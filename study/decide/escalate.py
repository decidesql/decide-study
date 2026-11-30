"""Which decisions to send to an LLM, and how to decide afterwards.

    python -m decide.escalate --tier s --oracle gold judge
    python -m decide.escalate --tier s --oracle gold --dry-run       # count the judge calls a judge run would need

Every policy gets the same oracle budget B (resolutions beyond the 200 human labels per literal used for
calibration). Selection rules:

    band   operator-local: the B unresolved events closest to 0.5 (an escalation band, as in JevDB), one round
    kim1   per-tuple prices (Kim, arXiv 2610.08089, Prop. 8.2 with symmetric prices): rank by c(i) * (1 - conf_i),
           where c(i) is the influence of event i on the answer under the deterministic per-event policy (events
           accepted iff q >= 0.5; rejected events count as false), in one round as in the paper
    kim    the same, recomputed in each of 4 adaptive rounds
    early  query-aware, deciding early: the exact expected reduction of the answer's error under per-event
           decisions at 0.5, in 4 adaptive rounds
    late   query-aware, deciding late: the exact expected reduction of the answer's expected symmetric difference
           (min(P, 1 - P) per candidate answer), in 4 adaptive rounds

Each selection is scored with three decision rules: early05 (an answer is returned iff its lineage is satisfied by
the per-event decisions at 0.5), early (the same with the single threshold t* that minimizes the answer's expected
error under the calibrated probabilities; kim and early select under t* too), and late (iff the marginal exceeds 0.5).

Oracles: `gold` (human labels) and `judge` (gpt-oss-120b, decide/judge.py, cached). With the judge, a resolved event
is set either to the judge's answer (`hard`) or to its posterior given the judge's sensitivity and specificity,
measured on a balanced sample (`bayes`). `llm` and `llm_cal` replay an LLM's answers on every decision
(decide/llm.py, --judge-llm): `llm` takes the answer as final; `llm_cal` sets the event to P(gold | p, answer), fit on
the same 200 labeled events per literal (where the judge's answers are known), and adds the selection rule
`noisy`: the expected reduction of the late answer's loss when the judge's answer only moves the event to q1 or q0.
Rows then also carry `symdiff_judge`, the error against the answer the judge's own decisions give.

Queries are conjunctions of (possibly negated) ORs over events grouped by answer: existence (one literal),
AND of ORs on different decisions (fire and crash), and negation (crash but no fire), on vehicles, movies and
products (products are included when their tapes exist; --only selects domains).
"""

from __future__ import annotations

import argparse
import asyncio
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .judge import Judge, sens_spec
from .late_vs_early import load_tapes, set_scores
from .late_vs_early_movies import load as load_movies
from .bench_products import load as load_products
from .tasks import SUITES

OUT = Path(__file__).resolve().parents[1] / "results" / "escalate"
ROUNDS = 4
LABELS = 200
BALANCED_K = {"nhtsa": 100, "movies": 150, "products": 150}


@dataclass
class Lit:
    name: str
    positive: bool
    mask: np.ndarray      # which items carry an event of this literal
    p: np.ndarray         # raw model probability that the event holds, per item
    y: np.ndarray         # gold, per item
    qid: str
    flip: bool            # the event is the negation of the judge's question


@dataclass
class Query:
    domain: str
    name: str
    pos: np.ndarray       # per literal: positive?
    group: np.ndarray     # per event: answer code
    lit: np.ndarray       # per event: literal index
    p: np.ndarray         # per event: raw probability
    y: np.ndarray         # per event: gold
    item: np.ndarray      # per event: item id (for the judge)
    qid: np.ndarray
    flip: np.ndarray
    n_groups: int


def build(domain: str, name: str, lits: list[Lit], groups: np.ndarray) -> Query:
    codes, uniq = pd.factorize(groups)
    parts = []
    for li, L in enumerate(lits):
        idx = np.where(L.mask)[0]
        parts.append(pd.DataFrame({"group": codes[idx], "lit": li, "p": L.p[idx], "y": L.y[idx], "row": idx,
                                   "qid": L.qid, "flip": L.flip}))
    d = pd.concat(parts, ignore_index=True)
    return Query(domain, name, np.array([L.positive for L in lits]), d.group.values, d.lit.values,
                 d.p.values.astype(float), d.y.values.astype(int), d.row.values, d.qid.values, d.flip.values,
                 len(uniq))


# ----------------------------------------------------------------------------------------- lineage algebra


def lit_stats(Q: Query, q: np.ndarray, t: float = 0.5):
    G, L = Q.n_groups, len(Q.pos)
    lg = np.log(np.clip(1 - q, 1e-12, 1))
    key = Q.group * L + Q.lit
    log_none = np.bincount(key, weights=lg, minlength=G * L).reshape(G, L)
    acc = np.bincount(key, weights=(q >= t).astype(float), minlength=G * L).reshape(G, L)
    return lg, log_none, acc, 1 - np.exp(log_none)


def best_threshold(Q: Query, q: np.ndarray) -> float:
    """The single per-event threshold whose early decisions minimize the answer's expected symmetric difference
    under the calibrated probabilities (no labels needed): the best rule in the class of per-event policies with one
    threshold, which is what an output target pushed down through prices yields (Kim, Prop. 8.2)."""
    G, L = Q.n_groups, len(Q.pos)
    _, _, _, P = lit_stats(Q, q)
    Pa = answer_prob(Q, P)
    maxq = np.full(G * L, -1.0)
    np.maximum.at(maxq, Q.group * L + Q.lit, q)
    maxq = maxq.reshape(G, L)
    grid = np.unique(np.concatenate([[0.5], np.quantile(q[(q > 0.01) & (q < 0.99)], np.linspace(0, 1, 41))
                                     if ((q > 0.01) & (q < 0.99)).any() else []]))
    best, best_t = np.inf, 0.5
    for t in grid:
        R = np.where(Q.pos, maxq >= t, maxq < t).all(1)
        e = np.where(R, 1 - Pa, Pa).sum()
        if e < best - 1e-9:
            best, best_t = e, float(t)
    return best_t


def answer_prob(Q: Query, P: np.ndarray) -> np.ndarray:
    return np.where(Q.pos, P, 1 - P).prod(1)


def early_answers(Q: Query, acc: np.ndarray) -> np.ndarray:
    return np.where(Q.pos, acc > 0, acc == 0).all(1)


def _rest(M_: np.ndarray, op) -> np.ndarray:
    L = M_.shape[1]
    return np.stack([op(np.delete(M_, l, 1), 1) if L > 1 else np.ones(M_.shape[0], M_.dtype)
                     for l in range(L)], 1)


def loss(P: np.ndarray) -> np.ndarray:
    return np.minimum(P, 1 - P)


def gains(Q: Query, q: np.ndarray, resolved: np.ndarray, rule: str, t: float = 0.5, ctx: dict | None = None
          ) -> np.ndarray:
    g, l, sgn = Q.group, Q.lit, Q.pos[Q.lit]
    if rule == "kim":
        qp = np.where(q >= t, q, 0.0)
        lgp, log_none_p, _, Pp = lit_stats(Q, qp)
        restF = _rest(np.where(Q.pos, Pp, 1 - Pp), np.prod)
        c = np.exp(log_none_p[g, l] - lgp) * restF[g, l]
        gain = c * np.minimum(q, 1 - q)
    else:
        lg, log_none, acc, P = lit_stats(Q, q, t)
        F = np.where(Q.pos, P, 1 - P)
        restF = _rest(F, np.prod)[g, l]
        P_wo = 1 - np.exp(log_none[g, l] - lg)
        P_now = restF * F[g, l]
        P1 = restF * np.where(sgn, 1.0, 0.0)
        P0 = restF * np.where(sgn, P_wo, 1 - P_wo)
        if rule == "late":
            gain = loss(P_now) - (q * loss(P1) + (1 - q) * loss(P0))
        elif rule == "noisy":   # late, with a noisy judge: the event becomes q1 or q0, not 1 or 0
            def after(qn):
                Pl = 1 - np.exp(log_none[g, l] - lg + np.log(np.clip(1 - qn, 1e-12, 1)))
                return restF * np.where(sgn, Pl, 1 - Pl)
            gain = loss(P_now) - (ctx["pi"] * loss(after(ctx["q1"])) + (1 - ctx["pi"]) * loss(after(ctx["q0"])))
        else:  # early
            r = np.where(Q.pos, acc > 0, acc == 0)
            restR = _rest(r, np.all)[g, l]
            acc_wo = acc[g, l] - (q >= t)
            R_now = restR & r[g, l]
            R1 = restR & sgn
            R0 = restR & np.where(sgn, acc_wo > 0, acc_wo == 0)

            def err(R, P):
                return np.where(R, 1 - P, P)
            gain = err(R_now, P_now) - (q * err(R1, P1) + (1 - q) * err(R0, P0))
    gain = gain.astype(float)
    gain[resolved] = -np.inf
    return gain


# -------------------------------------------------------------------------------------------- simulation


class Oracle:
    """gold; judge (live, decide/judge.py); llm and llm_cal (an LLM's recorded answers on every decision,
    decide/llm.py; llm_cal turns each answer into P(gold | decision-model p, answer), fit on the labeled items)."""

    def __init__(self, kind: str, judges: dict | None = None, rates: dict | None = None, tapes: dict | None = None):
        self.kind, self.judges, self.rates, self.tapes = kind, judges or {}, rates or {}, tapes or {}
        self._answers: dict[int, np.ndarray] = {}

    def answers(self, Q: Query) -> np.ndarray:
        """The LLM's answer for every event of Q (flipped for negated questions; -1 when missing)."""
        if id(Q) not in self._answers:
            J, ids = self.tapes[Q.domain]
            a = np.array([J.get((ids[r], qid), (-1, None))[0] for r, qid in zip(Q.item, Q.qid)], float)
            a = np.where(a < 0, -1, np.where(Q.flip, 1 - a, a)).astype(int)
            self._answers[id(Q)] = a
        return self._answers[id(Q)]

    async def ask(self, Q: Query, idx: np.ndarray) -> np.ndarray:
        if self.kind == "gold" or len(idx) == 0:
            return Q.y[idx].copy()
        if self.kind in ("llm", "llm_cal"):
            return self.answers(Q)[idx].copy()
        judge, items = self.judges[Q.domain]
        ans = await judge.answer([(items[r], q) for r, q in zip(Q.item[idx], Q.qid[idx])])
        a = np.array([-1 if x is None else x for x in ans])
        return np.where(a < 0, -1, np.where(Q.flip[idx], 1 - a, a))

    def posterior(self, Q: Query, idx: np.ndarray, a: np.ndarray, q: np.ndarray) -> np.ndarray:
        out = np.empty(len(idx))
        for j, (i, ans) in enumerate(zip(idx, a)):
            sens, spec = self.rates[(Q.domain, Q.qid[i])]
            if Q.flip[i]:
                sens, spec = spec, sens
            pr = q[i]
            out[j] = (pr * sens / (pr * sens + (1 - pr) * (1 - spec)) if ans == 1
                      else pr * (1 - sens) / (pr * (1 - sens) + (1 - pr) * spec))
        return out


def judge_maps(p: np.ndarray, y: np.ndarray, a: np.ndarray, idx: np.ndarray, w: np.ndarray) -> dict:
    """From the labeled events of one literal: q1, q0 = P(gold | p, judge says yes / no), and pi = P(judge says yes
    | p), each a logistic regression on the logit of the decision model's raw p (and the judge's answer)."""
    from sklearn.linear_model import LogisticRegression
    z = M.logit(p)
    ok = idx[a[idx] >= 0]
    wk = w[np.isin(idx, ok)]
    out = {}
    if len(set(y[ok])) > 1 and len(set(a[ok])) > 1:
        m = LogisticRegression(C=1.0, max_iter=1000).fit(np.c_[z[ok], a[ok]], y[ok], sample_weight=wk)
        out["q1"] = m.predict_proba(np.c_[z, np.ones_like(z)])[:, 1]
        out["q0"] = m.predict_proba(np.c_[z, np.zeros_like(z)])[:, 1]
    else:   # too few labels to separate: trust the judge as the band's accuracy allows
        base = float(np.average(y[ok], weights=wk)) if len(ok) else 0.5
        out["q1"], out["q0"] = np.full(len(p), max(base, 0.9)), np.full(len(p), min(base, 0.1))
    if len(set(a[ok])) > 1:
        m = LogisticRegression(C=1.0, max_iter=1000).fit(z[ok].reshape(-1, 1), a[ok], sample_weight=wk)
        out["pi"] = m.predict_proba(z.reshape(-1, 1))[:, 1]
    else:
        out["pi"] = np.full(len(p), float(a[ok].mean()) if len(ok) else 0.5)
    return out


async def simulate(Q: Query, q0: np.ndarray, labeled: np.ndarray, budget: int, sel: str, oracle: Oracle,
                   bayes: bool, ctx: dict | None = None):
    q, res = q0.copy(), labeled.copy()
    q[labeled] = Q.y[labeled]
    asked = []

    async def resolve(idx):
        a = await oracle.ask(Q, idx)
        ok = a >= 0
        idx_ok = idx[ok]
        if oracle.kind == "llm_cal":
            q[idx_ok] = np.where(a[ok] == 1, ctx["q1"][idx_ok], ctx["q0"][idx_ok])
        else:
            q[idx_ok] = oracle.posterior(Q, idx_ok, a[ok], q) if bayes else a[ok]
        res[idx] = True
        asked.append((idx, a))

    if sel == "band":
        cand = np.where(~res)[0]
        await resolve(cand[np.argsort(np.abs(q0[cand] - 0.5), kind="stable")[:budget]])
    else:
        rounds = 1 if sel == "kim1" else ROUNDS
        rule = "kim" if sel.startswith("kim") else sel
        left = budget
        for r in range(rounds):
            k = left // (rounds - r)
            left -= k
            if k <= 0:
                continue
            gn = gains(Q, q, res, rule, best_threshold(Q, q) if rule in ("kim", "early") else 0.5, ctx)
            top = np.argsort(-gn, kind="stable")[:k]
            await resolve(top[np.isfinite(gn[top])])
    idx = np.concatenate([i for i, _ in asked]) if asked else np.array([], int)
    a = np.concatenate([x for _, x in asked]) if asked else np.array([], int)
    return q, idx, a


def score(Q: Query, q: np.ndarray, truth: set) -> dict:
    _, _, acc, P = lit_stats(Q, q)
    _, _, acc_t, _ = lit_stats(Q, q, best_threshold(Q, q))
    return {"early05": set_scores(set(np.where(early_answers(Q, acc))[0]), truth),
            "early": set_scores(set(np.where(early_answers(Q, acc_t))[0]), truth),
            "late": set_scores(set(np.where(answer_prob(Q, P) > 0.5)[0]), truth)}


async def run_query(Q: Query, model: str, reps: int, budgets: list[int], oracles: dict, rng,
                    picked: set | None = None) -> list[dict]:
    _, _, accy, Py = lit_stats(Q, Q.y.astype(float))
    truth = set(np.where(answer_prob(Q, Py) > 0.5)[0])
    jobs, meta = [], []
    llm_oracle = next((o for o, _ in oracles.values() if o.kind in ("llm", "llm_cal")), None)
    truth_j = None
    if llm_oracle is not None:
        aj = llm_oracle.answers(Q)
        _, _, _, Pj = lit_stats(Q, np.where(aj < 0, 0, aj).astype(float))
        truth_j = set(np.where(answer_prob(Q, Pj) > 0.5)[0])
    for rep in range(reps):
        q0 = np.empty(len(Q.p))
        lab = np.zeros(len(Q.p), bool)
        ctx = None if llm_oracle is None else {k: np.empty(len(Q.p)) for k in ("q1", "q0", "pi")}
        for li in range(len(Q.pos)):
            ev = np.where(Q.lit == li)[0]
            idx, w = M._sample(Q.p[ev], LABELS, rng, stratified=True)
            q0[ev] = M.fit_map(Q.p[ev], Q.y[ev], idx, w, "platt")
            lab[ev[idx]] = True
            if ctx is not None:
                for k, v in judge_maps(Q.p[ev], Q.y[ev], llm_oracle.answers(Q)[ev], idx, w).items():
                    ctx[k][ev] = v
        for B in budgets:
            for oname, (oracle, bayes) in oracles.items():
                sels = ["band", "kim1", "kim", "early", "late"] + (["noisy"] if oracle.kind == "llm_cal" else [])
                for sel in sels:
                    jobs.append(simulate(Q, q0, lab, B, sel, oracle, bayes, ctx))
                    meta.append({"domain": Q.domain, "query": Q.name, "model": model, "rep": rep, "budget": B,
                                 "select": sel, "oracle": oname, "answers_true": len(truth)})
    results = await asyncio.gather(*jobs)
    rows = []
    for m, (q, idx, a) in zip(meta, results):
        if picked is not None:
            picked.update(zip(Q.item[idx].tolist(), Q.qid[idx].tolist()))
        sc = score(Q, q, truth)
        sj = score(Q, q, truth_j) if truth_j is not None else None
        wrong = int(((a >= 0) & (a != Q.y[idx])).sum())
        for rule in ("early05", "early", "late"):
            extra = {"symdiff_judge": sj[rule]["symdiff"]} if sj else {}
            rows.append({**m, "decide": rule, **sc[rule], **extra, "asked": len(idx), "oracle_wrong": wrong,
                         "unparsed": int((a < 0).sum())})
    return rows


# ------------------------------------------------------------------------------------------------ queries


def nhtsa_queries(tier: str, tapes: dict | None = None):
    """Queries per decider. `tapes` (name -> DataFrame of P(yes) per atom, aligned with the tier's complaints)
    replaces the recorded decision-model tapes when given."""
    items, recorded = load_tapes(tier)
    tapes = recorded if tapes is None else tapes
    vids = items.vid.values
    out = []
    for model, p in tapes.items():
        def lit(a, positive=True):
            return Lit(a, positive, np.ones(len(items), bool), p[a].values.astype(float),
                       items[f"g_{a}"].astype(int).values, a, False)
        for a in ["fire", "crash", "injury", "towed"]:
            out.append((model, build("nhtsa", f"exists {a}", [lit(a)], vids)))
        out.append((model, build("nhtsa", "fire and crash", [lit("fire"), lit("crash")], vids)))
        out.append((model, build("nhtsa", "crash, no fire", [lit("crash"), lit("fire", False)], vids)))
    return items, out


def movies_queries(tier: str, tapes: dict | None = None):
    """Queries per decider. `tapes` (name -> Series of P(positive), aligned with the tier's reviews) replaces the
    recorded decision-model tapes when given."""
    rev, _, recorded = load_movies(tier)
    tapes = recorded if tapes is None else tapes
    top = rev.top_critic.astype(bool).values
    mids = rev.mid.values
    gpos = rev.g_positive.astype(int).values
    out = []
    for model, p in tapes.items():
        pp = p.values.astype(float)
        neg_top = Lit("negative top review", True, top, 1 - pp, 1 - gpos, "positive", True)
        pos_other = Lit("positive other review", True, ~top, pp, gpos, "positive", False)
        neg_other = Lit("negative other review", False, ~top, 1 - pp, 1 - gpos, "positive", True)
        out.append((model, build("movies", "exists negative top review", [neg_top], mids)))
        out.append((model, build("movies", "negative top and positive other", [neg_top, pos_other], mids)))
        out.append((model, build("movies", "negative top, no negative other", [neg_top, neg_other], mids)))
    return rev, out


def products_queries(tier: str, tapes: dict | None = None):
    """Queries per decider on the Products domain. `tapes` (name -> DataFrame of P(yes) for positive and negative,
    aligned with the tier's reviews) replaces the recorded decision-model tapes when given. The answers are products;
    the events are reviews, by verified buyers or not, and by whether other users found them helpful."""
    rev, recorded = load_products(tier)
    tapes = recorded if tapes is None else tapes
    ver = rev.verified.astype(bool).values
    helpful = rev.helpful_votes.values >= 1
    pids = rev.pid.values
    gpos, gneg = rev.g_positive.astype(int).values, rev.g_negative.astype(int).values
    out = []
    for model, p in tapes.items():
        pp, pn = p["positive"].values.astype(float), p["negative"].values.astype(float)
        neg_ver = Lit("negative verified review", True, ver, pn, gneg, "negative", False)
        neg_help = Lit("negative helpful review", True, helpful, pn, gneg, "negative", False)
        pos_unv = Lit("positive unverified review", True, ~ver, pp, gpos, "positive", False)
        no_neg_ver = Lit("negative verified review", False, ver, pn, gneg, "negative", False)
        out.append((model, build("products", "exists negative verified review", [neg_ver], pids)))
        out.append((model, build("products", "exists negative helpful review", [neg_help], pids)))
        out.append((model, build("products", "negative verified and positive unverified", [neg_ver, pos_unv], pids)))
        out.append((model, build("products", "positive unverified, no negative verified", [pos_unv, no_neg_ver],
                                 pids)))
    return rev, out


async def main_async(args) -> None:
    rng = np.random.default_rng(args.seed)
    domains = []
    items, nq = nhtsa_queries(args.tier)
    domains.append(("nhtsa", f"nhtsa_{args.tier}_atoms", items.item_id.astype(str).values, nq))
    if args.tier == "s":
        rev, mq = movies_queries(args.tier)
        domains.append(("movies", f"movies_{args.tier}_reviews", rev.index.astype(str).values, mq))
    if (Path(__file__).resolve().parents[1] / "results" / "raw" / f"products_{args.tier}_reviews").exists():
        prev, pq = products_queries(args.tier)
        domains.append(("products", f"products_{args.tier}_reviews", prev.index.astype(str).values, pq))
    if args.only:
        domains = [d for d in domains if d[0] in args.only]

    judges, rates, ctx = {}, {}, []
    if "judge" in args.oracle:
        for dom, suite_name, item_ids, _ in domains:
            suite = SUITES[suite_name](10 ** 7)
            j = Judge(suite, concurrency=args.concurrency)
            ctx.append(j)
            judges[dom] = (j, item_ids)
            qids = {"nhtsa": ["fire", "crash", "injury", "towed"], "movies": ["positive"],
                    "products": ["positive", "negative"]}[dom]
            for qid in qids:
                rates[(dom, qid)] = sens_spec(suite, qid, BALANCED_K[dom], qids)
        for j in ctx:
            await j.__aenter__()
        print("judge sensitivity, specificity:", {k: tuple(round(x, 3) for x in v) for k, v in rates.items()})
    oracles = {}
    if "gold" in args.oracle:
        oracles["gold"] = (Oracle("gold"), False)
    if {"llm", "llm_cal"} & set(args.oracle):
        from .llm import load as load_llm
        tapes = {dom: (load_llm(args.judge_llm, "zero", suite_name), item_ids)
                 for dom, suite_name, item_ids, _ in domains}
        for dom, (J, ids) in tapes.items():
            print(f"{args.judge_llm} answers for {dom}: {len(J)}")
        for kind in ("llm", "llm_cal"):
            if kind in args.oracle:
                oracles[kind] = (Oracle(kind, tapes=tapes), False)
    if "judge" in args.oracle:
        oracles["judge"] = (Oracle("judge", judges, rates), False)
        oracles["judge_bayes"] = (Oracle("judge", judges, rates), True)

    budgets = [int(b) for b in args.budgets.split(",")]
    rows, t0 = [], time.time()
    for dom, _, _, queries in domains:
        picked: set = set()
        for model, Q in queries:
            r = await run_query(Q, model, args.reps, budgets, oracles, rng, picked)
            rows += r
            print(f"{time.time() - t0:6.0f}s {dom} {model} {Q.name}: {len(Q.p)} events, {Q.n_groups} answers, "
                  f"distinct events resolved so far {len(picked)}"
                  + (f", judge calls so far {sum(j.calls for j in ctx)}" if ctx else ""), flush=True)
    for j in ctx:
        await j.__aexit__()
    if args.dry_run:
        return
    out = OUT / args.tier
    out.mkdir(parents=True, exist_ok=True)
    A = pd.DataFrame(rows)
    tag = "_".join(sorted(args.oracle)) + (f"_{'_'.join(args.only)}" if args.only else "") + \
        (f"_{args.tag}" if args.tag else "")
    A.to_csv(out / f"escalate_{tag}.csv", index=False)
    pd.set_option("display.width", 250)
    for (dom, oracle), d in A.groupby(["domain", "oracle"]):
        print(f"\n{dom}, oracle {oracle}: mean symmetric difference by budget (over models, queries, reps)")
        print(d.groupby(["select", "decide", "budget"]).symdiff.mean().unstack("budget").round(1).to_string())
    if ctx:
        print("judge calls", sum(j.calls for j in ctx), "tokens", [sum(j.tokens[i] for j in ctx) for i in (0, 1)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="s")
    ap.add_argument("--oracle", nargs="+", default=["gold"])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--budgets", default="0,25,50,100,200,400")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--judge-llm", default="gpt-oss-120b", help="for the llm and llm_cal oracles")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    ap.add_argument("--dry-run", action="store_true")
    asyncio.run(main_async(ap.parse_args()))
