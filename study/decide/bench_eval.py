"""DecideBench v1: every engine on every generated instance, against human gold and against each LLM's own answers.

    python -m decide.bench_eval --tier s                       # vehicles, movies (and products when its tapes exist)
    python -m decide.bench_eval --tier m --domains vehicles    # decision models only (no LLM answers at M)
    python -m decide.bench_eval --tier s --check               # consistency checks only

Engines (each over the domain's recorded decisions; no model calls):
    decision model   elephant-1, pplx-decider-v1.2, pplx-decider-flash-v1.2 (recorded tapes, packed)
    LLM              open-weight LLMs through the gateway (decide/llm.py), variants zero and few, when they answered
                     at least 98% of the domain's decisions
    cascade-raw      the decision model, calibrated; decisions whose calibrated p is in [lo, hi] take the LLM's yes/no
    cascade-cal      the same, with the LLM's answer turned into P(gold | p, answer) (escalate.judge_maps)
Bands [0.2, 0.8] and [0.1, 0.9]. Every engine gets 200 stratified human labels per atom (drawn by its own scores; a
cascade uses its decision model's draw), in 5 repetitions; labeled decisions take their gold value.

Rules:
    as-is   the engine's own decisions (p >= 0.5; an LLM's yes/no); no labels
    tuned   calibrated, then hard decisions: sets at the single threshold that minimizes the answer's expected error
            (escalate.best_threshold); counts, HAVING and top-k at 0.5 on the calibrated probability
    prob    calibrated, then probabilistic answers: answer marginals > 0.5 (sets), expected counts (counts), the
            Poisson-binomial tail > 0.5 (HAVING), ranking by expected count (top-k)

Metrics, per reference answer (gold, or one LLM's own answers run through the same query):
    set, having   symmetric difference (`loss`) and F1
    count         mean relative error over groups, |est - ref| / max(ref, 1) (`loss`)
    topk          precision at k with ties in the reference (`f1` holds P@k; `loss` = 1 - P@k)
Output: results/bench/eval_<tier>.csv and summaries printed per template and engine family.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import metrics as M
from .bench_queries import DOMAIN_DB, OUT, Instance, Lit, generate, pb_tail, sql_connection, to_keyed
from .escalate import Query, answer_prob, best_threshold, early_answers, judge_maps, lit_stats
from .llm import load as load_llm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
DMS = ["elephant-1", "pplx-decider-v1.2", "pplx-decider-flash-v1.2"]
LLMS = ["gpt-oss-120b", "llama-4-maverick-17b-128e-fp8", "mistral-large-3-675b-2512-fp4"]
SHORT = {"gpt-oss-120b": "gpt-oss", "llama-4-maverick-17b-128e-fp8": "maverick",
         "mistral-large-3-675b-2512-fp4": "mistral", "llama-3.1-405b-instruct-fp8": "llama405b"}
VARIANTS = ["zero", "few", "logprob"]          # decide/llm.py prompt variants; logprob: P(yes) from token probabilities
FAMILY = {"zero": "LLM", "few": "LLM few-shot", "logprob": "LLM logprob"}
SUFFIX = {"zero": "", "few": "-few", "logprob": "-lp"}
BANDS = [(0.2, 0.8), (0.1, 0.9)]
LABELS = 200
COVER = 0.98


# ======================================================================================== domain data


class Data:
    """Items of one domain and tier, with gold, decision-model tapes and LLM answers per atom, aligned by item."""

    def __init__(self, domain: str, tier: str):
        self.domain, self.tier = domain, tier
        con = duckdb.connect(str(DOMAIN_DB[domain]), read_only=True)
        if domain == "vehicles":
            self.suite, self.atoms = f"nhtsa_{tier}_atoms", ["fire", "crash", "injury", "towed"]
            df = con.execute(f"SELECT cid AS item_id, g_fire, g_crash, g_injury, g_towed FROM complaint "
                             f"JOIN tier_{tier} USING (vid) ORDER BY cid").df()
        elif domain == "movies":
            self.suite, self.atoms = f"movies_{tier}_reviews", ["positive"]
            df = con.execute(f"SELECT rid AS item_id, g_positive FROM review JOIN tier_{tier} USING (mid) "
                             f"ORDER BY rid").df()
        else:
            self.suite, self.atoms = f"products_{tier}_reviews", ["positive", "negative"]
            df = con.execute(f"SELECT rid AS item_id, g_positive, g_negative FROM review JOIN tier_{tier} USING (pid) "
                             f"ORDER BY rid").df()
        con.close()
        self.ids = df.item_id.values.astype(np.int64)
        self.pos = pd.Series(np.arange(len(df)), index=self.ids)
        self.gold = {a: df[f"g_{a}"].astype(int).values for a in self.atoms}
        self.dm = self._tapes()
        self.llm = self._llms()

    def _tapes(self) -> dict:
        out = {}
        for m in DMS:
            files = list((RAW / self.suite / m / "packed").glob("shard-*.parquet"))
            if not files:
                continue
            d = pd.concat([pd.read_parquet(f, columns=["item_id", "qid", "p", "error"]) for f in files])
            d = d[d.error.isna() & d.qid.isin(self.atoms)].drop_duplicates(["item_id", "qid"], keep="last")
            d["item_id"] = d.item_id.astype(np.int64)
            P = d.pivot(index="item_id", columns="qid", values="p").reindex(self.ids)
            if P[self.atoms].notna().all(axis=1).mean() < COVER:
                print(f"  skipping {m} on {self.domain}: {P.notna().all(axis=1).sum()} of {len(self.ids)} items")
                continue
            out[m] = {a: P[a].fillna(0.5).values.astype(float) for a in self.atoms}
        return out

    def _llms(self) -> dict:
        out = {}
        if self.tier != "s":
            return out
        for m in list(LLMS) + ["llama-3.1-405b-instruct-fp8"]:
            for v in VARIANTS:
                L = load_llm(m, v, self.suite)
                n = sum(1 for (i, q) in L if q in self.atoms)
                if n < COVER * len(self.ids) * len(self.atoms):
                    continue
                st = {}
                for a in self.atoms:
                    ans = np.array([L.get((str(i), a), (np.nan, None))[0] for i in self.ids], float)
                    conf = np.array([np.nan if (x := L.get((str(i), a), (None, None))[1]) is None else x
                                     for i in self.ids], float)
                    conf = np.where(np.isnan(conf), 0.5, conf)
                    a01 = np.where(np.isnan(ans), 0, ans)
                    # P(yes) consistent with the answer, so that p >= 0.5 iff the LLM said yes
                    st[a] = (np.where(a01 == 1, np.maximum(conf, 0.5), np.minimum(conf, 0.5 - 1e-9)),
                             np.where(np.isnan(ans), -1, ans).astype(int))
                out[(m, v)] = st
        return out


# ======================================================================================== compiled instances


class Compiled:
    """An instance's lineage as arrays: per event its answer code, literal, item position, atom and negation."""

    def __init__(self, inst: Instance, lin: pd.DataFrame, data: Data):
        self.inst = inst
        lin = lin.drop_duplicates(["ans", "lit", "item_id"])
        codes, self.keys = pd.factorize(lin.ans)
        self.group = codes.astype(np.int64)
        self.lit = lin.lit.values.astype(np.int64)
        self.item = data.pos.reindex(lin.item_id.values.astype(np.int64)).values
        if np.isnan(self.item.astype(float)).any():
            raise ValueError(f"{inst.qid}: lineage items outside the tier")
        self.item = self.item.astype(np.int64)
        self.atom = np.array([inst.lits[l].atom for l in self.lit])
        self.neg = np.array([inst.lits[l].neg for l in self.lit])
        self.pos = np.array([L.positive for L in inst.lits])
        self.G = len(self.keys)
        self.kind, self.k = inst.kind, inst.k

    def values(self, S: dict) -> np.ndarray:
        v = np.empty(len(self.item))
        for a in np.unique(self.atom):
            m = self.atom == a
            v[m] = S[a][self.item[m]]
        return np.where(self.neg, 1 - v, v)

    def query(self, v: np.ndarray) -> Query:
        return Query(self.inst.domain, self.inst.qid, self.pos, self.group, self.lit, v, np.zeros(len(v), int),
                     self.item, self.atom, self.neg, self.G)

    # ---------------------------------------------------------------- answers under a rule
    def answer(self, S: dict, rule: str):
        """rule: hard (decisions at 0.5), tuned (sets: the best single threshold), prob. Returns a bool array over
        answers (set, having), or values per answer (count, topk)."""
        v = self.values(S)
        if self.kind == "set":
            Q = self.query(v)
            if rule == "prob":
                return answer_prob(Q, lit_stats(Q, v)[3]) > 0.5
            t = best_threshold(Q, v) if rule == "tuned" else 0.5
            return early_answers(Q, lit_stats(Q, v, t)[2])
        if rule == "prob":
            if self.kind == "having":
                out = np.zeros(self.G, bool)
                order = np.argsort(self.group, kind="stable")
                g, vv = self.group[order], v[order]
                bounds = np.flatnonzero(np.diff(g)) + 1
                for gi, chunk in zip(np.split(g, bounds), np.split(vv, bounds)):
                    out[gi[0]] = pb_tail(chunk.tolist(), self.k) > 0.5
                return out
            return np.bincount(self.group, weights=v, minlength=self.G)
        hard = np.bincount(self.group, weights=(v >= 0.5).astype(float), minlength=self.G)
        if self.kind == "having":
            return hard >= self.k
        if self.kind == "topk":   # ties among hard counts broken by the expected count
            return hard + 1e-6 * np.bincount(self.group, weights=v, minlength=self.G) / max(1, len(v))
        return hard

    def score(self, ans, ref) -> tuple[float, float]:
        """(loss, quality): set/having: (symmetric difference, F1); count: (mean relative error, nan);
        topk: (1 - P@k, P@k) with ties in the reference."""
        if self.kind in ("set", "having"):
            tp = int((ans & ref).sum())
            n_p, n_r = int(ans.sum()), int(ref.sum())
            return float(n_p + n_r - 2 * tp), (2 * tp / (n_p + n_r) if n_p + n_r else 1.0)
        if self.kind == "count":
            return float(np.mean(np.abs(ans - ref) / np.maximum(ref, 1))), float("nan")
        k = min(self.k, self.G)
        top = np.argsort(-ans, kind="stable")[:k]
        ck = np.sort(ref)[::-1][k - 1]
        p = float((ref[top] >= ck).mean())
        return 1 - p, p

    def ref(self, S: dict):
        if self.kind == "topk":   # plain counts: ties stay ties
            return np.bincount(self.group, weights=(self.values(S) >= 0.5).astype(float), minlength=self.G)
        return self.answer(S, "hard")


# ======================================================================================== engines


def calibrate(p: np.ndarray, y: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx, w = M._sample(p, LABELS, rng, stratified=True)
    q = M.fit_map(p, y, idx, w, "platt")
    q[idx] = y[idx]
    return q, idx, w


def engines(data: Data, reps: int, seed: int = 17):
    """Yields (meta, rep, rules) where rules maps a rule to the state it evaluates ({atom: values}) and the rule kind.
    as-is states do not depend on the label draw and are yielded once (rep 0)."""
    rng = np.random.default_rng(seed)
    for rep in range(reps):
        dm_cal = {}
        for m, P in data.dm.items():
            cal = {a: calibrate(P[a], data.gold[a], rng) for a in data.atoms}
            dm_cal[m] = cal
            rules = {"tuned": ({a: cal[a][0] for a in data.atoms}, "tuned"),
                     "prob": ({a: cal[a][0] for a in data.atoms}, "prob")}
            if rep == 0:
                rules["as-is"] = (P, "hard")
            yield {"family": "decision model", "engine": m, "dm": m, "llm": "", "variant": "", "band": ""}, rep, rules, None
        for (m, v), L in data.llm.items():
            P = {a: L[a][0] for a in data.atoms}
            cal = {a: calibrate(P[a], data.gold[a], rng)[0] for a in data.atoms}
            rules = {"tuned": (cal, "tuned"), "prob": (cal, "prob")}
            if rep == 0:
                rules["as-is"] = (P, "hard")
            yield ({"family": FAMILY[v], "engine": f"{SHORT[m]}" + SUFFIX[v],
                    "dm": "", "llm": SHORT[m], "variant": v, "band": ""}, rep, rules, None)
        for dm, cal in dm_cal.items():
            for (m, v), L in data.llm.items():
                if v == "few":
                    continue
                for lo, hi in BANDS:
                    raw, calb, esc = {}, {}, {}
                    for a in data.atoms:
                        q, idx, w = cal[a]
                        lab = np.zeros(len(q), bool)
                        lab[idx] = True
                        band = (q >= lo) & (q <= hi) & ~lab & (L[a][1] >= 0)
                        esc[a] = band
                        raw[a] = np.where(band, L[a][1], q).astype(float)
                        jm = judge_maps(data.dm[dm][a], data.gold[a], L[a][1], idx, w)
                        calb[a] = np.where(band, np.where(L[a][1] == 1, jm["q1"], jm["q0"]), q)
                    for kind, S in [("cascade-raw", raw), ("cascade-cal", calb)]:
                        rules = {"as-is": (S, "hard"), "tuned": (S, "tuned"), "prob": (S, "prob")}
                        yield ({"family": kind, "engine": f"{dm}>{SHORT[m]}{SUFFIX[v]}@{lo:.1f}-{hi:.1f}", "dm": dm,
                                "llm": SHORT[m], "variant": v, "band": f"{lo:.1f}-{hi:.1f}"}, rep, rules, esc)


# ======================================================================================== checks


def check(data: Data, comp: list[Compiled]) -> dict:
    """1. The probabilistic SQL equals the lineage evaluation (gold, and the raw tape of the first decision model).
    2. The user-facing SQL with hard decide() predicates on gold equals the gold answer."""
    stats = {"instances": len(comp), "sql_prob_max_abs_diff": 0.0, "sql_gold_mismatch": 0, "decide_sql_mismatch": 0}
    m0 = next(iter(data.dm))
    for name, S in [("gold", {a: data.gold[a].astype(float) for a in data.atoms}), (m0, data.dm[m0])]:
        dec = pd.concat([pd.DataFrame({"item_id": data.ids, "atom": a, "v": S[a]}) for a in data.atoms])
        con = sql_connection(data.domain, dec)
        for c in comp:
            got = con.execute(c.inst.sql()).df().set_index("ans").value.reindex(c.keys).fillna(0).values
            v = c.values(S)
            if c.kind == "set":
                Q = c.query(v)
                want = answer_prob(Q, lit_stats(Q, v)[3])
            elif c.kind == "having":
                order = np.argsort(c.group, kind="stable")
                want = np.zeros(c.G)
                for g in range(c.G):
                    want[g] = pb_tail(v[c.group == g].tolist(), c.k)
            else:
                want = np.bincount(c.group, weights=v, minlength=c.G)
            diff = float(np.max(np.abs(got - want))) if len(got) else 0.0
            stats["sql_prob_max_abs_diff"] = max(stats["sql_prob_max_abs_diff"], diff)
            if diff > 1e-6:
                print(f"  SQL/lineage mismatch on {c.inst.qid} ({name}): {diff:.2e}")
            if name == "gold":
                ref = c.ref(S)
                d = con.execute(to_keyed(c.inst.sql_decide)).df()
                d["ans"] = d.ans.astype(str)
                if c.kind in ("set", "having"):
                    ok = set(d.ans) == set(np.asarray(c.keys)[ref])
                elif c.kind == "count":
                    got_c = d.set_index("ans").value.reindex(c.keys).fillna(0).values
                    ok = np.allclose(got_c, ref)
                else:
                    ok = sorted(d.value.tolist(), reverse=True) == sorted(ref, reverse=True)[:len(d)]
                if not ok:
                    stats["decide_sql_mismatch"] += 1
                    print(f"  user-facing SQL differs from the gold answer on {c.inst.qid}")
        con.close()
    return stats


def check_nine(data: Data, comp: list[Compiled]) -> list[dict]:
    """The nine queries of decide/escalate.py against the matching generated instances, per decision-model tape."""
    from .escalate import movies_queries, nhtsa_queries
    rows = []
    if data.domain == "vehicles":
        _, qs = nhtsa_queries(data.tier)
        match = {"exists fire": ("T2", {"atom": "fire", "make": None}),
                 "exists crash": ("T2", {"atom": "crash", "make": None}),
                 "exists injury": ("T2", {"atom": "injury", "make": None}),
                 "exists towed": ("T2", {"atom": "towed", "make": None}),
                 "fire and crash": ("T3", {"atoms": ["crash", "fire"]}),
                 "crash, no fire": ("T4", {"atom": "crash", "not_atom": "fire"})}
        from .late_vs_early import load_tapes
        items, _ = load_tapes(data.tier)
        keys = pd.factorize(items.vid.values)[1].astype(str)
    else:
        _, qs = movies_queries(data.tier)
        match = {"exists negative top review": ("T2", {"polarity": "negative", "critics": "top", "genre": None}),
                 "negative top and positive other": ("T3", {"top": "negative", "other": "positive", "genre": None}),
                 "negative top, no negative other": ("T4", {"top": "negative", "not_other": "negative"})}
        from .late_vs_early_movies import load
        rev, _, _ = load(data.tier)
        keys = pd.factorize(rev.mid.values)[1].astype(str)
    for model, Q in qs:
        if Q.name not in match or model not in data.dm:
            continue
        t, params = match[Q.name]
        cands = [c for c in comp if c.inst.template == t and all(
            (sorted(c.inst.params.get(k)) == sorted(v) if isinstance(v, list) else c.inst.params.get(k) == v)
            for k, v in params.items()) and c.inst.params.get("min_year") is None]
        if not cands:
            rows.append({"query": Q.name, "model": model, "found": False})
            continue
        c = cands[0]
        if Q.name == "fire and crash" and c.inst.lits[0].atom != "fire":
            pass   # AND is symmetric
        P_off = answer_prob(Q, lit_stats(Q, Q.p)[3])
        hard_off = early_answers(Q, lit_stats(Q, Q.p, 0.5)[2])
        off = pd.Series(P_off, index=keys)
        S = data.dm[model]
        v = c.values(S)
        Qn = c.query(v)
        P_new = pd.Series(answer_prob(Qn, lit_stats(Qn, v)[3]), index=np.asarray(c.keys))
        hard_new = set(np.asarray(c.keys)[c.answer(S, "hard")])
        common = P_new.index.intersection(off.index)
        rows.append({"query": Q.name, "model": model, "found": True,
                     "max_abs_diff": float((P_new.reindex(common) - off.reindex(common)).abs().max()),
                     "outside_answers": int((off.drop(common, errors="ignore") > 0.5).sum()),
                     "late_sets_equal": set(off.index[off > 0.5]) == set(P_new.index[P_new > 0.5]),
                     "asis_sets_equal": set(np.asarray(keys)[hard_off]) == hard_new})
    return rows


# ======================================================================================== main


def run(domain: str, tier: str, reps: int, only_check: bool) -> pd.DataFrame | None:
    t0 = time.time()
    data = Data(domain, tier)
    print(f"{domain} {tier}: {len(data.ids)} items; decision models {list(data.dm)}; LLMs {list(data.llm)}")
    if not data.dm:
        print(f"  no decision-model tapes for {domain} {tier}")
        return None
    insts = generate(domain, tier)
    con = duckdb.connect(str(DOMAIN_DB[domain]), read_only=True)
    comp = [Compiled(x, con.execute(x.lineage_sql()).df(), data) for x in insts]
    con.close()
    print(f"  {len(comp)} instances compiled in {time.time() - t0:.0f}s")
    if tier == "s" or only_check:
        st = check(data, comp)
        nine = check_nine(data, comp) if domain in ("vehicles", "movies") else []
        print(f"  checks: {st}")
        if nine:
            print(pd.DataFrame(nine).to_string())
        with open(OUT / f"checks_{domain}_{tier}.json", "w") as f:
            json.dump({"sql": st, "nine": nine}, f, indent=1, default=str)
        if only_check:
            return None
    refs = {"gold": {a: data.gold[a].astype(float) for a in data.atoms}}
    for (m, v), L in data.llm.items():
        if v == "zero" or (v == "logprob" and (m, "zero") not in data.llm):
            refs[SHORT[m]] = {a: (L[a][1] == 1).astype(float) for a in data.atoms}
    R = {r: [c.ref(S) for c in comp] for r, S in refs.items()}
    rows = []
    for meta, rep, rules, esc in engines(data, reps):
        for rule, (S, how) in rules.items():
            for ci, c in enumerate(comp):
                ans = c.answer(S, how)
                base = {"domain": domain, "tier": tier, "qid": c.inst.qid, "template": c.inst.template,
                        "kind": c.kind, **meta, "rule": rule, "rep": rep}
                if esc is not None:
                    e = np.zeros(len(c.item), bool)
                    for a in np.unique(c.atom):
                        m = c.atom == a
                        e[m] = esc[a][c.item[m]]
                    base["esc_events"] = int(e.sum())
                    base["events"] = len(e)
                for r in refs:
                    loss, qual = c.score(ans, R[r][ci])
                    rows.append({**base, "ref": r, "loss": loss, "quality": qual,
                                 "ref_size": int(R[r][ci].sum()) if c.kind in ("set", "having") else c.G})
        if rep == 0 and meta["family"] in ("decision model", "LLM"):
            print(f"  {meta['engine']} done ({time.time() - t0:.0f}s)", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / f"eval_{domain}_{tier}.csv", index=False)
    print(f"  {len(D)} rows in {time.time() - t0:.0f}s")
    return D


def summarize(D: pd.DataFrame) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    g = D[D.ref == "gold"]
    best = (g.groupby(["domain", "template", "kind", "family", "engine", "rule"])
            .agg(loss=("loss", "mean"), quality=("quality", "mean")).reset_index())
    print("\nAgainst gold, mean loss per template (best engine and rule per family):")
    pick = best.sort_values("loss").groupby(["domain", "template", "family"]).head(1)
    print(pick.pivot_table(index=["domain", "template", "kind"], columns="family", values="loss").round(2).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="s")
    ap.add_argument("--domains", nargs="+", default=["vehicles", "movies", "products"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = []
    for d in args.domains:
        if not DOMAIN_DB[d].exists():
            continue
        try:
            D = run(d, args.tier, args.reps, args.check)
        except FileNotFoundError as e:
            print(f"skipping {d}: {e}")
            continue
        if D is not None:
            out.append(D)
    if out:
        summarize(pd.concat(out))


if __name__ == "__main__":
    main()
