"""Escalation to an LLM, scored against several references (revision 1).

    python -m decide.crossref --set esc13 --reps 5                       # the 13 queries of Section 8, every LLM
    python -m decide.crossref --set esc13 --domains movies --reps 1 --quick
    python -m decide.crossref --set bench --tier s --templates T2 T3 T4  # every T2-T4 instance of DecideBench S
    python -m decide.crossref --set bench --tier m --domains vehicles --oracles gold --budgets 0,100,200,400,800,1600
    python -m decide.crossref --set esc13 --reps 5 --truth text --tag truthtext   # labels and people read the text

What it adds to decide/escalate.py (whose lineage algebra and selection gains it reuses unchanged):

1. More LLMs as the source of evidence. Besides the three verbal LLMs (gpt-oss-120b, Llama 4 Maverick, Mistral
   Large 3), Llama 3.1 405B and Mistral Large 3 with token probabilities (variant `logprob` of decide/llm.py). Each
   LLM's recorded answers are replayed, so every selection rule and budget sees the same answers.
2. Three ways to use an LLM answer: `final` (the event is set to the answer, as a cascade does), `cal` (the event is
   set to P(gold | decision-model p, answer), escalate.judge_maps, fit on the labeled events), and `calp` (the event
   is set to P(gold | decision-model p, LLM probability): a logistic regression on the two logits, fit on the same
   labeled events).
3. Zones: escalate every unlabeled event whose calibrated probability lies in [lo, hi), with no budget (a cascade's
   band of a given width), next to the budgeted band (the B events closest to 0.5) and lineage-aware selection.
4. References that are not the escalation target. Every answer is scored against the gold, against each LLM's own
   answers (the reference a benchmark labeled by that LLM would give), against the majority of the LLMs other than
   the escalation target, and against any reference supplied as a file (see `file_reference`): a reference is a
   value per (item, atom), and the query is run over it to get the reference answer.
5. Decision-level counts on the escalated events: how many there are, how many the target LLM answers differently
   from the gold, and on how many the references (gold and the four LLMs, plus a file reference) disagree.

Sets of queries (`--set`):
    esc13   the 13 existence, conjunction and negation queries of Section 8 (escalate.nhtsa_queries,
            movies_queries, products_queries), with 200 labels per literal drawn inside the query (as in
            decide/escalate.py)
    bench   every instance of the chosen templates (default T2-T4) of DecideBench, with 200 labels per atom drawn
            over the domain's items (as in decide/bench_eval.py); labeled events are known in the answer

Selection rules (budgets in resolutions beyond the labels): band (the unresolved events closest to 0.5, one round),
kim1 / kim (Kim's per-tuple prices, one round / four adaptive rounds), early (query-aware under the tuned per-event
rule, four rounds), late (query-aware under the late rule, four rounds), noisy (late, with the judge's answer moving the
event only to q1 or q0; `cal` only), and zones zLO-HI (every unlabeled event with LO <= q < HI). Decision rules:
late (marginal > 0.5) and tuned (one threshold t* minimizing the expected error; escalate.best_threshold).

Output: results/rev1/escalation/crossref_<set>_<tier>[_<tag>].parquet, one row per (instance, decision model, draw,
oracle, selection, budget, decision rule), with the symmetric difference against every reference in columns sd_<ref>,
and the escalated-event counts. Also data/rev1/escalation/selected_<domain>.parquet: every (item, atom) that some
selection rule sends to an oracle at some budget (for annotators who read the escalated decisions).
"""

from __future__ import annotations

import argparse
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .escalate import (Query, answer_prob, best_threshold, early_answers, gains, judge_maps, lit_stats,
                       movies_queries, nhtsa_queries, products_queries)
from .llm import load as load_llm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "escalation"
DATA_OUT = ROOT / "data" / "rev1" / "escalation"
FRONTIER = ROOT / "results" / "rev1" / "frontier"
LABELS = 200
ROUNDS = 4
SEED = 20261109

# Escalation targets: short name -> (gateway model, decide/llm.py variant, model family)
LLMS = {
    "gptoss": ("gpt-oss-120b", "zero", "gptoss"),
    "maverick": ("llama-4-maverick-17b-128e-fp8", "zero", "maverick"),
    "mistral": ("mistral-large-3-675b-2512-fp4", "zero", "mistral"),
    "llama405b-tok": ("llama-3.1-405b-instruct-fp8", "logprob", "llama405b"),
    "mistral-tok": ("mistral-large-3-675b-2512-fp4", "logprob", "mistral"),
}
# Frontier LLMs recorded by decide/frontier_deciders.py (results/rev1/frontier/llm/<model>/<variant>/<suite>.jsonl);
# each joins as a target and a reference once its tape covers 98% of a domain's decisions.
LLMS.update({
    "gemini": ("gemini-2.5-flash", "zero", "gemini"),
    "gemini-tok": ("gemini-2.5-flash", "logprob", "gemini"),
    "gpt41": ("gpt-4.1", "zero", "gpt41"),
    "gpt41-tok": ("gpt-4.1", "logprob", "gpt41"),
})
# The reference each model family gives (its primary variant): verbal for the three verbal LLMs, token for Llama 405B.
# The majority of the other LLMs (sd_majo) and the disagreement counts use these four open families only;
# sd_majo_all adds the frontier families when they are present.
FAMILY_REF = {"gptoss": "gptoss", "maverick": "maverick", "mistral": "mistral", "llama405b": "llama405b-tok"}
FRONTIER_REF = {"gemini": "gemini", "gpt41": "gpt41"}
SUITE = {"vehicles": "nhtsa_{t}_atoms", "movies": "movies_{t}_reviews", "products": "products_{t}_reviews"}
DOM_ALIAS = {"nhtsa": "vehicles", "vehicles": "vehicles", "movies": "movies", "products": "products"}
ZONES = [(0.45, 0.55), (0.4, 0.6), (0.3, 0.7), (0.2, 0.8), (0.1, 0.9)]
COVER = 0.98
_ROUNDS = [ROUNDS]          # adaptive rounds of the lineage-aware rules (--rounds)


def stable_seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) ^ SEED


# ============================================================================================= references from files


def _label01(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(float)
    if s.dtype == object:
        m = s.astype(str).str.strip().str.lower().map({"yes": 1.0, "no": 0.0, "true": 1.0, "false": 0.0, "1": 1.0,
                                                      "0": 0.0, "y": 1.0, "n": 0.0})
        return m.astype(float)
    return pd.to_numeric(s, errors="coerce").astype(float)


def file_reference(domain: str, path: Path | None = None) -> dict:
    """References supplied as a file: a value per (item_id, atom). The default path is the text reference made by a
    panel of frontier LLM annotators reading the text (decide/annotate.py),
    results/rev1/frontier/text_reference_<domain>.parquet (domain vehicles, movies or products; nhtsa is accepted for
    vehicles). Columns: item_id; atom (or qid); the label in `value` (0/1; there, ambiguous texts count as no) or in
    one of label, reference, answer, y (0/1, bool or yes/no; anything else counts as missing). When the file also
    has `value_lenient` (ambiguous counts as yes), it is a second reference, and each `lfo_<vendor>_value` (the strict
    rule without that vendor's readers) is a reference textlfo_<vendor>. Returns {name: Series indexed by
    (item_id as str, atom)}: "text" and, when present, "textlen"; empty when there is no file."""
    if path is None:
        cands = [FRONTIER / f"text_reference_{d}.parquet" for d in {domain, "nhtsa" if domain == "vehicles" else domain}]
        path = next((p for p in cands if p.exists()), None)
        if path is None:
            return {}
    d = pd.read_parquet(path)
    atom = "atom" if "atom" in d else "qid"
    idx = pd.MultiIndex.from_arrays([d.item_id.astype(str).values, d[atom].astype(str).values])
    out = {}
    lab = next(c for c in ("value", "label", "reference", "answer", "y") if c in d)
    cols = [("text", lab)] + ([("textlen", "value_lenient")] if "value_lenient" in d else [])
    # leave-family-out versions of the strict reference (the same rule without one vendor's readers), when present
    cols += [(f"textlfo_{v}", f"lfo_{v}_value") for v in ("openai", "google", "anthropic") if f"lfo_{v}_value" in d]
    for name, c in cols:
        v = d[c].astype(object).where(d[c].notna(), None)
        s = pd.Series(_label01(pd.Series(v.values, dtype=object)).values, index=idx)
        out[name] = s[~s.index.duplicated(keep="last")]
    return out


# ============================================================================================= event sets


@dataclass
class ESet:
    """One query (or instance) under one decision model: its lineage (Q, with the model's raw probability and the
    gold per event), each LLM's answer and probability per event, and each reference's value per event (negated
    literals already flipped)."""
    domain: str
    name: str
    template: str
    dm: str
    Q: Query
    keys: pd.MultiIndex                        # (item_id, atom) per event
    flip: np.ndarray                           # per event: the event is the negation of the atom
    llm_a: dict = field(default_factory=dict)  # LLM -> 0/1 answer per event (-1 missing)
    llm_p: dict = field(default_factory=dict)  # LLM -> probability that the event holds
    ref_ev: dict = field(default_factory=dict) # reference -> 0/1 value per event (NaN missing)
    atom_ix: np.ndarray | None = None          # bench: item position per event (domain-level calibration)


def load_any(model: str, variant: str, suite: str) -> dict:
    """decide/llm.py's cache for gateway models; the frontier tapes (same record format) for vendor/model ids."""
    if "/" not in model:
        return load_llm(model, variant, suite)
    import json
    path = FRONTIER / "llm" / model.replace("/", "_") / variant / f"{suite}.jsonl"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("answer") is not None:
                out[(str(r["item_id"]), r["qid"])] = (r["answer"], r.get("conf"))
    return out


class LLMTapes:
    """Every escalation LLM's recorded answers on one domain, as Series indexed by (item_id, atom)."""

    def __init__(self, domain: str, tier: str, n_items: int, atoms: list[str]):
        self.a, self.p = {}, {}
        suite = SUITE[domain].format(t=tier)
        for name, (model, variant, _) in LLMS.items():
            L = load_any(model, variant, suite)
            L = {k: v for k, v in L.items() if k[1] in atoms}
            if len(L) < COVER * n_items * len(atoms):
                continue
            idx = pd.MultiIndex.from_tuples(list(L.keys()))
            vals = np.array([(a, np.nan if c is None else c) for a, c in L.values()], float)
            ans, conf = vals[:, 0], vals[:, 1]
            conf = np.where(np.isnan(conf), np.where(ans == 1, 0.75, 0.25), conf)
            # P(yes) consistent with the answer
            conf = np.where(ans == 1, np.maximum(conf, 0.5), np.minimum(conf, 0.5 - 1e-9))
            self.a[name] = pd.Series(ans, index=idx)
            self.p[name] = pd.Series(conf, index=idx)

    def attach(self, E: ESet) -> None:
        for name in self.a:
            a = self.a[name].reindex(E.keys).values
            p = self.p[name].reindex(E.keys).values
            miss = np.isnan(a)
            a = np.where(E.flip, 1 - a, a)
            p = np.where(E.flip, 1 - p, p)
            E.llm_a[name] = np.where(miss, -1, a).astype(int)
            E.llm_p[name] = np.where(miss, 0.5, p)


def attach_refs(E: ESet, fref: dict) -> None:
    E.ref_ev["gold"] = E.Q.y.astype(float)
    for fam, name in FAMILY_REF.items():
        if name in E.llm_a:
            a = E.llm_a[name]
            E.ref_ev[fam] = np.where(a < 0, 0.0, a).astype(float)   # missing counts as no (as in escalate.py)
    for fam, name in FRONTIER_REF.items():
        if name in E.llm_a:
            a = E.llm_a[name]
            E.ref_ev[fam] = np.where(a < 0, 0.0, a).astype(float)
    for name in E.llm_a:
        if name not in FAMILY_REF.values() and name not in FRONTIER_REF.values():
            a = E.llm_a[name]
            E.ref_ev[name] = np.where(a < 0, 0.0, a).astype(float)
    for name, ser in (fref or {}).items():
        v = ser.reindex(E.keys).values.astype(float)
        E.ref_ev[f"{name}_raw"] = np.where(E.flip, 1 - v, v)       # NaN where not read


def add_frontier(data) -> None:
    """Frontier deciders (the LLMS entries with a vendor/model id, recorded by decide/frontier_deciders.py) join a
    bench_eval.Data's LLM answers (data.llm, keyed by (model, variant)) in Data._llms's format, when their tape covers
    COVER of the domain's decisions; refusals are missing answers (-1)."""
    for _, (m, v, _) in LLMS.items():
        if "/" not in m or (m, v) in data.llm:
            continue
        L = load_any(m, v, data.suite)
        if sum(1 for (_, q) in L if q in data.atoms) < COVER * len(data.ids) * len(data.atoms):
            continue
        st = {}
        for a in data.atoms:
            got = [L.get((str(i), a), (np.nan, None)) for i in data.ids]
            ans = np.array([x[0] for x in got], float)
            conf = np.array([np.nan if x[1] is None else x[1] for x in got], float)
            conf = np.where(np.isnan(conf), 0.5, conf)
            a01 = np.where(np.isnan(ans), 0, ans)
            st[a] = (np.where(a01 == 1, np.maximum(conf, 0.5), np.minimum(conf, 0.5 - 1e-9)),
                     np.where(np.isnan(ans), -1, ans).astype(int))
        data.llm[(m, v)] = st


def use_text_truth(E: ESet) -> None:
    """--truth text: the 200 labels, the people who resolve escalated decisions and the reference `gold` all follow the
    strict text reference (the metadata gold where the text reference has no value); the metadata gold stays a
    reference (sd_metagold)."""
    from dataclasses import replace
    tv = E.ref_ev.get("text_raw")
    if tv is None:
        raise SystemExit("--truth text needs the text reference (results/rev1/frontier/text_reference_*.parquet)")
    meta = E.Q.y.copy()
    E.Q = replace(E.Q, y=np.where(np.isnan(tv), meta, tv).astype(int))
    E.ref_ev["gold"] = E.Q.y.astype(float)
    E.ref_ev["metagold_raw"] = meta.astype(float)


def _keys(ids: np.ndarray, rows: np.ndarray, atoms: np.ndarray) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([np.asarray(ids)[rows].astype(str), np.asarray(atoms).astype(str)])


def esc13_sets(domain: str, quick: bool = False) -> list[ESet]:
    """The queries of Section 8 for one domain, one ESet per (query, decision model)."""
    if domain == "vehicles":
        items, qs = nhtsa_queries("s")
        ids, atoms = items.item_id.astype(str).values, ["fire", "crash", "injury", "towed"]
    elif domain == "movies":
        rev, qs = movies_queries("s")
        ids, atoms = rev.index.astype(str).values, ["positive"]
    else:
        rev, qs = products_queries("s")
        ids, atoms = rev.index.astype(str).values, ["positive", "negative"]
    tapes = LLMTapes(domain, "s", len(ids), atoms)
    fref = file_reference(domain)
    out = []
    for model, Q in qs:
        if quick and model != "pplx-decider-v1.2":
            continue
        Q.p = np.where(np.isnan(Q.p), 0.5, Q.p)
        E = ESet(domain, Q.name, {1: "T2"}.get(len(Q.pos), "T3" if Q.pos.all() else "T4"), model, Q,
                 _keys(ids, Q.item, Q.qid), Q.flip.astype(bool))
        tapes.attach(E)
        attach_refs(E, fref)
        out.append(E)
    return out


def bench_sets(domain: str, tier: str, templates: list[str]):
    """Every instance of the templates, under each decision model, plus the domain data (for domain-level labels)."""
    import duckdb
    from .bench_eval import Compiled, Data
    from .bench_queries import DOMAIN_DB, generate
    data = Data(domain, tier)
    insts = [x for x in generate(domain, tier) if x.template in templates and x.kind == "set"]
    con = duckdb.connect(str(DOMAIN_DB[domain]), read_only=True)
    comp = [Compiled(x, con.execute(x.lineage_sql()).df(), data) for x in insts]
    con.close()
    tapes = LLMTapes(domain, tier, len(data.ids), data.atoms) if tier == "s" else None
    fref = file_reference(domain)
    out = []
    ids = data.ids.astype(str)
    for c in comp:
        y = c.values({a: data.gold[a].astype(float) for a in data.atoms}).astype(int)
        for m, P in data.dm.items():
            v = c.values(P)
            Q = Query(domain, c.inst.qid, c.pos, c.group, c.lit, v, y, c.item, c.atom, c.neg, c.G)
            E = ESet(domain, c.inst.qid, c.inst.template, m, Q, _keys(ids, c.item, c.atom), c.neg.astype(bool),
                     atom_ix=c.item)
            if tapes is not None:
                tapes.attach(E)
            attach_refs(E, fref)
            out.append(E)
    return data, out


# ============================================================================================= calibration per draw


def calp_map(p: np.ndarray, pl: np.ndarray, y: np.ndarray, a: np.ndarray, idx: np.ndarray, w: np.ndarray):
    """P(gold | decision-model p, LLM probability): logistic regression on the two logits, fit on the labeled
    events where the LLM answered."""
    from sklearn.linear_model import LogisticRegression
    X = np.c_[M.logit(p), M.logit(np.clip(pl, 1e-6, 1 - 1e-6))]
    ok = idx[a[idx] >= 0]
    wk = w[np.isin(idx, ok)]
    if len(set(y[ok])) < 2:
        return np.full(len(p), float(np.average(y[ok], weights=wk)) if len(ok) else 0.5)
    m = LogisticRegression(C=1.0, max_iter=1000).fit(X[ok], y[ok], sample_weight=wk)
    return m.predict_proba(X)[:, 1]


@dataclass
class Draw:
    q0: np.ndarray            # calibrated probability per event (labeled events keep theirs; set to gold in sims)
    labeled: np.ndarray       # per event
    maps: dict                # LLM -> {"q1", "q0", "pi", "qp"} per event


def draw_query(E: ESet, rep: int, llms: list[str]) -> Draw:
    """200 stratified labels per literal, inside the query (decide/escalate.py's design)."""
    Q = E.Q
    rng = np.random.default_rng(stable_seed(E.domain, E.name, E.dm, rep))
    q0, lab = np.empty(len(Q.p)), np.zeros(len(Q.p), bool)
    maps = {l: {k: np.empty(len(Q.p)) for k in ("q1", "q0", "pi", "qp")} for l in llms}
    for li in range(len(Q.pos)):
        ev = np.where(Q.lit == li)[0]
        idx, w = M._sample(Q.p[ev], LABELS, rng, stratified=True)
        q0[ev] = M.fit_map(Q.p[ev], Q.y[ev], idx, w, "platt")
        lab[ev[idx]] = True
        for l in llms:
            jm = judge_maps(Q.p[ev], Q.y[ev], E.llm_a[l][ev], idx, w)
            for k, v in jm.items():
                maps[l][k][ev] = v
            maps[l]["qp"][ev] = calp_map(Q.p[ev], E.llm_p[l][ev], Q.y[ev], E.llm_a[l][ev], idx, w)
    return Draw(q0, lab, maps)


class DomainDraws:
    """bench: 200 stratified labels per atom over the domain's items, per decision model and draw (decide/bench_eval.py's
    design), with each LLM's maps fit on the same labels; per instance the event arrays are gathered and flipped."""

    def __init__(self, data, llm_tapes: LLMTapes | None, reps: int):
        self.data, self.reps = data, reps
        self.cache: dict = {}
        self.llm_atom = {}
        if llm_tapes is not None:
            ids = data.ids.astype(str)
            for l in llm_tapes.a:
                self.llm_atom[l] = {}
                for a in data.atoms:
                    k = pd.MultiIndex.from_arrays([ids, np.full(len(ids), a)])
                    ans = llm_tapes.a[l].reindex(k).values
                    pr = llm_tapes.p[l].reindex(k).values
                    self.llm_atom[l][a] = (np.where(np.isnan(ans), -1, ans).astype(int), np.where(np.isnan(ans), .5, pr))

    def atom_draw(self, dm: str, rep: int):
        key = (dm, rep)
        if key not in self.cache:
            rng = np.random.default_rng(stable_seed(self.data.domain, self.data.tier, dm, rep))
            per = {}
            for a in self.data.atoms:
                p, y = self.data.dm[dm][a], self.data.gold[a]
                idx, w = M._sample(p, LABELS, rng, stratified=True)
                q = M.fit_map(p, y, idx, w, "platt")
                lab = np.zeros(len(p), bool)
                lab[idx] = True
                maps = {}
                for l, A in self.llm_atom.items():
                    jm = judge_maps(p, y, A[a][0], idx, w)
                    jm["qp"] = calp_map(p, A[a][1], y, A[a][0], idx, w)
                    maps[l] = jm
                per[a] = (q, lab, maps)
            self.cache[key] = per
        return self.cache[key]

    def draw(self, E: ESet, rep: int, llms: list[str]) -> Draw:
        per = self.atom_draw(E.dm, rep)
        n = len(E.Q.p)
        q0, lab = np.empty(n), np.zeros(n, bool)
        maps = {l: {k: np.empty(n) for k in ("q1", "q0", "pi", "qp")} for l in llms}
        for a in np.unique(E.Q.qid):
            m = E.Q.qid == a
            it, fl = E.atom_ix[m], E.flip[m]
            q, L, mp = per[a]
            q0[m] = np.where(fl, 1 - q[it], q[it])
            lab[m] = L[it]
            for l in llms:
                J = mp[l]
                # for a negated event, "the LLM says the event holds" is "the LLM says the atom does not"
                maps[l]["q1"][m] = np.where(fl, 1 - J["q0"][it], J["q1"][it])
                maps[l]["q0"][m] = np.where(fl, 1 - J["q1"][it], J["q0"][it])
                maps[l]["pi"][m] = np.where(fl, 1 - J["pi"][it], J["pi"][it])
                maps[l]["qp"][m] = np.where(fl, 1 - J["qp"][it], J["qp"][it])
        return Draw(q0, lab, maps)


# ============================================================================================= simulation


def simulate(Q: Query, q0: np.ndarray, labeled: np.ndarray, budget: int, sel: str, val: np.ndarray,
             ctx: dict | None = None, rounds: int = ROUNDS):
    """decide/escalate.simulate with a replayed oracle: `val` is the value an event takes when resolved (NaN when the
    oracle gives no answer; the event then counts as asked but keeps its probability). Returns the final
    probabilities and the asked events."""
    q, res = q0.copy(), labeled.copy()
    q[labeled] = Q.y[labeled]
    asked = []

    def resolve(idx):
        v = val[idx]
        ok = ~np.isnan(v)
        q[idx[ok]] = v[ok]
        res[idx] = True
        asked.append(idx)

    if sel.startswith("z"):
        lo, hi = map(float, sel[1:].split("-"))
        cand = np.where(~res & (q0 >= lo) & (q0 < hi))[0]
        resolve(cand)
    elif budget <= 0:
        pass
    elif sel == "band":
        cand = np.where(~res)[0]
        resolve(cand[np.argsort(np.abs(q0[cand] - 0.5), kind="stable")[:budget]])
    else:
        nr = 1 if sel == "kim1" else rounds
        rule = "kim" if sel.startswith("kim") else sel
        left = budget
        for r in range(nr):
            k = left // (nr - r)
            left -= k
            if k <= 0:
                continue
            gn = gains(Q, q, res, rule, best_threshold(Q, q) if rule in ("kim", "early") else 0.5, ctx)
            top = np.argsort(-gn, kind="stable")[:k]
            resolve(top[np.isfinite(gn[top])])
    idx = np.concatenate(asked) if asked else np.array([], int)
    return q, idx


def answers_of(Q: Query, q: np.ndarray) -> dict:
    _, _, _, P = lit_stats(Q, q)
    t = best_threshold(Q, q)
    return {"late": answer_prob(Q, P) > 0.5, "tuned": early_answers(Q, lit_stats(Q, q, t)[2])}


def ref_answer(Q: Query, v: np.ndarray) -> np.ndarray:
    return answer_prob(Q, lit_stats(Q, v.astype(float))[3]) > 0.5


def oracle_values(E: ESet, D: Draw, oracle: str) -> np.ndarray:
    """gold, or LLM|mode with mode final, cal or calp."""
    if oracle == "gold":
        return E.Q.y.astype(float)
    l, mode = oracle.split("|")
    a = E.llm_a[l]
    if mode == "final":
        v = a.astype(float)
    elif mode == "cal":
        v = np.where(a == 1, D.maps[l]["q1"], D.maps[l]["q0"])
    else:
        v = D.maps[l]["qp"].copy()
    v[a < 0] = np.nan
    return v


def run_set(E: ESet, draw_fn, reps: int, budgets: list[int], oracles: list[str], sels_budget: list[str],
            zones: list[tuple], sels_gold: list[str], selected: set) -> list[dict]:
    Q = E.Q
    llms = sorted({o.split("|")[0] for o in oracles if o != "gold"})
    # reference answers (do not depend on the draw)
    R = {r: ref_answer(Q, np.nan_to_num(v, nan=0.0)) for r, v in E.ref_ev.items() if not r.endswith("_raw")}
    text_cover = np.nan
    for r in [r for r in E.ref_ev if r.endswith("_raw")]:
        tv = E.ref_ev[r]
        R[r[:-4]] = ref_answer(Q, np.where(np.isnan(tv), Q.y, tv))      # the file's value where read, gold elsewhere
        if r == "text_raw":
            text_cover = float((~np.isnan(tv)).mean())
    fams = [f for f in FAMILY_REF if f in E.ref_ev]
    majo = {}
    for l in llms:
        others = [f for f in fams if f != LLMS[l][2]]
        if len(others) >= 2:
            s = np.sum([E.ref_ev[f] for f in others], 0)
            majo[l] = ref_answer(Q, (s * 2 > len(others)).astype(float))
    if len(fams) >= 3:
        s = np.sum([E.ref_ev[f] for f in fams], 0)
        R["llm_majority"] = ref_answer(Q, (s * 2 > len(fams)).astype(float))   # ties count as no
    ffams = [f for f in FRONTIER_REF if f in E.ref_ev]
    majo_all = {}
    if ffams:
        for l in llms:
            others = [f for f in fams + ffams if f != LLMS[l][2]]
            s = np.sum([E.ref_ev[f] for f in others], 0)
            majo_all[l] = ref_answer(Q, (s * 2 > len(others)).astype(float))
        if len(ffams) >= 2:
            s = np.sum([E.ref_ev[f] for f in ffams], 0)
            R["frontier_majority"] = ref_answer(Q, (s * 2 > len(ffams)).astype(float))
    ref_events = np.stack([E.ref_ev["gold"]] + [E.ref_ev[f] for f in fams])     # for disagreement counts
    # per-event majority for the three-reference counts (gold, LLM majority, text): for an LLM target the majority of
    # the open families other than its own (as sd_majo), for people the majority of all four (ties count as no)
    maj_ev = {}
    if len(fams) >= 3:
        maj_ev[""] = (np.sum([E.ref_ev[f] for f in fams], 0) * 2 > len(fams)).astype(float)
        for l in llms:
            others = [f for f in fams if f != LLMS[l][2]]
            maj_ev[l] = (np.sum([E.ref_ev[f] for f in others], 0) * 2 > len(others)).astype(float)
    rows = []
    for rep in range(reps):
        D = draw_fn(E, rep, llms)
        for oracle in oracles:
            val = oracle_values(E, D, oracle)
            mode = "people" if oracle == "gold" else oracle.split("|")[1]
            llm = "" if oracle == "gold" else oracle.split("|")[0]
            ctx = None
            if mode == "cal":
                ctx = {"q1": D.maps[llm]["q1"], "q0": D.maps[llm]["q0"], "pi": D.maps[llm]["pi"]}
            sels = (sels_gold if oracle == "gold" else sels_budget + (["noisy"] if mode == "cal" else []))
            jobs = [(s, B) for s in sels for B in budgets if not (B == 0 and s != sels[0])]
            jobs += [(f"z{lo:g}-{hi:g}", -1) for lo, hi in zones]
            for sel, B in jobs:
                q, idx = simulate(Q, D.q0, D.labeled, max(B, 0), sel if B != 0 else "band", val, ctx, rounds=_ROUNDS[0])
                if len(idx) and (oracle == "gold" or mode == "final") and (B > 0 or sel == "z0.3-0.7"):
                    how = "budget" if B > 0 else "zone .3-.7"
                    k = E.keys[idx]
                    selected.update(zip(k.get_level_values(0), k.get_level_values(1), [how] * len(idx)))
                ans = answers_of(Q, q)
                ev = {"asked": len(idx), "unanswered": int(np.isnan(val[idx]).sum()) if len(idx) else 0}
                if len(idx):
                    re = ref_events[:, idx]
                    ev["refs_disagree"] = int((re.min(0) != re.max(0)).sum())
                    if re.shape[0] >= 4:      # gold against the LLMs' majority, and the LLMs among themselves
                        lm = re[1:]
                        ev["llms_split"] = int((lm.min(0) != lm.max(0)).sum())
                        ev["gold_vs_llm_majority"] = int(((lm.sum(0) * 2 > lm.shape[0]) != (re[0] == 1)).sum())
                    if llm:
                        a = E.llm_a[llm][idx]
                        ev["target_vs_gold"] = int(((a >= 0) & (a != E.Q.y[idx])).sum())
                    if "text_raw" in E.ref_ev:
                        tv = E.ref_ev["text_raw"][idx]
                        ev["text_read"] = int((~np.isnan(tv)).sum())
                        ev["text_vs_gold"] = int((~np.isnan(tv) & (tv != E.Q.y[idx])).sum())
                        if llm:
                            ev["text_vs_target"] = int((~np.isnan(tv) & (a >= 0) & (tv != a)).sum())
                        if "textlen_raw" in E.ref_ev:
                            tl = E.ref_ev["textlen_raw"][idx]
                            ev["textlen_vs_gold"] = int((~np.isnan(tl) & (tl != E.Q.y[idx])).sum())
                    if llm in maj_ev:      # three references: gold, the (other) LLMs' majority, the text reference
                        mj, g = maj_ev[llm][idx], E.Q.y[idx]
                        ev["majo_vs_gold"] = int((mj != g).sum())
                        if "text_raw" in E.ref_ev:
                            rd = ~np.isnan(tv)
                            ev["text_vs_majo"] = int((rd & (tv != mj)).sum())
                            ev["refs3_disagree"] = int((rd & ~((tv == mj) & (mj == g))).sum())
                for rule, A in ans.items():
                    row = {"domain": E.domain, "query": E.name, "template": E.template, "dm": E.dm, "rep": rep,
                           "oracle": oracle, "llm": llm, "mode": mode, "select": "band" if B == 0 else sel,
                           "budget": B, "decide": rule, "answers": Q.n_groups, "events": len(Q.p),
                           "labeled": int(D.labeled.sum()), "text_cover": text_cover, **ev}
                    for r, T in R.items():
                        row[f"sd_{r}"] = int((A != T).sum())
                        row[f"n_{r}"] = int(T.sum())
                    if llm:
                        fam = LLMS[llm][2]
                        prim = FAMILY_REF.get(fam, FRONTIER_REF.get(fam))
                        row["sd_own"] = row.get(f"sd_{fam}" if prim == llm else f"sd_{llm}", np.nan)
                        if llm in majo_all:
                            row["sd_majo_all"] = int((A != majo_all[llm]).sum())
                        if llm in majo:
                            row["sd_majo"] = int((A != majo[llm]).sum())
                            row["n_majo"] = int(majo[llm].sum())
                    rows.append(row)
    return rows


# ============================================================================================= main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["esc13", "bench"], default="esc13")
    ap.add_argument("--tier", default="s")
    ap.add_argument("--domains", nargs="+", default=["vehicles", "movies", "products"])
    ap.add_argument("--templates", nargs="+", default=["T2", "T3", "T4"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--budgets", default="0,25,50,100,200,400")
    ap.add_argument("--oracles", nargs="+", default=None,
                    help="gold and/or LLM|mode (mode final, cal, calp); default: gold and every LLM in every mode")
    ap.add_argument("--select", nargs="+", default=["band", "late", "kim"], help="rules for LLM oracles")
    ap.add_argument("--select-gold", nargs="+", default=["band", "kim1", "kim", "early", "late"])
    ap.add_argument("--no-zones", action="store_true")
    ap.add_argument("--zones", default="", help="zones as lo-hi,lo-hi (default: the five of ZONES)")
    ap.add_argument("--quick", action="store_true", help="one decision model")
    ap.add_argument("--only", nargs="*", default=[], help="query names or instance ids to run")
    ap.add_argument("--tag", default="")
    ap.add_argument("--rounds", type=int, default=ROUNDS, help="adaptive rounds of kim, early, late, noisy")
    ap.add_argument("--truth", choices=["gold", "text"], default="gold",
                    help="text: labels, people and the reference `gold` follow the text reference (use with --tag)")
    args = ap.parse_args()
    _ROUNDS[0] = args.rounds
    OUT.mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    budgets = [int(b) for b in args.budgets.split(",")]
    zones = [] if args.no_zones else ([tuple(map(float, z.split("-"))) for z in args.zones.split(",")]
                                      if args.zones else ZONES)
    for dom in [DOM_ALIAS[d] for d in args.domains]:
        t0 = time.time()
        if args.set == "esc13":
            sets = esc13_sets(dom, args.quick)
            draw_fn = draw_query
        else:
            data, sets = bench_sets(dom, args.tier, args.templates)
            if args.quick:
                sets = [E for E in sets if E.dm == "pplx-decider-v1.2"]
            dd = DomainDraws(data, LLMTapes(dom, args.tier, len(data.ids), data.atoms) if args.tier == "s" else None,
                             args.reps)
            draw_fn = dd.draw
        if args.truth == "text":
            for E in sets:
                use_text_truth(E)
            if args.set == "bench":     # domain-level labels and calibration maps follow the text reference too
                fr = file_reference(dom)["text"]
                for a in data.atoms:
                    k = pd.MultiIndex.from_arrays([data.ids.astype(str), np.full(len(data.ids), a)])
                    tv = fr.reindex(k).values.astype(float)
                    data.gold[a] = np.where(np.isnan(tv), data.gold[a], tv).astype(int)
                dd.cache.clear()
        if args.only:
            sets = [E for E in sets if E.name in args.only]
        if not sets:
            continue
        avail = sorted(set.intersection(*[set(E.llm_a) for E in sets])) if sets[0].llm_a else []
        oracles = args.oracles or (["gold"] + [f"{l}|{m}" for l in avail for m in ("final", "cal", "calp")])
        oracles = [o for o in oracles if o == "gold" or o.split("|")[0] in avail]
        print(f"{dom}: {len(sets)} query x model sets, LLMs {avail}, oracles {len(oracles)}, file references "
              f"{[r[:-4] for r in sets[0].ref_ev if r.endswith('_raw')]} ({time.time() - t0:.0f}s)", flush=True)
        rows, selected = [], set()
        for i, E in enumerate(sets):
            rows += run_set(E, draw_fn, args.reps, budgets, oracles, args.select, zones, args.select_gold, selected)
            print(f"  {time.time() - t0:6.0f}s {E.name} / {E.dm}: {len(E.Q.p)} events, {E.Q.n_groups} answers "
                  f"({i + 1}/{len(sets)})", flush=True)
        D = pd.DataFrame(rows)
        tag = f"_{args.tag}" if args.tag else ""
        f = OUT / f"crossref_{args.set}_{args.tier}_{dom}{tag}.parquet"
        D.to_parquet(f, index=False)
        sel = pd.DataFrame(sorted(selected), columns=["item_id", "atom", "how"])
        sel.to_parquet(DATA_OUT / f"selected_{args.set}_{args.tier}_{dom}{tag}.parquet", index=False)
        print(f"{dom}: {len(D)} rows -> {f.name}; {len(sel)} distinct escalated decisions ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
