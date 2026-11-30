"""DecideBench S (Q2, Tables 6 and 7) scored against the text reference of the blind annotator panel.

    python -m decide.textref_eval run [--configs gold text ...] [--domains ...]    # per-instance results
    python -m decide.textref_eval cascades                 # cascades (Table 7) under the text reference, 5 draws
    python -m decide.textref_eval curve                    # label curve (0-400 labels) under the text reference
    python -m decide.textref_eval decisions                # decision-level decomposition, gold against text
    python -m decide.textref_eval extra                    # tapes in the layout decide.label_curve --extra reads
    python -m decide.textref_eval check                    # reproduction of results/bench and results/rev1/stats
    python -m decide.textref_eval summary                  # tables, intervals, numbers.json

Everything is written to results/rev1/textref/. No model calls; every decider's recorded decisions are reused.

References, per (item, atom) of DecideBench S (bench_eval.Data's items; atoms fire, crash, injury, towed; Movies
positive; Products positive, negative), from results/rev1/frontier/text_reference_<domain>.parquet:
    gold        metadata gold of the paper (critic verdict, star rating, complaint-form fields)
    text        the panel's strict value: yes = 1; no, silent and ambiguous = 0
    lenient     value_lenient: ambiguous = 1
    lfo_openai  the strict value without the OpenAI reader (the comparison for GPT-4.1); lfo_google without the
                Google reader (for Gemini 2.5 Flash)
    amb_text    gold, except decisions the panel calls ambiguous take the text value (0)
    clear_text  gold, except decisions the panel does not call ambiguous take the text value
The last two split the change from gold to text into the ambiguous snippets and the clear disagreements (a
two-factor Shapley split, averaged over both orders).

Answers. Every instance's reference answer is recomputed from the reference's decisions with bench_eval's own
lineage (Compiled.ref); the error of a template is its pooled loss over the pooled reference size, as in the paper.
Labels. Under a configuration, the 200 labels per atom take their values from the configuration's reference (the
labels a user would collect by reading the texts, for `text`). Which decisions are labeled depends only on each
engine's own probability (metrics._sample), so every reference labels the same decisions in a draw.
Scores. A configuration's states are scored against its own reference and, for `gold`, also against `text` (labels
from the metadata, answers judged by the text); `text_tol` is ambiguity-tolerant: an answer group (sets, HAVING)
whose membership differs between the strict and the lenient reference is not scored, a count is wrong only by its
distance to the [strict, lenient] interval, and a top-k pick is right if it is in the top k under either reading.
Draws. 0-4: bench_eval's recorded draws (seed 17, its rng order) for the decision models and open LLM engines,
which reproduces results/bench; for frontier deciders, own draws (label_curve._rng("textref", ...)). 5-24: the 20
draws of decide/label_curve.py design "own strata" (label_curve._rng("design", domain, "own strata", k)), which
reproduces results/rev1/stats/label_design (and so the 25-draw Table 6 of results/rev1/stats). Baselines: 0-4 only,
on pplx-decider's recorded draws (as decide/baselines_eval.py); trained baselines are retrained on the
configuration's labels (logistic regression over the cached embeddings, decide/baselines.LR, cross-fitted Platt),
except SetFit, whose metadata-trained tapes appear only in the `gold` configuration.
Frontier deciders: decide/frontier_deciders.load_frontier(..., refusals="no"), turned into P(yes) consistent with
the answer by stats.llm_state, exactly as bench_eval treats a missing LLM answer (no, P just below 0.5).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from . import stats as ST
from .label_curve import _rng

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "textref"
INST = OUT / "inst"
FRONT = ROOT / "results" / "rev1" / "frontier"
DOMAINS = ["movies", "vehicles", "products"]
SUITE = ST.SUITE
LABELS = 200
REC = 5            # recorded draws
DM_FAM = "decision model"
OPEN_FAMS = ["LLM", "LLM few-shot", "LLM logprob"]
FRONT_FAMS = ["frontier LLM", "frontier LLM logprob"]
BASE_FAMS = ["baseline zero-shot", "baseline trained"]
FRONTIER = [("gpt-4.1", "zero", "gpt-4.1", "frontier LLM", "openai"),
            ("gpt-4.1", "logprob", "gpt-4.1-lp", "frontier LLM logprob", "openai"),
            ("gpt-4.1", "pfinal", "gpt-4.1-pfinal", "frontier LLM logprob", "openai"),
            ("gemini-2.5-flash", "zero", "gemini-2.5-flash", "frontier LLM", "google"),
            ("gemini-2.5-flash", "logprob", "gemini-2.5-flash-lp", "frontier LLM logprob", "google")]
ZS_BASE = ["nli", "nli-deberta", "gliclass"]
TR_BASE = ["lr-e5", "lr-minilm", "lr-qwen3", "setfit-e5"]
# configuration -> (label reference, scoring references, draws, with baselines)
CONFIGS = {
    "gold": ("gold", ["gold", "text", "text_tol"], 25, True),
    "text": ("text", ["text", "text_tol"], 25, True),
    "lenient": ("lenient", ["lenient"], 10, False),
    "lfo_openai": ("lfo_openai", ["lfo_openai"], 10, False),
    "lfo_google": ("lfo_google", ["lfo_google"], 10, False),
    "amb_text": ("amb_text", ["amb_text"], 10, False),
    "clear_text": ("clear_text", ["clear_text"], 10, False),
    "drop_text": ("text", ["text_drop"], 10, False),
    "drop_gold": ("gold", ["gold_drop", "text_drop"], 10, False),
}
DROP_CONFIGS = {"drop_text", "drop_gold"}      # labels on ambiguous texts discarded
CURVE_NS = [0, 25, 50, 100, 200, 400]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ======================================================================================== one domain


class Dom:
    """A domain of DecideBench S with its compiled instances, every reference, every decider and the label draws."""

    def __init__(self, domain: str, baselines: bool = True):
        from .bench_eval import FAMILY, SHORT, SUFFIX
        from .frontier_deciders import load_frontier
        t0 = time.time()
        self.domain = domain
        self.B = ST.Bench(domain)
        self.data, self.comp = self.B.data, self.B.comp
        self.atoms = self.data.atoms
        self.ids = self.data.ids
        n = len(self.ids)
        # ------------------------------------------------------------ references
        T = pd.read_parquet(FRONT / f"text_reference_{domain}.parquet")
        T = T[T.atom.isin(self.atoms)]
        self.refs: dict[str, dict[str, np.ndarray]] = {"gold": {a: self.data.gold[a].astype(int) for a in self.atoms}}
        self.amb, self.textclass = {}, {}
        for col, name in [("value", "text"), ("value_lenient", "lenient"), ("lfo_openai_value", "lfo_openai"),
                          ("lfo_google_value", "lfo_google")]:
            self.refs[name] = {}
        for a in self.atoms:
            r = T[T.atom == a].set_index("item_id").reindex(self.ids.astype(str))
            if r.value.isna().any():
                raise ValueError(f"{domain} {a}: {int(r.value.isna().sum())} decisions without a text reference")
            for col, name in [("value", "text"), ("value_lenient", "lenient"), ("lfo_openai_value", "lfo_openai"),
                              ("lfo_google_value", "lfo_google")]:
                self.refs[name][a] = r[col].astype(int).values
            self.amb[a] = r.ambiguous.astype(bool).values
            self.textclass[a] = r.final_label.values
            g = self.refs["gold"][a]
            if not (r.gold_meta.astype(int).values == g).all():
                raise ValueError(f"{domain} {a}: gold_meta differs from bench_eval gold")
        self.refs["amb_text"] = {a: np.where(self.amb[a], self.refs["text"][a], self.refs["gold"][a])
                                 for a in self.atoms}
        self.refs["clear_text"] = {a: np.where(self.amb[a], self.refs["gold"][a], self.refs["text"][a])
                                   for a in self.atoms}
        # reference answers and sizes per instance
        self.R, self.den = {}, {}
        for name, Y in self.refs.items():
            Yf = {a: Y[a].astype(float) for a in self.atoms}
            self.R[name] = [c.ref(Yf) for c in self.comp]
            self.den[name] = np.array([float(r.sum()) if c.kind in ("set", "having") else 1.0
                                       for c, r in zip(self.comp, self.R[name])])
        self.den["text_tol"] = np.array([float((rs & rl).sum()) if c.kind in ("set", "having") else 1.0
                                         for c, rs, rl in zip(self.comp, self.R["text"], self.R["lenient"])])
        # the same instances over the texts the panel does not call ambiguous (per atom): events on ambiguous
        # decisions are removed from every instance's lineage, for the engine and the reference alike
        self.comp_drop = [drop_events(c, self.amb) for c in self.comp]
        for name in ["gold", "text"]:
            Yf = {a: self.refs[name][a].astype(float) for a in self.atoms}
            R = [c.ref(Yf) for c in self.comp_drop]
            self.R[name + "_drop"] = R
            self.den[name + "_drop"] = np.array([float(r.sum()) if c.kind in ("set", "having") else 1.0
                                                 for c, r in zip(self.comp_drop, R)])
        # ------------------------------------------------------------ deciders
        self.eng: dict[str, dict] = {}
        for m, P in self.data.dm.items():
            self.eng[m] = {"family": DM_FAM, "kind": "decider", "P": P}
        for (m, v), L in self.data.llm.items():
            self.eng[SHORT[m] + SUFFIX[v]] = {"family": FAMILY[v], "kind": "decider",
                                              "P": {a: L[a][0] for a in self.atoms},
                                              "A": {a: L[a][1] for a in self.atoms}}
        self.recorded = list(self.eng)          # bench_eval's rng order: decision models, then LLM engines
        for model, variant, name, fam, vend in FRONTIER:
            Tp = load_frontier(model, variant, SUITE[domain], refusals="no")
            cover = min(np.mean([(str(i), a) in Tp for i in self.ids]) for a in self.atoms)
            if cover < 0.98:
                log(f"  skipping {name} on {domain}: coverage {cover:.3f}")
                continue
            P, A = ST.llm_state(self.data, Tp)
            self.eng[name] = {"family": fam, "kind": "decider", "P": P, "A": A, "vendor": vend}
        self.frontier = [f[2] for f in FRONTIER if f[2] in self.eng]
        if baselines:
            self._baselines()
        # ------------------------------------------------------------ label draws
        self.draws: dict[tuple[str, int], dict] = {}
        rng = np.random.default_rng(17)
        for k in range(REC):
            for name in self.recorded:
                P = self.eng[name]["P"]
                self.draws[(name, k)] = {a: M._sample(P[a], LABELS, rng, stratified=True) for a in self.atoms}
            for name in self.frontier:
                r2 = _rng("textref", domain, name, k)
                P = self.eng[name]["P"]
                self.draws[(name, k)] = {a: M._sample(P[a], LABELS, r2, stratified=True) for a in self.atoms}
        log(f"{domain}: {n} items, {len(self.comp)} instances, {len(self.eng)} engines ({time.time() - t0:.0f}s)")

    def _baselines(self) -> None:
        from .baselines import load_tape
        for name in ZS_BASE:
            T = load_tape(self.domain, name)
            if T is None:
                continue
            T["item_id"] = T.item_id.astype(np.int64)
            P = {}
            for a in self.atoms:
                s = T[T.qid == a].drop_duplicates("item_id", keep="last").set_index("item_id").p.reindex(self.ids)
                if s.isna().any():
                    P = None
                    break
                P[a] = s.values.astype(float)
            if P:
                self.eng[name] = {"family": "baseline zero-shot", "kind": "zs", "P": P}
        for name in TR_BASE:
            T = load_tape(self.domain, name)
            if T is None or "rep" not in T.columns or T.rep.nunique() < REC:
                continue
            T["item_id"] = T.item_id.astype(np.int64)
            tape = {}
            for k in range(REC):
                for a in self.atoms:
                    x = T[(T.qid == a) & (T.rep == k)].set_index("item_id").reindex(self.ids)
                    tape[(k, a)] = (x.p.values.astype(float), x.p_cal.values.astype(float))
            self.eng[name] = {"family": "baseline trained", "kind": "trained", "tape": tape}

    def design_draws(self, K: int) -> None:
        """Draws 5..K-1: label_curve design 'own strata' (one rng per draw, the same for every engine)."""
        for k in range(REC, K):
            for name in self.recorded + self.frontier:
                if (name, k) in self.draws:
                    continue
                r = _rng("design", self.domain, "own strata", k - REC)
                P = self.eng[name]["P"]
                self.draws[(name, k)] = {a: M._sample(P[a], LABELS, r, stratified=True) for a in self.atoms}

    # ------------------------------------------------------------------ states
    def states(self, name: str, k: int, label: str, n_labels: int = LABELS, lab: dict | None = None,
               drop_amb: bool = False):
        """Rules -> (state, how) of one engine for draw k with labels from reference `label`. drop_amb: labels on
        texts the panel calls ambiguous are discarded (the database without ambiguous texts)."""
        e = self.eng[name]
        Y = self.refs[label]
        if e["kind"] in ("decider", "zs"):
            P = e["P"]
            if n_labels == 0:
                return {"as-is": (P, "hard")}
            if lab is None:
                lab = self.draws[("pplx-decider-v1.2" if e["kind"] == "zs" else name, k)]
            Q = {}
            for a in self.atoms:
                idx, w = lab[a]
                if drop_amb:
                    keep = ~self.amb[a][idx]
                    idx, w = idx[keep], w[keep]
                q = M.fit_map(P[a], Y[a], idx, w, "platt")
                q[idx] = Y[a][idx]
                Q[a] = q
            rules = {"tuned": (Q, "tuned"), "prob": (Q, "prob")}
            if k == 0:
                rules["as-is"] = (P, "hard")
            return rules
        # trained baselines: the tape for gold labels; retrained on the reference's labels otherwise
        lab = self.draws[("pplx-decider-v1.2", k)]
        Praw, Q = {}, {}
        for a in self.atoms:
            idx, w = lab[a]
            if label == "gold":
                p, q = self.eng[name]["tape"][(k, a)]
                q = q.copy()
            elif name.startswith("lr-"):
                p, q = self._retrain(name, a, idx, w, Y[a][idx], k)
            else:
                return {}
            q[idx] = Y[a][idx]
            Praw[a], Q[a] = p, q
        return {"as-is": (Praw, "hard"), "tuned": (Q, "tuned"), "prob": (Q, "prob")}

    def _retrain(self, name: str, a: str, idx, w, y, k: int):
        """decide/baselines.run_trained for one atom and draw, on the given labels."""
        from .baselines import LR, folds, get_embeddings, platt_crossfit
        key = name[3:]
        if not hasattr(self, "_emb"):
            self._emb = {}
        if (key, a) not in self._emb:
            self._emb[(key, a)] = get_embeddings(key, self.domain, a)
        L = LR(self._emb[(key, a)])
        y = np.asarray(y, int)
        p = L.fit_predict(idx, y, w, None, seed=k)
        oof = np.empty(len(idx))
        for te in folds(y, seed=100 + k, n_folds=5):
            tr = np.setdiff1d(np.arange(len(idx)), te)
            oof[te] = L.fit_predict(idx[tr], y[tr], w[tr], idx[te], seed=k)
        return p, platt_crossfit(oof, y, w, p)

    # ------------------------------------------------------------------ scoring
    def answers(self, S: dict, how: str, scores: list[str]) -> dict:
        """Answers over the full instances and, when a score needs them, over the instances without ambiguous
        texts."""
        out = {"full": [c.answer(S, how) for c in self.comp]} if any(not s.endswith("_drop") for s in scores) else {}
        if any(s.endswith("_drop") for s in scores):
            out["drop"] = [c.answer(S, how) for c in self.comp_drop]
        return out

    def score_any(self, ans: dict, ref: str) -> tuple[np.ndarray, np.ndarray]:
        if ref.endswith("_drop"):
            num = np.array([c.score(a, r)[0] for c, a, r in zip(self.comp_drop, ans["drop"], self.R[ref])])
            return num, self.den[ref]
        return self.score(ans["full"], ref)

    def score(self, answers: list, ref: str) -> tuple[np.ndarray, np.ndarray]:
        if ref == "text_tol":
            num = np.array([tol_loss(c, ans, rs, rl) for c, ans, rs, rl in
                            zip(self.comp, answers, self.R["text"], self.R["lenient"])])
        else:
            num = np.array([c.score(ans, r)[0] for c, ans, r in zip(self.comp, answers, self.R[ref])])
        return num, self.den[ref]

    def frame(self, num, den, **meta) -> pd.DataFrame:
        return pd.DataFrame({**meta, "qid": self.B.qid, "template": np.array(self.B.templates)[self.B.tidx],
                             "num": num, "den": den})


def drop_events(c, amb: dict):
    """A copy of a compiled instance without the events on decisions in `amb` (per atom, a mask over items)."""
    import copy
    keep = np.ones(len(c.item), bool)
    for a in np.unique(c.atom):
        m = c.atom == a
        keep[m] = ~amb[a][c.item[m]]
    d = copy.copy(c)
    d.group, d.lit, d.item, d.atom, d.neg = c.group[keep], c.lit[keep], c.item[keep], c.atom[keep], c.neg[keep]
    return d


def tol_loss(c, ans, rs, rl) -> float:
    """Ambiguity-tolerant loss of one answer against the strict (rs) and lenient (rl) text references."""
    if c.kind in ("set", "having"):
        return float(((ans != rs) & (rs == rl)).sum())
    if c.kind == "count":
        lo, hi = np.minimum(rs, rl), np.maximum(rs, rl)
        d = np.maximum(0, np.maximum(lo - ans, ans - hi))
        return float(np.mean(d / np.maximum(lo, 1)))
    k = min(c.k, c.G)
    top = np.argsort(-ans, kind="stable")[:k]
    ok = (rs[top] >= np.sort(rs)[::-1][k - 1]) | (rl[top] >= np.sort(rl)[::-1][k - 1])
    return 1 - float(ok.mean())


# ======================================================================================== per-instance results


def run_config(D: Dom, cfg: str, engines: list[str] | None = None) -> None:
    label, scores, K, with_base = CONFIGS[cfg]
    f = INST / f"{cfg}_{D.domain}.parquet"
    old = pd.read_parquet(f) if f.exists() else None
    done = set(old.engine) if old is not None else set()
    D.design_draws(K)
    t0 = time.time()
    parts = []
    for name, e in D.eng.items():
        if name in done or (engines and name not in engines):
            continue
        if e["kind"] != "decider" and not with_base:
            continue
        ks = range(K) if e["kind"] == "decider" else range(REC)
        for k in ks:
            for rule, (S, how) in D.states(name, k, label, drop_amb=cfg in DROP_CONFIGS).items():
                ans = D.answers(S, how, scores)
                for s in scores:
                    num, den = D.score_any(ans, s)
                    parts.append(D.frame(num, den, domain=D.domain, config=cfg, score=s, engine=name,
                                         family=e["family"], rule=rule, draw=k))
        log(f"  {cfg} {D.domain} {name} ({time.time() - t0:.0f}s)")
        new = pd.concat(([old] if old is not None else []) + parts, ignore_index=True)
        new.to_parquet(f, index=False)            # after every engine: resumable
    return None


def run_curve(D: Dom) -> None:
    """Label curve under the text reference: n labels from the text reference, draws as label_curve.curve (same
    rng keys, so the labeled decisions equal those of the metadata-gold curve)."""
    f = INST / f"curve_text_{D.domain}.parquet"
    old = pd.read_parquet(f) if f.exists() else None
    done = set(old.engine) if old is not None else set()
    t0 = time.time()
    parts = []
    for name, e in D.eng.items():
        if name in done or e["kind"] == "trained":
            continue
        for n in CURVE_NS:
            for k in range(1 if n == 0 else 5):
                lab = None
                if n:
                    r = _rng(D.domain, n, k)
                    lab = {a: M._sample(e["P"][a], n, r, stratified=True) for a in D.atoms}
                rules = D.states(name, 1, "text", n_labels=n, lab=lab)
                for rule, (S, how) in rules.items():
                    answers = [c.answer(S, how) for c in D.comp]
                    for s in ["text", "text_tol"]:
                        num, den = D.score(answers, s)
                        parts.append(D.frame(num, den, domain=D.domain, config="curve_text", score=s, engine=name,
                                             family=e["family"], labels=n, rule=rule, draw=k))
        log(f"  curve {D.domain} {name} ({time.time() - t0:.0f}s)")
        new = pd.concat(([old] if old is not None else []) + parts, ignore_index=True)
        new.to_parquet(f, index=False)


def run_cascades(D: Dom, labels=("gold", "text"), only: dict | None = None) -> None:
    """Cascades as bench_eval.engines builds them (the decision model's calibrated draw; band decisions take the
    LLM's answer, raw or through judge_maps), on draws 0-4, with labels and judge maps from each reference."""
    from .bench_eval import BANDS, SHORT, SUFFIX
    from .escalate import judge_maps
    for label in labels:
        f = INST / f"casc_{label}_{D.domain}.parquet"
        old = pd.read_parquet(f) if f.exists() else None
        done = set(old.engine) if old is not None else set()
        scores = [label, "text_tol"] if label == "text" else [label]
        t0 = time.time()
        parts = []
        Y = D.refs[label]
        for dm in D.data.dm:
            for (m, v), L in D.data.llm.items():
                if v == "few":
                    continue
                for lo, hi in BANDS:
                    base = f"{dm}>{SHORT[m]}{SUFFIX[v]}@{lo:.1f}-{hi:.1f}"
                    names = {"raw": "raw:" + base, "cal": "cal:" + base}
                    if names["raw"] in done and names["cal"] in done:
                        continue
                    if only is not None and base not in only.get(label, {base}):
                        continue
                    for k in range(REC):
                        lab = D.draws[(dm, k)]
                        raw, calb = {}, {}
                        for a in D.atoms:
                            idx, w = lab[a]
                            q = M.fit_map(D.data.dm[dm][a], Y[a], idx, w, "platt")
                            q[idx] = Y[a][idx]
                            labm = np.zeros(len(q), bool)
                            labm[idx] = True
                            band = (q >= lo) & (q <= hi) & ~labm & (L[a][1] >= 0)
                            raw[a] = np.where(band, L[a][1], q).astype(float)
                            jm = judge_maps(D.data.dm[dm][a], Y[a], L[a][1], idx, w)
                            calb[a] = np.where(band, np.where(L[a][1] == 1, jm["q1"], jm["q0"]), q)
                        for kind, S, fam in [("raw", raw, "cascade-raw"), ("cal", calb, "cascade-cal")]:
                            for rule in ["as-is", "tuned", "prob"]:
                                answers = [c.answer(S, "hard" if rule == "as-is" else rule) for c in D.comp]
                                for s in scores:
                                    num, den = D.score(answers, s)
                                    parts.append(D.frame(num, den, domain=D.domain, config=f"casc_{label}", score=s,
                                                         engine=names[kind], family=fam, rule=rule, draw=k))
                    log(f"  cascades {label} {D.domain} {base} ({time.time() - t0:.0f}s)")
                    new = pd.concat(([old] if old is not None else []) + parts, ignore_index=True)
                    new.to_parquet(f, index=False)


# ======================================================================================== tables


class TCells(ST.Cells):
    """stats.Cells built from this module's per-instance rows (one domain, configuration and score), so that the
    stats functions (loo_pick, stack, best_rule, table7_consistent) apply unchanged."""

    def __init__(self, X: pd.DataFrame, draws: int | None = None):
        X = X if draws is None else X[X.draw < draws]
        inst = X.drop_duplicates("qid")[["qid", "template"]].copy()
        order = sorted(inst.template.unique(), key=lambda t: int(t[1:]))
        inst["t"] = inst.template.map({t: i for i, t in enumerate(order)})
        self.inst = inst.sort_values(["t", "qid"]).reset_index(drop=True)
        self.templates, self.tidx = order, self.inst.t.values
        self.domain, self.tier = X.domain.iloc[0], "s"
        pos = pd.Series(np.arange(len(self.inst)), index=self.inst.qid)
        self.R = int(X.draw.max()) + 1
        self.family = dict(zip(X.engine, X.family))
        self.num, self.den = {}, {}
        for (e, r), g in X.groupby(["engine", "rule"]):
            R_e = int(g.draw.max()) + 1
            if R_e not in (1, self.R):
                continue                  # engines with fewer draws (baselines) belong in a cell set of their own
            n = np.full((len(self.inst), R_e), np.nan)
            d = np.full_like(n, np.nan)
            i = pos.reindex(g.qid).values
            n[i, g.draw.values], d[i, g.draw.values] = g.num.values, g.den.values
            if R_e == 1:
                n, d = np.repeat(n, self.R, 1), np.repeat(d, self.R, 1)
            if np.isnan(n).any():
                raise ValueError(f"{self.domain}: missing cells for {e} {r}")
            self.num[(e, r)], self.den[(e, r)] = n, d


def loo_arrays(C: TCells, e: str):
    cands = [(e, r) for r in ST.RULES if (e, r) in C.num]
    k = ST.loo_pick(C, cands, "domain")
    num, den = ST.stack(C, cands, k)
    return num, den, ST._counts(cands, k), C.best_rule(e)


def engine_table(C: TCells, bt: ST.Boot, tag: dict) -> tuple[pd.DataFrame, dict]:
    """Every engine with its rule chosen leave-one-instance-out (and the oracle rule), with intervals."""
    rows, vec = [], {}
    for e in C.engines():
        num, den, loo, orc = loo_arrays(C, e)
        v = bt.domain(num, den)
        vo = bt.domain(C.num[(e, orc)], C.den[(e, orc)])
        vec[e] = {"v": v, "inst": num.mean(1), "family": C.family[e]}
        p, lo, hi = ST.ci(v)
        rows.append({**tag, "engine": e, "family": C.family[e], "rule_loo": loo, "rule_oracle": orc,
                     "err": p, "lo": lo, "hi": hi, "err_oracle": vo[0],
                     **{f"err_{r}": C.err(e, r) for r in ST.RULES if (e, r) in C.num}})
    return pd.DataFrame(rows), vec


def best(vec: dict, fams: list[str], names: list[str] | None = None) -> str | None:
    c = [e for e in vec if vec[e]["family"] in fams and (names is None or e in names)]
    return min(c, key=lambda e: vec[e]["v"][0]) if c else None


def compare(vec: dict, a: str, b: str, C: TCells, tag: dict, B: int = ST.NB) -> dict:
    """a minus b, paired bootstrap; per-instance win rate of a (ties half) with an interval and sign test."""
    from scipy.stats import binomtest
    d = ST.diff_row(vec[a]["v"], vec[b]["v"])
    x, y = vec[a]["inst"], vec[b]["inst"]
    s = (x < y - 1e-12).astype(float) + 0.5 * (np.abs(x - y) <= 1e-12)
    w, l = int((x < y - 1e-12).sum()), int((x > y + 1e-12).sum())
    bt1 = ST.Boot(C.tidx, 1, B)
    rate = bt1.C @ s / bt1.C.sum(1)
    wr, wlo, whi = ST.ci(rate)
    return {**tag, "a": a, "b": b, "a_err": vec[a]["v"][0], "b_err": vec[b]["v"][0], **d,
            "a_wins": w, "ties": len(x) - w - l, "b_wins": l, "win_rate": wr, "win_lo": wlo, "win_hi": whi,
            "sign_p": binomtest(w, w + l).pvalue if w + l else np.nan}


def load_inst(cfg: str, dom: str) -> pd.DataFrame | None:
    f = INST / f"{cfg}_{dom}.parquet"
    return pd.read_parquet(f) if f.exists() else None


def summary() -> dict:
    """Tables 6 and 7 under every reference, gaps with intervals and win rates, the decomposition, numbers.json."""
    t6, gaps, base_rows, decomp, t7 = [], [], [], [], []
    nums: dict = {}
    for dom in DOMAINS:
        vecs = {}
        for cfg, (label, scores, K, with_base) in CONFIGS.items():
            X = load_inst(cfg, dom)
            if X is None:
                continue
            for s in scores:
                Xs = X[X.score == s]
                C = TCells(Xs[~Xs.family.isin(BASE_FAMS)])
                bt = ST.Boot(C.tidx, C.R)
                tag = {"domain": dom, "config": cfg, "labels": label, "score": s, "draws": C.R}
                T, vec = engine_table(C, bt, tag)
                t6.append(T)
                vecs[(cfg, s)] = (vec, C)
                dm = best(vec, [DM_FAM])
                pairs = [("best open LLM", best(vec, OPEN_FAMS)), ("best frontier LLM", best(vec, FRONT_FAMS)),
                         ("best LLM incl. frontier", best(vec, OPEN_FAMS + FRONT_FAMS))]
                pairs += [(e, e) for e in vec if vec[e]["family"] in FRONT_FAMS]
                pairs += [("llama405b-lp", "llama405b-lp")] if "llama405b-lp" in vec else []
                for what, other in pairs:
                    if dm and other:
                        gaps.append({**compare(vec, dm, other, C, tag), "against": what})
                if with_base:              # 5 draws, with the baselines
                    C5 = TCells(Xs, draws=REC)
                    bt5 = ST.Boot(C5.tidx, C5.R)
                    T5, vec5 = engine_table(C5, bt5, {**tag, "draws": REC})
                    base_rows.append(T5)
                    b = best(vec5, BASE_FAMS)
                    dm5 = best(vec5, [DM_FAM])
                    ll5 = best(vec5, OPEN_FAMS)
                    if b:
                        gaps.append({**compare(vec5, dm5, b, C5, {**tag, "draws": REC}), "against": "best baseline"})
                        gaps.append({**compare(vec5, ll5, b, C5, {**tag, "draws": REC}),
                                     "against": "best open LLM vs best baseline"})
        # ---- change of the gap from gold to text (paired: same instances and draw resamples)
        if ("gold", "gold") in vecs and ("text", "text") in vecs:
            for what, fams in [("open", OPEN_FAMS), ("all", OPEN_FAMS + FRONT_FAMS)]:
                g = {}
                for key in [("gold", "gold"), ("gold", "text"), ("text", "text"), ("text", "text_tol")]:
                    vec, C = vecs[key]
                    dm, ll = best(vec, [DM_FAM]), best(vec, fams)
                    g[key] = vec[dm]["v"] - vec[ll]["v"]
                for a, b in [(("text", "text"), ("gold", "gold")), (("gold", "text"), ("gold", "gold")),
                             (("text", "text"), ("gold", "text")), (("text", "text_tol"), ("gold", "gold"))]:
                    p, lo, hi = ST.ci(g[a] - g[b])
                    decomp.append({"domain": dom, "llms": what, "kind": "gap change",
                                   "from": "/".join(b), "to": "/".join(a), "value": p, "lo": lo, "hi": hi})
        # ---- without ambiguous texts: gold against text on the same restricted database (10 draws)
        dk = [("drop_gold", "gold_drop"), ("drop_gold", "text_drop"), ("drop_text", "text_drop")]
        if all(k in vecs for k in dk):
            for what, fams in [("open", OPEN_FAMS), ("all", OPEN_FAMS + FRONT_FAMS)]:
                g = {}
                for key in dk:
                    vec, C = vecs[key]
                    dm, ll = best(vec, [DM_FAM]), best(vec, fams)
                    g[key] = vec[dm]["v"] - vec[ll]["v"]
                for a, b in [(dk[2], dk[0]), (dk[1], dk[0])]:
                    p, lo, hi = ST.ci(g[a] - g[b])
                    decomp.append({"domain": dom, "llms": what, "kind": "gap change",
                                   "from": "/".join(b), "to": "/".join(a), "value": p, "lo": lo, "hi": hi})
        # ---- Shapley split of the gap change into ambiguous snippets and clear disagreements (10 draws)
        keys = [("gold", "gold"), ("amb_text", "amb_text"), ("clear_text", "clear_text"), ("text", "text")]
        if all(k in vecs for k in keys):
            for what, fams in [("open", OPEN_FAMS), ("all", OPEN_FAMS + FRONT_FAMS)]:
                g, err = {}, {}
                for key in keys:
                    vec, C = vecs[key]
                    vec10 = vec
                    if C.R != 10:          # restrict to the first 10 draws for a paired split
                        X = load_inst(key[0], dom)
                        C10 = TCells(X[(X.score == key[1]) & ~X.family.isin(BASE_FAMS)], draws=10)
                        _, vec10 = engine_table(C10, ST.Boot(C10.tidx, 10), {})
                    dm, ll = best(vec10, [DM_FAM]), best(vec10, fams)
                    g[key[0]] = vec10[dm]["v"] - vec10[ll]["v"]
                    err[key[0]] = (dm, vec10[dm]["v"][0], ll, vec10[ll]["v"][0])
                amb = 0.5 * ((g["amb_text"] - g["gold"]) + (g["text"] - g["clear_text"]))
                clr = 0.5 * ((g["clear_text"] - g["gold"]) + (g["text"] - g["amb_text"]))
                for part, v in [("total", g["text"] - g["gold"]), ("ambiguous snippets", amb),
                                ("clear disagreements", clr)]:
                    p, lo, hi = ST.ci(v)
                    decomp.append({"domain": dom, "llms": what, "kind": "shapley (10 draws)", "from": "gold",
                                   "to": "text", "part": part, "value": p, "lo": lo, "hi": hi})
                for k_, (dm, de, ll, le) in err.items():
                    decomp.append({"domain": dom, "llms": what, "kind": "reference", "to": k_, "part": f"{dm} vs {ll}",
                                   "dm_err": de, "llm_err": le, "value": de - le})
        # ---- Table 7, consistent version (5 draws), under gold (recomputed) and text
        for label in ["gold", "text"]:
            Xc = load_inst(f"casc_{label}", dom)
            Xm = load_inst(label, dom)
            if Xc is None or Xm is None:
                continue
            for s in ([label, "text_tol"] if label == "text" else [label]):
                X = pd.concat([Xm[(Xm.score == s) & ~Xm.family.isin(BASE_FAMS)], Xc[Xc.score == s]])
                C = TCells(X, draws=REC)
                t7.append(table7(C, {"domain": dom, "labels": label, "score": s}))
    T6 = pd.concat(t6, ignore_index=True) if t6 else pd.DataFrame()
    G = pd.DataFrame(gaps)
    TB = pd.concat(base_rows, ignore_index=True) if base_rows else pd.DataFrame()
    DC = pd.DataFrame(decomp)
    T7 = pd.concat(t7, ignore_index=True) if t7 else pd.DataFrame()
    T6.to_csv(OUT / "table6.csv", index=False)
    G.to_csv(OUT / "gaps.csv", index=False)
    TB.to_csv(OUT / "table6_with_baselines_5draws.csv", index=False)
    DC.to_csv(OUT / "decomposition_answers.csv", index=False)
    if len(T7):
        T7.to_csv(OUT / "table7_consistent.csv", index=False)
    return {"t6": T6, "gaps": G, "base": TB, "decomp": DC, "t7": T7}


def table7(C: TCells, tag: dict, B: int = ST.NB) -> pd.DataFrame:
    """stats.table7_consistent with each column's engine and rule chosen leave-one-instance-out on the domain (the
    held-out selection of results/rev1/stats), and also with the oracle (scored-reference) choice."""
    rows = []
    cols = {"DM": [DM_FAM], "LLM": OPEN_FAMS, "LLM incl. frontier": OPEN_FAMS + FRONT_FAMS,
            "Raw": ["cascade-raw"], "Cal": ["cascade-cal"]}
    bt = ST.Boot(C.tidx, C.R, B)
    tv, pick = {}, {}
    for col, fams in cols.items():
        eng = [e for e in C.engines() if C.family[e] in fams]
        if not eng:
            continue
        cands = [(e, r) for e in eng for r in ST.RULES if (e, r) in C.num]
        k = ST.loo_pick(C, cands, "domain")
        tv[(col, "loo")] = bt.templates(*ST.stack(C, cands, k))
        ce = min(eng, key=lambda e: C.err(e, C.best_rule(e)))
        tv[(col, "oracle")] = bt.templates(C.num[(ce, C.best_rule(ce))], C.den[(ce, C.best_rule(ce))])
        pick[col] = (ST._counts(cands, k), f"{ce}/{C.best_rule(ce)}")
    for t, tname in enumerate(C.templates + ["mean"]):
        for col in pick:
            row = {**tag, "template": tname, "column": col, "engine_loo": pick[col][0], "engine_oracle": pick[col][1],
                   "instances": int((C.tidx == t).sum()) if tname != "mean" else len(C.tidx)}
            for how in ["loo", "oracle"]:
                v = tv[(col, how)][:, t] if tname != "mean" else tv[(col, how)].mean(1)
                p, lo, hi = ST.ci(v)
                row.update({how: p, f"{how}_lo": lo, f"{how}_hi": hi})
                if col != "DM":
                    dv = tv[("DM", how)][:, t] if tname != "mean" else tv[("DM", how)].mean(1)
                    d = ST.diff_row(dv, v)
                    row.update({f"{how}_dm_minus": d["diff"], f"{how}_dm_minus_lo": d["diff_lo"],
                                f"{how}_dm_minus_hi": d["diff_hi"]})
            rows.append(row)
    return pd.DataFrame(rows)


def curve_summary() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label curve under the text reference: error per engine and n with intervals; best DM minus best open LLM,
    best frontier LLM and best zero-shot baseline per n and rule (as label_curve.summary)."""
    from .label_curve import _arrays
    rows, gaps = [], []
    for dom in DOMAINS:
        D = load_inst("curve_text", dom)
        if D is None:
            continue
        for s in ["text", "text_tol"]:
            X = D[D.score == s]
            inst = X.drop_duplicates("qid")[["qid", "template"]].copy()
            order = sorted(inst.template.unique(), key=lambda t: int(t[1:]))
            inst["t"] = inst.template.map({t: i for i, t in enumerate(order)})
            inst = inst.sort_values(["t", "qid"])
            qids, tidx = inst.qid.values, inst.t.values
            bt = ST.Boot(tidx, 5)
            vec = {}
            for (e, fam, n, r), g in X.groupby(["engine", "family", "labels", "rule"]):
                num, den = _arrays(g, qids, 5)
                v = bt.domain(num, den)
                vec[(e, n, r)] = (fam, v)
                p, lo, hi = ST.ci(v)
                rows.append({"domain": dom, "score": s, "engine": e, "family": fam, "labels": n, "rule": r,
                             "err": p, "lo": lo, "hi": hi})
            for n in sorted(X.labels.unique()):
                for r in (["as-is"] if n == 0 else ["tuned", "prob", "best"]):
                    if r == "best":     # each engine's better rule at this n (on the scored reference)
                        cand = {}
                        for (e, nn, rr), (fam, v) in vec.items():
                            if nn == n and rr in ("tuned", "prob") and (e not in cand or v[0] < cand[e][1][0]):
                                cand[e] = (fam, v)
                    else:
                        cand = {e: (fam, v) for (e, nn, rr), (fam, v) in vec.items() if nn == n and rr == r}
                    dms = [e for e in cand if cand[e][0] == DM_FAM]
                    for other, fams in [("open LLM", OPEN_FAMS), ("open LLM without examples", ["LLM", "LLM logprob"]),
                                        ("frontier LLM", FRONT_FAMS), ("zero-shot baseline", ["baseline zero-shot"])]:
                        oth = [e for e in cand if cand[e][0] in fams]
                        if not dms or not oth:
                            continue
                        a = min(dms, key=lambda e: cand[e][1][0])
                        b = min(oth, key=lambda e: cand[e][1][0])
                        gaps.append({"domain": dom, "score": s, "labels": n, "rule": r, "against": other, "dm": a,
                                     "other": b, "dm_err": cand[a][1][0], "other_err": cand[b][1][0],
                                     **ST.diff_row(cand[a][1], cand[b][1])})
    C, G = pd.DataFrame(rows), pd.DataFrame(gaps)
    (OUT / "label_curve").mkdir(parents=True, exist_ok=True)
    C.to_csv(OUT / "label_curve" / "curve_text.csv", index=False)
    G.to_csv(OUT / "label_curve" / "gap_text.csv", index=False)
    return C, G


# ======================================================================================== decisions


def decisions() -> pd.DataFrame:
    """Per domain, atom and decider: decisions split into gold and text agreeing, clear disagreements (each
    direction) and ambiguous texts (by gold); per cell the decider's yes rate at 0.5 (as-is), and overall accuracy
    against gold and text, accuracy where they agree, the share of clear disagreements on which the decider sides
    with gold, and AUROC for gold within each text class (does P(yes) track the metadata beyond the text?)."""
    from sklearn.metrics import roc_auc_score

    def auc(y, s):
        return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan

    rows = []
    for dom in DOMAINS:
        D = Dom(dom, baselines=False)
        for a in D.atoms:
            g, t, amb = D.refs["gold"][a], D.refs["text"][a], D.amb[a]
            cats = {"agree": ~amb & (g == t), "gold yes, text no": ~amb & (g == 1) & (t == 0),
                    "gold no, text yes": ~amb & (g == 0) & (t == 1), "ambiguous, gold yes": amb & (g == 1),
                    "ambiguous, gold no": amb & (g == 0)}
            silent = np.array([c == "silent" for c in D.textclass[a]])
            for name, e in D.eng.items():
                P = e["P"][a]
                yes = (P >= 0.5).astype(int)
                row = {"domain": dom, "atom": a, "decider": name, "family": e["family"], "n": len(g),
                       "acc_gold": float((yes == g).mean()), "acc_text_clear": float((yes == t)[~amb].mean()),
                       "acc_text_all": float((yes == t).mean()), "acc_agree": float((yes == g)[cats["agree"]].mean()),
                       "auroc_gold": auc(g, P), "auroc_text_clear": auc(t[~amb], P[~amb]),
                       "auroc_gold_within_text_yes": auc(g[~amb & (t == 1)], P[~amb & (t == 1)]),
                       "auroc_gold_within_text_no": auc(g[~amb & (t == 0)], P[~amb & (t == 0)]),
                       "auroc_gold_within_ambiguous": auc(g[amb], P[amb]),
                       "sides_with_gold_on_clear_disagreements": float((yes == g)[~amb & (g != t)].mean())
                       if (~amb & (g != t)).any() else np.nan,
                       "yes_rate_gold_yes_text_silent": float(yes[~amb & (g == 1) & silent].mean())
                       if (~amb & (g == 1) & silent).any() else np.nan}
                for c, m in cats.items():
                    row[f"share[{c}]"] = float(m.mean())
                    row[f"yes[{c}]"] = float(yes[m].mean()) if m.any() else np.nan
                rows.append(row)
        log(f"  decisions {dom}")
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "decisions.csv", index=False)
    return R


# ======================================================================================== extra tapes for label_curve


def extra_tapes() -> None:
    """Frontier deciders and zero-shot baselines in the layout stats.load_extra reads (<engine>/<suite>.parquet with
    item_id, qid, p). Frontier p is P(yes) consistent with the answer, refusals and unparsed replies just below 0.5
    (as bench_eval treats a missing LLM answer); load_extra reading the raw tapes of results/rev1/frontier would
    give them 0.5, i.e. yes as-is. Trained baselines are left out: their tapes were fit on 200 metadata labels, so a
    label curve would need retraining per label count."""
    for dom in DOMAINS:
        D = Dom(dom)
        for name, e in D.eng.items():
            if e["family"] in FRONT_FAMS:
                sub = "frontier"
            elif e["kind"] == "zs":
                sub = "baselines"
            else:
                continue
            d = OUT / "extra" / sub / name
            d.mkdir(parents=True, exist_ok=True)
            T = pd.concat([pd.DataFrame({"item_id": D.ids.astype(str), "qid": a, "p": e["P"][a]}) for a in D.atoms])
            T.to_parquet(d / f"{SUITE[dom]}.parquet", index=False)
        log(f"  extra tapes {dom}")


# ======================================================================================== checks


def check() -> pd.DataFrame:
    """The gold configuration against the recorded results: draws 0-4 against results/bench/eval_<domain>_s.csv
    (stats.Cells), draws 5-24 against results/rev1/stats/label_design/inst.parquet (own strata), baselines against
    results/rev1/baselines/eval_<domain>_s.csv; also the 25-draw Table 6 of results/rev1/stats."""
    rows = []
    LD = pd.read_parquet(ST.OUT / "label_design" / "inst.parquet")
    LD = LD[LD.design == "own strata"]
    for dom in DOMAINS:
        X = load_inst("gold", dom)
        if X is None:
            continue
        X = X[X.score == "gold"]
        C = ST.Cells(dom)
        pos = pd.Series(np.arange(len(C.inst)), index=C.inst.qid)
        for (e, r, k), g in X[X.draw < REC].groupby(["engine", "rule", "draw"]):
            if (e, r) in C.num:
                rec = C.num[(e, r)][pos.reindex(g.qid).values, k]
                rows.append({"domain": dom, "engine": e, "rule": r, "draw": k, "against": "results/bench",
                             "max_abs_diff": float(np.max(np.abs(g.num.values - rec)))})
        Xc = load_inst("casc_gold", dom)
        if Xc is not None:
            for (e, r, k), g in Xc[Xc.score == "gold"].groupby(["engine", "rule", "draw"]):
                if (e, r) in C.num:
                    rec = C.num[(e, r)][pos.reindex(g.qid).values, k]
                    rows.append({"domain": dom, "engine": e, "rule": r, "draw": k, "against": "results/bench cascades",
                                 "max_abs_diff": float(np.max(np.abs(g.num.values - rec)))})
        L = LD[LD.domain == dom].set_index(["engine", "rule", "draw", "qid"]).num
        for (e, r, k), g in X[X.draw >= REC].groupby(["engine", "rule", "draw"]):
            key = [(e, r, k - REC, q) for q in g.qid]
            if (e, r, k - REC, g.qid.iloc[0]) in L.index:
                rows.append({"domain": dom, "engine": e, "rule": r, "draw": k, "against": "stats label_design",
                             "max_abs_diff": float(np.max(np.abs(g.num.values - L.reindex(key).values)))})
        fb = ROOT / "results" / "rev1" / "baselines" / f"eval_{dom}_s.csv"
        if fb.exists():
            Bv = pd.read_csv(fb)
            Bv = Bv[Bv.ref == "gold"].set_index(["engine", "rule", "rep", "qid"]).loss
            for (e, r, k), g in X[X.family.isin(BASE_FAMS)].groupby(["engine", "rule", "draw"]):
                key = [(e, r, k, q) for q in g.qid]
                if (e, r, k, g.qid.iloc[0]) in Bv.index:
                    rows.append({"domain": dom, "engine": e, "rule": r, "draw": k, "against": "baselines eval",
                                 "max_abs_diff": float(np.nanmax(np.abs(g.num.values - Bv.reindex(key).values)))})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "check_reproduction.csv", index=False)
    if len(R):
        print(R.groupby(["domain", "against"]).max_abs_diff.agg(["count", "max"]).to_string())
        bad = R[R.max_abs_diff > 1e-9]
        if len(bad):
            print("cells that differ:\n", bad.sort_values("max_abs_diff").tail(20).to_string())
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "cascades", "curve", "decisions", "extra", "check", "summary"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--domains", nargs="+", default=DOMAINS)
    ap.add_argument("--engines", nargs="*", default=None)
    args = ap.parse_args()
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)        # many small sklearn fits: threaded BLAS only oversubscribes the cores
    OUT.mkdir(parents=True, exist_ok=True)
    INST.mkdir(parents=True, exist_ok=True)
    if args.cmd in ("run", "cascades", "curve"):
        for dom in args.domains:
            D = Dom(dom, baselines=args.cmd != "cascades")
            if args.cmd == "run":
                for cfg in args.configs:
                    run_config(D, cfg, args.engines)
            elif args.cmd == "cascades":
                run_cascades(D)
            else:
                run_curve(D)
            del D
    elif args.cmd == "decisions":
        decisions()
    elif args.cmd == "extra":
        extra_tapes()
    elif args.cmd == "check":
        check()
    else:
        summary()
        curve_summary()
        write_report()



# ======================================================================================== report


ENGINE_ROWS = ["pplx-decider-v1.2", "pplx-decider-flash-v1.2", "elephant-1", "gpt-oss", "gpt-oss-few", "maverick",
               "maverick-few", "mistral", "mistral-few", "mistral-lp", "llama405b-lp", "gpt-4.1", "gpt-4.1-lp",
               "gpt-4.1-pfinal", "gemini-2.5-flash", "gemini-2.5-flash-lp"]


def _ci(p, lo, hi, d=3) -> str:
    return "" if p != p else f"{p:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def _pct(p, lo, hi) -> str:
    return "" if p != p else f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def report() -> tuple[str, dict]:
    """Markdown tables for summary.md and the numbers a paper would cite (numbers.json)."""
    T6 = pd.read_csv(OUT / "table6.csv")
    G = pd.read_csv(OUT / "gaps.csv")
    TB = pd.read_csv(OUT / "table6_with_baselines_5draws.csv")
    DC = pd.read_csv(OUT / "decomposition_answers.csv")
    out, nums = [], {}

    def key(*parts):
        return ".".join(str(p) for p in parts)

    # ---- Table 6 under both references
    out.append("### Table 6 under both references (answer error, mean over templates, rule chosen leave-one-instance-"
               "out; 25 label draws; 95% paired-bootstrap interval)\n")
    head = "| Engine | " + " | ".join(f"{d.capitalize()} gold | {d.capitalize()} text" for d in DOMAINS) + " |"
    out += [head, "|" + "---|" * (1 + 2 * len(DOMAINS))]
    sel = {(r.domain, r.config, r.score, r.engine): r for r in T6.itertuples()}
    for e in ENGINE_ROWS:
        cells = []
        for d in DOMAINS:
            for cfg in ["gold", "text"]:
                r = sel.get((d, cfg, cfg, e))
                cells.append("" if r is None else f"{r.err:.3f} [{r.lo:.3f}, {r.hi:.3f}]")
                if r is not None:
                    nums[key("table6", cfg, d, e)] = {"err": r.err, "lo": r.lo, "hi": r.hi, "rule": r.rule_loo}
        out.append(f"| {e} | " + " | ".join(cells) + " |")
    # best baseline (5 draws)
    cells = []
    for d in DOMAINS:
        for cfg in ["gold", "text"]:
            b = TB[(TB.domain == d) & (TB.config == cfg) & (TB.score == cfg) & TB.family.isin(BASE_FAMS)]
            if len(b):
                r = b.sort_values("err").iloc[0]
                cells.append(f"{r.err:.3f} [{r.lo:.3f}, {r.hi:.3f}] ({r.engine})")
                nums[key("table6", cfg, d, "best_baseline")] = {"engine": r.engine, "err": r.err, "lo": r.lo,
                                                                 "hi": r.hi, "draws": REC}
            else:
                cells.append("")
    out.append("| best small baseline (5 draws) | " + " | ".join(cells) + " |")
    out.append("")

    # ---- gaps
    def gap_rows(cfg, score, against_list, title):
        out.append(f"### {title}\n")
        out.append("| Domain | Against | DM | Other | DM err | Other err | Difference [95%] | DM gain [95%] | "
                   "Win rate [95%] (DM/tie/other) | Sign p | Draws |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for d in DOMAINS:
            for ag in against_list:
                g = G[(G.domain == d) & (G.config == cfg) & (G.score == score) & (G.against == ag)]
                if not len(g):
                    continue
                r = g.iloc[0]
                out.append(f"| {d} | {ag} | {r.a} | {r.b} | {r.a_err:.3f} | {r.b_err:.3f} | "
                           f"{_ci(r['diff'], r.diff_lo, r.diff_hi)} | {_pct(r.gain, r.gain_lo, r.gain_hi)} | "
                           f"{r.win_rate:.2f} [{r.win_lo:.2f}, {r.win_hi:.2f}] ({r.a_wins}/{r.ties}/{r.b_wins}) | "
                           f"{r.sign_p:.2g} | {r.draws} |")
                nums[key("gap", cfg, score, d, ag.replace(" ", "_"))] = {
                    "dm": r.a, "other": r.b, "dm_err": r.a_err, "other_err": r.b_err, "diff": r["diff"],
                    "diff_lo": r.diff_lo, "diff_hi": r.diff_hi, "gain": r.gain, "gain_lo": r.gain_lo,
                    "gain_hi": r.gain_hi, "p_boot": r.p_boot, "win_rate": r.win_rate, "win_lo": r.win_lo,
                    "win_hi": r.win_hi, "dm_wins": int(r.a_wins), "ties": int(r.ties), "other_wins": int(r.b_wins),
                    "sign_p": r.sign_p, "draws": int(r.draws)}
        out.append("")

    main_against = ["best open LLM", "best frontier LLM", "best LLM incl. frontier"]
    gap_rows("gold", "gold", main_against + ["best baseline"], "Best DM against the best LLM, metadata gold "
             "(labels and scoring)")
    gap_rows("text", "text", main_against + ["best baseline"], "Best DM against the best LLM, text reference "
             "(labels and scoring)")
    gap_rows("gold", "text", main_against, "Sensitivity: labels from metadata gold, answers scored on the text")
    gap_rows("text", "text_tol", main_against, "Sensitivity: text labels, ambiguity-tolerant scoring")
    gap_rows("lenient", "lenient", main_against, "Sensitivity: lenient text reference (ambiguous = yes), 10 draws")
    gap_rows("lfo_openai", "lfo_openai", ["gpt-4.1", "gpt-4.1-lp", "gpt-4.1-pfinal", "best open LLM"],
             "Sensitivity: reference without the OpenAI reader (for GPT-4.1), 10 draws")
    gap_rows("lfo_google", "lfo_google", ["gemini-2.5-flash", "gemini-2.5-flash-lp", "best open LLM"],
             "Sensitivity: reference without the Google reader (for Gemini 2.5 Flash), 10 draws")
    gap_rows("drop_gold", "gold_drop", main_against, "Without ambiguous texts: metadata gold, 10 draws")
    gap_rows("drop_text", "text_drop", main_against, "Without ambiguous texts: text reference, 10 draws")
    gap_rows("text", "text", ["gpt-4.1", "gpt-4.1-lp", "gpt-4.1-pfinal", "gemini-2.5-flash", "gemini-2.5-flash-lp",
                              "llama405b-lp"], "Best DM against each frontier variant and Llama 405B, text reference")

    # ---- frontier ranks
    out.append("### Rank of the frontier deciders (by answer error among the 16 DM and LLM engines)\n")
    out.append("| Domain | Reference | Order (best first) |")
    out.append("|---|---|---|")
    for d in DOMAINS:
        for cfg in ["gold", "text"]:
            t = T6[(T6.domain == d) & (T6.config == cfg) & (T6.score == cfg)].sort_values("err")
            out.append(f"| {d} | {cfg} | " + ", ".join(f"{e} {x:.3f}" for e, x in zip(t.engine, t.err)) + " |")
            nums[key("rank", cfg, d)] = list(t.engine)
    out.append("")

    # ---- gap changes and decomposition
    out.append("### Change of the DM-LLM gap (best DM minus best LLM; negative favors the DM)\n")
    out.append("| Domain | LLMs | From | To | Change [95%] |")
    out.append("|---|---|---|---|---|")
    for _, r in DC[DC.kind == "gap change"].iterrows():
        out.append(f"| {r.domain} | {r.llms} | {r['from']} | {r.to} | {_ci(r.value, r.lo, r.hi)} |")
        nums[key("gap_change", r.domain, r.llms, r['from'].replace("/", "-"), r.to.replace("/", "-"))] = {
            "value": r.value, "lo": r.lo, "hi": r.hi}
    out.append("")
    sh = DC[DC.kind == "shapley (10 draws)"]
    if len(sh):
        out.append("### Where the gap change comes from (Shapley split over ambiguous snippets and clear "
                   "disagreements; 10 draws)\n")
        out.append("| Domain | LLMs | Part | Gap change [95%] |")
        out.append("|---|---|---|---|")
        for r in sh.itertuples():
            out.append(f"| {r.domain} | {r.llms} | {r.part} | {_ci(r.value, r.lo, r.hi)} |")
            nums[key("shapley", r.domain, r.llms, r.part.replace(" ", "_"))] = {"value": r.value, "lo": r.lo,
                                                                                "hi": r.hi}
        ref = DC[DC.kind == "reference"]
        out.append("\n| Domain | LLMs | Reference (10 draws) | Engines | DM err | LLM err |")
        out.append("|---|---|---|---|---|---|")
        for r in ref.itertuples():
            out.append(f"| {r.domain} | {r.llms} | {r.to} | {r.part} | {r.dm_err:.3f} | {r.llm_err:.3f} |")
        out.append("")
    return "\n".join(out), nums


def report_more(nums: dict) -> str:
    """Decision-level split, Table 7 (consistent), label curves; adds to nums."""
    out = []
    f = OUT / "decisions.csv"
    if f.exists():
        R = pd.read_csv(f)
        show = ["pplx-decider-v1.2", "elephant-1", "llama405b-lp", "mistral-few", "gpt-4.1", "gpt-4.1-lp",
                "gemini-2.5-flash-lp"]
        cats = ["agree", "gold yes, text no", "gold no, text yes", "ambiguous, gold yes", "ambiguous, gold no"]
        for dom in DOMAINS:
            X = R[R.domain == dom]
            if not len(X):
                continue
            for a in X.atom.unique():
                Y = X[X.atom == a].set_index("decider")
                out.append(f"### Decisions, {dom} {a}: yes rate (as-is, P >= 0.5) per cell of gold against text\n")
                out.append("| Cell (share of decisions) | " + " | ".join(show) + " |")
                out.append("|---|" + "---|" * len(show))
                for c in cats:
                    share = Y[f"share[{c}]"].iloc[0]
                    out.append(f"| {c} ({100 * share:.1f}%) | " +
                               " | ".join(f"{Y.loc[e, f'yes[{c}]']:.2f}" if e in Y.index else "" for e in show) + " |")
                for m, lab in [("acc_gold", "accuracy vs gold"), ("acc_text_clear", "accuracy vs text (not ambiguous)"),
                               ("acc_agree", "accuracy where gold = text"),
                               ("sides_with_gold_on_clear_disagreements", "sides with gold on clear disagreements"),
                               ("auroc_gold_within_text_no", "AUROC for gold within text = no"),
                               ("auroc_gold_within_text_yes", "AUROC for gold within text = yes"),
                               ("auroc_gold_within_ambiguous", "AUROC for gold within ambiguous")]:
                    out.append(f"| {lab} | " + " | ".join(f"{Y.loc[e, m]:.3f}" if e in Y.index and Y.loc[e, m] == Y.loc[e, m]
                                                         else "" for e in show) + " |")
                    for e in show:
                        if e in Y.index:
                            nums[f"decisions.{dom}.{a}.{e}.{m}"] = float(Y.loc[e, m])
                for c in cats:
                    nums[f"decisions.{dom}.{a}.share.{c.replace(' ', '_').replace(',', '')}"] = float(
                        Y[f"share[{c}]"].iloc[0])
                out.append("")
    f = OUT / "table7_consistent.csv"
    if f.exists():
        T7 = pd.read_csv(f)
        out.append("### Table 7, consistent version (one engine per column and domain, engine and rule chosen leave-"
                   "one-instance-out; 5 draws)\n")
        out.append("| Domain | Reference | Column | Engines chosen | Mean error [95%] | DM minus column [95%] | "
                   "Templates with DM <= column |")
        out.append("|---|---|---|---|---|---|---|")
        for (dom, lab, sc), X in T7.groupby(["domain", "labels", "score"], sort=False):
            for col in X.column.unique():
                Z = X[X.column == col]
                m = Z[Z.template == "mean"].iloc[0]
                per = Z[Z.template != "mean"]
                if col == "DM":
                    k = ""
                else:
                    dm = X[(X.column == "DM") & (X.template != "mean")].set_index("template").loo
                    k = f"{int((dm.reindex(per.template).values <= per.loo.values + 5e-4).sum())} of {len(per)}"
                dmm = "" if col == "DM" else _ci(m.loo_dm_minus, m.loo_dm_minus_lo, m.loo_dm_minus_hi)
                eng = json.loads(m.engine_loo)
                eng = ", ".join(f"{k_} ({v})" for k_, v in sorted(eng.items(), key=lambda x: -x[1])[:2])
                out.append(f"| {dom} | {lab}/{sc} | {col} | {eng} | {_ci(m.loo, m.loo_lo, m.loo_hi)} | {dmm} | {k} |")
                nums[f"table7.{lab}.{sc}.{dom}.{col}"] = {"err": m.loo, "lo": m.loo_lo, "hi": m.loo_hi,
                                                          "dm_minus": None if col == "DM" else m.loo_dm_minus,
                                                          "dm_minus_lo": None if col == "DM" else m.loo_dm_minus_lo,
                                                          "dm_minus_hi": None if col == "DM" else m.loo_dm_minus_hi,
                                                          "templates_dm_at_most": k}
        out.append("")
    for name, f, score in [("metadata gold (decide.label_curve with extras)", ST.OUT / "label_curve" / "gap.csv", None),
                           ("text reference", OUT / "label_curve" / "gap_text.csv", "text")]:
        if not f.exists():
            continue
        Gc = pd.read_csv(f)
        if score:
            Gc = Gc[Gc.score == score]
        out.append(f"### Label curve, {name}: best DM minus best engine of the other family (5 draws per n)\n")
        out.append("| Domain | Labels | Rule | Against | DM | Other | Difference [95%] | DM gain |")
        out.append("|---|---|---|---|---|---|---|---|")
        for _, r in Gc.iterrows():
            if r.rule not in ("as-is", "prob", "best") and not (score is None and r.rule == "prob"):
                continue
            if score is None and r.rule not in ("as-is", "prob"):
                continue
            if score and r.rule not in ("as-is", "best"):
                continue
            out.append(f"| {r.domain} | {r.labels} | {r.rule} | {r.against} | {r.dm} | {r.other} | "
                       f"{_ci(r['diff'], r.diff_lo, r.diff_hi)} | {100 * r.gain:.1f}% |")
            nums[f"curve.{'gold' if score is None else score}.{r.domain}.{r.labels}.{r.rule}.{r.against.replace(' ', '_')}"] = {
                "dm": r.dm, "other": r.other, "dm_err": r.dm_err, "other_err": r.other_err, "diff": r["diff"],
                "lo": r.diff_lo, "hi": r.diff_hi, "gain": r.gain}
        out.append("")
    return "\n".join(out)


NUM_DOC = {
    "table6.<config>.<domain>.<engine>": "Table 6 entry: answer error (mean over templates), 95% interval, rule chosen "
                                          "leave-one-instance-out; config gold = metadata labels and scoring, text = "
                                          "text-reference labels and scoring; 25 draws (best_baseline: 5 draws)",
    "gap.<config>.<score>.<domain>.<against>": "best DM minus the named engine or the best engine of a family: error "
                                               "difference with 95% paired-bootstrap interval and one-sided p_boot, "
                                               "relative gain 1 - DM/other, per-instance win rate (ties half) with "
                                               "interval, wins/ties/losses, sign-test p; config = label reference, "
                                               "score = scoring reference (text_tol: ambiguity-tolerant; *_drop: "
                                               "instances without ambiguous texts)",
    "rank.<config>.<domain>": "engines by answer error, best first",
    "gap_change.<domain>.<llms>.<from>.<to>": "change of (best DM minus best LLM) between two (labels/score) settings, "
                                              "paired; llms = open (paper's LLM engines) or all (with frontier)",
    "shapley.<domain>.<llms>.<part>": "the gold-to-text gap change split into ambiguous snippets and clear "
                                      "disagreements (two-factor Shapley, 10 draws)",
    "decisions.<domain>.<atom>.<decider>.<metric>": "decision level, as-is (P >= 0.5): accuracies against gold and "
                                                    "text, AUROC for gold within a text class",
    "decisions.<domain>.<atom>.share.<cell>": "share of decisions in each cell of gold against text",
    "table7.<labels>.<score>.<domain>.<column>": "consistent Table 7 mean error (5 draws), DM minus column, template "
                                                 "rows with DM at most the column",
    "curve.<reference>.<domain>.<labels>.<rule>.<against>": "label curve: best DM minus best other engine at n labels",
}


def write_report() -> None:
    md, nums = report()
    md2 = report_more(nums)
    (OUT / "numbers.json").write_text(json.dumps({"_doc": NUM_DOC, **nums}, indent=1, default=float))
    (OUT / "summary_tables.part").write_text(md + "\n" + md2)


if __name__ == "__main__":
    main()
