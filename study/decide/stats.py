"""Statistics for DecideBench: paired bootstrap intervals, per-instance win rates, and selection without the test gold.

    python -m decide.stats intervals     # Tables 6, 7, 9, AUROC and SemBench decisions, with intervals
    python -m decide.stats selection     # held-out rule and engine selection; Table 7 consistent with Table 6
    python -m decide.stats calibration   # ECE on DecideBench S: raw, Platt and isotonic, 25-400 labels
    python -m decide.stats all

Everything is written to results/rev1/stats/. The recorded per-instance results (results/bench/eval_<domain>_<tier>.csv,
from decide/bench_eval.py) are read, never rewritten.

Error (as in decide/bench_summary.py): per template, the loss pooled over instances and label draws divided by the
pooled reference size (sets, HAVING: symmetric difference over the size of the gold answer; counts: mean relative
error; top-k: 1 - P@k); per domain, the mean over templates (each template weighs the same).

Bootstrap (class Boot): one replicate resamples the instances of every template with replacement (so each template
keeps its instance count) and the label draws with replacement; the same resample is applied to every engine, so
differences between engines are paired. Rules that use no labels (as-is) have one draw, which every resampled draw
repeats. Intervals are 2.5% and 97.5% percentiles of 2,000 replicates; `p_boot` is the share of replicates in
which a difference has the other sign (a one-sided bootstrap p-value).

Decision-level AUROC: items are resampled with replacement (all atoms of an item together), paired across deciders.

Bench (class Bench) recomputes engines from the recorded decisions with any label design and count; it is the
machinery decide/label_curve.py and decide/variance.py build on. With 200 labels, stratified on each engine's own
probability, seed 17, it reproduces results/bench/eval_*_s.csv exactly (checked by `python -m decide.stats verify`).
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

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "stats"
BENCH = ROOT / "results" / "bench"
DOMAINS = ["movies", "vehicles", "products"]
SUITE = {"movies": "movies_s_reviews", "vehicles": "nhtsa_s_atoms", "products": "products_s_reviews"}
LLM_FAMS = ["LLM", "LLM few-shot", "LLM logprob"]
RULES = ["as-is", "tuned", "prob"]
NB = 2000
SEED = 20261109


def _fmt(x: float, d: int = 3) -> str:
    return "" if x is None or x != x else f"{x:.{d}f}"


def md(df: pd.DataFrame, digits: int = 3) -> str:
    def f(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else f"{x:.{digits}f}"
        return str(x)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


# ======================================================================================== recorded per-instance results


class Cells:
    """The recorded per-instance results of one domain and tier against gold: for every (engine, rule), arrays
    num and den of shape (instances, draws)."""

    def __init__(self, domain: str, tier: str = "s", ref: str = "gold"):
        f = BENCH / f"eval_{domain}_{tier}.csv"
        D = pd.read_csv(f, usecols=["qid", "template", "kind", "family", "engine", "rule", "rep", "ref", "loss",
                                    "quality", "ref_size", "dm", "llm", "variant", "band"])
        D = D[D.ref == ref].copy()
        # raw and calibrated cascades share engine names in eval_*.csv: name them by family
        casc = D.family.str.startswith("cascade")
        D.loc[casc, "engine"] = D.family[casc].str.replace("cascade-", "", regex=False) + ":" + D.engine[casc]
        D["num"] = np.where(D.kind.isin(["set", "having"]), D.loss,
                            np.where(D.kind == "count", D.loss, 1 - D.quality))
        D["den"] = np.where(D.kind.isin(["set", "having"]), D.ref_size, 1.0)
        self.domain, self.tier = domain, tier
        inst = D.drop_duplicates("qid")[["qid", "template", "kind"]]
        order = sorted(inst.template.unique(), key=lambda t: int(t[1:]))
        inst["t"] = inst.template.map({t: i for i, t in enumerate(order)})
        self.inst = inst.sort_values(["t", "qid"]).reset_index(drop=True)
        self.templates = order
        self.tidx = self.inst.t.values
        pos = pd.Series(np.arange(len(self.inst)), index=self.inst.qid)
        self.R = int(D.rep.max()) + 1
        self.family = dict(zip(D.engine, D.family))
        self.meta = D.drop_duplicates("engine").set_index("engine")[["family", "dm", "llm", "variant", "band"]]
        self.num, self.den = {}, {}
        for (e, r), g in D.groupby(["engine", "rule"]):
            n = np.full((len(self.inst), self.R), np.nan)
            d = np.full((len(self.inst), self.R), np.nan)
            i = pos.reindex(g.qid).values
            n[i, g.rep.values] = g.num.values
            d[i, g.rep.values] = g.den.values
            if np.isnan(n).all(axis=0)[1:].all() and self.R > 1:    # no labels: one draw, repeated
                n[:, 1:] = n[:, :1]
                d[:, 1:] = d[:, :1]
            if np.isnan(n).any():
                raise ValueError(f"{domain}: missing cells for {e} {r}")
            self.num[(e, r)], self.den[(e, r)] = n, d

    def engines(self, families: list[str] | None = None) -> list[str]:
        return sorted({e for e, _ in self.num if families is None or self.family[e] in families})

    def err(self, e: str, r: str) -> float:
        return domain_err(self.num[(e, r)], self.den[(e, r)], self.tidx)

    def best_rule(self, e: str, rules=RULES) -> str:
        return min((r for r in rules if (e, r) in self.num), key=lambda r: self.err(e, r))


def template_err(num: np.ndarray, den: np.ndarray, tidx: np.ndarray) -> np.ndarray:
    T = tidx.max() + 1
    N = np.bincount(tidx, weights=num.sum(1), minlength=T)
    D = np.bincount(tidx, weights=den.sum(1), minlength=T)
    return N / np.maximum(D, 1)


def domain_err(num, den, tidx) -> float:
    return float(template_err(num, den, tidx).mean())


# ======================================================================================== bootstrap


class Boot:
    """Paired bootstrap over instances (stratified by template) and label draws. Row 0 of every result is the point
    estimate (all weights one); rows 1..B are replicates."""

    def __init__(self, tidx: np.ndarray, R: int, B: int = NB, seed: int = SEED):
        rng = np.random.default_rng(seed)
        n = len(tidx)
        self.tidx, self.T, self.B = tidx, int(tidx.max()) + 1, B
        C = np.zeros((B, n))
        for t in range(self.T):
            idx = np.flatnonzero(tidx == t)
            k = len(idx)
            draws = rng.integers(0, k, size=(B, k)) + np.arange(B)[:, None] * k
            C[:, idx] = np.bincount(draws.ravel(), minlength=B * k).reshape(B, k)
        self.C = np.vstack([np.ones(n), C])
        Rw = rng.multinomial(R, np.full(R, 1 / R), size=B).astype(float)
        self.Rw = np.vstack([np.ones(R), Rw])

    def templates(self, num: np.ndarray, den: np.ndarray) -> np.ndarray:
        """(B+1, T) template errors."""
        out = np.empty((self.B + 1, self.T))
        for t in range(self.T):
            idx = np.flatnonzero(self.tidx == t)
            N = ((self.C[:, idx] @ num[idx]) * self.Rw).sum(1)
            D = ((self.C[:, idx] @ den[idx]) * self.Rw).sum(1)
            out[:, t] = N / np.maximum(D, 1)
        return out

    def domain(self, num, den) -> np.ndarray:
        return self.templates(num, den).mean(1)


def boot_mean(x: np.ndarray, y: np.ndarray | None = None, strata: np.ndarray | None = None, B: int = NB,
              seed: int = SEED, ratio_den: np.ndarray | None = None) -> dict:
    """A general paired bootstrap for other analyses (e.g. escalation curves over queries). x, y: per-unit values
    (units x draws, or units); units are resampled with replacement (within strata if given) and draws with
    replacement. Returns point, lo, hi of mean(x) and, with y, of mean(x - y) and of 1 - mean(x)/mean(y). With
    ratio_den, the statistic is sum(x)/sum(ratio_den) instead of the mean (pooled ratios)."""
    x = np.asarray(x, float)
    x = x[:, None] if x.ndim == 1 else x
    t = np.zeros(len(x), int) if strata is None else pd.factorize(np.asarray(strata))[0]
    bt = Boot(t, x.shape[1], B, seed)
    def stat(v):
        num = ((bt.C @ v) * bt.Rw).sum(1)
        if ratio_den is None:
            return num / (bt.C.sum(1) * bt.Rw.sum(1))
        d = np.asarray(ratio_den, float)
        d = d[:, None] if d.ndim == 1 else d
        return num / np.maximum(((bt.C @ np.broadcast_to(d, v.shape)) * bt.Rw).sum(1), 1e-12)
    out = {}
    a = stat(x)
    out["mean"], out["lo"], out["hi"] = ci(a)
    if y is not None:
        y = np.asarray(y, float)
        y = y[:, None] if y.ndim == 1 else y
        b = stat(y)
        d = diff_row(a, b)
        out.update(d)
    return out


def ci(x: np.ndarray) -> tuple[float, float, float]:
    """(point, lo, hi) from a (B+1,) bootstrap vector."""
    return float(x[0]), float(np.percentile(x[1:], 2.5)), float(np.percentile(x[1:], 97.5))


def diff_row(a: np.ndarray, b: np.ndarray) -> dict:
    """a - b with interval and one-sided bootstrap p-value against the observed sign; also 1 - a/b."""
    d = a - b
    p, lo, hi = ci(d)
    s = np.sign(p) if p != 0 else 1.0
    rel = 1 - a / np.where(b == 0, np.nan, b)
    r, rlo, rhi = ci(rel)
    return {"diff": p, "diff_lo": lo, "diff_hi": hi, "p_boot": float(np.mean(np.sign(d[1:]) != s)),
            "gain": r, "gain_lo": rlo, "gain_hi": rhi}


# ======================================================================================== Tables 6, 7, 9 with intervals


ENGINE_ORDER = ["pplx-decider-v1.2", "pplx-decider-flash-v1.2", "elephant-1", "gpt-oss", "gpt-oss-few", "maverick",
                "maverick-few", "mistral", "mistral-few", "mistral-lp", "llama405b-lp"]


def table6(cells: dict[str, Cells]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every DM and LLM engine with its best rule (as in the paper), with intervals; and best DM minus best LLM."""
    rows, diffs = [], []
    for dom, C in cells.items():
        bt = Boot(C.tidx, C.R)
        fams = ["decision model"] + LLM_FAMS
        vec = {}
        for e in C.engines(fams):
            r = C.best_rule(e)
            v = bt.domain(C.num[(e, r)], C.den[(e, r)])
            vec[e] = v
            p, lo, hi = ci(v)
            rows.append({"domain": dom, "engine": e, "family": C.family[e], "rule": r, "err": p, "lo": lo, "hi": hi})
        dm = min((e for e in vec if C.family[e] == "decision model"), key=lambda e: vec[e][0])
        ll = min((e for e in vec if C.family[e] in LLM_FAMS), key=lambda e: vec[e][0])
        diffs.append({"domain": dom, "dm": dm, "llm": ll, "dm_err": vec[dm][0], "llm_err": vec[ll][0],
                      **diff_row(vec[dm], vec[ll]),
                      # with the best engine of each family re-selected in every replicate
                      **{f"resel_{k}": v for k, v in diff_row(
                          np.min([vec[e] for e in vec if C.family[e] == "decision model"], axis=0),
                          np.min([vec[e] for e in vec if C.family[e] in LLM_FAMS], axis=0)).items()
                         if k in ("diff", "diff_lo", "diff_hi", "p_boot")}})
        # every other DM against the best LLM, and pplx-decider against every LLM
        for e in vec:
            if e in (dm, ll):
                continue
            a, b = (vec[e], vec[ll]) if C.family[e] == "decision model" else (vec[dm], vec[e])
            x, y = (e, ll) if C.family[e] == "decision model" else (dm, e)
            diffs.append({"domain": dom, "dm": x, "llm": y, "dm_err": a[0], "llm_err": b[0], **diff_row(a, b)})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def table7(cells: dict[str, Cells]) -> pd.DataFrame:
    """Per template, the best engine of each family as in the paper (each engine with its best rule per domain; the
    best engine per template), with intervals, and DM minus each other column, paired."""
    rows = []
    cols = {"DM": ["decision model"], "LLM": LLM_FAMS, "Raw": ["cascade-raw"], "Cal": ["cascade-cal"]}
    for dom, C in cells.items():
        bt = Boot(C.tidx, C.R)
        best = {e: C.best_rule(e) for e in C.engines()}
        tv = {e: bt.templates(C.num[(e, r)], C.den[(e, r)]) for e, r in best.items()}
        for t, tname in enumerate(C.templates):
            pick = {}
            for col, fams in cols.items():
                cand = [e for e in tv if C.family[e] in fams]
                if cand:
                    pick[col] = min(cand, key=lambda e: tv[e][0, t])
            n = int((C.tidx == t).sum())
            for col, e in pick.items():
                v = tv[e][:, t]
                p, lo, hi = ci(v)
                row = {"domain": dom, "template": tname, "instances": n, "column": col, "engine": e, "rule": best[e],
                       "err": p, "lo": lo, "hi": hi}
                if col != "DM" and "DM" in pick:
                    d = diff_row(tv[pick["DM"]][:, t], v)
                    row.update({"dm_minus": d["diff"], "dm_minus_lo": d["diff_lo"], "dm_minus_hi": d["diff_hi"],
                                "p_boot": d["p_boot"]})
                rows.append(row)
    return pd.DataFrame(rows)


def winrates(cells: dict[str, Cells], B: int = NB) -> pd.DataFrame:
    """Per instance, the best DM against the best LLM engine (each with its best rule; losses averaged over the
    label draws): wins, ties and losses, the win rate with ties counted half, its bootstrap interval (instances
    resampled within templates), and a two-sided sign test on the untied instances."""
    from scipy.stats import binomtest
    rows = []
    for dom, C in cells.items():
        fams = ["decision model"] + LLM_FAMS
        best = {e: C.best_rule(e) for e in C.engines(fams)}
        err = {e: C.err(e, r) for e, r in best.items()}
        pairs = []
        dm = min((e for e in best if C.family[e] == "decision model"), key=err.get)
        ll = min((e for e in best if C.family[e] in LLM_FAMS), key=err.get)
        pairs.append((dm, ll))
        for e in best:            # pplx-decider (or the best DM) against every LLM engine
            if C.family[e] in LLM_FAMS and e != ll:
                pairs.append((dm, e))
        for a_e, b_e in pairs:
            a = C.num[(a_e, best[a_e])].mean(1)
            b = C.num[(b_e, best[b_e])].mean(1)
            s = (a < b - 1e-12).astype(float) + 0.5 * (np.abs(a - b) <= 1e-12)
            bt = Boot(C.tidx, 1, B)
            for t in [None] + list(range(len(C.templates))):
                m = np.ones(len(a), bool) if t is None else C.tidx == t
                w, l = int((a[m] < b[m] - 1e-12).sum()), int((a[m] > b[m] + 1e-12).sum())
                tie = int(m.sum()) - w - l
                rate = bt.C[:, m] @ s[m] / bt.C[:, m].sum(1)
                p, lo, hi = ci(rate)
                rows.append({"domain": dom, "template": "all" if t is None else C.templates[t], "dm": a_e,
                             "llm": b_e, "instances": int(m.sum()), "dm_wins": w, "ties": tie, "llm_wins": l,
                             "win_rate": p, "lo": lo, "hi": hi,
                             "sign_p": binomtest(w, w + l).pvalue if w + l else np.nan})
    return pd.DataFrame(rows)


def table9(tiers=(("s", "movies"), ("s", "vehicles"), ("m", "vehicles"))) -> pd.DataFrame:
    """Decision rules, the three decision models pooled (as in the paper's Table 9), with intervals and paired
    differences between rules."""
    rows = []
    for tier, dom in tiers:
        C = Cells(dom, tier)
        bt = Boot(C.tidx, C.R)
        dms = C.engines(["decision model"])
        tv = {}
        for r in RULES:
            num = sum(C.num[(e, r)] for e in dms)
            den = sum(C.den[(e, r)] for e in dms)
            tv[r] = bt.templates(num, den)
        for t, tname in enumerate(C.templates):
            row = {"tier": tier, "domain": dom, "template": tname, "instances": int((C.tidx == t).sum())}
            for r in RULES:
                p, lo, hi = ci(tv[r][:, t])
                row.update({r: p, f"{r}_lo": lo, f"{r}_hi": hi})
            for a, b in [("prob", "tuned"), ("tuned", "as-is"), ("prob", "as-is")]:
                d = diff_row(tv[a][:, t], tv[b][:, t])
                row.update({f"{a}-{b}": d["diff"], f"{a}-{b}_lo": d["diff_lo"], f"{a}-{b}_hi": d["diff_hi"]})
            rows.append(row)
        row = {"tier": tier, "domain": dom, "template": "mean", "instances": len(C.tidx)}
        for r in RULES:
            p, lo, hi = ci(tv[r].mean(1))
            row.update({r: p, f"{r}_lo": lo, f"{r}_hi": hi})
        for a, b in [("prob", "tuned"), ("tuned", "as-is"), ("prob", "as-is")]:
            d = diff_row(tv[a].mean(1), tv[b].mean(1))
            row.update({f"{a}-{b}": d["diff"], f"{a}-{b}_lo": d["diff_lo"], f"{a}-{b}_hi": d["diff_hi"]})
        rows.append(row)
    return pd.DataFrame(rows)


# ======================================================================================== decision-level AUROC


def _auc_prep(p: np.ndarray, y: np.ndarray):
    u, inv = np.unique(p, return_inverse=True)
    return inv, len(u), y.astype(float)


def _auc_w(inv, U, y, W: np.ndarray) -> np.ndarray:
    """Weighted AUROC for every row of W (replicates x items); ties count half."""
    B = W.shape[0]
    off = (np.arange(B)[:, None] * U + inv[None, :]).ravel()
    pos = np.bincount(off, weights=(W * y[None, :]).ravel(), minlength=B * U).reshape(B, U)
    neg = np.bincount(off, weights=(W * (1 - y)[None, :]).ravel(), minlength=B * U).reshape(B, U)
    below = np.cumsum(neg, 1) - neg
    return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def decision_inputs(domain: str) -> tuple[np.ndarray, dict]:
    """Per decider (decision-model tapes, packed; every LLM variant), per atom: (valid mask, p) over the domain's
    items, as decide/decisions.py computes AUROC (DM: recorded p; LLM: stated P(yes), 0.5 when missing, over the
    decisions it answered)."""
    from .bench_eval import Data, SHORT, SUFFIX
    from .llm import load as load_llm
    data = Data(domain, "s")
    out = {}
    for m, P in data.dm.items():
        out[m] = {a: (np.ones(len(data.ids), bool), P[a]) for a in data.atoms}
    ids = data.ids.astype(str)
    for (m, v) in data.llm:
        L = load_llm(m, v, SUITE[domain])
        d = {}
        for a in data.atoms:
            ans = np.array([L.get((i, a), (np.nan, None))[0] for i in ids], float)
            conf = np.array([np.nan if (x := L.get((i, a), (None, None))[1]) is None else x for i in ids], float)
            d[a] = (~np.isnan(ans), np.where(np.isnan(conf), 0.5, conf))
        out[SHORT[m] + SUFFIX[v]] = d
    return data.gold, out


def auroc_table(B: int = 1000, chunk: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, diffs = [], []
    for dom in DOMAINS:
        gold, dec = decision_inputs(dom)
        n = len(next(iter(gold.values())))
        rng = np.random.default_rng(SEED)
        vals = {e: np.zeros(B + 1) for e in dec}
        for start in range(0, B + 1, chunk):
            b = min(chunk, B + 1 - start)
            W = np.zeros((b, n))
            for j in range(b):
                if start + j == 0:
                    W[j] = 1
                else:
                    W[j] = np.bincount(rng.integers(0, n, n), minlength=n)
            for e, per in dec.items():
                acc = 0
                for a, (ok, p) in per.items():
                    inv, U, y = _auc_prep(p[ok], gold[a][ok])
                    acc = acc + _auc_w(inv, U, y, W[:, ok])
                vals[e][start:start + b] = acc / len(per)
        for e, v in vals.items():
            p, lo, hi = ci(v)
            rows.append({"domain": dom, "decider": e, "auroc": p, "lo": lo, "hi": hi})
        dms = [e for e in vals if e in ("elephant-1", "pplx-decider-v1.2", "pplx-decider-flash-v1.2")]
        best_dm = max(dms, key=lambda e: vals[e][0])
        for e in vals:
            if e in dms:
                continue
            d = vals[best_dm] - vals[e]
            p, lo, hi = ci(d)
            diffs.append({"domain": dom, "dm": best_dm, "llm": e, "diff": p, "lo": lo, "hi": hi,
                          "p_boot": float(np.mean(np.sign(d[1:]) != np.sign(p)))})
        print(f"  AUROC {dom} done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def sembench_decisions(B: int = 2000) -> pd.DataFrame:
    """SemBench movie reviews (the Q1 wording, every distinct review): accuracy and AUROC of each decider, and
    pplx-decider minus Llama 3.1 405B (token probabilities), paired over reviews."""
    from . import sembench as SB
    from .db import Store, h
    r, _ = SB.movie_tables()
    rv = r.drop_duplicates("reviewText")
    texts = rv.reviewText.astype(str).tolist()
    y = (rv.scoreSentiment == "POSITIVE").astype(int).values
    P = {}
    for name in ["pplx-decider-v1.2", "pplx-decider-flash-v1.2", "elephant-1",
                 "llm-logprob:llama-3.1-405b-instruct-fp8"]:
        llm = name.split(":", 1)[1] if name.startswith("llm-logprob:") else None
        st = Store(f"tape:sembench-{llm}-logprob" if llm else name)
        known = st.get(h(SB.Q["clear"]))
        P[name] = np.array([known.get(h(t), np.nan) for t in texts], float)
    ok = np.all([~np.isnan(p) for p in P.values()], axis=0)
    n = int(ok.sum())
    rng = np.random.default_rng(SEED)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)])
    acc, auc = {}, {}
    for e, p in P.items():
        pp, yy = p[ok], y[ok]
        acc[e] = (W @ ((pp >= 0.5) == yy).astype(float)) / W.sum(1)
        inv, U, yf = _auc_prep(pp, yy)
        auc[e] = np.concatenate([_auc_w(inv, U, yf, W[k:k + 200]) for k in range(0, B + 1, 200)])
    rows = []
    for e in P:
        a, alo, ahi = ci(acc[e])
        u, ulo, uhi = ci(auc[e])
        rows.append({"decider": e, "n": n, "accuracy": a, "acc_lo": alo, "acc_hi": ahi, "auroc": u, "auc_lo": ulo,
                     "auc_hi": uhi})
    L = "llm-logprob:llama-3.1-405b-instruct-fp8"
    for e in P:
        if e == L:
            continue
        row = {"decider": f"{e} minus Llama 405B", "n": n}
        for name, short, v in [("accuracy", "acc", acc), ("auroc", "auc", auc)]:
            d = v[e] - v[L]
            p, lo, hi = ci(d)
            row.update({name: p, f"{short}_lo": lo, f"{short}_hi": hi,
                        f"{short}_p_boot": float(np.mean(np.sign(d[1:]) != np.sign(p)))})
        rows.append(row)
    return pd.DataFrame(rows)


# ======================================================================================== held-out selection


def _rep_mean(C: Cells, e: str, r: str) -> tuple[np.ndarray, np.ndarray]:
    return C.num[(e, r)].mean(1), C.den[(e, r)].mean(1)


def loo_pick(C: Cells, cands: list[tuple[str, str]], scope: str) -> np.ndarray:
    """Leave-one-instance-out choice among (engine, rule) candidates; returns the chosen candidate per instance.
    scope 'domain': for instance i, the candidate with the lowest domain error (mean over templates of the pooled
    template errors) over the other instances (Table 6: an engine's rule, or the best engine of a family);
    scope 'template': the lowest pooled error over the other instances of i's template (Table 7's best per
    template). Errors are pooled over the label draws."""
    n, T = len(C.tidx), len(C.templates)
    nn = np.array([_rep_mean(C, *c)[0] for c in cands])
    dd = np.array([_rep_mean(C, *c)[1] for c in cands])
    Ns = np.array([np.bincount(C.tidx, weights=x, minlength=T) for x in nn])
    Ds = np.array([np.bincount(C.tidx, weights=x, minlength=T) for x in dd])
    full = (Ns / np.maximum(Ds, 1)).sum(1)
    k = np.empty(n, int)
    for i in range(n):
        t = C.tidx[i]
        wo = (Ns[:, t] - nn[:, i]) / np.maximum(Ds[:, t] - dd[:, i], 1)
        k[i] = int(np.argmin(wo)) if scope == "template" else int(np.argmin(full - Ns[:, t] / np.maximum(Ds[:, t], 1) + wo))
    return k


def stack(C: Cells, cands: list[tuple[str, str]], k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(instances, draws) num and den where instance i takes candidate cands[k[i]]."""
    num = np.vstack([C.num[cands[j]][i] for i, j in enumerate(k)])
    den = np.vstack([C.den[cands[j]][i] for i, j in enumerate(k)])
    return num, den


def _counts(cands, k) -> str:
    return json.dumps(pd.Series([f"{cands[j][0]}/{cands[j][1]}" for j in k]).value_counts().to_dict())


def selection(cells: dict[str, Cells], B: int = NB) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Table 6 and Table 7 under several ways of choosing rules and engines:
        oracle    as in the paper: each engine's rule (and Table 7's engine per template) chosen on the scored gold
        loo       chosen on the other instances' gold (leave one instance out), scored on the left-out instance
        as-is, tuned, prob    one rule for every engine, fixed before seeing any result
    Table 7 'consistent': one engine per column and domain (the family's best engine by domain error under the same
    selection), so that the column means of Table 7 are exactly Table 6's entries. Intervals resample instances
    within templates and label draws (class Boot)."""
    rows6, rows7, gaps = [], [], []
    cols = {"DM": ["decision model"], "LLM": LLM_FAMS, "Raw": ["cascade-raw"], "Cal": ["cascade-cal"]}
    for dom, C in cells.items():
        bt = Boot(C.tidx, C.R, B)
        engines = C.engines(["decision model"] + LLM_FAMS)
        vec, arrays = {}, {}
        for e in engines:
            orc = C.best_rule(e)
            rs = [r for r in RULES if (e, r) in C.num]
            for how in ["oracle"] + rs:
                r = orc if how == "oracle" else how
                arrays[(e, how)] = (C.num[(e, r)], C.den[(e, r)])
            cands = [(e, r) for r in rs]
            k = loo_pick(C, cands, "domain")
            arrays[(e, "loo")] = stack(C, cands, k)
            for how, (num, den) in arrays.items():
                if how[0] != e:
                    continue
                vec[how] = bt.domain(num, den)
                p, lo, hi = ci(vec[how])
                rows6.append({"domain": dom, "engine": e, "family": C.family[e], "selection": how[1],
                              "rule": orc if how[1] == "oracle" else (_counts(cands, k) if how[1] == "loo" else how[1]),
                              "err": p, "lo": lo, "hi": hi})
        # best DM against best LLM: engines chosen on the scored gold under each rule selection
        for how in ["oracle", "loo", "as-is", "tuned", "prob"]:
            dms = [e for e in engines if C.family[e] == "decision model" and (e, how) in vec]
            lls = [e for e in engines if C.family[e] in LLM_FAMS and (e, how) in vec]
            dm = min(dms, key=lambda e: vec[(e, how)][0])
            ll = min(lls, key=lambda e: vec[(e, how)][0])
            gaps.append({"domain": dom, "selection": f"rule {how}; engine oracle", "dm": dm, "llm": ll,
                         "dm_err": vec[(dm, how)][0], "llm_err": vec[(ll, how)][0],
                         **diff_row(vec[(dm, how)], vec[(ll, how)])})
        # engine and rule both chosen leave-one-out
        lv, pick = {}, {}
        for col, fams in [("DM", ["decision model"]), ("LLM", LLM_FAMS)]:
            cands = [(e, r) for e in engines if C.family[e] in fams for r in RULES if (e, r) in C.num]
            k = loo_pick(C, cands, "domain")
            lv[col] = bt.domain(*stack(C, cands, k))
            pick[col] = _counts(cands, k)
        gaps.append({"domain": dom, "selection": "rule loo; engine loo", "dm": pick["DM"], "llm": pick["LLM"],
                     "dm_err": lv["DM"][0], "llm_err": lv["LLM"][0], **diff_row(lv["DM"], lv["LLM"])})
        # Table 7 under each selection
        best = {e: C.best_rule(e) for e in C.engines()}
        tv = {}
        for col, fams in cols.items():
            fam_eng = [e for e in C.engines() if C.family[e] in fams]
            if not fam_eng:
                continue
            cands = [(e, r) for e in fam_eng for r in RULES if (e, r) in C.num]
            terr = {e: bt.templates(C.num[(e, best[e])], C.den[(e, best[e])]) for e in fam_eng}
            # oracle: the paper's Table 7 (best engine per template, each with its best rule per domain)
            orc_pick = [min(fam_eng, key=lambda e: terr[e][0, t]) for t in range(len(C.templates))]
            tv[(col, "oracle")] = np.stack([terr[orc_pick[t]][:, t] for t in range(len(C.templates))], 1)
            # loo: engine and rule per template chosen on the template's other instances
            tv[(col, "loo")] = bt.templates(*stack(C, cands, loo_pick(C, cands, "template")))
            # consistent: one engine for the domain (oracle), or engine and rule chosen leave-one-out on the domain
            ce = min(fam_eng, key=lambda e: C.err(e, best[e]))
            tv[(col, "consistent")] = terr[ce]
            k = loo_pick(C, cands, "domain")
            tv[(col, "consistent_loo")] = bt.templates(*stack(C, cands, k))
            for t, tname in enumerate(C.templates + ["mean"]):
                row = {"domain": dom, "template": tname, "column": col,
                       "instances": int((C.tidx == t).sum()) if tname != "mean" else len(C.tidx),
                       "oracle_engine": orc_pick[t] + "/" + best[orc_pick[t]] if tname != "mean" else "",
                       "consistent_engine": f"{ce}/{best[ce]}", "consistent_loo_engines": _counts(cands, k)}
                for how in ["oracle", "loo", "consistent", "consistent_loo"]:
                    v = tv[(col, how)][:, t] if tname != "mean" else tv[(col, how)].mean(1)
                    p, lo, hi = ci(v)
                    row.update({how: p, f"{how}_lo": lo, f"{how}_hi": hi})
                    if col != "DM":
                        dv = tv[("DM", how)][:, t] if tname != "mean" else tv[("DM", how)].mean(1)
                        d = diff_row(dv, v)
                        row.update({f"{how}_dm_minus": d["diff"], f"{how}_dm_minus_lo": d["diff_lo"],
                                    f"{how}_dm_minus_hi": d["diff_hi"]})
                rows7.append(row)
    return pd.DataFrame(rows6), pd.DataFrame(gaps), pd.DataFrame(rows7)


def label_selection(cells: dict[str, Cells]) -> pd.DataFrame:
    """Engines chosen without any answer-level gold: in every label draw, the decision model and the LLM engine
    whose Platt-calibrated probabilities have the lowest log loss on that draw's 200 labeled decisions per atom
    (weighted by inverse inclusion; mean over atoms), each with a fixed rule (tuned or prob). The draws are
    decide/bench_eval.py's own (Bench.recorded_draws), so the scored errors are the recorded ones."""
    rows = []
    for dom, C in cells.items():
        Bn = Bench(dom)
        ll = {}
        for rep, name, rules, lab in Bn.recorded_draws():
            v = []
            for a, (idx, w) in lab.items():
                q = M.fit_map(Bn.deciders[name]["P"][a], Bn.data.gold[a], idx, w, "platt")[idx]
                y = Bn.data.gold[a][idx]
                q = np.clip(q, 1e-6, 1 - 1e-6)
                v.append(float(np.average(-(y * np.log(q) + (1 - y) * np.log(1 - q)), weights=w)))
            ll[(rep, name)] = float(np.mean(v))
        bt = Boot(C.tidx, C.R)
        for rule in ["tuned", "prob"]:
            vecs, picks = {}, {}
            for col, fams in [("DM", ["decision model"]), ("LLM", LLM_FAMS)]:
                names = [e for e in C.engines(fams)]
                num = np.empty((len(C.tidx), C.R))
                den = np.empty((len(C.tidx), C.R))
                chosen = []
                for rep in range(C.R):
                    e = min(names, key=lambda x: ll[(rep, x)])
                    chosen.append(e)
                    num[:, rep], den[:, rep] = C.num[(e, rule)][:, rep], C.den[(e, rule)][:, rep]
                vecs[col] = bt.domain(num, den)
                picks[col] = json.dumps(pd.Series(chosen).value_counts().to_dict())
            rows.append({"domain": dom, "selection": f"labels (log loss); rule {rule}", "dm": picks["DM"],
                         "llm": picks["LLM"], "dm_err": vecs["DM"][0], "llm_err": vecs["LLM"][0],
                         **diff_row(vecs["DM"], vecs["LLM"])})
        L = pd.Series(ll).unstack(0).mean(1).sort_values()
        print(f"  {dom}: labeled log loss, mean over draws:", L.round(4).to_dict(), flush=True)
    return pd.DataFrame(rows)


def table7_consistent(cells: dict[str, Cells], B: int = NB) -> pd.DataFrame:
    """Table 7 with one engine per column and domain: the engine of the family with the lowest domain error, each
    with its best rule (the engines of Table 6), with intervals and paired differences; and the column means, which
    equal Table 6's entries."""
    rows = []
    cols = {"DM": ["decision model"], "LLM": LLM_FAMS, "Raw": ["cascade-raw"], "Cal": ["cascade-cal"]}
    for dom, C in cells.items():
        bt = Boot(C.tidx, C.R, B)
        best = {e: C.best_rule(e) for e in C.engines()}
        pick = {col: min([e for e in best if C.family[e] in fams], key=lambda e: C.err(e, best[e]))
                for col, fams in cols.items() if any(C.family[e] in fams for e in best)}
        tv = {col: bt.templates(C.num[(e, best[e])], C.den[(e, best[e])]) for col, e in pick.items()}
        for t, tname in enumerate(C.templates + ["mean"]):
            for col, e in pick.items():
                v = tv[col][:, t] if tname != "mean" else tv[col].mean(1)
                p, lo, hi = ci(v)
                row = {"domain": dom, "template": tname, "instances": int((C.tidx == t).sum()) if tname != "mean" else len(C.tidx),
                       "column": col, "engine": e, "rule": best[e], "err": p, "lo": lo, "hi": hi}
                if col != "DM":
                    dv = tv["DM"][:, t] if tname != "mean" else tv["DM"].mean(1)
                    d = diff_row(dv, v)
                    row.update({"dm_minus": d["diff"], "dm_minus_lo": d["diff_lo"], "dm_minus_hi": d["diff_hi"],
                                "p_boot": d["p_boot"]})
                rows.append(row)
    return pd.DataFrame(rows)


def row_counts(cells: dict[str, Cells], B: int = NB) -> pd.DataFrame:
    """How stable is "the best DM is at least as good as the best LLM engine in k of the template rows"? For the
    paper's Table 7 (oracle: best engine per family and template) and for the consistent version (Table 6's engines),
    the count of rows with DM <= LLM in the point estimate and its bootstrap percentiles; the template rows of the
    three domains are resampled independently."""
    rows = []
    for how in ["oracle", "consistent"]:
        total = 0
        for dom, C in cells.items():
            bt = Boot(C.tidx, C.R, B, seed=SEED + DOMAINS.index(dom))
            best = {e: C.best_rule(e) for e in C.engines(["decision model"] + LLM_FAMS)}
            tv = {e: bt.templates(C.num[(e, r)], C.den[(e, r)]) for e, r in best.items()}
            dms = [e for e in tv if C.family[e] == "decision model"]
            lls = [e for e in tv if C.family[e] in LLM_FAMS]
            if how == "oracle":       # the engines picked per template on the point estimate, as in the paper
                dmv = np.stack([tv[min(dms, key=lambda e: tv[e][0, t])][:, t] for t in range(bt.T)], 1)
                llv = np.stack([tv[min(lls, key=lambda e: tv[e][0, t])][:, t] for t in range(bt.T)], 1)
            else:
                dmv = tv[min(dms, key=lambda e: tv[e][0].mean())]
                llv = tv[min(lls, key=lambda e: tv[e][0].mean())]
            total = total + (dmv <= llv + 5e-4).sum(1)
        rows.append({"table7": how, "rows": int(sum(len(C.templates) for C in cells.values())),
                     "dm_at_least_as_good": int(total[0]), "lo": float(np.percentile(total[1:], 2.5)),
                     "hi": float(np.percentile(total[1:], 97.5))})
    return pd.DataFrame(rows)


# ======================================================================================== recomputing engines


class Bench:
    """One domain of DecideBench (tier S by default) with its compiled instances, gold answers and deciders, able
    to recompute any engine under any label design. Extra deciders (baselines, frontier models) are read from
    tape files by `extra` (see load_extra)."""

    def __init__(self, domain: str, tier: str = "s", extra: list[str] | tuple = ()):
        from .bench_eval import Compiled, Data, FAMILY, SHORT, SUFFIX
        from .bench_queries import DOMAIN_DB, generate
        self.domain, self.tier = domain, tier
        self.data = Data(domain, tier)
        insts = generate(domain, tier)
        con = duckdb.connect(str(DOMAIN_DB[domain]), read_only=True)
        self.comp = [Compiled(x, con.execute(x.lineage_sql()).df(), self.data) for x in insts]
        con.close()
        gold = {a: self.data.gold[a].astype(float) for a in self.data.atoms}
        self.ref = [c.ref(gold) for c in self.comp]
        order = sorted({c.inst.template for c in self.comp}, key=lambda t: int(t[1:]))
        self.templates = order
        self.tidx = np.array([order.index(c.inst.template) for c in self.comp])
        self.qid = np.array([c.inst.qid for c in self.comp])
        self.den = np.array([float(r.sum()) if c.kind in ("set", "having") else 1.0
                             for c, r in zip(self.comp, self.ref)])
        self.deciders: dict[str, dict] = {}
        for m, P in self.data.dm.items():
            self.deciders[m] = {"family": "decision model", "P": P}
        for (m, v), L in self.data.llm.items():
            self.deciders[SHORT[m] + SUFFIX[v]] = {"family": FAMILY[v], "P": {a: L[a][0] for a in self.data.atoms}}
        for d in extra:
            for name, P in load_extra(d, self).items():
                self.deciders[name] = {"family": f"extra:{Path(d).name}", "P": P}

    # ------------------------------------------------------------------ answers
    def losses(self, S: dict, how: str) -> np.ndarray:
        """Per instance loss against gold (num; den is self.den)."""
        return np.array([c.score(c.answer(S, how), r)[0] for c, r in zip(self.comp, self.ref)])

    def err(self, num: np.ndarray) -> float:
        return domain_err(num[:, None], self.den[:, None], self.tidx)

    # ------------------------------------------------------------------ labels
    def draw(self, p: np.ndarray, n: int, design: str, rng, strata_p: np.ndarray | None = None):
        """Indices and inverse inclusion weights of n labeled decisions of one atom. design: 'strata' (five
        equal-population quantile strata of strata_p, or of p; n/5 from each, as decide/metrics._sample) or
        'random' (simple random sample)."""
        if design == "random":
            N = len(p)
            idx = rng.choice(N, size=min(n, N), replace=False)
            return idx, np.full(len(idx), N / len(idx))
        return M._sample(p if strata_p is None else strata_p, n, rng, stratified=True)

    def states(self, name: str, n: int, rng, design: str = "strata", strata: str | None = None,
               method: str = "platt", replace: bool = True) -> tuple[dict, dict]:
        """Rules -> (state, how) of one decider with n labels per atom, and the labeled indices per atom.
        n = 0: the decider's own decisions at 0.5 (as-is). strata: the decider whose probability defines the label
        strata (default: the decider itself)."""
        P = self.deciders[name]["P"]
        if n == 0:
            return {"as-is": (P, "hard")}, {}
        Q, lab = {}, {}
        for a in self.data.atoms:
            sp = None if strata is None else self.deciders[strata]["P"][a]
            idx, w = self.draw(P[a], n, design, rng, sp)
            y = self.data.gold[a]
            q = M.fit_map(P[a], y, idx, w, method)
            if replace:
                q[idx] = y[idx]
            Q[a], lab[a] = q, (idx, w)
        return {"tuned": (Q, "tuned"), "prob": (Q, "prob")}, lab

    def engine_errors(self, P: dict, A: dict | None = None, reps: int = 5, seed: int = 17, n: int = 200,
                      strata: dict | None = None) -> dict:
        """Domain error of an engine given by its probabilities per atom: as-is, and tuned and prob after n labels
        (stratified on `strata`, by default on P itself), averaged over reps fixed-seed draws. Passing the same
        strata and seed for two engines gives them the same labeled events."""
        out = {"as-is": self.err(self.losses(P, "hard"))}
        rng = np.random.default_rng(seed)
        acc = {"tuned": [], "prob": []}
        for _ in range(reps):
            Q = {}
            for a in self.data.atoms:
                idx, w = M._sample(P[a] if strata is None else strata[a], n, rng, stratified=True)
                y = self.data.gold[a]
                q = M.fit_map(P[a], y, idx, w, "platt")
                q[idx] = y[idx]
                Q[a] = q
            for r in acc:
                acc[r].append(self.losses(Q, r))
        for r, v in acc.items():
            num = np.mean(v, axis=0)
            out[r] = self.err(num)
        return out

    def recorded_draws(self, reps: int = 5, seed: int = 17):
        """The label draws of decide/bench_eval.py (same rng sequence): yields (rep, engine, rules, labels)."""
        from .bench_eval import SHORT, SUFFIX
        rng = np.random.default_rng(seed)
        for rep in range(reps):
            names = list(self.data.dm) + [SHORT[m] + SUFFIX[v] for (m, v) in self.data.llm]
            for name in names:
                rules, lab = self.states(name, 200, rng)
                yield rep, name, rules, lab


def llm_state(data, T: dict) -> tuple[dict, dict]:
    """P(yes) consistent with the answer and the answer itself, per atom, from {(item_id, qid): (answer, conf)},
    exactly as decide/bench_eval.Data._llms builds them."""
    P, A = {}, {}
    for a in data.atoms:
        ans = np.array([T.get((str(i), a), (np.nan, None))[0] for i in data.ids], float)
        conf = np.array([np.nan if (x := T.get((str(i), a), (None, None))[1]) is None else x for i in data.ids], float)
        conf = np.where(np.isnan(conf), 0.5, conf)
        a01 = np.where(np.isnan(ans), 0, ans)
        P[a] = np.where(a01 == 1, np.maximum(conf, 0.5), np.minimum(conf, 0.5 - 1e-9))
        A[a] = np.where(np.isnan(ans), -1, ans).astype(int)
    return P, A


def load_extra(directory: str, bench: Bench) -> dict[str, dict]:
    """Extra deciders for a domain from tape files under `directory`: any <engine>/<suite>.{parquet,csv,jsonl}
    (at any depth) whose stem is the domain's suite (e.g. movies_s_reviews), with columns item_id, qid and a
    probability of yes (p, p_yes, prob or conf; or answer alone). The engine is named by the file's parent
    directories relative to `directory`. Deciders that cover less than 98% of an atom's items are skipped; missing
    items take 0.5."""
    root = Path(directory)
    if not root.is_absolute():
        root = ROOT / root
    out = {}
    suite = SUITE.get(bench.domain, "")
    for f in sorted(list(root.rglob(f"{suite}.parquet")) + list(root.rglob(f"{suite}.csv")) +
                    list(root.rglob(f"{suite}.jsonl"))):
        if f.suffix == ".parquet":
            d = pd.read_parquet(f)
        elif f.suffix == ".csv":
            d = pd.read_csv(f)
        else:
            d = pd.read_json(f, lines=True)
        col = next((c for c in ["p", "p_yes", "prob", "conf"] if c in d.columns), None)
        if col is None and "answer" in d.columns:
            d["p"], col = d.answer.astype(float), "p"
        if col is None or "item_id" not in d or "qid" not in d:
            continue
        d["item_id"] = d.item_id.astype(str)
        d = d.drop_duplicates(["item_id", "qid"], keep="last")
        P = {}
        ids = bench.data.ids.astype(str)
        for a in bench.data.atoms:
            s = d[d.qid == a].set_index("item_id")[col].reindex(ids)
            if s.notna().mean() < 0.98:
                P = None
                break
            P[a] = s.fillna(0.5).values.astype(float)
        if P:
            out[str(f.parent.relative_to(root)).replace("/", ":")] = P
    return out


def verify() -> pd.DataFrame:
    """Bench reproduces results/bench/eval_<domain>_s.csv for the decision-model and LLM engines (gold reference)."""
    rows = []
    for dom in DOMAINS:
        Bn = Bench(dom)
        C = Cells(dom)
        for rep, name, rules, _ in Bn.recorded_draws():
            for r, (S, how) in rules.items():
                num = Bn.losses(S, how)
                rec = C.num[(name, r)][:, rep]
                order = pd.Series(np.arange(len(C.inst)), index=C.inst.qid).reindex(Bn.qid).values
                rows.append({"domain": dom, "engine": name, "rule": r, "rep": rep,
                             "max_abs_diff": float(np.max(np.abs(num - rec[order])))})
        for name in Bn.deciders:
            if (name, "as-is") in C.num:
                num = Bn.losses(Bn.deciders[name]["P"], "hard")
                order = pd.Series(np.arange(len(C.inst)), index=C.inst.qid).reindex(Bn.qid).values
                rows.append({"domain": dom, "engine": name, "rule": "as-is", "rep": 0,
                             "max_abs_diff": float(np.max(np.abs(num - C.num[(name, "as-is")][order, 0])))})
        print(f"  verified {dom}", flush=True)
    return pd.DataFrame(rows)


# ======================================================================================== calibration on DecideBench


def calibration(ns=(25, 50, 100, 200, 400), reps: int = 20) -> pd.DataFrame:
    """Per domain, atom and decider: ECE (ten equal-mass bins, as decide/decisions.py) of the raw probability and
    after Platt or isotonic maps fit on n stratified labels, scored on the unlabeled decisions; mean and the 2.5%
    and 97.5% percentiles over draws. Also Brier score and log loss after Platt and isotonic."""
    from .bench_eval import SHORT, SUFFIX
    rows = []
    for dom in DOMAINS:
        gold, dec = decision_inputs(dom)
        rng = np.random.default_rng(SEED)
        for e, per in dec.items():
            for a, (ok, p) in per.items():
                p, y = p[ok].astype(float), gold[a][ok].astype(float)
                base = {"domain": dom, "decider": e, "atom": a, "n_decisions": int(ok.sum()),
                        "positive_rate": float(y.mean())}
                rows.append({**base, "labels": 0, "method": "raw", "ece": M.ece(p, y, bins=10), "ece_lo": np.nan,
                             "ece_hi": np.nan, "brier": float(np.mean((p - y) ** 2))})
                for n in ns:
                    for method in ("platt", "isotonic"):
                        e_, b_ = [], []
                        for _ in range(reps):
                            idx, w = M._sample(p, n, rng, stratified=True)
                            q = M.fit_map(p, y.astype(int), idx, w, method)
                            test = np.ones(len(p), bool)
                            test[idx] = False
                            e_.append(M.ece(q[test], y[test], bins=10))
                            b_.append(float(np.mean((q[test] - y[test]) ** 2)))
                        rows.append({**base, "labels": n, "method": method, "ece": float(np.mean(e_)),
                                     "ece_lo": float(np.percentile(e_, 2.5)), "ece_hi": float(np.percentile(e_, 97.5)),
                                     "brier": float(np.mean(b_))})
            print(f"  calibration {dom} {e}", flush=True)
    return pd.DataFrame(rows)


def table6_more_draws() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 6 with 25 label draws instead of 5: the five recorded draws (results/bench) and the 20 draws of the
    recorded design (strata of each engine's own probability, 200 labels) from decide/label_curve.py design.
    Each engine with its best rule (on the scored gold, and leave-one-instance-out); best DM against best LLM."""
    D = pd.read_parquet(OUT / "label_design" / "inst.parquet")
    D = D[D.design == "own strata"]
    rows, gaps = [], []
    for dom in DOMAINS:
        C = Cells(dom)
        X = D[D.domain == dom]
        pos = pd.Series(np.arange(len(C.inst)), index=C.inst.qid)
        R = C.R + int(X.draw.max()) + 1
        bt = Boot(C.tidx, R)
        fams = ["decision model"] + LLM_FAMS
        vec = {}
        for e in C.engines(fams):
            arr = {}
            for r in RULES:
                if (e, r) not in C.num:
                    continue
                if r == "as-is":
                    arr[r] = (np.repeat(C.num[(e, r)][:, :1], R, 1), np.repeat(C.den[(e, r)][:, :1], R, 1))
                    continue
                g = X[(X.engine == e) & (X.rule == r)]
                n = np.full((len(C.inst), R - C.R), np.nan)
                d = np.full_like(n, np.nan)
                i = pos.reindex(g.qid).values
                n[i, g.draw.values], d[i, g.draw.values] = g.num.values, g.den.values
                arr[r] = (np.hstack([C.num[(e, r)], n]), np.hstack([C.den[(e, r)], d]))
            err = {r: domain_err(*a, C.tidx) for r, a in arr.items()}
            r = min(err, key=err.get)
            vec[e] = bt.domain(*arr[r])
            p, lo, hi = ci(vec[e])
            rows.append({"domain": dom, "engine": e, "family": C.family[e], "rule": r, "draws": R, "err": p,
                         "lo": lo, "hi": hi, **{f"err_{k}": v for k, v in err.items()}})
        dm = min((e for e in vec if C.family[e] == "decision model"), key=lambda e: vec[e][0])
        ll = min((e for e in vec if C.family[e] in LLM_FAMS), key=lambda e: vec[e][0])
        gaps.append({"domain": dom, "draws": R, "dm": dm, "llm": ll, "dm_err": vec[dm][0], "llm_err": vec[ll][0],
                     **diff_row(vec[dm], vec[ll])})
    T, G = pd.DataFrame(rows), pd.DataFrame(gaps)
    T.to_csv(OUT / "table6_draws25.csv", index=False)
    G.to_csv(OUT / "table6_draws25_gap.csv", index=False)
    return T, G


# ======================================================================================== numbers for the paper


SHORT_LLM = {"gpt-oss-120b": "gpt-oss", "llama-4-maverick-17b-128e-fp8": "maverick",
             "mistral-large-3-675b-2512-fp4": "mistral", "llama-3.1-405b-instruct-fp8": "llama405b"}


def collect_numbers() -> pd.DataFrame:
    """The numbers the paper may cite, one row each (name, value, lo, hi, source, how), from the CSVs above."""
    rows = []

    def add(name, value, lo=np.nan, hi=np.nan, source="", how=""):
        rows.append({"name": name, "value": value, "lo": lo, "hi": hi, "source": source, "how": how})

    cap = {"movies": "Movies", "vehicles": "Vehicles", "products": "Products"}
    d = pd.read_csv(OUT / "table6_diff.csv").drop_duplicates(["domain", "dm", "llm"])
    for r in d[(d.dm == "pplx-decider-v1.2") & (d.llm == "llama405b-lp")].itertuples():
        add(f"Gap{cap[r.domain]}", r.diff, r.diff_lo, r.diff_hi, "table6_diff.csv",
            "best DM minus best LLM engine (each with its best rule), domain error; paired bootstrap")
        add(f"Gain{cap[r.domain]}", r.gain, r.gain_lo, r.gain_hi, "table6_diff.csv", "1 - DM/LLM")
        add(f"GapP{cap[r.domain]}", r.p_boot, source="table6_diff.csv", how="one-sided bootstrap p")
    g = pd.read_csv(OUT / "selection_gap.csv")
    for r in g.itertuples():
        add(f"Gain{cap[r.domain]}[{r.selection}]", r.gain, r.gain_lo, r.gain_hi, "selection_gap.csv",
            f"1 - DM/LLM under selection '{r.selection}'")
    w = pd.read_csv(OUT / "winrates.csv")
    for r in w[(w.template == "all") & (w.llm == "llama405b-lp")].itertuples():
        add(f"WinRate{cap[r.domain]}", r.win_rate, r.lo, r.hi, "winrates.csv",
            f"pplx-decider beats Llama 405B per instance (ties half): {r.dm_wins}/{r.ties}/{r.llm_wins}; sign test p={r.sign_p:.3g}")
    rc = pd.read_csv(OUT / "table7_rowcounts.csv")
    for r in rc.itertuples():
        add(f"Table7DMRows[{r.table7}]", r.dm_at_least_as_good, r.lo, r.hi, "table7_rowcounts.csv",
            f"template rows (of {r.rows}) with DM <= LLM; bootstrap percentiles of the count")
    a = pd.read_csv(OUT / "auroc_diff.csv")
    for r in a[a.llm == "llama405b-lp"].itertuples():
        add(f"AucDiff{cap[r.domain]}", r.diff, r.lo, r.hi, "auroc_diff.csv", "pplx-decider minus Llama 405B AUROC")
    t9 = pd.read_csv(OUT / "table9_ci.csv")
    for r in t9[t9.template == "mean"].to_dict("records"):
        name = f"{cap[r['domain']]}{r['tier'].upper()}"
        for a, b in [("prob", "tuned"), ("tuned", "as-is")]:
            add(f"Rule[{a}-{b}]{name}", r[f"{a}-{b}"], r[f"{a}-{b}_lo"], r[f"{a}-{b}_hi"], "table9_ci.csv",
                f"decision models pooled, mean over templates: {a} minus {b}")
    lc = OUT / "label_curve" / "gap.csv"
    if lc.exists():
        x = pd.read_csv(lc)
        for r in x[x.labels == 0].itertuples():
            add(f"ZeroLabelGain{cap[r.domain]}[{r.against}]", r.gain, r.gain_lo, r.gain_hi, "label_curve/gap.csv",
                f"as-is, best DM ({r.dm}) against best {r.against} ({r.other})")
    t25 = OUT / "table6_draws25_gap.csv"
    if t25.exists():
        for r in pd.read_csv(t25).itertuples():
            add(f"Gain{cap[r.domain]}[25 draws]", r.gain, r.gain_lo, r.gain_hi, "table6_draws25_gap.csv",
                f"best DM ({r.dm}) against best LLM ({r.llm}), each with its best rule, 25 label draws")
            add(f"Gap{cap[r.domain]}[25 draws]", r.diff, r.diff_lo, r.diff_hi, "table6_draws25_gap.csv", "DM minus LLM error")
    dg = OUT / "label_design" / "design_gap.csv"
    if dg.exists():
        x = pd.read_csv(dg)
        for r in x.itertuples():
            add(f"Gain{cap[r.domain]}[{r.design}, {r.rule}]", r.gain, r.gain_lo, r.gain_hi, "label_design/design_gap.csv",
                f"200 labels, 20 draws, {r.design}: best DM ({r.dm}) against best LLM ({r.llm})")
    for variant in ["zero", "logprob"]:
        f = OUT / "variance" / f"flips_{variant}.csv"
        if not f.exists():
            continue
        x = pd.read_csv(f)
        x = x[(x.atom == "all") & (x.stratum == "all")]
        for r in x.itertuples():
            short = SHORT_LLM.get(r.llm, r.llm)
            add(f"Flip[{short} {variant}, {r.pair}]{cap[r.domain]}", r.flip, source=f"variance/flips_{variant}.csv",
                how=f"share of decisions whose yes/no changes between runs (population-weighted, n={r.n}); "
                    f"stated confidence changes on {r.conf_change:.3f}")
        f = OUT / "variance" / f"answer_effect_summary_{variant}.csv"
        if f.exists():
            for r in pd.read_csv(f).itertuples():
                short = SHORT_LLM.get(r.llm, r.llm)
                add(f"RerunAnswerChange[{short} {variant}, {r.rule}]{cap[r.domain]}", r.mixed_max_abs_change,
                    source=f"variance/answer_effect_summary_{variant}.csv",
                    how=f"max |error(rerun on the subset) - error(recorded)|, recorded error {r.r0:.3f}; imputed full "
                        f"rerun (an upper bound) up to {r.imputed_max_abs_change:.3f}")
    out = pd.DataFrame(rows)
    out = out[out.value.notna()]
    out.to_csv(OUT / "paper_numbers.csv", index=False)
    return out


# ======================================================================================== main


def run_intervals() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cells = {d: Cells(d) for d in DOMAINS}
    print(f"loaded recorded results ({time.time() - t0:.0f}s)", flush=True)
    T6, G6 = table6(cells)
    T6.to_csv(OUT / "table6_ci.csv", index=False)
    G6.to_csv(OUT / "table6_diff.csv", index=False)
    T7 = table7(cells)
    T7.to_csv(OUT / "table7_ci.csv", index=False)
    W = winrates(cells)
    W.to_csv(OUT / "winrates.csv", index=False)
    T9 = table9()
    T9.to_csv(OUT / "table9_ci.csv", index=False)
    print(f"tables 6, 7, 9 ({time.time() - t0:.0f}s)", flush=True)
    A, AD = auroc_table()
    A.to_csv(OUT / "auroc_ci.csv", index=False)
    AD.to_csv(OUT / "auroc_diff.csv", index=False)
    S = sembench_decisions()
    S.to_csv(OUT / "sembench_decisions_ci.csv", index=False)
    print(f"AUROC and SemBench ({time.time() - t0:.0f}s)", flush=True)


def run_selection() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cells = {d: Cells(d) for d in DOMAINS}
    S6, G, S7 = selection(cells)
    S6.to_csv(OUT / "selection_table6.csv", index=False)
    G = pd.concat([G, label_selection(cells)], ignore_index=True)
    G.to_csv(OUT / "selection_gap.csv", index=False)
    S7.to_csv(OUT / "selection_table7.csv", index=False)
    C7 = table7_consistent(cells)
    C7.to_csv(OUT / "table7_consistent.csv", index=False)
    row_counts(cells).to_csv(OUT / "table7_rowcounts.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["intervals", "selection", "calibration", "verify", "numbers", "all"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd in ("intervals", "all"):
        run_intervals()
    if args.cmd in ("selection", "all"):
        run_selection()
    if args.cmd in ("calibration", "all"):
        calibration().to_csv(OUT / "calibration_decidebench.csv", index=False)
    if args.cmd in ("numbers", "all"):
        print(collect_numbers().round(4).to_string(index=False))
    if args.cmd == "verify":
        V = verify()
        V.to_csv(OUT / "verify_bench.csv", index=False)
        print(V.groupby(["domain", "rule"]).max_abs_diff.max())


if __name__ == "__main__":
    main()
