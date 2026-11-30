"""Published cascades with oracle-relative guarantees, replayed on recorded decisions and checked against the gold
(revision 1).

    python -m decide.cascade_sim [--trials 100]   -> results/rev1/escalation/cascade_sim.parquet, cascade_sim_summary.csv

A semantic filter (keep the items whose answer to an atom is yes) runs as a cascade: a proxy (a decision model) decides
the items it is sure of, and an oracle (an LLM, replayed from its recorded answers) decides the rest. The cascades
promise precision, recall or accuracy targets *relative to the oracle*. We measure what they deliver against the oracle
and against the gold.

LOTUS approximate filter (lotus/sem_ops/cascade_utils.py and sem_filter.py of the LOTUS release in
lotus-sage/release, ported line by line and vectorized; defaults from lotus/types.py CascadeArgs):
    1. proxy scores: the decision model's P(yes), mapped to quantile ranks in 50 bins (calibrate_llm_logprobs, the
       helper-LM path);
    2. importance sampling: weights 0.9 * sqrt(score) / sum + 0.1 / N; `sampling_percentage` = 10% of N draws with
       replacement, from the first `cascade_IS_max_sample_range` = 200 rows (the native prefix cap; the row order is a
       fresh random permutation in every trial); correction factors (1/N) / w;
    3. the oracle labels the sample; learn_cascade_thresholds picks tau- for the recall target (with the
       UB/LB correction at failure_probability / 2) and tau+ as the lowest threshold whose precision lower bound
       (failure_probability / sample size) exceeds the precision target;
    4. items with score >= tau+ are kept, <= tau- dropped, the rest go to the oracle.
    Variant `lotus_nocap`: the same without the prefix cap (sampling over all N rows).

BARGAIN-style cascades (after Zeighami, Shankar and Parameswaran, "Cut Costs, Not Accuracy", 2025; our simplified
re-implementation with the same guarantee structure, not their code): one uniform sample without replacement of 10% of
the items (the same label budget as LOTUS), labeled by the oracle; fixed-sequence testing over a descending grid of
proxy thresholds (AT_GRID, PT_GRID), each test on the sampled items its region covers with a one-sided Clopper-Pearson
bound at level delta, stopping at the first failure; thresholds whose region holds fewer than 30 sampled items are
skipped (a choice made on sample sizes alone, which keeps the sequence valid).
    bargain_at   accuracy target: the proxy decides every item whose confidence max(p, 1-p) is at least the lowest
                 certified threshold t, where t is certified if the proxy's errors in {conf >= t} are at most
                 (1 - T) N; the oracle decides the rest (and every sampled item).
                 Guarantee: accuracy against the oracle >= T with probability >= 1 - delta.
    bargain_pt   precision target: return {p >= the lowest certified threshold} plus the sampled items the oracle
                 labeled yes. Guarantee: precision against the oracle >= T with probability >= 1 - delta.

Per (domain, atom, decision model, LLM, method, target, delta) and trial we record the realized precision, recall
and accuracy of the output against the oracle's answers on every item and against the gold, the oracle calls, and
(when a file reference exists, crossref.file_reference) the same against that reference on the items it covers
(`_text`: strict; `_textlen`: ambiguous texts count as yes). The oracles are the open LLMs and, through
crossref.add_frontier, GPT-4.1 and Gemini 2.5 Flash.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from .bench_eval import Data
from .crossref import LLMS, add_frontier, file_reference, stable_seed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "escalation"
TARGETS = [0.8, 0.9, 0.95]
DELTAS = [0.2, 0.05]


# ============================================================================================= LOTUS (ported)


def lotus_calibrate(p: np.ndarray, num_quantiles: int = 50) -> np.ndarray:
    qv = np.percentile(p, np.linspace(0, 100, num_quantiles + 1))
    return np.clip((np.digitize(p, qv) - 1) / num_quantiles, 0, 1)


def lotus_importance_sampling(scores: np.ndarray, rng, pct=0.1, is_weight=0.9, max_range=200):
    w = np.sqrt(np.maximum(scores, 0))
    tot = w.sum()
    w = is_weight * w / tot + (1 - is_weight) / len(scores) if tot > 0 else np.full(len(scores), 1 / len(scores))
    rng_n = min(max_range, len(scores))
    sw = w[:rng_n] / w[:rng_n].sum()
    idx = rng.choice(np.arange(rng_n), int(pct * len(scores)), p=sw)
    corr = (1 / len(scores)) / w
    return idx, corr


def lotus_thresholds(proxy: np.ndarray, oracle: np.ndarray, corr: np.ndarray, recall_target: float,
                     precision_target: float, delta: float) -> tuple[float, float]:
    """learn_cascade_thresholds of LOTUS, vectorized over the distinct sample scores; returns (tau_pos, tau_neg).

    Bit-exact with lotus-ai (checked against the installed lotus-ai 1.1.3 on random inputs): LOTUS sums the weighted
    recall terms with Python's sequential sum over the score-sorted sample, so the sums here are sequential too
    (np.cumsum over the same order), and the precision bound uses np.mean / np.std and LOTUS's own expression. The
    first version of this port (results/rev1/escalation/pre_textref/code/cascade_sim.py) used pairwise sums and a
    closed-form standard deviation; at the recall boundary (corrected target 1.0) rounding then rejected candidates
    LOTUS accepts, giving a lower tau- than LOTUS in 18 of 400 random cases (more oracle calls, higher recall)."""
    order = np.argsort(-proxy, kind="stable")             # sorted(..., reverse=True) keeps ties in input order
    x0, x1, x2 = proxy[order], oracle[order].astype(bool), corr[order]
    n = len(x0)

    def UB(m, s, k, d):
        return float(m + (s / (k ** 0.5)) * ((2 * np.log(1 / d)) ** 0.5))

    def LB(m, s, k, d):
        return float(m - (s / (k ** 0.5)) * ((2 * np.log(1 / d)) ** 0.5))

    z = x1 * x2                                           # LOTUS: pair[1] * pair[2]
    total = float(np.cumsum(z)[-1]) if n else 0.0        # Python's sum over sorted_pairs: sequential
    vals = np.unique(x0)
    n_gt = np.searchsorted(-x0, -vals, side="left")       # how many x0 > v (x0 descending)

    def tau_neg(tau_pos: float, target: float) -> float:
        # recall(tau_pos, neg) = (#{x0 >= tau_pos and x1} + sum_{neg < x0 < tau_pos} x1 x2) / total, for neg = each x0;
        # the oracle block {neg < x0 < tau_pos} is contiguous in the sorted order and summed from its start
        if not total > 0:
            rec = np.zeros(len(vals))
        else:
            a_pos = int(((x0 >= tau_pos) & x1).sum())
            i0 = int((x0 >= tau_pos).sum())               # first position with x0 < tau_pos
            c = np.concatenate([[0.0], np.cumsum(z[i0:])])
            rec = (a_pos + c[np.maximum(n_gt - i0, 0)]) / total
        ok = vals[rec >= target]
        return float(ok.max()) if len(ok) else 0.0

    tau_p = 1.0
    tn0 = tau_neg(tau_p, recall_target)
    Z1, Z2 = z[x0 >= tn0], z[x0 < tn0]
    m1, s1 = (float(np.mean(Z1)), float(np.std(Z1))) if len(Z1) else (0.0, 0.0)
    m2, s2 = (float(np.mean(Z2)), float(np.std(Z2))) if len(Z2) else (0.0, 0.0)
    ub, lb = UB(m1, s1, n, delta / 2), LB(m2, s2, n, delta / 2)
    corrected = 1.0 if ub + lb == 0 else ub / (ub + lb)
    corrected = min(1, corrected)
    tnp = tau_neg(tau_p, corrected)
    # precision candidates: for each sample score, Z = oracle among x0 >= threshold (unweighted), bound at delta / n
    xi = x1.astype(int)
    cands = [1.0]
    for v in vals[::-1]:
        Z = xi[: int((x0 >= v).sum())]
        if LB(float(np.mean(Z)), float(np.std(Z)), len(Z), delta / n) > precision_target:
            cands.append(float(v))
    return max(tnp, min(cands)), tnp


def run_lotus(p, oracle, rng, rt, pt, delta, cap=True):
    N = len(p)
    perm = rng.permutation(N)
    s = lotus_calibrate(p)[perm]
    o = oracle[perm]
    idx, corr = lotus_importance_sampling(s, rng, max_range=200 if cap else N)
    tp, tn = lotus_thresholds(s[idx], o[idx], corr[idx], rt, pt, delta)
    out = np.where(s >= tp, 1, np.where(s <= tn, 0, o))
    to_oracle = (s < tp) & (s > tn)
    calls = int(to_oracle.sum()) + len(np.unique(idx))
    res = np.empty(N, int)
    res[perm] = out
    return res, calls, {"tau_pos": tp, "tau_neg": tn}


# ============================================================================================= BARGAIN-style


def cp_lower(k: int, n: int, delta: float) -> float:
    return 0.0 if k == 0 else float(beta.ppf(delta, k, n - k + 1))


def run_bargain(p, oracle, rng, target, delta, kind, budget_frac=0.1):
    """One uniform sample (without replacement) of 10% of the items, labeled by the oracle; candidate thresholds are
    tested from the most to the least conservative on the sampled items they cover (fixed-sequence testing: each test
    at level delta, stop at the first failure), with a one-sided Clopper-Pearson bound."""
    N = len(p)
    S = rng.choice(N, int(budget_frac * N), replace=False)
    best = np.inf
    if kind == "at":
        conf = np.maximum(p, 1 - p)
        dec = (p >= 0.5).astype(int)
        for t in AT_GRID:
            R = conf >= t
            s = S[R[S]]
            if len(s) < MIN_TEST:      # skipped on the sample size alone (not on labels): the sequence stays valid
                continue
            # overall accuracy >= T iff the proxy's errors in R are at most (1 - T) N
            need = 1 - (1 - target) * N / max(1, int(R.sum()))
            if cp_lower(int((dec[s] == oracle[s]).sum()), len(s), delta) >= need:
                best = t
            else:
                break
        use_proxy = conf >= best
        out = np.where(use_proxy, dec, oracle)
        out[S] = oracle[S]                                   # labels already paid for are used
        calls = int((~use_proxy).sum()) + int(use_proxy[S].sum())
    else:
        for t in PT_GRID:
            s = S[p[S] >= t]
            if len(s) < MIN_TEST:
                continue
            if cp_lower(int(oracle[s].sum()), len(s), delta) >= target:
                best = t
            else:
                break
        out = (p >= best).astype(int)
        out[S] = np.maximum(out[S], oracle[S])               # sampled items the oracle labeled yes are returned too
        calls = len(S)
    return out, calls, {"threshold": float(best)}


MIN_TEST = 30
AT_GRID = [0.999, 0.995, 0.99, 0.98, 0.97, 0.95, 0.925, 0.9, 0.875, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5]
PT_GRID = [0.999, 0.995, 0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001]


# ============================================================================================= scoring


def prf(out: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> dict:
    if mask is not None:
        out, ref = out[mask], ref[mask]
    tp = int(((out == 1) & (ref == 1)).sum())
    npred, npos = int((out == 1).sum()), int((ref == 1).sum())
    return {"precision": tp / npred if npred else 1.0, "recall": tp / npos if npos else 1.0,
            "accuracy": float((out == ref).mean()) if len(out) else np.nan, "returned": npred, "positives": npos}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--domains", nargs="+", default=["vehicles", "movies", "products"])
    args = ap.parse_args()
    rows = []
    llm_names = {f"{m}|{v}": short for short, (m, v, _) in LLMS.items()}
    for dom in args.domains:
        data = Data(dom, "s")
        add_frontier(data)          # GPT-4.1 and Gemini 2.5 Flash as oracles (refusals count as no, like unparsed)
        fref = file_reference(dom)
        for a in data.atoms:
            y = data.gold[a]
            tref = tlen = None
            k = pd.MultiIndex.from_arrays([data.ids.astype(str), np.full(len(data.ids), a)])
            if "text" in fref:
                tref = fref["text"].reindex(k).values.astype(float)
            if "textlen" in fref:
                tlen = fref["textlen"].reindex(k).values.astype(float)
            for (m, v), L in data.llm.items():
                short = llm_names.get(f"{m}|{v}")
                if short is None:
                    continue
                ans = L[a][1]
                orc = np.where(ans < 0, 0, ans)               # an unparsed reply counts as no
                base = {"domain": dom, "atom": a, "llm": short, "n": len(y)}
                r0 = {**base, "dm": "", "method": "oracle_only", "target": np.nan, "delta": np.nan,
                      "trial": 0, "calls": len(y), **{f"{k}_gold": x for k, x in prf(orc, y).items()},
                      **{f"{k}_oracle": x for k, x in prf(orc, orc).items()}}
                if tref is not None and (~np.isnan(tref)).any():
                    mk = ~np.isnan(tref)
                    r0.update({f"{k}_text": x for k, x in prf(orc, np.nan_to_num(tref).astype(int), mk).items()})
                if tlen is not None and (~np.isnan(tlen)).any():
                    ml = ~np.isnan(tlen)
                    r0.update({f"{k}_textlen": x for k, x in prf(orc, np.nan_to_num(tlen).astype(int), ml).items()})
                rows.append(r0)
                for dm, P in data.dm.items():
                    p = P[a]
                    if short == "gptoss":    # once per decision model
                        d05 = (p >= 0.5).astype(int)
                        rp = {**base, "llm": "", "dm": dm, "method": "proxy_only", "target": np.nan,
                              "delta": np.nan, "trial": 0, "calls": 0,
                              **{f"{k}_gold": x for k, x in prf(d05, y).items()}}
                        if tref is not None and (~np.isnan(tref)).any():
                            mk = ~np.isnan(tref)
                            rp.update({f"{k}_text": x for k, x in
                                       prf(d05, np.nan_to_num(tref).astype(int), mk).items()})
                        rows.append(rp)
                    for T in TARGETS:
                        for dl in DELTAS:
                            for trial in range(args.trials):
                                rng = np.random.default_rng(stable_seed("cascade", dom, a, short, dm, T, dl, trial))
                                for method in ["lotus", "lotus_nocap", "bargain_at", "bargain_pt"]:
                                    if method.startswith("lotus"):
                                        out, calls, extra = run_lotus(p, orc, rng, T, T, dl, cap=method == "lotus")
                                    else:
                                        out, calls, extra = run_bargain(p, orc, rng, T, dl, method[-2:])
                                    r = {**base, "dm": dm, "method": method, "target": T, "delta": dl,
                                         "trial": trial, "calls": calls, **extra}
                                    r.update({f"{k}_oracle": x for k, x in prf(out, orc).items()})
                                    r.update({f"{k}_gold": x for k, x in prf(out, y).items()})
                                    if tref is not None:
                                        mk = ~np.isnan(tref)
                                        if mk.any():
                                            tr = np.nan_to_num(tref).astype(int)
                                            r.update({f"{k}_text": x for k, x in prf(out, tr, mk).items()})
                                            r.update({f"{k}_goldontext": x for k, x in prf(out, y, mk).items()})
                                            r["text_items"] = int(mk.sum())
                                    if tlen is not None and (~np.isnan(tlen)).any():
                                        ml = ~np.isnan(tlen)
                                        r.update({f"{k}_textlen": x for k, x in
                                                  prf(out, np.nan_to_num(tlen).astype(int), ml).items()})
                                    rows.append(r)
                print(f"{dom} {a} {short}: done", flush=True)
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_parquet(OUT / "cascade_sim.parquet", index=False)
    summarize(D)


def summarize(D: pd.DataFrame) -> pd.DataFrame:
    X = D[D.method.isin(["lotus", "lotus_nocap", "bargain_at", "bargain_pt"])].copy()
    T = X.target
    X["meets_oracle"] = np.where(X.method == "bargain_at", X.accuracy_oracle >= T,
                                 np.where(X.method == "bargain_pt", X.precision_oracle >= T,
                                          (X.precision_oracle >= T) & (X.recall_oracle >= T)))
    X["meets_gold"] = np.where(X.method == "bargain_at", X.accuracy_gold >= T,
                               np.where(X.method == "bargain_pt", X.precision_gold >= T,
                                        (X.precision_gold >= T) & (X.recall_gold >= T)))
    if "precision_text" in X:
        X["meets_text"] = np.where(X.method == "bargain_at", X.accuracy_text >= T,
                                   np.where(X.method == "bargain_pt", X.precision_text >= T,
                                            (X.precision_text >= T) & (X.recall_text >= T)))
    if "precision_textlen" in X:
        X["meets_textlen"] = np.where(X.method == "bargain_at", X.accuracy_textlen >= T,
                                      np.where(X.method == "bargain_pt", X.precision_textlen >= T,
                                               (X.precision_textlen >= T) & (X.recall_textlen >= T)))
    X["call_share"] = X.calls / X.n
    cols = ["meets_oracle", "meets_gold", "precision_oracle", "recall_oracle", "accuracy_oracle", "precision_gold",
            "recall_gold", "accuracy_gold", "call_share"]
    for c in ["meets_text", "meets_textlen", "precision_text", "recall_text", "accuracy_text"]:
        if c in X:
            cols.append(c)
    S = X.groupby(["method", "target", "delta", "domain", "atom", "llm"])[cols].mean().reset_index()
    S.to_csv(OUT / "cascade_sim_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(X.groupby(["method", "target", "delta"])[cols].mean().round(3).to_string())
    print(X.groupby(["method", "target", "delta", "domain"])[[c for c in ["meets_oracle", "meets_gold", "meets_text"]
                                                             if c in X]].mean().round(3).unstack("domain").to_string())
    return S


if __name__ == "__main__":
    main()
