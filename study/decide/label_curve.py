"""Answer error against the number of labels per atom, and a check of the label design.

    python -m decide.label_curve curve                          # every engine, 0-400 labels, five draws
    python -m decide.label_curve curve --extra results/rev1/baselines results/rev1/frontier
    python -m decide.label_curve design                         # which probability defines the label strata
    python -m decide.label_curve summary                        # intervals from the per-instance results
    python -m decide.label_curve curve --method isotonic --labels 0 200 400   # isotonic maps instead of Platt

Curve. For every decider of DecideBench S (the three decision models, every LLM variant, and any extra deciders read
from tape files by --extra; see decide/stats.load_extra) and every label count n in 0, 25, 50, 100, 200, 400 per
atom: n = 0 is the decider's own decisions at 0.5 (as-is: raw probabilities, or the LLM's yes or no); n > 0 draws n
labels from five equal-population quantile strata of the decider's own probability (as decide/bench_eval.py does
with 200), fits a Platt map, sets the labeled events to their gold, and answers with the tuned and the late (prob)
rule. Five draws per n. Per-instance losses go to results/rev1/stats/label_curve/inst_<domain>.parquet; the summary
(error with bootstrap intervals over instances and draws, and the best decision model minus the best LLM per n,
paired) to curve.csv and gap.csv.

Design. With 200 labels per atom, the labels of every engine are drawn under four designs: strata of the engine's
own probability (the recorded design), strata of pplx-decider's probability, strata of Llama 3.1 405B's token
probability, and a simple random sample; the last three give every engine the same labeled events in a draw. With
the engine's own strata, also without replacing the labeled events by their gold (calibration only). 20 draws.
For each engine: the error under each design, and the share of its own wrong as-is decisions that the design labels.
"""

from __future__ import annotations

import argparse
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .stats import Boot, Bench, DOMAINS, LLM_FAMS, OUT as STATS, ci, diff_row

OUT = STATS / "label_curve"
NS = [0, 25, 50, 100, 200, 400]
SEED = 20261110


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng([SEED] + [zlib.crc32(str(k).encode()) for k in key])


def _suffix(method: str) -> str:
    return "" if method == "platt" else f"_{method}"


def curve(domains: list[str], extra: list[str], draws: int, ns: list[int], method: str = "platt") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for dom in domains:
        t0 = time.time()
        B = Bench(dom, extra=extra)
        f = OUT / f"inst_{dom}{_suffix(method)}.parquet"
        old = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["engine"])
        rows = []
        for name, d in B.deciders.items():
            if name in set(old.engine):          # resumable: an engine already computed is kept
                continue
            for n in ns:
                for k in range(1 if n == 0 else draws):
                    rules, _ = B.states(name, n, _rng(dom, n, k), method=method)
                    for r, (S, how) in rules.items():
                        num = B.losses(S, how)
                        rows.append(pd.DataFrame({"domain": dom, "engine": name, "family": d["family"],
                                                  "labels": n, "rule": r, "draw": k, "qid": B.qid,
                                                  "template": np.array(B.templates)[B.tidx], "num": num,
                                                  "den": B.den}))
            print(f"  {dom} {name} ({time.time() - t0:.0f}s)", flush=True)
        if rows:
            new = pd.concat([old] + rows, ignore_index=True) if len(old) else pd.concat(rows, ignore_index=True)
            new.to_parquet(f, index=False)


def _arrays(g: pd.DataFrame, qids: np.ndarray, R: int):
    """(instances, R) num and den arrays of one engine, label count and rule; one draw is repeated R times."""
    pos = pd.Series(np.arange(len(qids)), index=qids)
    k = int(g.draw.max()) + 1
    num = np.full((len(qids), k), np.nan)
    den = np.full((len(qids), k), np.nan)
    i = pos.reindex(g.qid).values
    num[i, g.draw.values] = g.num.values
    den[i, g.draw.values] = g.den.values
    if k < R:
        num, den = np.repeat(num[:, :1], R, 1), np.repeat(den[:, :1], R, 1)
    return num, den


def summary(domains: list[str], draws: int, method: str = "platt") -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, gaps = [], []
    for dom in domains:
        f = OUT / f"inst_{dom}{_suffix(method)}.parquet"
        if not f.exists():
            continue
        D = pd.read_parquet(f)
        inst = D.drop_duplicates("qid")[["qid", "template"]]
        order = sorted(inst.template.unique(), key=lambda t: int(t[1:]))
        inst["t"] = inst.template.map({t: i for i, t in enumerate(order)})
        inst = inst.sort_values(["t", "qid"])
        qids, tidx = inst.qid.values, inst.t.values
        bt = Boot(tidx, draws)
        vec = {}
        for (e, fam, n, r), g in D.groupby(["engine", "family", "labels", "rule"]):
            num, den = _arrays(g, qids, draws)
            v = bt.domain(num, den)
            vec[(e, n, r)] = (fam, v)
            p, lo, hi = ci(v)
            rows.append({"domain": dom, "engine": e, "family": fam, "labels": n, "rule": r, "err": p, "lo": lo,
                         "hi": hi})
        # the best decision model against the best LLM engine (and against every other family) per n and rule;
        # n = 0 compares the as-is rules
        for n in sorted(D.labels.unique()):
            for r in (["as-is"] if n == 0 else ["tuned", "prob"]):
                cand = {e: v for (e, nn, rr), (fam, v) in vec.items() if nn == n and rr == r}
                fam = {e: vec[(e, n, r)][0] for e in cand}
                dms = [e for e in cand if fam[e] == "decision model"]
                groups = {"LLM": LLM_FAMS, "LLM without examples": ["LLM", "LLM logprob"]}
                for other in list(groups) + sorted({f for f in fam.values() if f.startswith("extra:")}):
                    oth = [e for e in cand if fam[e] in groups.get(other, [other])]
                    if not dms or not oth:
                        continue
                    a = min(dms, key=lambda e: cand[e][0])
                    b = min(oth, key=lambda e: cand[e][0])
                    gaps.append({"domain": dom, "labels": n, "rule": r, "against": other, "dm": a, "other": b,
                                 "dm_err": cand[a][0], "other_err": cand[b][0], **diff_row(cand[a], cand[b])})
        print(f"  summary {dom}", flush=True)
    C, G = pd.DataFrame(rows), pd.DataFrame(gaps)
    C.to_csv(OUT / f"curve{_suffix(method)}.csv", index=False)
    G.to_csv(OUT / f"gap{_suffix(method)}.csv", index=False)
    return C, G


# ======================================================================================== label design


DESIGNS = [("own strata", "strata", None, True), ("pplx-decider strata", "strata", "pplx-decider-v1.2", True),
           ("Llama 405B strata", "strata", "llama405b-lp", True), ("random", "random", None, True),
           ("own strata, no replacement", "strata", None, False)]


def design(domains: list[str], draws: int, n: int = 200) -> pd.DataFrame:
    out = STATS / "label_design"
    out.mkdir(parents=True, exist_ok=True)
    rows, cover = [], []
    for dom in domains:
        t0 = time.time()
        B = Bench(dom)
        for name, d in B.deciders.items():
            wrong = {a: (d["P"][a] >= 0.5).astype(int) != B.data.gold[a] for a in B.data.atoms}
            for label, kind, strata, replace in DESIGNS:
                if strata is not None and strata not in B.deciders:
                    continue
                for k in range(draws):
                    # one rng per design and draw (not per engine): the shared-strata and random designs label the
                    # same events for every engine in a draw
                    rules, lab = B.states(name, n, _rng("design", dom, label, k), design=kind, strata=strata,
                                          replace=replace)
                    for r, (S, how) in rules.items():
                        num = B.losses(S, how)
                        rows.append(pd.DataFrame({"domain": dom, "engine": name, "family": d["family"],
                                                  "design": label, "rule": r, "draw": k, "qid": B.qid,
                                                  "template": np.array(B.templates)[B.tidx], "num": num,
                                                  "den": B.den}))
                    lab_wrong = sum(int(wrong[a][idx].sum()) for a, (idx, w) in lab.items())
                    n_wrong = sum(int(wrong[a].sum()) for a in lab)
                    n_all = sum(len(wrong[a]) for a in lab)
                    n_lab = sum(len(idx) for a, (idx, w) in lab.items())
                    cover.append({"domain": dom, "engine": name, "design": label, "draw": k,
                                  "labeled_share_of_wrong": lab_wrong / max(n_wrong, 1),
                                  "labeled_share_of_all": n_lab / n_all})
            print(f"  design {dom} {name} ({time.time() - t0:.0f}s)", flush=True)
    D = pd.concat(rows, ignore_index=True)
    D.to_parquet(out / "inst.parquet", index=False)
    pd.DataFrame(cover).to_csv(out / "coverage.csv", index=False)
    return D


def design_summary(draws: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    out = STATS / "label_design"
    D = pd.read_parquet(out / "inst.parquet")
    rows, gaps = [], []
    for dom, X in D.groupby("domain"):
        inst = X.drop_duplicates("qid")[["qid", "template"]]
        order = sorted(inst.template.unique(), key=lambda t: int(t[1:]))
        inst["t"] = inst.template.map({t: i for i, t in enumerate(order)})
        inst = inst.sort_values(["t", "qid"])
        qids, tidx = inst.qid.values, inst.t.values
        bt = Boot(tidx, draws)
        vec = {}
        for (e, fam, des, r), g in X.groupby(["engine", "family", "design", "rule"]):
            num, den = _arrays(g, qids, draws)
            vec[(e, des, r)] = (fam, bt.domain(num, den))
        for (e, des, r), (fam, v) in vec.items():
            p, lo, hi = ci(v)
            row = {"domain": dom, "engine": e, "family": fam, "design": des, "rule": r, "err": p, "lo": lo, "hi": hi}
            if des != "own strata" and (e, "own strata", r) in vec:
                d = diff_row(vec[(e, "own strata", r)][1], v)       # own minus this design (negative: own favors)
                row.update({"own_minus": d["diff"], "own_minus_lo": d["diff_lo"], "own_minus_hi": d["diff_hi"]})
            rows.append(row)
        for des in sorted({k[1] for k in vec}):
            for r in ["tuned", "prob"]:
                cand = {e: v for (e, dd, rr), (fam, v) in vec.items() if dd == des and rr == r}
                fam = {e: vec[(e, des, r)][0] for e in cand}
                dms = [e for e in cand if fam[e] == "decision model"]
                lls = [e for e in cand if fam[e] in LLM_FAMS]
                if dms and lls:
                    a = min(dms, key=lambda e: cand[e][0])
                    b = min(lls, key=lambda e: cand[e][0])
                    gaps.append({"domain": dom, "design": des, "rule": r, "dm": a, "llm": b, "dm_err": cand[a][0],
                                 "llm_err": cand[b][0], **diff_row(cand[a], cand[b])})
    E, G = pd.DataFrame(rows), pd.DataFrame(gaps)
    E.to_csv(out / "design.csv", index=False)
    G.to_csv(out / "design_gap.csv", index=False)
    return E, G


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["curve", "summary", "design", "design-summary"])
    ap.add_argument("--domains", nargs="+", default=DOMAINS)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--draws", type=int, default=None)
    ap.add_argument("--labels", nargs="+", type=int, default=NS)
    ap.add_argument("--method", default="platt", choices=["platt", "isotonic"])
    args = ap.parse_args()
    if args.cmd == "curve":
        curve(args.domains, args.extra, args.draws or 5, args.labels, args.method)
        summary(args.domains, args.draws or 5, args.method)
    elif args.cmd == "summary":
        summary(args.domains, args.draws or 5, args.method)
    elif args.cmd == "design":
        design(args.domains, args.draws or 20)
        design_summary(args.draws or 20)
    else:
        design_summary(args.draws or 20)


if __name__ == "__main__":
    main()
