"""Why calibration on tier-M labels transfers less well (Vehicles M, the decision-rule table of the paper).

    python -m decide.tierm_rev decisions   # per tier, decision model and atom: labeled positives, Platt map, ECE, counts
    python -m decide.tierm_rev rules       # per template: as-is against tuned and late under other calibration maps
    python -m decide.tierm_rev summary     # tierm_rules.csv from the per-instance results of `rules`
    python -m decide.tierm_rev all

Everything is written to results/rev1/tierm/. No model calls; the recorded decision-model tapes of Vehicles S and M
(results/raw/nhtsa_{s,m}_atoms) and the gold of the domain database are read through stats.Bench.

Label draws are those of decide/bench_eval.py (stats.Bench.recorded_draws, seed 17, five draws): 200 labels per atom,
40 from each fifth of the decision model's probability, labeled decisions taking their gold value.

decisions (tierm_decisions.csv), per tier, decision model, atom and draw: positives and positive rate; AUROC and ECE
(ten equal-mass bins, as the paper's ECE on DecideBench) of the raw probability; the share of gold positives among the
decisions with p > 0.9 (prec_p09); positives among the 200 labels; the fitted Platt map (slope and intercept on the
logit scale); ECE after Platt on the decisions not labeled; and how many decisions reach 0.5 before and after
calibration against the gold positives (the counts the tuned rule's aggregates use), with the expected count sum(q),
for the 200-label map and for a map fit on every decision of the tier (oracle_*).

rules (tierm_rules.csv, tierm_rules_instances.parquet), per tier and template, decision models pooled as in
bench_summary.table_rules (loss pooled over models, instances and draws, over the pooled gold size), over all
instances and split by whether an instance asks about towed: as-is, and tuned and late under four calibration maps:
    recorded   the 200-label Platt map with labeled decisions set to their gold (the paper's rule; reproduces
               results/bench/eval_vehicles_<tier>.csv)
    noinject   the same map, labeled decisions left at their calibrated probability
    oracle     a Platt map fit on every decision of the tier (all gold), no labeled decisions
    s_map      (tier M only) the 200-label map of tier S, draw for draw, applied to tier M
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import metrics as M
from . import stats as ST

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "tierm"
REPS = 5
BINS = 10


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def platt(p: np.ndarray, y: np.ndarray, idx: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """(intercept, slope) of metrics.fit_map's Platt map; nan when the labels hold one class."""
    if y[idx].min() == y[idx].max():
        return float("nan"), float("nan")
    m = LogisticRegression(C=1.0, max_iter=1000).fit(M.logit(p[idx]).reshape(-1, 1), y[idx], sample_weight=w)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def apply_map(p: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    a, b = ab
    return 1 / (1 + np.exp(-(a + b * M.logit(p))))


def draws(B: ST.Bench) -> dict:
    """{(model, rep): {atom: (idx, w)}} of the recorded label draws (decision models only)."""
    out = {}
    for rep, name, _, lab in B.recorded_draws(REPS):
        if name in B.data.dm:
            out[(name, rep)] = lab
    return out


# ======================================================================================== decisions


def run_decisions() -> None:
    rows = []
    for tier in ["s", "m"]:
        B = ST.Bench("vehicles", tier)
        L = draws(B)
        N = len(B.data.ids)
        for m, P in B.data.dm.items():
            for a in B.data.atoms:
                p, y = P[a], B.data.gold[a].astype(int)
                orc = M.fit_map(p, y, np.arange(N), np.ones(N), "platt")
                base = {"tier": tier, "model": m, "atom": a, "N": N, "pos": int(y.sum()), "pos_rate": y.mean(),
                        "auroc": roc_auc_score(y, p), "ece_raw": M.ece(p, y, BINS), "mean_p": p.mean(),
                        "count_p05": int((p >= 0.5).sum()), "share_labeled": 200 / N,
                        "n_p09": int((p > 0.9).sum()), "prec_p09": float(y[p > 0.9].mean()),
                        "oracle_count_q05": int((orc >= 0.5).sum()), "oracle_q_max": float(orc.max())}
                for rep in range(REPS):
                    idx, w = L[(m, rep)][a]
                    q = M.fit_map(p, y, idx, w, "platt")
                    a0, b0 = platt(p, y, idx, w)
                    held = np.ones(N, bool)
                    held[idx] = False
                    rows.append({**base, "rep": rep, "labeled_pos": int(y[idx].sum()), "platt_a": a0, "platt_b": b0,
                                 "ece_platt": M.ece(q[held], y[held], BINS), "count_q05": int((q >= 0.5).sum()),
                                 "expected_count": float(q.sum()),
                                 "tail_q_sum": float(q[p < 0.5].sum()), "tail_pos": int(y[p < 0.5].sum()),
                                 "q_max": float(q.max())})
        log(f"decisions: tier {tier}, {N} complaints")
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "tierm_decisions.csv", index=False)
    s = D.groupby(["tier", "atom"]).agg(pos_rate=("pos_rate", "mean"), auroc=("auroc", "mean"),
                                         ece_raw=("ece_raw", "mean"), labeled_pos=("labeled_pos", "mean"),
                                         ece_platt=("ece_platt", "mean"), slope=("platt_b", "median"),
                                         count_p05=("count_p05", "mean"), count_q05=("count_q05", "mean"),
                                         pos=("pos", "mean"), expected=("expected_count", "mean"))
    log("decision level, models and draws pooled:\n" + s.round(3).to_string())


# ======================================================================================== rules


def run_rules() -> None:
    parts = []
    s_maps = {}
    for tier in ["s", "m"]:
        t0 = time.time()
        B = ST.Bench("vehicles", tier)
        L = draws(B)
        atoms = B.data.atoms
        gold = {a: B.data.gold[a].astype(int) for a in atoms}
        tpl = np.array(B.templates)[B.tidx]

        def add(model, variant, rule, rep, S, how):
            num = B.losses(S, how)
            parts.append(pd.DataFrame({"tier": tier, "model": model, "variant": variant, "rule": rule, "rep": rep,
                                       "qid": B.qid, "template": tpl, "num": num, "den": B.den}))

        for m, P in B.data.dm.items():
            add(m, "as-is", "as-is", 0, P, "hard")
            orc = {a: M.fit_map(P[a], gold[a], np.arange(len(P[a])), np.ones(len(P[a])), "platt") for a in atoms}
            for rule in ["tuned", "prob"]:
                add(m, "oracle", rule, 0, orc, rule)
            for rep in range(REPS):
                rec, noinj, smap = {}, {}, {}
                for a in atoms:
                    idx, w = L[(m, rep)][a]
                    q = M.fit_map(P[a], gold[a], idx, w, "platt")
                    noinj[a] = q.copy()
                    q[idx] = gold[a][idx]
                    rec[a] = q
                    if tier == "s":
                        s_maps[(m, rep, a)] = platt(P[a], gold[a], idx, w)
                    elif not np.isnan(s_maps[(m, rep, a)][0]):
                        smap[a] = apply_map(P[a], s_maps[(m, rep, a)])
                for rule in ["tuned", "prob"]:
                    add(m, "recorded", rule, rep, rec, rule)
                    add(m, "noinject", rule, rep, noinj, rule)
                    if tier == "m" and len(smap) == len(atoms):
                        add(m, "s_map", rule, rep, smap, rule)
            log(f"rules: tier {tier}, {m} ({time.time() - t0:.0f}s)")
    OUT.mkdir(parents=True, exist_ok=True)
    I = pd.concat(parts, ignore_index=True)
    I.to_parquet(OUT / "tierm_rules_instances.parquet", index=False)
    # reproduction of results/bench/eval_vehicles_<tier>.csv (decision models, recorded draws)
    for tier in ["s", "m"]:
        E = pd.read_csv(ROOT / "results" / "bench" / f"eval_vehicles_{tier}.csv")
        E = E[(E.family == "decision model") & (E.ref == "gold")].copy()
        E["num_e"] = np.where(E.kind == "topk", 1 - E.quality, E.loss)
        x = I[(I.tier == tier) & I.variant.isin(["as-is", "recorded"])].merge(
            E[["qid", "engine", "rule", "rep", "num_e"]], left_on=["qid", "model", "rule", "rep"],
            right_on=["qid", "engine", "rule", "rep"], how="left")
        if x.num_e.isna().any() or not np.allclose(x.num, x.num_e, atol=1e-9):
            raise ValueError(f"tier {tier}: recomputed losses differ from eval_vehicles_{tier}.csv")
        log(f"tier {tier}: recorded rules reproduce eval_vehicles_{tier}.csv ({len(x)} rows)")
    summary()


def summary() -> None:
    """tierm_rules.csv: per tier, calibration map, rule and template, decision models pooled, over every instance
    (subset all), the instances that ask about towed (towed), and the others (no_towed)."""
    import json
    I = pd.read_parquet(OUT / "tierm_rules_instances.parquet")
    atoms = {}
    for tier in ["s", "m"]:
        for line in open(ROOT / "results" / "bench" / f"instances_{tier}.jsonl"):
            x = json.loads(line)
            atoms[x["qid"]] = {L["atom"] for L in x["lits"]}
    tow = I.qid.map(lambda q: "towed" in atoms[q])
    parts = []
    for name, m in [("all", np.ones(len(I), bool)), ("towed", tow.values), ("no_towed", ~tow.values)]:
        g = I[m].groupby(["tier", "variant", "rule", "template"])[["num", "den"]].sum()
        T = (g.num / g.den.clip(lower=1)).rename("err").reset_index()
        mean = T.groupby(["tier", "variant", "rule"]).err.mean().reset_index().assign(template="mean")
        parts.append(pd.concat([T, mean], ignore_index=True).assign(subset=name))
    T = pd.concat(parts, ignore_index=True)
    T.to_csv(OUT / "tierm_rules.csv", index=False)
    piv = T[T.subset == "all"].pivot_table(index=["tier", "template"], columns=["variant", "rule"], values="err")
    log("decision models pooled, error against the gold per template:\n" + piv.round(3).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["decisions", "rules", "summary", "all"])
    args = ap.parse_args()
    if args.what in ("decisions", "all"):
        run_decisions()
    if args.what in ("rules", "all"):
        run_rules()
    if args.what == "summary":
        summary()


if __name__ == "__main__":
    main()
