"""Summarize the pilot runs: discrimination and calibration per question, recalibration with few labels,
calibration within groups, and the effect of packing questions into one request.

    python -m decide.analyze            # writes results/pilot/*.csv and prints a summary
"""

from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .tasks import SUITES

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
OUT = Path(__file__).resolve().parents[1] / "results" / "pilot"
# (suite, item attribute) pairs whose groups stand for a WHERE or GROUP BY of a query
GROUPINGS = [("dbpedia_noul", "l1"), ("nhtsa_s_atoms", "make"), ("movies_s_reviews", "top_critic")]


def load(suite: str, mode: str) -> pd.DataFrame:
    files = list((RAW / suite).glob(f"*/{mode}/shard-*.parquet"))
    if not files:
        return pd.DataFrame()
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d = d[d.error.isna()].drop_duplicates(["model", "item_id", "qid"], keep="last")
    d["y"] = d.gold.map(json.loads)
    return d[d.y.notna()]


def noul_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (suite, model, qid), g in d[d.kind == "noul"].groupby(["suite", "model", "qid"]):
        s = M.binary_summary(g.p.values, g.y.values.astype(int))
        rows.append({"suite": suite, "model": model, "qid": qid, **s})
    return pd.DataFrame(rows)


def recal_table(d: pd.DataFrame, ns=(50, 100, 200), reps: int = 20) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(20261107)
    for (suite, model, qid), g in d[d.kind == "noul"].groupby(["suite", "model", "qid"]):
        p, y = g.p.values.astype(float), g.y.values.astype(int)
        if y.sum() < 5:
            continue
        for n in ns:
            for method in ("platt", "isotonic"):
                for strat in (False, True):
                    eces, cerr = [], []
                    for _ in range(reps):
                        held, q = M.recalibrate(p, y, n, method, rng, strat)
                        eces.append(M.ece(q[held], y[held]))
                        if y[held].sum() > 0:
                            cerr.append(abs(q[held].sum() - y[held].sum()) / y[held].sum())
                    rows.append({"suite": suite, "model": model, "qid": qid, "n_labels": n, "method": method,
                                 "stratified": strat, "ece": float(np.mean(eces)),
                                 "count_err": float(np.mean(cerr)) if cerr else np.nan})
    return pd.DataFrame(rows)


def group_table(d: pd.DataFrame, suite_name: str, attr: str, min_items: int = 40) -> pd.DataFrame:
    """Calibration of every noul question within the groups of an item attribute (a GROUP BY)."""
    items = SUITES[suite_name](10 ** 6).items[["item_id", attr]]
    x = d[(d.suite == suite_name) & (d.kind == "noul")].merge(items, on="item_id")
    rows = []
    for (model, qid, grp), g in x.groupby(["model", "qid", attr]):
        if len(g) < min_items or g.y.sum() == 0:
            continue
        p, y = g.p.values.astype(float), g.y.values.astype(int)
        rows.append({"model": model, "qid": qid, "group": grp, "n": len(g), "positives": int(y.sum()),
                     "count_err_expected": abs(p.sum() - y.sum()) / y.sum(),
                     "count_err_threshold": abs((p >= 0.5).sum() - y.sum()) / y.sum(),
                     "ece": M.ece(p, y)})
    return pd.DataFrame(rows)


def group_recal_table(d: pd.DataFrame, suite_name: str, attr: str, n_labels: int = 200, reps: int = 10,
                      min_items: int = 40) -> pd.DataFrame:
    """Does one global recalibration (Platt on n stratified labels) give calibrated counts within groups?
    For every (question, group) with positives, compare the count error of the recalibrated expected count with
    that of the thresholded count, on the items that were not labeled. `noise` is the standard deviation the
    expected count would have if the recalibrated probabilities were exactly calibrated, relative to the truth."""
    items = SUITES[suite_name](10 ** 6).items[["item_id", attr]]
    x = d[(d.suite == suite_name) & (d.kind == "noul")].merge(items, on="item_id")
    rng = np.random.default_rng(7)
    rows = []
    for (model, qid), g in x.groupby(["model", "qid"]):
        p, y, grp = g.p.values.astype(float), g.y.values.astype(int), g[attr].values
        if y.sum() < 5:
            continue
        for _ in range(reps):
            held, q = M.recalibrate(p, y, n_labels, "platt", rng, stratified=True)
            for gv in np.unique(grp):
                m = held & (grp == gv)
                t = y[m].sum()
                if m.sum() < min_items or t == 0:
                    continue
                rows.append({"model": model, "qid": qid, "group": gv, "n": int(m.sum()), "positives": int(t),
                             "err_expected_raw": abs(p[m].sum() - t) / t,
                             "err_expected_recal": abs(q[m].sum() - t) / t,
                             "err_threshold_raw": abs((p[m] >= 0.5).sum() - t) / t,
                             "err_threshold_recal": abs((q[m] >= 0.5).sum() - t) / t,
                             "noise": float(np.sqrt((q[m] * (1 - q[m])).sum()) / t)})
    return pd.DataFrame(rows)


def choice_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (suite, model, qid), g in d[d.kind == "choice"].groupby(["suite", "model", "qid"]):
        probs = [json.loads(x) for x in g.probs]
        classes = list(probs[0])
        P = np.array([[pr[c] for c in classes] for pr in probs])
        y = np.array([classes.index(v) for v in g.y])
        rows.append({"suite": suite, "model": model, "qid": qid, **M.multiclass_summary(P, y, classes)})
    return pd.DataFrame(rows)


def score_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (suite, model, qid), g in d[d.kind == "score"].groupby(["suite", "model", "qid"]):
        probs = [json.loads(x) for x in g.probs]
        k = len(probs[0])
        P = np.array([[pr[str(i)] for i in range(k)] for pr in probs])
        y = g.y.values.astype(int)
        s = M.multiclass_summary(P, y, [str(i) for i in range(k)])
        exp_level = P @ np.arange(k)
        s.update({"mae_expected_level": float(np.abs(exp_level - y).mean()),
                  "avg_true": float(y.mean() + 1), "avg_expected": float(exp_level.mean() + 1),
                  "avg_argmax": float(P.argmax(1).mean() + 1)})
        rows.append({"suite": suite, "model": model, "qid": qid, **s})
    return pd.DataFrame(rows)


def packing_table(packed: pd.DataFrame, isolated: pd.DataFrame) -> pd.DataFrame:
    x = packed.merge(isolated, on=["suite", "model", "item_id", "qid"], suffixes=("_packed", "_iso"))
    x = x[x.kind_packed == "noul"]
    rows = []
    for (suite, model), g in x.groupby(["suite", "model"]):
        a, b = g.p_packed.values, g.p_iso.values
        y = g.y_packed.values.astype(int)
        rows.append({"suite": suite, "model": model, "pairs": len(g),
                     "mean_abs_diff": float(np.abs(a - b).mean()),
                     "decision_flips": float(((a >= 0.5) != (b >= 0.5)).mean()),
                     "logit_corr": float(np.corrcoef(M.logit(a), M.logit(b))[0, 1]),
                     "ece_packed": M.ece(a, y), "ece_isolated": M.ece(b, y),
                     "auroc_packed": M.binary_summary(a, y)["auroc"], "auroc_isolated": M.binary_summary(b, y)["auroc"]})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    suites = sorted(p.name for p in RAW.iterdir() if p.is_dir())
    packed = pd.concat([load(s, "packed") for s in suites], ignore_index=True)
    isolated = pd.concat([load(s, "isolated") for s in suites], ignore_index=True)
    tables = {"noul": noul_table(packed), "choice": choice_table(packed), "score": score_table(packed),
              "recal": recal_table(packed), "packing": packing_table(packed, isolated) if len(isolated) else None,
              "groups_dbpedia_l1": group_table(packed, "dbpedia_noul", "l1") if "dbpedia_noul" in suites else None}
    for suite_name, attr in GROUPINGS:
        if suite_name in suites:
            tables[f"group_recal_{suite_name}_{attr}"] = group_recal_table(packed, suite_name, attr)
    for name, t in tables.items():
        if t is not None and len(t):
            t.to_csv(OUT / f"{name}.csv", index=False)
    pd.set_option("display.width", 200)
    n = tables["noul"]
    agg = n.groupby(["suite", "model"]).agg(questions=("qid", "count"), auroc=("auroc", "median"),
                                            ece=("ece", "median"), slope=("slope", "median"),
                                            brier=("brier", "median"), f1=("f1", "median"),
                                            cerr_exp=("count_err_expected", "median"),
                                            cerr_thr=("count_err_threshold", "median"))
    print("\nNOUL (medians over questions)\n", agg.round(3).to_string())
    for name in ("choice", "score", "packing"):
        if tables[name] is not None and len(tables[name]):
            print(f"\n{name.upper()}\n", tables[name].round(3).to_string(index=False))
    r = tables["recal"]
    if len(r):
        print("\nRECALIBRATION (median ECE and count error over questions)\n",
              r.groupby(["model", "n_labels", "method", "stratified"])[["ece", "count_err"]].median().round(3)
              .unstack(["method", "stratified"]).to_string())
    gt = tables["groups_dbpedia_l1"]
    if gt is not None and len(gt):
        print("\nWITHIN l1 GROUPS (dbpedia): median and 90th percentile count error\n",
              gt.groupby("model")[["count_err_expected", "count_err_threshold"]].quantile([0.5, 0.9]).round(3)
              .to_string())
    cols = ["err_expected_raw", "err_expected_recal", "err_threshold_raw", "err_threshold_recal", "noise"]
    for suite_name, attr in GROUPINGS:
        gr = tables.get(f"group_recal_{suite_name}_{attr}")
        if gr is not None and len(gr):
            print(f"\n{suite_name} WITHIN {attr} GROUPS after one global Platt recalibration on 200 stratified "
                  "labels (median and 90th percentile over question x group x repetition)\n",
                  gr.groupby("model")[cols].quantile([0.5, 0.9]).round(3).to_string())


if __name__ == "__main__":
    main()
