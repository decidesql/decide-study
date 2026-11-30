"""Per-decision quality of every decider on DecideBench S: decision models (packed and isolated tapes) and LLMs (every
prompt variant), against human gold.

    python -m decide.decisions        -> results/decisions/decisions_s.csv

Per (domain, atom, decider, variant): coverage, accuracy of the decider's own decision (p >= 0.5, or the LLM's yes or
no), AUROC of its probability, ECE before and after Platt on 200 stratified labels (mean of five draws, scored on the
unlabeled decisions), and the share of decisions with p in (0.1, 0.9). Packed and isolated tapes of the same model are
also compared directly: the share of decisions whose side of 0.5 changes.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import metrics as M
from .tasks import SUITES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "decisions"
DOMAINS = {"nhtsa_s_atoms": ("vehicles", ["fire", "crash", "injury", "towed"]),
           "movies_s_reviews": ("movies", ["positive"]),
           "products_s_reviews": ("products", ["positive", "negative"])}
COVER = 0.98


def dm_tapes(suite: str) -> dict[tuple[str, str], pd.DataFrame]:
    out = {}
    for mdir in sorted((ROOT / "results" / "raw" / suite).glob("*/*")):
        files = sorted(mdir.glob("shard-*.parquet"))
        if not files:
            continue
        d = pd.concat([pd.read_parquet(f, columns=["item_id", "qid", "p", "error"]) for f in files])
        d = d[d.error.isna()].drop_duplicates(["item_id", "qid"], keep="last")
        out[(mdir.parent.name, mdir.name)] = d.pivot(index="item_id", columns="qid", values="p")
    return out


def llm_tapes(suite: str) -> dict[tuple[str, str], dict]:
    out = {}
    for f in sorted(glob.glob(str(ROOT / "results" / "llm" / "*" / "*" / f"{suite}.jsonl"))):
        p = Path(f)
        L = {}
        for line in open(f):
            r = json.loads(line)
            if r.get("answer") is not None:
                L[(str(r["item_id"]), r["qid"])] = (r["answer"], r.get("conf"))
        out[(p.parent.parent.name, p.parent.name)] = L
    return out


def metrics(p, a, y, rng, reps=5):
    """p: probability; a: the decider's own 0/1 decision."""
    ok = ~np.isnan(p)
    p, a, y = p[ok], a[ok], y[ok]
    eces = []
    for _ in range(reps):
        idx, w = M._sample(p, 200, rng, stratified=True)
        q = M.fit_map(p, y, idx, w, "platt")
        test = np.ones(len(p), bool)
        test[idx] = False
        eces.append(M.ece(q[test], y[test].astype(float), bins=10))
    return {"n": int(ok.sum()), "accuracy": float((a == y).mean()),
            "auroc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else np.nan,
            "ece_raw": float(M.ece(p, y.astype(float), bins=10)), "ece_cal": float(np.mean(eces)),
            "uncertain": float(((p > 0.1) & (p < 0.9)).mean())}


def main() -> None:
    rng = np.random.default_rng(31)
    rows, flips = [], []
    for suite, (dom, atoms) in DOMAINS.items():
        try:
            S = SUITES[suite](10 ** 7)
        except Exception as e:                     # a domain not built yet
            print(f"skipping {suite}: {e}")
            continue
        ids = S.items.item_id.astype(str).values
        for (model, mode), P in dm_tapes(suite).items():
            P.index = P.index.astype(str)
            for a in atoms:
                if a not in P.columns:
                    continue
                p = P[a].reindex(ids).values.astype(float)
                if np.isnan(p).mean() > 1 - COVER:
                    continue
                y = np.array([S.gold[(i, a)] if (i, a) in S.gold else S.gold.get((int(i), a), -1) for i in ids])
                k = y >= 0
                rows.append({"domain": dom, "atom": a, "decider": model, "kind": "decision model", "variant": mode,
                             **metrics(p[k], (p[k] >= 0.5).astype(int), y[k], rng)})
        T = dm_tapes(suite)
        for (model, mode), P in T.items():
            if mode != "isolated" or (model, "packed") not in T:
                continue
            Q = T[(model, "packed")]
            for a in atoms:
                if a in P.columns and a in Q.columns:
                    j = P[a].dropna().index.intersection(Q[a].dropna().index)
                    flips.append({"domain": dom, "atom": a, "decider": model, "n": len(j),
                                  "flips": float(((P.loc[j, a] >= 0.5) != (Q.loc[j, a] >= 0.5)).mean()),
                                  "mean_abs_diff": float((P.loc[j, a] - Q.loc[j, a]).abs().mean())})
        for (model, variant), L in llm_tapes(suite).items():
            for a in atoms:
                ans = np.array([L.get((i, a), (np.nan, None))[0] for i in ids], float)
                if np.isnan(ans).mean() > 1 - COVER:
                    continue
                conf = np.array([np.nan if (x := L.get((i, a), (None, None))[1]) is None else x for i in ids], float)
                y = np.array([S.gold[(i, a)] if (i, a) in S.gold else S.gold.get((int(i), a), -1) for i in ids])
                k = (y >= 0) & ~np.isnan(ans)
                p = np.where(np.isnan(conf[k]), 0.5, conf[k])
                rows.append({"domain": dom, "atom": a, "decider": model, "kind": "LLM", "variant": variant,
                             **metrics(p, ans[k].astype(int), y[k], rng)})
    OUT.mkdir(parents=True, exist_ok=True)
    D, F = pd.DataFrame(rows), pd.DataFrame(flips)
    D.to_csv(OUT / "decisions_s.csv", index=False)
    F.to_csv(OUT / "packing_s.csv", index=False)
    pd.set_option("display.width", 220)
    print(D.groupby(["domain", "kind", "decider", "variant"])[["n", "accuracy", "auroc", "ece_raw", "ece_cal",
                                                                "uncertain"]].mean().round(3).to_string())
    if len(F):
        print("\npacked vs isolated\n", F.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
