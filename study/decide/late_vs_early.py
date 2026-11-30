"""Deciding late against deciding early on the Vehicles benchmark (NHTSA tier S), from recorded decisions.

    python -m decide.late_vs_early [--labels 200] [--reps 10]

For every model, every policy gets the same evidence: the decision model's probability for each (complaint,
atom), plus `--labels` gold labels per atom drawn stratified by score (those complaints count as resolved).

Policies
    early_05      threshold every atom at 0.5, then run the query
    early_tuned   threshold every atom at the F1-optimal threshold on the labeled sample, then run the query
    early_oracle  threshold every atom at its F1-optimal threshold on ALL gold (an upper bound for thresholds)
    late_raw      answer probabilities from the raw probabilities; decide once per answer
    late_recal    the same after a per-atom Platt recalibration fit on the labeled sample

Templates (answers in parentheses); lineage is computed under independence of distinct events:
    T1  complaints with atom a AND atom b                (complaints)   same-text conjunction
    T2  vehicles with >= 1 complaint with a              (vehicles)     OR over a varying fan-out
    T3  vehicles with a complaint with a and one with b  (vehicles)     AND of ORs
    T4  vehicles with a complaint with a and none with b (vehicles)     negation
    T5  components with >= 1 complaint with a            (components)   events shared between answers
    T6  number of complaints with a, per make            (makes)        aggregate
    T7  makes with >= k complaints with a                (makes)        HAVING over a random count
    T8  top 10 vehicles by number of complaints with a   (vehicles)     ranking
Set answers are decided by expected symmetric difference (include iff P > 0.5) and, separately, by the
expected-F1-optimal prefix of answers ordered by probability.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .tasks import NHTSA_ATOMS, SUITES

RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
OUT = Path(__file__).resolve().parents[1] / "results" / "late_vs_early"
MIN_POS = 5  # atoms with fewer positives in tier S are skipped as query atoms


def load_tapes(tier: str = "s") -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    items = SUITES[f"nhtsa_{tier}_atoms"](10 ** 7).items
    items["cid"] = items.cid.astype(int)
    tapes = {}
    for mdir in (RAW / f"nhtsa_{tier}_atoms").glob("*"):
        files = list((mdir / "packed").glob("shard-*.parquet"))
        if not files:
            continue
        d = pd.concat([pd.read_parquet(f) for f in files])
        d = d[d.error.isna()].drop_duplicates(["item_id", "qid"], keep="last")
        p = d.pivot(index="item_id", columns="qid", values="p")
        p.index = p.index.astype(int)
        if len(p) < len(items) * 0.98:
            print(f"skipping {mdir.name}: {len(p)} of {len(items)} complaints answered")
            continue
        tapes[mdir.name] = p.reindex(items.cid)
    return items, tapes


# ------------------------------------------------------------------------------------------- set decisions


def decide_symdiff(prob: pd.Series) -> set:
    return set(prob.index[prob.values > 0.5])


def decide_f1(prob: pd.Series, samples: int = 400, rng=np.random.default_rng(0)) -> set:
    """The prefix of answers ordered by probability that maximizes expected F1, estimated by sampling worlds
    under independence of answers (exact for T2-T4, an approximation where answers share events)."""
    order = prob.sort_values(ascending=False)
    p = order.values
    if len(p) == 0:
        return set()
    Y = rng.random((samples, len(p))) < p
    tp = np.cumsum(Y, axis=1)                       # true positives among the first k
    pos = Y.sum(1, keepdims=True)
    k = np.arange(1, len(p) + 1)
    f1 = (2 * tp / (k + pos)).mean(0)
    f1_empty = (pos == 0).mean()
    best = int(np.argmax(f1))
    return set() if f1_empty >= f1[best] else set(order.index[: best + 1])


def set_scores(pred: set, truth: set) -> dict:
    tp = len(pred & truth)
    return {"symdiff": len(pred ^ truth), "f1": 2 * tp / (len(pred) + len(truth)) if (pred or truth) else 1.0}


# ------------------------------------------------------------------------------------------- query answers


def noisy_or(values: pd.Series, groups: pd.Series) -> pd.Series:
    return 1 - (1 - values).groupby(groups).prod()


def poisson_binomial_tail(p: np.ndarray, k: int) -> float:
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for x in p:
        dist[1:] = dist[1:] * (1 - x) + dist[:-1] * x
        dist[0] *= 1 - x
    return float(dist[k:].sum())


def run_queries(items: pd.DataFrame, V: pd.DataFrame, probabilistic: bool, atoms: list[str]) -> dict:
    """Answers of every template instance. V holds 0/1 values (early) or probabilities (late) per atom.
    Returns {query_id: ("set", answer_probability_or_indicator Series) | ("count", Series) | ("rank", Series)}."""
    vid, make = items.vid, items.make
    out = {}
    comp = items["components"].explode().dropna()                      # indexed by cid
    for a in atoms:
        exists = noisy_or(V[a], vid)                                    # = max for 0/1 values
        out[f"T2|{a}"] = ("set", exists)
        cv = V[a].groupby(make).sum()
        out[f"T6|{a}"] = ("count", cv)
        out[f"T8|{a}"] = ("rank", V[a].groupby(vid).sum())
        vals = V[a].reindex(comp.index).values
        out[f"T5|{a}"] = ("set", 1 - pd.Series(1 - vals).groupby(comp.values).prod())
    for a, b in itertools.permutations(atoms, 2):
        if a < b:
            out[f"T1|{a}&{b}"] = ("set", V[a] * V[b])                   # same complaint, independence
            ea, eb = noisy_or(V[a], vid), noisy_or(V[b], vid)
            out[f"T3|{a}&{b}"] = ("set", ea * eb)
        out[f"T4|{a}!{b}"] = ("set", noisy_or(V[a], vid) * (1 - noisy_or(V[b], vid)))
    return out


def having(items: pd.DataFrame, V: pd.DataFrame, atoms: list[str], k_of: dict, probabilistic: bool) -> dict:
    out = {}
    for a in atoms:
        k = k_of[a]
        if probabilistic:
            s = V[a].groupby(items.make).apply(lambda x: poisson_binomial_tail(x.values, k))
        else:
            s = (V[a].groupby(items.make).sum() >= k).astype(float)
        out[f"T7|{a}|k={k}"] = ("set", s)
    return out


# ------------------------------------------------------------------------------------------- policies


def policy_values(p: pd.DataFrame, gold: pd.DataFrame, atoms: list[str], n_labels: int, rng) -> dict:
    """The four policies' per-complaint values for every atom, with the same labeled complaints resolved."""
    vals = {k: pd.DataFrame(index=p.index) for k in ("early_05", "early_tuned", "early_oracle", "late_raw",
                                                     "late_recal")}
    for a in atoms:
        x, y = p[a].values.astype(float), gold[a].values.astype(int)
        idx, w = M._sample(x, n_labels, rng, stratified=True)
        lab = np.zeros(len(x), bool)
        lab[idx] = True
        q = M.fit_map(x, y, idx, w, "platt")
        # F1-optimal threshold on the labeled sample, with inverse-inclusion weights (an estimate of the
        # population F1 at each threshold)
        xs, ys = x[idx], y[idx]
        best, tau = -1.0, 0.5
        for t in np.unique(np.concatenate([[0.5], xs])):
            pred = xs >= t
            tp = w[pred & (ys == 1)].sum()
            f1 = 2 * tp / max(1e-9, w[pred].sum() + w[ys == 1].sum())
            if f1 > best:
                best, tau = f1, t
        # The oracle threshold maximizes the atom's F1 over all gold: the best any per-operator threshold can do.
        cands = np.quantile(x, np.linspace(0, 1, 401))
        f1s = [2 * ((x >= t) & (y == 1)).sum() / max(1, (x >= t).sum() + y.sum()) for t in cands]
        tau_star = cands[int(np.argmax(f1s))]
        for name, v in (("early_05", (x >= 0.5).astype(float)), ("early_tuned", (x >= tau).astype(float)),
                        ("early_oracle", (x >= tau_star).astype(float)),
                        ("late_raw", x.copy()), ("late_recal", q.copy())):
            v[lab] = y[lab]
            vals[name][a] = v
    return vals


def evaluate(items, tapes, n_labels: int, reps: int) -> pd.DataFrame:
    gold = items.set_index("cid")[[f"g_{a}" for a in NHTSA_ATOMS]].astype(int)
    gold.columns = list(NHTSA_ATOMS)
    atoms = [a for a in NHTSA_ATOMS if gold[a].sum() >= MIN_POS]
    it = items.set_index("cid")
    truth = run_queries(it, gold.astype(float), False, atoms)
    k_of = {a: max(2, int(np.ceil(np.percentile(gold[a].groupby(it.make).sum().values, 90)))) for a in atoms}
    truth.update(having(it, gold.astype(float), atoms, k_of, False))
    rows = []
    rng = np.random.default_rng(20261107)
    for model, p in tapes.items():
        p = p[atoms]
        for rep in range(reps):
            vals = policy_values(p, gold, atoms, n_labels, rng)
            for pol, V in vals.items():
                prob = pol.startswith("late")
                res = run_queries(it, V, prob, atoms)
                res.update(having(it, V, atoms, k_of, prob))
                for qid, (kind, s) in res.items():
                    tkind, t = truth[qid]
                    base = {"model": model, "rep": rep, "policy": pol, "query": qid, "template": qid.split("|")[0]}
                    if kind == "set":
                        tset = set(t.index[t.values > 0.5])
                        rows.append({**base, "rule": "symdiff", **set_scores(decide_symdiff(s), tset),
                                     "answers": len(tset)})
                        if prob:
                            rows.append({**base, "rule": "f1", **set_scores(decide_f1(s), tset),
                                         "answers": len(tset)})
                    elif kind == "count":
                        tt = t.reindex(s.index).fillna(0)
                        mask = tt > 0
                        rows.append({**base, "rule": "count",
                                     "rel_err": float((np.abs(s - tt)[mask] / tt[mask]).mean()),
                                     "answers": int(mask.sum())})
                    else:  # rank: precision@10 against the gold top 10 (ties broken by id)
                        top_t = set(t.sort_values(ascending=False, kind="stable").index[:10])
                        top_s = set(s.sort_values(ascending=False, kind="stable").index[:10])
                        rows.append({**base, "rule": "p@10", "p_at_10": len(top_t & top_s) / 10, "answers": 10})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=int, default=200)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tier", default="s")
    args = ap.parse_args()
    items, tapes = load_tapes(args.tier)
    if not tapes:
        raise SystemExit("no complete nhtsa_s_atoms tapes yet")
    r = evaluate(items, tapes, args.labels, args.reps)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / f"nhtsa_{args.tier}_labels{args.labels}.csv", index=False)
    pd.set_option("display.width", 220)
    sets = r[r.rule.isin(["symdiff", "f1"])]
    print("\nSET TEMPLATES: mean F1 (and mean symmetric difference) by template, model and policy/rule")
    t = sets.groupby(["template", "model", "policy", "rule"])[["f1", "symdiff"]].mean().round(3)
    print(t.unstack(["policy", "rule"]).to_string())
    c = r[r.rule == "count"].groupby(["model", "policy"]).rel_err.mean().round(3)
    print("\nT6 COUNT per make: mean relative error\n", c.unstack().to_string())
    k = r[r.rule == "p@10"].groupby(["model", "policy"]).p_at_10.mean().round(3)
    print("\nT8 TOP-10 vehicles: precision@10\n", k.unstack().to_string())


if __name__ == "__main__":
    main()
