"""Deciding late against deciding early on the Movies benchmark (Rotten Tomatoes, tier S), from recorded
decisions. The atom is `positive` (the critic's fresh/rotten verdict); `negative` is its complement.

    python -m decide.late_vs_early_movies [--labels 200] [--reps 3]

Templates (answers in parentheses):
    M2   movies with >= 1 negative top-critic review         (movies)   OR over a varying fan-out
    M3   movies with a positive and a negative review         (movies)   AND of ORs over complements
    M4   movies with no negative top-critic review            (movies)   negation (a product over reviews)
    M5   genres with >= 1 negative review by a frequent critic (genres)  events shared between answers
    M6   number of positive reviews per genre                 (genres)   aggregate
    M7   movies with >= k negative reviews                    (movies)   HAVING
    M8   top 10 movies by number of positive reviews          (movies)   ranking
    M10  pairs of reviews of one movie with opposite verdicts (pairs)    SemBench Movie Q7, shared events
Policies are those of late_vs_early (early_05, early_tuned, early_oracle, late_raw, late_recal).
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .late_vs_early import RAW, decide_f1, decide_symdiff, policy_values, poisson_binomial_tail, set_scores
from .tasks import MOVIES_DB

OUT = Path(__file__).resolve().parents[1] / "results" / "late_vs_early"


def load(tier: str = "s"):
    con = duckdb.connect(str(MOVIES_DB), read_only=True)
    rev = con.execute(f"""SELECT rid, mid, critic, top_critic, g_positive FROM review JOIN tier_{tier} USING (mid)
                          ORDER BY rid""").df()
    genres = con.execute(f"SELECT mid, genre FROM movie_genre JOIN tier_{tier} USING (mid)").df()
    con.close()
    rev["rid"] = rev.rid.astype(str)
    tapes = {}
    for mdir in (RAW / f"movies_{tier}_reviews").glob("*"):
        files = list((mdir / "packed").glob("shard-*.parquet"))
        if not files:
            continue
        d = pd.concat([pd.read_parquet(f) for f in files])
        d = d[(d.error.isna()) & (d.qid == "positive")].drop_duplicates("item_id", keep="last")
        if len(d) < 0.98 * len(rev):
            print(f"skipping {mdir.name}: {len(d)} of {len(rev)} reviews answered")
            continue
        tapes[mdir.name] = d.set_index("item_id").p.reindex(rev.rid)
    return rev.set_index("rid"), genres, tapes


def queries(rev: pd.DataFrame, genres: pd.DataFrame, pos: pd.Series, k_neg: int, critics: list[str]) -> dict:
    """pos: probability (late) or 0/1 value (early) that each review is positive, indexed by rid."""
    neg = 1 - pos
    mid, top = rev.mid, rev.top_critic.astype(bool)
    out = {}
    tneg = neg[top]
    out["M2"] = ("set", 1 - (1 - tneg).groupby(mid[top]).prod())
    all_pos = pos.groupby(mid).prod()
    all_neg = neg.groupby(mid).prod()
    out["M3"] = ("set", (1 - all_pos - all_neg).clip(lower=0))
    m4 = (1 - tneg).groupby(mid[top]).prod()
    out["M4"] = ("set", m4)
    rg = rev[["mid", "critic"]].reset_index().merge(genres, on="mid")
    for c in critics:
        sub = rg[rg.critic == c]
        if len(sub):
            v = neg.reindex(sub.rid).values
            out[f"M5|{c}"] = ("set", 1 - pd.Series(1 - v).groupby(sub.genre.values).prod())
    gv = pos.reindex(rg.rid).values
    out["M6"] = ("count", pd.Series(gv).groupby(rg.genre.values).sum())
    out[f"M8"] = ("rank", pos.groupby(mid).sum())
    out[f"M7|k={k_neg}"] = ("tail", neg.groupby(mid))
    # M10: pairs of reviews of the same movie with opposite verdicts (movies with at most 25 reviews)
    small = rev.groupby("mid").filter(lambda g: len(g) <= 25)
    pairs = {}
    for m, g in small.groupby("mid"):
        ids = list(g.index)
        for a, b in itertools.combinations(ids, 2):
            pa, pb = pos[a], pos[b]
            pairs[f"{a}|{b}"] = pa * (1 - pb) + (1 - pa) * pb
    out["M10"] = ("set", pd.Series(pairs))
    return out


def evaluate(rev, genres, tapes, n_labels: int, reps: int) -> pd.DataFrame:
    gold = rev[["g_positive"]].astype(int).rename(columns={"g_positive": "positive"})
    critics = list(rev[rev.top_critic.astype(bool)].critic.value_counts().index[:5])
    k_neg = max(2, int(np.percentile((1 - gold.positive).groupby(rev.mid).sum(), 90)))
    truth = queries(rev, genres, gold.positive.astype(float), k_neg, critics)
    rng = np.random.default_rng(20261107)
    rows = []
    for model, p in tapes.items():
        P = pd.DataFrame({"positive": p.values}, index=rev.index)
        for rep in range(reps):
            vals = policy_values(P, gold, ["positive"], n_labels, rng)
            for pol, V in vals.items():
                prob = pol.startswith("late")
                res = queries(rev, genres, V.positive, k_neg, critics)
                for qid, (kind, s) in res.items():
                    tkind, t = truth[qid]
                    base = {"model": model, "rep": rep, "policy": pol, "query": qid, "template": qid.split("|")[0]}
                    if kind == "tail":
                        tset = set(t.sum().index[t.sum().values >= k_neg])
                        if prob:
                            sp = s.apply(lambda x: poisson_binomial_tail(x.values, k_neg))
                        else:
                            sp = (s.sum() >= k_neg).astype(float)
                        kind, s = "set", sp
                    elif kind == "set":
                        tset = set(t.index[t.values > 0.5])
                    if kind == "set":
                        rows.append({**base, "rule": "symdiff", **set_scores(decide_symdiff(s), tset)})
                        if prob:
                            rows.append({**base, "rule": "f1", **set_scores(decide_f1(s), tset)})
                    elif kind == "count":
                        tt = t.reindex(s.index).fillna(0)
                        mask = tt > 0
                        rows.append({**base, "rule": "count", "rel_err": float((np.abs(s - tt)[mask] / tt[mask]).mean())})
                    else:
                        top_t = set(t.sort_values(ascending=False, kind="stable").index[:10])
                        top_s = set(s.sort_values(ascending=False, kind="stable").index[:10])
                        rows.append({**base, "rule": "p@10", "p_at_10": len(top_t & top_s) / 10})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=int, default=200)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    rev, genres, tapes = load()
    if not tapes:
        raise SystemExit("no complete movies tapes yet")
    r = evaluate(rev, genres, tapes, args.labels, args.reps)
    OUT.mkdir(parents=True, exist_ok=True)
    r.to_csv(OUT / f"movies_s_labels{args.labels}.csv", index=False)
    pd.set_option("display.width", 240)
    sets = r[r.rule.isin(["symdiff", "f1"])]
    print("\nSET TEMPLATES: mean F1 and mean symmetric difference")
    print(sets.groupby(["template", "model", "policy", "rule"])[["f1", "symdiff"]].mean().round(3)
          .unstack(["policy", "rule"]).to_string())
    print("\nM6 positive reviews per genre: mean relative error\n",
          r[r.rule == "count"].groupby(["model", "policy"]).rel_err.mean().round(3).unstack().to_string())
    print("\nM8 top-10 movies: precision@10\n",
          r[r.rule == "p@10"].groupby(["model", "policy"]).p_at_10.mean().round(3).unstack().to_string())


if __name__ == "__main__":
    main()
