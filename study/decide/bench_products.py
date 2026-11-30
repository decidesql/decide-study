"""Build the Products domain of the benchmark from Amazon Reviews 2023 (Electronics).

    python -m decide.bench_products          # writes data/bench/products.duckdb

Source: the first 250,000 lines of Amazon Reviews 2023 `Electronics.jsonl` (McAuley Lab, UCSD), as cached by semviews
in data/raw/electronics_head250k.jsonl. The file is ordered by user, so each user's history is complete, while
products carry only the reviews of those users. The dataset is released for research use; check its terms before
redistributing the text.

Tables:
    product(pid, parent_asin, reviews, tier_rank)
    user(uid, user_id, reviews)
    review(rid, pid, uid, asin, verified, helpful_votes, date, rating, title, body, text,
           g_positive, g_negative, g_stars)
    tier_s(pid), tier_m(pid)

The decided text is `text`: the reviewer's title and body. Titles that Amazon generated from the rating ("Five Stars",
"One Star", ...) are dropped, so the rating is not in the text. g_positive is rating >= 4, g_negative is rating <= 2 and
g_stars is the rating (1-5), all entered by the reviewer. Tiers sample products with at least three reviews,
stratified by review count into five strata as in the other domains.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SOURCE = Path(__file__).resolve().parents[2] / "downloads" / "electronics_head250k.jsonl"
OUT = Path(__file__).resolve().parents[1] / "data" / "bench" / "products.duckdb"
SEED = 20261108
MIN_REVIEWS = 3
TIERS = {"s": 1250, "m": 7500}
AUTO_TITLE = re.compile(r"^\s*(one|two|three|four|five)\s+stars?\s*$", re.I)
TAGS = re.compile(r"<br\s*/?>", re.I)


def clean(s) -> str:
    if not isinstance(s, str):
        return ""
    return re.sub(r"[ \t]+", " ", TAGS.sub("\n", s)).strip()


def build() -> None:
    con = duckdb.connect()
    r = con.execute(f"""SELECT parent_asin, asin, user_id, timestamp, rating, title, text AS body, helpful_vote,
                               verified_purchase FROM read_json_auto('{SOURCE}')""").df()
    con.close()
    r["title"] = r.title.map(clean).map(lambda t: "" if AUTO_TITLE.match(t) else t)
    r["body"] = r.body.map(clean)
    r["text"] = [f"{t}\n{b}" if t else b for t, b in zip(r.title, r.body)]
    r = r[r.text.str.len() >= 30].drop_duplicates(["user_id", "asin", "timestamp", "body"])
    r = r[r.rating.isin([1.0, 2.0, 3.0, 4.0, 5.0])]
    counts = r.groupby("parent_asin").size().rename("reviews")
    p = counts.reset_index().sort_values("parent_asin").reset_index(drop=True)
    p["pid"] = np.arange(len(p))
    u = r.groupby("user_id").size().rename("reviews").reset_index().sort_values("user_id").reset_index(drop=True)
    u["uid"] = np.arange(len(u))
    r = r.merge(p[["parent_asin", "pid"]], on="parent_asin").merge(u[["user_id", "uid"]], on="user_id")
    r = r.sort_values(["pid", "uid", "timestamp"]).reset_index(drop=True)
    r["rid"] = np.arange(len(r))
    r["g_stars"] = r.rating.astype(int)
    r["g_positive"] = r.g_stars >= 4
    r["g_negative"] = r.g_stars <= 2
    r["date"] = pd.to_datetime(r.timestamp, unit="ms")

    rng = np.random.default_rng(SEED)
    elig = p[p.reviews >= MIN_REVIEWS]
    strata = pd.qcut(elig.reviews.rank(method="first"), 5, labels=False)
    ranks = pd.Series(np.inf, index=p.index)
    for s in range(5):
        idx = rng.permutation(elig.index[strata == s])
        ranks[idx] = np.arange(len(idx)) * 5 + s
    p["tier_rank"] = ranks.values

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    con = duckdb.connect(str(OUT))
    con.register("p_df", p)
    con.register("u_df", u)
    con.register("r_df", r)
    con.execute("CREATE TABLE product AS SELECT pid, parent_asin, reviews, tier_rank FROM p_df")
    con.execute("CREATE TABLE \"user\" AS SELECT uid, user_id, reviews FROM u_df")
    con.execute("""CREATE TABLE review AS SELECT rid, pid, uid, asin, verified_purchase AS verified,
                   helpful_vote AS helpful_votes, date, g_stars AS rating, title, body, text, g_positive, g_negative,
                   g_stars FROM r_df""")
    for t, k in TIERS.items():
        con.execute(f"""CREATE TABLE tier_{t} AS SELECT pid FROM product WHERE isfinite(tier_rank)
                        ORDER BY tier_rank LIMIT {k}""")
    for t in TIERS:
        print(t, con.execute(f"""SELECT count(DISTINCT pid), count(*), avg(g_positive::int), avg(g_negative::int),
                                 avg(verified::int), count(DISTINCT uid), max(c) FROM review JOIN tier_{t} USING (pid)
                                 JOIN (SELECT pid, count(*) c FROM review GROUP BY pid) USING (pid)""").fetchone())
    print("all", con.execute("SELECT count(*), count(DISTINCT pid), count(DISTINCT uid) FROM review").fetchone())
    con.close()
    print("wrote", OUT)


RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
ATOMS = ["positive", "negative"]


def load(tier: str = "s"):
    """The tier's reviews (indexed by rid as a string) and the recorded decision-model tapes: model -> DataFrame of
    P(yes) for positive and negative, aligned with the reviews. Models with under 98% of the decisions are skipped."""
    con = duckdb.connect(str(OUT), read_only=True)
    rev = con.execute(f"""SELECT rid, pid, uid, verified, helpful_votes, g_positive, g_negative, g_stars FROM review
                          JOIN tier_{tier} USING (pid) ORDER BY rid""").df()
    con.close()
    rev["rid"] = rev.rid.astype(str)
    tapes = {}
    for mdir in (RAW / f"products_{tier}_reviews").glob("*"):
        files = list((mdir / "packed").glob("shard-*.parquet"))
        if not files:
            continue
        d = pd.concat([pd.read_parquet(f) for f in files])
        d = d[d.error.isna() & d.qid.isin(ATOMS)].drop_duplicates(["item_id", "qid"], keep="last")
        t = d.pivot(index="item_id", columns="qid", values="p")
        if len(t) < 0.98 * len(rev) or not set(ATOMS) <= set(t.columns):
            print(f"skipping {mdir.name}: {len(t)} of {len(rev)} reviews answered")
            continue
        tapes[mdir.name] = t.reindex(rev.rid)[ATOMS]
    return rev.set_index("rid"), tapes


if __name__ == "__main__":
    build()
