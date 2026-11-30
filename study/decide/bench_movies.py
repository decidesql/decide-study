"""Build the Movies domain of the benchmark from the Rotten Tomatoes data behind SemBench's Movie scenario.

    python -m decide.bench_movies            # writes data/bench/movies.duckdb

Source: movie.zip (rotten_tomatoes_movies.csv, rotten_tomatoes_movie_reviews.csv) as cached by duckdb-sage
under ~/.cache/sage-workloads/sembench-movie. Check the upstream licence before redistributing.

Tables:
    movie(mid, title, year, rating, director, runtime, reviews)
    movie_genre(mid, genre)                     -- multi-valued
    review(rid, mid, critic, publication, top_critic, date, text, g_positive, original_score, g_score5)
    tier_s(mid), tier_m(mid)
g_positive is the critic's own fresh/rotten verdict (scoreSentiment); g_score5 is the critic's original score
normalized to five levels where it parses ("3/5", "7.5/10", "B+"), NULL otherwise.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ARCHIVE = Path(__file__).resolve().parents[2] / "downloads" / "sembench-movie/movie.zip"
OUT = Path(__file__).resolve().parents[1] / "data" / "bench" / "movies.duckdb"
SEED = 20261107
TIERS = {"s": 500, "m": 5000}
LETTER = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1, "F": 1}
FRACTION = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")


def score5(raw) -> float | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip().upper()
    m = FRACTION.match(s)
    if m:
        x, y = float(m.group(1)), float(m.group(2))
        if y <= 0 or x > y:
            return None
        return float(min(5, max(1, int(np.ceil(5 * x / y))))) if x > 0 else 1.0
    if s and s[0] in LETTER and len(s) <= 2 and (len(s) == 1 or s[1] in "+-"):
        return float(LETTER[s[0]])
    return None


def build() -> None:
    z = zipfile.ZipFile(ARCHIVE)
    m = pd.read_csv(z.open("rotten_tomatoes_movies.csv"), encoding="latin-1")
    r = pd.read_csv(z.open("rotten_tomatoes_movie_reviews.csv"),
                    usecols=["id", "reviewId", "creationDate", "criticName", "isTopCritic", "originalScore",
                             "publicatioName", "reviewText", "scoreSentiment"])
    r = r[r.reviewText.notna() & (r.reviewText.str.len() >= 30) & r.scoreSentiment.isin(["POSITIVE", "NEGATIVE"])]
    r = r.drop_duplicates("reviewId")
    m = m[m.id.isin(r.id)].drop_duplicates("id")
    m["year"] = pd.to_datetime(m.releaseDateTheaters.fillna(m.releaseDateStreaming), errors="coerce").dt.year
    counts = r.groupby("id").size().rename("reviews")
    m = m.merge(counts, left_on="id", right_index=True)
    m = m.sort_values("id").reset_index(drop=True)
    m["mid"] = np.arange(len(m))
    r = r.merge(m[["id", "mid"]], on="id")
    r["g_positive"] = r.scoreSentiment == "POSITIVE"
    r["g_score5"] = r.originalScore.map(score5)
    genres = (m[["mid", "genre"]].dropna().assign(genre=lambda d: d.genre.str.split(r",\s*"))
              .explode("genre"))
    rng = np.random.default_rng(SEED)
    strata = pd.qcut(m.reviews.rank(method="first"), 5, labels=False)
    ranks = pd.Series(np.empty(len(m)), index=m.index)
    for s in range(5):
        idx = rng.permutation(m.index[strata == s])
        ranks[idx] = np.arange(len(idx)) * 5 + s
    m["tier_rank"] = ranks.values
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    con = duckdb.connect(str(OUT))
    con.register("m_df", m)
    con.register("r_df", r)
    con.register("g_df", genres)
    con.execute("""CREATE TABLE movie AS SELECT mid, title, year, rating, director, runtimeMinutes AS runtime,
                   reviews, tier_rank FROM m_df""")
    con.execute("CREATE TABLE movie_genre AS SELECT mid, genre FROM g_df")
    con.execute("""CREATE TABLE review AS SELECT reviewId AS rid, mid, criticName AS critic,
                   publicatioName AS publication, isTopCritic AS top_critic, creationDate AS date,
                   reviewText AS text, g_positive, originalScore AS original_score, g_score5 FROM r_df""")
    for t, k in TIERS.items():
        con.execute(f"CREATE TABLE tier_{t} AS SELECT mid FROM movie ORDER BY tier_rank LIMIT {k}")
    for t in TIERS:
        print(t, con.execute(f"""SELECT count(DISTINCT mid), count(*), avg(g_positive::int), avg((g_score5 IS NOT NULL)::int),
                                 count(DISTINCT critic) FROM review JOIN tier_{t} USING (mid)""").fetchone())
    print("all", con.execute("SELECT count(*), count(DISTINCT mid), count(DISTINCT critic) FROM review").fetchone())
    con.close()
    print("wrote", OUT)


if __name__ == "__main__":
    build()
