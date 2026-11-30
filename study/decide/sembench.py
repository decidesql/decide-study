"""E4: SemBench's text queries in DecideSQL, against SemBench's human gold.

    python -m decide.sembench --engine elephant-1 --part movie cars      # a decision model, one question per request
    python -m decide.sembench --engine pplx-decider-v1.2 --part pairwise # Q5-Q7 with one decision per pair of reviews
    python -m decide.sembench --engine llm-logprob:llama-3.1-405b-instruct-fp8 --part movie
    python -m decide.sembench --report                                   # tables from results/sembench/

Queries (SemBench c814e38; Movie at sf 2000, the SemBench paper's base scale; Cars at sf 19,672), run as SQL over
DuckDB tables in DecideSQL:
    Movie Q1, Q2   five (clearly) positive reviews, of any movie / of taken_3
    Movie Q3, Q4   count and ratio of positive taken_3 reviews
    Movie Q8       positive and negative counts of taken_3 reviews
    Movie Q5, Q6   ten pairs of ant-man reviews with the same / opposite sentiment
    Movie Q7       all pairs of ant-man reviews with opposite sentiment
    Movie Q9       a 1-5 score per ant-man review (the decision models' score question)
    Cars Q1        cars with a complaint about a crash
    Cars Q4        average age of cars with a complaint about the engine
Q5-Q7 are rewritten: one positivity decision per review, combined per pair (P(same) = p1 p2 + (1 - p1)(1 - p2)),
as factorized engines do. `--part pairwise` decides each pair of texts instead (8,128 pairs per question).

LIMIT queries rank by probability and break ties by a hash of the row (any of the equally confident rows), so a
decider whose probabilities saturate is not judged on one tie order.

Rules per engine:
    raw   the decider's own probability, decided at 0.5 (LIMIT queries rank by probability)
    cal   Platt on 200 stratified labels drawn from DecideBench S texts that are not query inputs (five draws), at 0.5
    exp   expected values under the calibrated probabilities: sum / avg of p for aggregates, P(pair) > 0.5 for Q7,
          p_any per car for Cars Q1, the p-weighted mean age for Cars Q4

Gold is recomputed from SemBench's gold SQL (Movie) and its evaluator's ground-truth code (Cars, on the tables SAGE built
from SemBench's data). Every answer is scored with SemBench's own evaluator methods, and quality is reported as in the
SemBench paper: F1 for retrieval, 1 / (1 + relative error) for aggregates, Spearman's rho for Q9.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
from duckdb.sqltypes import DOUBLE, VARCHAR

from . import metrics as M
from .db import DecideSQL, Store, h

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sembench"
SEMBENCH = Path(__file__).resolve().parents[2] / "downloads" / "SemBench"
CARS = Path(__file__).resolve().parents[2] / "downloads" / "duckdb-sage" / "bench" / "work" / "extra" / "sembench_cars_sf19672"
SAGE_RERUN = Path(__file__).resolve().parents[2] / "downloads" / "duckdb-sage" / "bench"
ANT, TAKEN = "ant_man_and_the_wasp_quantumania", "taken_3"
LABELS, DRAWS, POOL = 200, 5, 1000

# SemBench's predicates, in the decision models' question form (one wording per predicate)
Q = {
    "clear": "Answer yes if the movie review is clearly positive, and no otherwise.",
    "pos": "Answer yes if the movie review is positive, and no otherwise.",
    "same": "Answer yes if these two movie reviews express the same sentiment (both positive or both negative), "
            "and no otherwise.",
    "opp": "Answer yes if these two movie reviews express opposite sentiments (one positive and the other "
           "negative), and no otherwise.",
    "crash": "Answer yes if, according to this vehicle complaint, the car was in a crash, accident or collision, "
             "and no otherwise.",
    "engine": "Answer yes if, according to this vehicle complaint, the car has a problem with the engine or with "
              "something connected to the engine, and no otherwise.",
}
SCORE_Q = {"type": "score", "instructions": "Score from 1 to 5 how much the reviewer liked the movie.",
           "criteria": ["1: Very negative. Strong negative sentiment, indicating high dissatisfaction, frustration, "
                        "or anger.",
                        "2: Negative. Noticeably negative sentiment, indicating some level of dissatisfaction but "
                        "without strong anger or frustration.",
                        "3: Neutral. Expresses no clear positive or negative sentiment. May be factual or descriptive "
                        "without emotional language.",
                        "4: Positive. Noticeably positive sentiment, indicating general satisfaction.",
                        "5: Very positive. Strong positive sentiment, indicating high satisfaction."]}

# SemBench paper (arXiv 2511.01716v2), Table 4(a) Movie sf 2000 and 4(e) Cars sf 19,672, gemini-2.5-flash, mean of
# 5 runs: (cost USD, quality, latency s). Quality on the paper's scale. ThalamusDB has no Q9.
PUBLISHED = {
    "Q1": {"LOTUS": (0.09, 1.00, 33.1), "Palimpzest": (0.001, 1.00, 3.8), "ThalamusDB": (0.0004, 0.95, 4.2),
           "BigQuery": (0.05, 1.00, 26.3)},
    "Q2": {"LOTUS": (0.01, 1.00, 2.1), "Palimpzest": (0.01, 1.00, 29.7), "ThalamusDB": (0.002, 0.92, 1.9),
           "BigQuery": (0.003, 1.00, 9.5)},
    "Q3": {"LOTUS": (0.005, 0.64, 2.1), "Palimpzest": (0.01, 0.64, 4.6), "ThalamusDB": (0.002, 0.74, 3.1),
           "BigQuery": (0.003, 0.64, 11.0)},
    "Q4": {"LOTUS": (0.005, 0.64, 2.8), "Palimpzest": (0.02, 0.74, 4.4), "ThalamusDB": (0.002, 0.74, 3.8),
           "BigQuery": (0.003, 0.64, 11.4)},
    "Q5": {"LOTUS": (2.38, 0.59, 536.5), "Palimpzest": (0.01, 0.39, 1.9), "ThalamusDB": (0.001, 1.00, 2.3),
           "BigQuery": (1.01, 0.89, 54.5)},
    "Q6": {"LOTUS": (1.81, 0.67, 432.4), "Palimpzest": (0.01, 0.83, 2.3), "ThalamusDB": (0.0009, 0.84, 1.7),
           "BigQuery": (1.00, 0.69, 54.5)},
    "Q7": {"LOTUS": (1.81, 0.21, 431.8), "Palimpzest": (7.72, 0.68, 1056.1), "ThalamusDB": (0.15, 0.57, 636.9),
           "BigQuery": (3.31, 0.70, 198.3)},
    "Q8": {"LOTUS": (0.004, 0.93, 2.3), "Palimpzest": (0.02, 0.86, 4.3), "ThalamusDB": (0.005, 0.83, 6.8),
           "BigQuery": (0.003, 0.76, 10.9)},
    "Q9": {"LOTUS": (0.02, 0.75, 4.9), "Palimpzest": (0.05, 0.78, 5.7), "BigQuery": (0.02, 0.78, 13.3)},
    "Cars Q1": {"LOTUS": (1.74, 0.90, 550.0), "Palimpzest": (2.44, 0.69, 465.6), "ThalamusDB": (1.37, 0.81, 829.7),
                "BigQuery": (1.44, 0.71, 61.7)},
    "Cars Q4": {"LOTUS": (1.71, 0.99, 822.0), "Palimpzest": (2.41, 0.99, 443.6), "ThalamusDB": (1.34, 1.00, 768.8),
                "BigQuery": (1.41, 0.99, 68.7)},
}
SYSTEMS = ["LOTUS", "Palimpzest", "ThalamusDB", "BigQuery"]
MOVIE_QS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "Q9"]
CARS_QS = ["Cars Q1", "Cars Q4"]


def lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


# ------------------------------------------------------------------------------------------------ data and gold


def movie_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = SEMBENCH / "files" / "movie" / "data" / "sf_2000"
    r = pd.read_csv(d / "Reviews.csv")
    r["rn"] = np.arange(len(r))
    return r, pd.read_csv(d / "Movies.csv")


def movie_gold(r: pd.DataFrame, m: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """SemBench's gold SQL on the sf 2000 tables, as its evaluator runs it."""
    con = duckdb.connect()
    con.register("Reviews", r.drop(columns=["rn"]))
    con.register("Movies", m)
    out = {}
    for q in MOVIE_QS:
        sql = (SEMBENCH / "files" / "movie" / "query" / "gold_sql" / f"{q}.sql").read_text().strip()
        out[q] = con.execute(sql).fetchdf()
    con.close()
    return out


def cars_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    p = "x_sembench_cars_sf19672_{}.parquet"
    return (pd.read_parquet(CARS / p.format("cars")), pd.read_parquet(CARS / p.format("complaints")),
            pd.read_parquet(CARS / p.format("gold_complaints")))


def cars_gold(cars, gold) -> dict[str, pd.DataFrame]:
    """SemBench's CarsEvaluator._generate_q1/_q4_ground_truth on the same data."""
    q1 = gold[gold.crash == True][["car_id"]].drop_duplicates()            # noqa: E712
    eng = gold.loc[gold.component_class == "ENGINE", "car_id"]
    q4 = pd.DataFrame({"average_age": [2026 - cars.loc[cars.car_id.isin(eng), "year"].mean()]})
    return {"Cars Q1": q1, "Cars Q4": q4}


def evaluators():
    sys.path.insert(0, str(SEMBENCH / "src"))
    from scenario.cars.evaluation.evaluate import CarsEvaluator
    from scenario.movie.evaluation.evaluate import MovieEvaluator
    return MovieEvaluator.__new__(MovieEvaluator), CarsEvaluator.__new__(CarsEvaluator)


def score(ev_movie, ev_cars, q: str, sys_df: pd.DataFrame, gold: pd.DataFrame) -> dict:
    """SemBench's metric for query q, and the quality the SemBench paper reports for it."""
    with contextlib.redirect_stdout(io.StringIO()):
        if q.startswith("Cars"):
            k = int(q.split("Q")[1])
            m = getattr(ev_cars, f"_evaluate_q{k}")(sys_df.copy(), gold.copy())
        else:
            m = ev_movie._evaluate_single_query(int(q[1:]), sys_df.copy(), gold.copy())
    kind = type(m).__name__
    d = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in vars(m).items()}
    if kind == "QueryMetricRetrieval":
        qual = m.f1_score
    elif kind == "QueryMetricAggregation":
        qual = 1 / (1 + m.relative_error) if np.isfinite(m.relative_error) else 0.0
    else:
        qual = m.spearman_correlation
    return {"metric": kind, "quality": float(qual), "details": json.dumps(d, default=float)}


# ------------------------------------------------------------------------------------------------- deciders


class UsageBackend:
    """DecideSQL's decision-model backend (one question per request), also recording the server's usage."""

    def __init__(self, model: str):
        self.model = model
        self.usage: list[dict] = []

    async def decide(self, texts: list[str], question: str) -> list[float | None]:
        from .client import DecideClient
        q = {"q": {"type": "noul", "instructions": question}}
        async with DecideClient(self.model) as c:
            res = await c.decide_many([{"state": t, "questions": q} for t in texts])
        out = []
        for t, r in zip(texts, res):
            ok = not isinstance(r, Exception) and "q" in r.get("answers", {})
            out.append(float(r["answers"]["q"]["noul"]) if ok else None)
            if ok:
                self.usage.append({"qh": h(question), "ih": h(t), "input_tokens": (r.get("usage") or {}).get(
                    "input_tokens"), "server_ms": r.get("server_ms")})
        return out


class ScoreCache:
    """The decision model's 1-5 score question for Movie Q9, cached by input hash."""

    def __init__(self, model: str):
        self.model = model
        self.path = OUT / "scores" / f"{model}.parquet"
        self.data = {}
        if self.path.exists():
            d = pd.read_parquet(self.path)
            self.data = dict(zip(d.ih, d.score))

    def get(self, texts: list[str]) -> list[float | None]:
        miss = sorted({h(t): t for t in texts if h(t) not in self.data}.items())
        if miss:
            from .client import DecideClient

            async def go():
                async with DecideClient(self.model) as c:
                    return await c.decide_many([{"state": t, "questions": {"s": SCORE_Q}} for _, t in miss])
            res = asyncio.run(go())
            for (i, _), r in zip(miss, res):
                if not isinstance(r, Exception) and "s" in r.get("answers", {}):
                    self.data[i] = float(r["answers"]["s"]["score"])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"ih": list(self.data), "score": list(self.data.values())}).to_parquet(self.path)
        return [self.data.get(h(t)) for t in texts]


class Engine:
    """A DecideSQL instance whose decider is a decision model, or an LLM's logprob answers stored as a tape."""

    def __init__(self, name: str):
        self.name = name
        self.llm = name.split(":", 1)[1] if name.startswith("llm-logprob:") else None
        decider = f"tape:sembench-{self.llm}-logprob" if self.llm else name
        self.db = DecideSQL(":memory:", decider=decider, read_only=False)
        self.usage = None
        if not self.llm:
            self.usage = UsageBackend(name)
            self.db.backend = self.usage
            self.scores = ScoreCache(name)
            self.db.con.create_function("decide_score", self._score_udf, [VARCHAR], DOUBLE, type="arrow",
                                        side_effects=False)
        self.fetch_s = 0.0
        self.fetched = 0

    def _score_udf(self, texts: pa.Array) -> pa.Array:
        t = texts.to_pylist()
        s = np.array([np.nan if x is None else x for x in self.scores.get(t)], float)
        return pa.array(s, mask=np.isnan(s), type=pa.float64())

    def prefetch(self, texts: list[str], key: str, chunk: int = 2000) -> None:
        """Decide every distinct (text, question) pair the queries need, in chunks, before running them."""
        question = Q[key]
        texts = sorted(set(texts))
        known = self.db.store.get(h(question))
        todo = [t for t in texts if h(t) not in known]
        t0 = time.time()
        if self.llm:
            self._llm_fetch(todo, key)
        else:
            for k in range(0, len(todo), chunk):
                self.db.raw(todo[k:k + chunk], question)
                self.db.flush()
                print(f"    {self.name} {key}: {min(k + chunk, len(todo))}/{len(todo)} decided, "
                      f"{time.time() - t0:.0f}s", flush=True)
        self.fetch_s += time.time() - t0
        self.fetched += len(todo)

    def _llm_fetch(self, texts: list[str], key: str) -> None:
        from .llm import LLM
        from .tasks import Suite
        if not texts:
            return
        items = pd.DataFrame({"item_id": [h(t) for t in texts], "state": texts})
        suite = Suite(f"sembench_{key}", {key: {"type": "noul", "instructions": Q[key]}}, items)

        async def go():
            async with LLM(suite, self.llm, "logprob", concurrency=8) as m:
                out = []
                for k in range(0, len(items), 1000):
                    out += await m.ask([(i, key) for i in items.item_id[k:k + 1000]])
                    print(f"    {self.name} {key}: {min(k + 1000, len(items))}/{len(items)} decided", flush=True)
                return out
        res = asyncio.run(go())
        miss = sum(c is None for _, c in res)
        if miss:
            print(f"    {self.name} {key}: {miss} answers unparsed after retries, stored as 0.5", flush=True)
        self.db.store.put(Q[key], items.item_id.tolist(), [0.5 if c is None else c for _, c in res])
        self.db.flush()

    def calibrate(self, key: str, texts: list[str], y: np.ndarray, rng) -> tuple:
        p = np.array([np.nan if x is None else x for x in self.db.raw(texts, Q[key])], float)
        ok = ~np.isnan(p)
        p, y, texts = p[ok], y[ok], [t for t, o in zip(texts, ok) if o]
        idx, w = M._sample(p, LABELS, rng, stratified=True)
        return self.db.calibrate(Q[key], [texts[i] for i in idx], y[idx], weights=w)

    def sql(self, query: str) -> pd.DataFrame:
        return self.db.sql(query).df()


# ------------------------------------------------------------------------------------------------ the queries


def movie_answers(e: Engine, rule: str) -> dict[str, pd.DataFrame]:
    D = "decide_raw" if rule == "raw" else "decide"
    clear, pos = lit(Q["clear"]), lit(Q["pos"])
    out = {}
    out["Q1"] = e.sql(f"""SELECT reviewId FROM (SELECT reviewId, max({D}(reviewText, {clear})) AS p FROM reviews
                          GROUP BY reviewId) ORDER BY p DESC, hash(reviewId) LIMIT 5""")
    out["Q2"] = e.sql(f"""SELECT reviewId FROM (SELECT reviewId, max({D}(reviewText, {pos})) AS p FROM reviews
                          WHERE id = '{TAKEN}' GROUP BY reviewId) ORDER BY p DESC, hash(reviewId) LIMIT 5""")
    t = f"(SELECT {D}(reviewText, {pos}) AS p FROM reviews WHERE id = '{TAKEN}')"
    if rule == "exp":
        out["Q3"] = e.sql(f"SELECT sum(p) AS positive_review_cnt FROM {t}")
        out["Q4"] = e.sql(f"SELECT avg(p) AS positivity_ratio FROM {t}")
        out["Q8"] = e.sql(f"""SELECT 'POSITIVE' AS scoreSentiment, sum(p) AS count FROM {t}
                              UNION ALL SELECT 'NEGATIVE', sum(1 - p) FROM {t}""")
    else:
        out["Q3"] = e.sql(f"SELECT count(*) FILTER (WHERE p >= 0.5) AS positive_review_cnt FROM {t}")
        out["Q4"] = e.sql(f"SELECT avg((p >= 0.5)::DOUBLE) AS positivity_ratio FROM {t}")
        out["Q8"] = e.sql(f"""SELECT CASE WHEN p >= 0.5 THEN 'POSITIVE' ELSE 'NEGATIVE' END AS scoreSentiment,
                              count(*) AS count FROM {t} GROUP BY 1""")
    d = f"""WITH d AS (SELECT DISTINCT id, reviewId, {D}(reviewText, {pos}) AS p FROM reviews WHERE id = '{ANT}'),
            pr AS (SELECT a.id, a.reviewId AS reviewId1, b.reviewId AS reviewId2, a.p AS p1, b.p AS p2,
                          a.p * b.p + (1 - a.p) * (1 - b.p) AS p_same
                   FROM d a JOIN d b ON a.id = b.id AND a.reviewId < b.reviewId)"""
    if rule == "exp":
        out["Q5"] = e.sql(f"{d} SELECT id, reviewId1, reviewId2 FROM pr ORDER BY p_same DESC, hash(reviewId1, reviewId2) LIMIT 10")
        out["Q6"] = e.sql(f"{d} SELECT id, reviewId1, reviewId2 FROM pr ORDER BY p_same, hash(reviewId1, reviewId2) LIMIT 10")
        out["Q7"] = e.sql(f"{d} SELECT id, reviewId1, reviewId2 FROM pr WHERE p_same < 0.5")
    else:
        out["Q5"] = e.sql(f"""{d} SELECT id, reviewId1, reviewId2 FROM pr WHERE (p1 >= 0.5) = (p2 >= 0.5)
                              ORDER BY p_same DESC, hash(reviewId1, reviewId2) LIMIT 10""")
        out["Q6"] = e.sql(f"""{d} SELECT id, reviewId1, reviewId2 FROM pr WHERE (p1 >= 0.5) <> (p2 >= 0.5)
                              ORDER BY p_same, hash(reviewId1, reviewId2) LIMIT 10""")
        out["Q7"] = e.sql(f"{d} SELECT id, reviewId1, reviewId2 FROM pr WHERE (p1 >= 0.5) <> (p2 >= 0.5)")
    if rule == "raw":
        if e.llm:     # no score question for an LLM's logprob answers: rank by P(positive)
            out["Q9"] = e.sql(f"""SELECT DISTINCT reviewId, decide_raw(reviewText, {pos}) AS reviewScore
                                  FROM reviews WHERE id = '{ANT}'""")
        else:
            out["Q9"] = e.sql(f"""SELECT DISTINCT reviewId, decide_score(reviewText) AS reviewScore
                                  FROM reviews WHERE id = '{ANT}'""")
            out["Q9 by P(positive)"] = e.sql(f"""SELECT DISTINCT reviewId, decide_raw(reviewText, {pos}) AS reviewScore
                                               FROM reviews WHERE id = '{ANT}'""")
    return out


def pairwise_answers(e: Engine) -> dict[str, pd.DataFrame]:
    same, opp = lit(Q["same"]), lit(Q["opp"])
    d = f"""WITH r AS (SELECT DISTINCT id, reviewId, reviewText FROM reviews WHERE id = '{ANT}'),
            pr AS (SELECT a.id, a.reviewId AS reviewId1, b.reviewId AS reviewId2,
                          decide_raw('Review 1: ' || a.reviewText || chr(10) || chr(10) || 'Review 2: ' || b.reviewText,
                                     {{q}}) AS p
                   FROM r a JOIN r b ON a.id = b.id AND a.reviewId < b.reviewId)"""
    return {
        "Q5": e.sql(d.format(q=same) + " SELECT id, reviewId1, reviewId2 FROM pr WHERE p >= 0.5 "
                                        "ORDER BY p DESC, hash(reviewId1, reviewId2) LIMIT 10"),
        "Q6": e.sql(d.format(q=opp) + " SELECT id, reviewId1, reviewId2 FROM pr WHERE p >= 0.5 "
                                       "ORDER BY p DESC, hash(reviewId1, reviewId2) LIMIT 10"),
        "Q7": e.sql(d.format(q=opp) + " SELECT id, reviewId1, reviewId2 FROM pr WHERE p >= 0.5"),
    }


def cars_answers(e: Engine, rule: str) -> dict[str, pd.DataFrame]:
    D = "decide_raw" if rule == "raw" else "decide"
    crash, engine = lit(Q["crash"]), lit(Q["engine"])
    out = {}
    if rule == "exp":
        out["Cars Q1"] = e.sql(f"""SELECT car_id FROM complaints GROUP BY car_id
                                   HAVING p_any({D}(summary, {crash})) > 0.5""")
        out["Cars Q4"] = e.sql(f"""SELECT 2026 - sum(p * year) / sum(p) AS average_age FROM
                                   (SELECT c.year, {D}(s.summary, {engine}) AS p
                                    FROM cars c JOIN complaints s ON c.car_id = s.car_id)""")
    else:
        out["Cars Q1"] = e.sql(f"SELECT DISTINCT car_id FROM complaints WHERE {D}(summary, {crash}) >= 0.5")
        out["Cars Q4"] = e.sql(f"""SELECT 2026 - avg(c.year) AS average_age FROM cars c
                                   JOIN complaints s ON c.car_id = s.car_id WHERE {D}(s.summary, {engine}) >= 0.5""")
    return out


# --------------------------------------------------------------------------------------- calibration pools


def movie_pool(exclude: set[str], rng) -> tuple[list[str], np.ndarray]:
    from .tasks import SUITES
    s = SUITES["movies_s_reviews"](10 ** 7)
    it = s.items[~s.items.state.map(h).isin(exclude)]
    it = it.iloc[rng.permutation(len(it))[:POOL]]
    return it.state.astype(str).tolist(), np.array([s.gold[(i, "positive")] for i in it.item_id])


def vehicle_pool(exclude: set[str], rng) -> tuple[list[str], np.ndarray, np.ndarray]:
    from .tasks import SUITES
    s = SUITES["nhtsa_s_atoms"](10 ** 7)
    it = s.items[~s.items.state.map(h).isin(exclude)]
    it = it.iloc[rng.permutation(len(it))[:POOL]]
    crash = np.array([s.gold[(i, "crash")] for i in it.item_id])
    engine = np.array([int(isinstance(c, (list, np.ndarray)) and "ENGINE" in list(c)) for c in it.components])
    return it.state.astype(str).tolist(), crash, engine


# ---------------------------------------------------------------------------------------------------- running


def needs_movie(r: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """The (question, texts) decisions each Movie query needs, for prefetching and for its cost."""
    taken = r[r.id == TAKEN].reviewText.astype(str).tolist()
    ant = r[r.id == ANT].reviewText.astype(str).tolist()
    return {"Q1": {"clear": r.reviewText.astype(str).tolist()}, "Q2": {"pos": taken}, "Q3": {"pos": taken},
            "Q4": {"pos": taken}, "Q8": {"pos": taken}, "Q5": {"pos": ant}, "Q6": {"pos": ant}, "Q7": {"pos": ant},
            "Q9": {"score": ant}}


def throughput(e: Engine, part: str) -> float:
    """Decisions per second when the store was cold, measured on the run that fetched them (kept across reruns)."""
    path = OUT / "throughput.json"
    d = json.loads(path.read_text()) if path.exists() else {}
    key = f"{e.name}|{part}"
    if e.fetched >= 100 and e.fetch_s > 0:
        d[key] = e.fetched / e.fetch_s
        path.write_text(json.dumps(d, indent=1))
    return d.get(key, float("nan"))


def cost_rows(e: Engine, needs: dict, part: str) -> list[dict]:
    rows = []
    usage = None
    if e.usage is not None:
        upath = OUT / "usage" / f"{e.name}.parquet"
        upath.parent.mkdir(parents=True, exist_ok=True)
        parts = ([pd.read_parquet(upath)] if upath.exists() else []) + (
            [pd.DataFrame(e.usage.usage)] if e.usage.usage else [])
        if parts:
            usage = pd.concat(parts).drop_duplicates(["qh", "ih"], keep="last")
            usage.to_parquet(upath)
            tok = {(a, b): t for a, b, t in zip(usage.qh, usage.ih, usage.input_tokens)}
    llm_tok = {}
    if e.llm:
        for key in Q:
            path = ROOT / "results" / "llm" / e.llm / "logprob" / f"sembench_{key}.jsonl"
            if path.exists():
                for line in path.read_text().splitlines():
                    x = json.loads(line)
                    llm_tok[(h(Q[key]), x["item_id"])] = (x.get("prompt_tokens") or 0, x.get("completion_tokens") or 0)
    rate = throughput(e, part)
    for q, need in needs.items():
        n = tin = tout = 0
        for key, texts in need.items():
            ihs = {h(t) for t in texts}
            n += len(ihs)
            qh = h(Q[key]) if key in Q else None
            for i in ihs:
                if usage is not None and qh:
                    tin += tok.get((qh, i)) or 0
                if e.llm and qh:
                    a, b = llm_tok.get((qh, i), (0, 0))
                    tin, tout = tin + a, tout + b
        rows.append({"engine": e.name, "query": q, "decisions": n, "input_tokens": tin, "output_tokens": tout,
                     "decisions_per_s": rate, "est_latency_s": n / rate if rate == rate else float("nan")})
    return rows


def run(engine: str, parts: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261108)
    ev_m, ev_c = evaluators()
    e = Engine(engine)
    rows, costs = [], []
    if "movie" in parts or "pairwise" in parts:
        r, m = movie_tables()
        e.db.con.register("reviews_df", r)
        e.db.con.execute("CREATE TABLE reviews AS SELECT * FROM reviews_df ORDER BY rn")
        gold = movie_gold(r, m)
    if "movie" in parts:
        needs = needs_movie(r)
        for key in ["clear", "pos"]:
            e.prefetch(sorted({t for n in needs.values() for t in n.get(key, [])}), key)
        pool_t, pool_y = movie_pool(set(r.reviewText.astype(str).map(h)), np.random.default_rng(1))
        for key in ["clear", "pos"]:
            e.prefetch(pool_t, key)
        if not e.llm:
            e.scores.get(r[r.id == ANT].reviewText.astype(str).tolist())
        for rule in ["raw", "cal", "exp"]:
            for draw in range(DRAWS if rule != "raw" else 1):
                if rule != "raw":
                    for key in ["clear", "pos"]:
                        e.calibrate(key, pool_t, pool_y, np.random.default_rng(100 + draw))
                for q, df in movie_answers(e, rule).items():
                    g = gold["Q9" if q.startswith("Q9") else q]
                    rows.append({"engine": engine, "query": q, "rule": rule, "draw": draw,
                                 **score(ev_m, ev_c, "Q9" if q.startswith("Q9") else q, df, g),
                                 "answer": df.head(20).to_json(orient="values")})
        costs += cost_rows(e, needs, "movie")
    if "pairwise" in parts:
        t0, c0 = time.time(), e.db.calls
        ans = pairwise_answers(e)
        e.db.flush()
        for q, df in ans.items():
            rows.append({"engine": engine, "query": q, "rule": "pairwise", "draw": 0,
                         **score(ev_m, ev_c, q, df, gold[q]), "answer": df.head(20).to_json(orient="values")})
        if e.db.calls - c0 >= 100:          # a rerun from the store keeps the cost of the run that fetched
            costs.append({"engine": engine, "query": "Q5-Q7 pairwise", "decisions": e.db.calls - c0,
                          "input_tokens": None, "output_tokens": 0,
                          "decisions_per_s": (e.db.calls - c0) / max(1e-9, time.time() - t0),
                          "est_latency_s": time.time() - t0})
    if "cars" in parts:
        cars, comp, cgold = cars_tables()
        e.db.con.register("cars_df", cars)
        e.db.con.register("comp_df", comp)
        e.db.con.execute("CREATE TABLE cars AS SELECT * FROM cars_df")
        e.db.con.execute("CREATE TABLE complaints AS SELECT * FROM comp_df")
        gold_c = cars_gold(cars, cgold)
        texts = comp.summary.astype(str).tolist()
        for key in ["crash", "engine"]:
            e.prefetch(texts, key)
        pool_t, pool_c, pool_e = vehicle_pool(set(comp.summary.astype(str).map(h)), np.random.default_rng(2))
        for key in ["crash", "engine"]:
            e.prefetch(pool_t, key)
        for rule in ["raw", "cal", "exp"]:
            for draw in range(DRAWS if rule != "raw" else 1):
                if rule != "raw":
                    e.calibrate("crash", pool_t, pool_c, np.random.default_rng(200 + draw))
                    e.calibrate("engine", pool_t, pool_e, np.random.default_rng(300 + draw))
                for q, df in cars_answers(e, rule).items():
                    rows.append({"engine": engine, "query": q, "rule": rule, "draw": draw,
                                 **score(ev_m, ev_c, q, df, gold_c[q]), "answer": df.head(20).to_json(orient="values")})
        costs += cost_rows(e, {"Cars Q1": {"crash": texts}, "Cars Q4": {"engine": texts}}, "cars")
    e.db.flush()
    tag = engine.replace(":", "_") + "_" + "_".join(parts)
    pd.DataFrame(rows).to_csv(OUT / f"answers_{tag}.csv", index=False)
    if costs:
        pd.DataFrame(costs).to_csv(OUT / f"cost_{tag}.csv", index=False)
    D = pd.DataFrame(rows)
    print(D.groupby(["query", "rule"]).quality.mean().unstack("rule").round(3).to_string())
    print(pd.DataFrame(costs).to_string())


# ----------------------------------------------------------------------------------------------------- report


def sage_rerun() -> pd.DataFrame:
    """SAGE's re-run of the baselines (gpt-oss-120b, SAGE's sf 1000 snapshot, whose Q2-Q9 inputs equal sf 2000's),
    rescored on the SemBench paper's scale from the raw metrics: F1, 1 / (1 + relative error), Spearman."""
    rows = []
    for d in sorted(SAGE_RERUN.glob("results_baselines_sembench*")):
        if not d.is_dir():
            continue
        for f in d.glob("*/Q*.metrics.json"):
            q = f.name.split(".")[0]
            if q not in MOVIE_QS[1:]:          # Q1 (and Q10) have other inputs at sf 1000
                continue
            x = json.loads(f.read_text())
            if len(x) == 1 and isinstance(next(iter(x.values())), dict):
                x = next(iter(x.values()))
            if x.get("status", "success") != "success":
                continue
            f1 = x.get("f1_score", x.get("f1"))
            if f1 is None and x.get("precision") is not None and x.get("recall") is not None:
                pr, rc = x["precision"], x["recall"]
                f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
            if f1 is not None:
                v = f1
            elif x.get("relative_error") is not None:
                v = 1 / (1 + x["relative_error"])
            elif x.get("spearman_correlation") is not None:
                v = x["spearman_correlation"]
            else:
                continue
            rows.append({"run": d.name, "system": f.parent.name, "query": q, "quality": v})
    return pd.DataFrame(rows)


def per_decision(engines: list[str]) -> pd.DataFrame:
    """Per-decision quality on SemBench's own texts, from the recorded decisions (no model calls): the Q1 wording on
    every distinct sf 2000 review against the critic's fresh/rotten verdict, and the Cars wordings on every complaint
    against NHTSA's crash flag and the ENGINE component class."""
    from sklearn.metrics import roc_auc_score
    r, _ = movie_tables()
    rv = r.drop_duplicates("reviewText")
    _, comp, cg = cars_tables()
    cg = comp.merge(cg, on=["complaint_id", "car_id"])
    tasks = [("movie", "clear", rv.reviewText.astype(str).tolist(), (rv.scoreSentiment == "POSITIVE").astype(int).values),
             ("cars", "crash", cg.summary.astype(str).tolist(), cg.crash.astype(int).values),
             ("cars", "engine", cg.summary.astype(str).tolist(), (cg.component_class == "ENGINE").astype(int).values)]
    rows = []
    for name in engines:
        llm = name.split(":", 1)[1] if name.startswith("llm-logprob:") else None
        st = Store(f"tape:sembench-{llm}-logprob" if llm else name)
        for part, key, texts, y in tasks:
            known = st.get(h(Q[key]))
            p = np.array([known.get(h(t), np.nan) for t in texts], float)
            ok = ~np.isnan(p)
            if ok.mean() < 0.98:
                continue
            rows.append({"engine": name, "part": part, "question": key, "n": int(ok.sum()), "positives": float(y[ok].mean()),
                         "accuracy": float(((p[ok] >= 0.5) == y[ok]).mean()),
                         "auroc": float(roc_auc_score(y[ok], p[ok])), "yes_rate": float((p[ok] >= 0.5).mean())})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "decisions.csv", index=False)
    return D


def md(df: pd.DataFrame, digits: int = 2) -> str:
    """A DataFrame as a Markdown table (no tabulate dependency)."""
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:,.{digits}f}"
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([str(df.index.name or "")] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [cell(v) for v in r.values]) + " |")
    return "\n".join(lines)


def report() -> str:
    """Markdown tables: quality per query for our engines and the published systems, and the cost of our engines."""
    A = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("answers_*.csv"))])
    C = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("cost_*.csv"))]).drop_duplicates(["engine", "query"])
    A["col"] = A.engine.str.replace("llm-logprob:", "") + " " + A.rule
    q = A.groupby(["query", "col"]).quality.mean().unstack("col")
    order = [c for e in ["elephant-1", "pplx-decider-v1.2", "pplx-decider-flash-v1.2",
                         "llama-3.1-405b-instruct-fp8"] for c in q.columns if c.startswith(e + " ")]
    order = [c for r in ["raw", "cal", "exp", "pairwise"] for c in order if c.endswith(" " + r)]
    pub = pd.DataFrame({k: {s_: v[1] for s_, v in d.items()} for k, d in PUBLISHED.items()}).T[SYSTEMS]
    S = sage_rerun()
    rerun = S.groupby(["query", "system"]).quality.mean().unstack("system") if len(S) else pd.DataFrame()
    rows = MOVIE_QS + ["Q9 by P(positive)"] + CARS_QS
    T = pd.concat([q.reindex(rows)[order], pub.reindex(rows).add_prefix("SemBench paper: "),
                   rerun.reindex(rows).add_prefix("re-run: ")], axis=1)
    out = ["Quality (SemBench's metrics on the paper's scale). Engines: decision models and Llama 3.1 405B "
           "(token probabilities); rules raw, cal, exp, pairwise.", "",
           md(T), "",
           "Cost of our engines per query (distinct decisions; input and output tokens; latency estimated from "
           "the measured decisions per second, cold store).", "",
           md(C.pivot_table(index="query", columns="engine", values="decisions", aggfunc="sum"), 0), "",
           md(C.pivot_table(index="query", columns="engine", values="input_tokens", aggfunc="sum"), 0), "",
           md(C.pivot_table(index="query", columns="engine", values="est_latency_s", aggfunc="sum"), 1)]
    engines = sorted({e for e in A.engine.unique()})
    Dq = per_decision(engines)
    if len(Dq):
        out += ["", "Per decision on SemBench's own texts (all distinct sf 2000 reviews with the Q1 wording; all 19,657 "
                "Cars complaints), decided at 0.5:", "", md(Dq.set_index(["engine", "question"])
                                                         [["n", "positives", "accuracy", "auroc", "yes_rate"]], 3)]
    text = "\n".join(out)
    (OUT / "report.md").write_text(text + "\n")
    print(text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine")
    ap.add_argument("--part", nargs="+", default=["movie", "cars"], choices=["movie", "cars", "pairwise"])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
    else:
        run(a.engine, a.part)
