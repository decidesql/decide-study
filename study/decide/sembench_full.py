"""SemBench's 25 text queries: which can be asked as yes/no, choice or score decisions, and the ones E4 did not run,
run in DecideSQL and scored with SemBench's own evaluators.

    python -m decide.sembench_full --engine pplx-decider-v1.2 --part new pairwise
    python -m decide.sembench_full --engine llm-logprob:llama-3.1-405b-instruct-fp8 --part new
    python -m decide.sembench_full --engine llm-logprob:llama-3.1-405b-instruct-fp8 --part pairwise ecom_q7
    python -m decide.sembench_full --report      # results/rev1/bench_v11/sembench/report.md, coverage.csv

The 25 text-only queries of the SemBench paper (arXiv 2511.01716v2, Table 4; notes/steps/census/census.csv): Movie
Q1-Q10, E-commerce Q1, Q3, Q5, Q7, MMQA Q1, Q3a, Q3f, Q4, Q5, Q6a-c, Cars Q1, Q4, Q10. decide/sembench.py (E4) ran
Movie Q1-Q9 and Cars Q1, Q4. This module runs, at the SemBench paper's base scales:
    Movie Q10      (sf 2,000)  the score question on every review, averaged per movie (Spearman against audienceScore)
    E-commerce Q1  (sf 500)    yes/no on title and description: a backpack from Reebok (F1)
    E-commerce Q5  (sf 500)    choice among the five categories with SemBench's definitions, 228 apparel products (ARI)
    E-commerce Q7  (sf 500)    yes/no on every ordered pair of the 89 products priced <= 500, identity pairs included,
                               7,921 pair decisions (F1 on 'p1-p2' ids)
    MMQA Q3a, Q3f  (sf 200)    yes/no on title and passage: a comedy / a romantic comedy (F1 against the answer list)
    MMQA Q6a-c     (sf 200)    yes/no on airline and destinations: flies to Frankfurt / Germany / Europe (F1)
    Cars Q10       (sf 19,672) choice among SemBench's 24 component classes (macro F1)
and Movie Q5-Q7 pairwise (one decision per pair of reviews, as the published systems ran them) for every engine.
Not expressible as yes/no, choice or score decisions (an open-vocabulary output is generated): E-commerce Q3 (brand
extraction), MMQA Q1 (a director's name), MMQA Q4 (open genre lists), MMQA Q5 (an actor's name).

Engines: the three decision models (one question per request; choice and score through the server's question types),
and Llama 3.1 405B with P(yes) from YES/NO token probabilities (choice queries as one yes/no question per option,
argmax; Cars Q10 not run: 24 x 19,657 calls). Rule: raw (the decider's own probability at 0.5; argmax for choice;
the expected score for score questions); no labels.

Decisions are recorded in data/rev1/bench_v11/store/ (E4's store in data/store/ is read, never written); choice and
score answers in results/rev1/bench_v11/sembench/{choices,scores}/; LLM answers in results/rev1/bench_v11/sembench/llm/.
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

from . import db as DB
from . import llm as LLMmod
from . import sembench as SB
from .db import h

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "bench_v11" / "sembench"
STORE = ROOT / "data" / "rev1" / "bench_v11" / "store"
OLD_STORE = ROOT / "data" / "store"
OLD_OUT = ROOT / "results" / "sembench"
WORK = Path(__file__).resolve().parents[2] / "downloads" / "duckdb-sage" / "bench" / "work" / "extra"
ECOMM = WORK / "sembench_ecomm_sf500"
MMQA = ROOT / "data" / "rev1" / "bench_v11" / "sembench" / "sembench_mmqa_sf200"
CARS = SB.CARS

# New predicates, in the decision models' question form (one wording per predicate), keyed like sembench.Q
NEWQ = {
    "ecom_q1": "Answer yes if the product is a backpack from Reebok, and no otherwise.",
    "ecom_q7": "Answer yes if both products are of the same category and from the same brand, and no otherwise.",
    "mmqa_comedy": "Answer yes if the movie is a comedy movie, given its description, and no otherwise.",
    "mmqa_romcom": "Answer yes if the movie is a romantic comedy, given its description, and no otherwise.",
    "mmqa_frankfurt": "Answer yes if, given its destinations, the airline has flights to Frankfurt, and no otherwise.",
    "mmqa_germany": "Answer yes if, given its destinations, the airline has flights to Germany, and no otherwise.",
    "mmqa_europe": "Answer yes if, given its destinations, the airline has flights to Europe, and no otherwise.",
}
ECOM_CLASSES = {
    "Dress": "A dress is a one-piece outer garment that is worn on the torso, hangs down over the legs, and often "
             "consist of a bodice attached to a skirt.",
    "Bottomwear": "Bottomwear refers to clothing worn on the lower part of the body, such as trousers, jeans, skirts, "
                  "shorts, and leggings.",
    "Socks": "Socks are a type of clothing worn on the feet, typically made of soft fabric, designed to provide comfort "
             "and warmth.",
    "Topwear": "Topwear refers to clothing worn on the upper part of the body, such as shirts, blouses, t-shirts, and "
               "jackets.",
    "Innerwear": "Innerwear refers to clothing worn beneath outer garments, typically close to the skin, such as "
                 "underwear, bras, and undershirts.",
}
for _c, _d in ECOM_CLASSES.items():    # Llama: one yes/no question per category, argmax
    NEWQ[f"ecom_q5_{_c.lower()}"] = (f"Based solely on the title and description of the product, answer yes if the "
                                     f"product is in the category {_c} ({_d}), and no otherwise.")
CARS_CLASSES = ["ELECTRICAL SYSTEM", "POWER TRAIN", "ENGINE", "STEERING", "SERVICE BRAKES", "STRUCTURE", "AIR BAGS",
                "ENGINE AND ENGINE COOLING", "VEHICLE SPEED CONTROL", "VISIBILITY/WIPER", "FUEL/PROPULSION SYSTEM",
                "FORWARD COLLISION AVOIDANCE", "EXTERIOR LIGHTING", "SUSPENSION", "FUEL SYSTEM", "VISIBILITY",
                "WHEELS", "SEAT BELTS", "BACK OVER PREVENTION", "TIRES", "SEATS", "LATCHES/LOCKS/LINKAGES",
                "LANE DEPARTURE", "EQUIPMENT"]           # SemBench files/cars/query/bigquery/Q10.sql, verbatim
CHOICE = {
    "ecom_q5": {"type": "choice", "instructions": "Based solely on the title and description of the product, classify "
                "the product into one of the following categories. Each product can only have one category.",
                "criteria": ECOM_CLASSES},
    "cars_q10": {"type": "choice", "instructions": "Classify the car complaint into one of the given problem "
                 "categories.", "criteria": {c: "" for c in CARS_CLASSES}},
}

# SemBench paper (arXiv 2511.01716v2), Table 4, gemini-2.5-flash, mean of 5 runs: (cost USD, quality, latency s)
PUBLISHED = {
    "Movie Q10": {"LOTUS": (0.13, 0.40, 30.9), "Palimpzest": (0.38, 0.42, 39.2), "BigQuery": (0.13, 0.44, 32.1)},
    "E-com Q1": {"LOTUS": (0.06, 1.00, 12.2), "Palimpzest": (0.08, 1.00, 12.2), "ThalamusDB": (0.03, 1.00, 34.8),
                 "BigQuery": (0.04, 0.59, 21.2)},
    "E-com Q3": {"LOTUS": (0.07, 0.97, 17.1), "Palimpzest": (0.12, 0.98, 16.5), "BigQuery": (0.12, 0.97, 21.2)},
    "E-com Q5": {"LOTUS": (0.04, 0.99, 7.4), "Palimpzest": (0.07, 0.98, 6.6), "BigQuery": (0.17, 0.98, 25.7)},
    "E-com Q7": {"LOTUS": (1.33, 0.75, 199.4), "Palimpzest": (1.79, 0.92, 287.6), "ThalamusDB": (0.08, 0.51, 97.7),
                 "BigQuery": (0.86, 0.83, 45.4)},
    "MMQA Q1": {"LOTUS": (0.02, 1.00, 7.4), "Palimpzest": (0.003, 1.00, 4.5), "BigQuery": (0.01, 1.00, 14.1)},
    "MMQA Q3a": {"LOTUS": (0.01, 0.83, 4.2), "Palimpzest": (0.02, 0.80, 4.5), "ThalamusDB": (0.01, 0.75, 11.0),
                 "BigQuery": (0.01, 0.72, 19.6)},
    "MMQA Q3f": {"LOTUS": (0.01, 1.00, 4.2), "Palimpzest": (0.02, 1.00, 8.0), "ThalamusDB": (0.01, 1.00, 7.0),
                 "BigQuery": (0.01, 0.67, 22.3)},
    "MMQA Q4": {"Palimpzest": (0.005, 0.54, 1.2), "BigQuery": (0.002, 0.60, 9.7)},
    "MMQA Q5": {"LOTUS": (0.001, 1.00, 0.48), "Palimpzest": (0.001, 1.00, 0.50)},
    "MMQA Q6a": {"LOTUS": (0.01, 1.00, 4.4), "Palimpzest": (0.02, 1.00, 4.0), "ThalamusDB": (0.002, 0.33, 5.6),
                 "BigQuery": (0.004, 0.03, 18.9)},
    "MMQA Q6b": {"LOTUS": (0.01, 1.00, 3.8), "Palimpzest": (0.02, 1.00, 4.1), "ThalamusDB": (0.002, 1.00, 5.5),
                 "BigQuery": (0.004, 0.04, 17.3)},
    "MMQA Q6c": {"LOTUS": (0.01, 1.00, 4.6), "Palimpzest": (0.02, 1.00, 4.7), "ThalamusDB": (0.002, 0.53, 13.4),
                 "BigQuery": (0.004, 0.13, 17.4)},
    "Cars Q10": {"LOTUS": (3.09, 0.41, 618.1), "Palimpzest": (4.69, 0.51, 594.9), "BigQuery": (2.70, 0.57, 62.0)},
}

# Every SemBench paper text query: (scenario query, decision form or None, operator in SemBench, why / how)
COVERAGE = [
    ("Movie Q1", "yes/no", "filter + LIMIT", "E4"),
    ("Movie Q2", "yes/no", "filter + LIMIT", "E4"),
    ("Movie Q3", "yes/no", "filter + count", "E4"),
    ("Movie Q4", "yes/no", "filter + avg", "E4"),
    ("Movie Q5", "yes/no (pair)", "join + LIMIT", "E4 factorized (per-review yes/no); pairwise here"),
    ("Movie Q6", "yes/no (pair)", "join + LIMIT", "E4 factorized; pairwise here"),
    ("Movie Q7", "yes/no (pair)", "join", "E4 factorized; pairwise here"),
    ("Movie Q8", "yes/no", "classify (2 classes) + group", "E4"),
    ("Movie Q9", "score", "score + rank", "E4"),
    ("Movie Q10", "score", "score + avg + rank", "here: score per review, averaged per movie"),
    ("E-com Q1", "yes/no", "filter", "here"),
    ("E-com Q3", None, "map (extract brand)", "open-vocabulary extraction: the brand name is generated; a closed "
                                              "choice would need the gold brand list"),
    ("E-com Q5", "choice", "classify (5 classes)", "here"),
    ("E-com Q7", "yes/no (pair)", "join", "here: one decision per ordered pair"),
    ("MMQA Q1", None, "map (extract director) + join", "open-vocabulary extraction: a person's name is generated"),
    ("MMQA Q3a", "yes/no", "filter", "here"),
    ("MMQA Q3f", "yes/no", "filter", "here"),
    ("MMQA Q4", None, "map (extract genres) + group", "open-vocabulary multi-label extraction: genre names are "
                                                      "generated; a closed label set would come from the gold"),
    ("MMQA Q5", None, "aggregate generation", "generates the one actor common to 16 passages; yes/no decisions "
                                              "would need candidate names extracted first"),
    ("MMQA Q6a", "yes/no", "filter", "here"),
    ("MMQA Q6b", "yes/no", "filter", "here"),
    ("MMQA Q6c", "yes/no", "filter", "here"),
    ("Cars Q1", "yes/no", "filter", "E4"),
    ("Cars Q4", "yes/no", "filter + avg", "E4"),
    ("Cars Q10", "choice", "classify (24 classes)", "here"),
]


def lit(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


# ============================================================================================ engines


def _patch() -> None:
    """Point the imported E4 machinery at this module's store and caches (no file of E4 is written)."""
    DB.STORE = STORE
    SB.OUT = OUT
    LLMmod.OUT = OUT / "llm"
    SB.Q.update(NEWQ)


class ChoiceCache:
    """A decision model's choice question, cached by input hash: the option probabilities."""

    def __init__(self, model: str, key: str):
        self.model, self.key, self.spec = model, key, CHOICE[key]
        self.path = OUT / "choices" / f"{model}_{key}.parquet"
        self.data: dict[str, dict] = {}
        if self.path.exists():
            d = pd.read_parquet(self.path)
            self.data = {i: json.loads(p) for i, p in zip(d.ih, d.probs)}
        self.fetched, self.fetch_s = 0, 0.0

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"ih": list(self.data), "probs": [json.dumps(v) for v in self.data.values()]}).to_parquet(self.path)

    def get(self, texts: list[str], chunk: int = 1000) -> list[dict | None]:
        from .client import DecideClient
        miss = sorted({h(t): t for t in texts if h(t) not in self.data}.items())
        t0 = time.time()
        for k in range(0, len(miss), chunk):
            part = miss[k:k + chunk]

            async def go():
                async with DecideClient(self.model) as c:
                    return await c.decide_many([{"state": t, "questions": {"c": self.spec}} for _, t in part])
            res = asyncio.run(go())
            for (i, _), r in zip(part, res):
                if not isinstance(r, Exception) and "c" in r.get("answers", {}):
                    self.data[i] = r["answers"]["c"]["probabilities"]
            self._save()
            print(f"    {self.model} {self.key}: {min(k + chunk, len(miss))}/{len(miss)} decided, "
                  f"{time.time() - t0:.0f}s", flush=True)
        self.fetched += len(miss)
        self.fetch_s += time.time() - t0
        return [self.data.get(h(t)) for t in texts]


class Engine(SB.Engine):
    """E4's engine over this module's store, with E4's recorded decisions and scores read in, and a choice UDF."""

    def __init__(self, name: str):
        super().__init__(name)
        old = OLD_STORE / DB._safe(self.db.decider)
        for f in sorted(old.glob("shard-*.parquet")):           # read only
            self.db.store._absorb(pd.read_parquet(f))
        if not self.llm:
            oldp = OLD_OUT / "scores" / f"{name}.parquet"
            if oldp.exists():
                d = pd.read_parquet(oldp)
                for i, s in zip(d.ih, d.score):
                    self.scores.data.setdefault(i, s)
            self.choices = {k: ChoiceCache(name, k) for k in CHOICE}
            self.db.con.create_function("decide_choice", self._choice_udf, [VARCHAR, VARCHAR], VARCHAR, type="arrow",
                                        side_effects=False)

    def _choice_udf(self, texts: pa.Array, keys: pa.Array) -> pa.Array:
        t, k = texts.to_pylist(), keys.to_pylist()
        out = [None] * len(t)
        for key in set(k):
            idx = [j for j, x in enumerate(k) if x == key]
            res = self.choices[key].get([t[j] for j in idx])
            for j, p in zip(idx, res):
                out[j] = max(p.items(), key=lambda kv: kv[1])[0] if p else None
        return pa.array(out, type=pa.string())

    def prefetch_choice(self, texts: list[str], key: str) -> None:
        self.choices[key].get(sorted(set(texts)))


# ============================================================================================ data and gold


def ecomm_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(ECOMM / "x_sembench_ecomm_sf500_products.parquet")
    g = pd.read_parquet(ECOMM / "x_sembench_ecomm_sf500_gold.parquet")
    p["text"] = "Title: " + p.title.fillna("") + "\nDescription: " + p.description.fillna("")
    return p, g


def ecomm_gold(p: pd.DataFrame, g: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """SemBench files/ecomm/queries/q{1,5,7}.toml ground_truth SQL on the sf 500 sample (ids as strings)."""
    con = duckdb.connect()
    con.register("g", g)
    con.register("p", p)
    q1 = con.execute("SELECT CAST(id AS VARCHAR) AS id FROM g WHERE article_type = 'Backpacks' "
                     "AND brand_name = 'Reebok'").df()
    q5 = con.execute("""SELECT CAST(id AS VARCHAR) AS id, sub_category AS category FROM g WHERE master_category =
                        'Apparel' AND sub_category NOT IN ('Saree', 'Apparel Set', 'Loungewear and Nightwear')""").df()
    q7 = con.execute("""WITH s AS (SELECT g.* FROM g JOIN p USING (id) WHERE p.price <= 500)
                        SELECT CAST(a.id AS VARCHAR) || '-' || CAST(b.id AS VARCHAR) AS id FROM s a JOIN s b
                        ON a.article_type = b.article_type AND a.brand_name = b.brand_name""").df()
    con.close()
    return {"E-com Q1": q1, "E-com Q5": q5, "E-com Q7": q7}


def mmqa_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    lz = pd.read_parquet(MMQA / "x_sembench_mmqa_sf200_lizzy_caplan_text.parquet")
    tp = pd.read_parquet(MMQA / "x_sembench_mmqa_sf200_tampa_airport.parquet")
    lz["state"] = "Movie: " + lz.title.fillna("") + "\nDescription: " + lz.text.fillna("")
    tp["state"] = "Airline: " + tp.airlines.fillna("") + "\nDestinations: " + tp.destinations.fillna("")
    return lz, tp


def evaluators():
    sys.path.insert(0, str(SB.SEMBENCH / "src"))
    from evaluator.generic_evaluator import GenericEvaluator
    from scenario.mmqa.evaluation.evaluate import MMQAEvaluator
    ev_m, ev_c = SB.evaluators()
    return ev_m, ev_c, MMQAEvaluator.__new__(MMQAEvaluator), GenericEvaluator


def _metric(m) -> dict:
    kind = type(m).__name__
    d = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in vars(m).items()}
    if hasattr(m, "f1_score") and kind != "SingleAccuracyScore":
        qual = m.f1_score
    elif hasattr(m, "spearman_correlation"):
        qual = m.spearman_correlation
    elif hasattr(m, "accuracy"):
        qual = m.accuracy
    else:
        qual = float("nan")
    return {"metric": kind, "quality": float(qual), "details": json.dumps(d, default=float)}


def score(evs, q: str, df: pd.DataFrame, gold) -> dict:
    ev_m, ev_c, ev_mm, GE = evs
    with contextlib.redirect_stdout(io.StringIO()):
        if q == "Movie Q10":
            m = ev_m._evaluate_single_query(10, df.copy(), gold.copy())
        elif q == "Cars Q10":
            m = ev_c._evaluate_q10(df.copy(), gold.copy())
        elif q.startswith("MMQA"):
            qid = q.rsplit("Q", 1)[1].lower()
            path = SB.SEMBENCH / "files" / "mmqa" / "query" / "natural_language" / f"q{qid}.json"
            m = ev_mm._evaluate_single_query(qid, df.copy(), str(path))
        elif q == "E-com Q5":
            m = GE.compute_accuracy_score("adjusted-rand-index", gold.copy(), df.copy())
        elif q.startswith("E-com"):
            m = GE.compute_accuracy_score("f1-score", gold.copy(), df.copy())
        else:
            return SB.score(ev_m, ev_c, q, df, gold)
    return _metric(m)


# ============================================================================================ queries


def new_answers(e: Engine, parts: set) -> dict[str, pd.DataFrame]:
    out = {}
    D = "decide_raw"
    if "movie" in parts:
        pos = lit(SB.Q["pos"])
        if e.llm:
            out["Movie Q10"] = e.sql(f"SELECT id AS movieId, avg({D}(reviewText, {pos})) AS movieScore FROM reviews "
                                     f"GROUP BY id")
        else:
            out["Movie Q10"] = e.sql("SELECT id AS movieId, avg(decide_score(reviewText)) AS movieScore FROM reviews "
                                     "GROUP BY id")
            out["Movie Q10 by P(positive)"] = e.sql(f"SELECT id AS movieId, avg({D}(reviewText, {pos})) AS movieScore "
                                                    f"FROM reviews GROUP BY id")
    if "ecom" in parts:
        out["E-com Q1"] = e.sql(f"SELECT CAST(id AS VARCHAR) AS id FROM products "
                                f"WHERE {D}(text, {lit(NEWQ['ecom_q1'])}) >= 0.5")
        if e.llm:
            cols = ", ".join(f"{D}(text, {lit(NEWQ['ecom_q5_' + c.lower()])}) AS \"{c}\"" for c in ECOM_CLASSES)
            P = e.sql(f"SELECT CAST(id AS VARCHAR) AS id, {cols} FROM apparel")
            out["E-com Q5"] = pd.DataFrame({"id": P.id, "category": P[list(ECOM_CLASSES)].idxmax(axis=1)})
        else:
            out["E-com Q5"] = e.sql("SELECT CAST(id AS VARCHAR) AS id, decide_choice(text, 'ecom_q5') AS category "
                                    "FROM apparel")
    if "ecom_q7" in parts:
        out["E-com Q7"] = e.sql(f"""SELECT CAST(a.id AS VARCHAR) || '-' || CAST(b.id AS VARCHAR) AS id
                                    FROM cheap a JOIN cheap b ON {D}('Product 1:' || chr(10) || a.text || chr(10) ||
                                    chr(10) || 'Product 2:' || chr(10) || b.text, {lit(NEWQ['ecom_q7'])}) >= 0.5""")
    if "mmqa" in parts:
        for q, key in [("MMQA Q3a", "mmqa_comedy"), ("MMQA Q3f", "mmqa_romcom")]:
            out[q] = e.sql(f"SELECT title FROM lizzy WHERE {D}(state, {lit(NEWQ[key])}) >= 0.5")
        for q, key in [("MMQA Q6a", "mmqa_frankfurt"), ("MMQA Q6b", "mmqa_germany"), ("MMQA Q6c", "mmqa_europe")]:
            out[q] = e.sql(f"SELECT airlines AS Airlines FROM tampa WHERE {D}(state, {lit(NEWQ[key])}) >= 0.5")
    if "cars" in parts and not e.llm:
        out["Cars Q10"] = e.sql("""SELECT c.car_id, decide_choice(c.summary, 'cars_q10') AS problem_category
                                   FROM cars p JOIN complaints c ON p.car_id = c.car_id""")
    return out


def pair_texts(e: Engine) -> list[str]:
    return e.sql(f"""WITH r AS (SELECT DISTINCT id, reviewId, reviewText FROM reviews WHERE id = '{SB.ANT}')
                     SELECT 'Review 1: ' || a.reviewText || chr(10) || chr(10) || 'Review 2: ' || b.reviewText AS t
                     FROM r a JOIN r b ON a.id = b.id AND a.reviewId < b.reviewId""").t.tolist()


def ecom_pair_texts(e: Engine) -> list[str]:
    return e.sql("""SELECT 'Product 1:' || chr(10) || a.text || chr(10) || chr(10) || 'Product 2:' || chr(10) || b.text
                    AS t FROM cheap a JOIN cheap b ON TRUE""").t.tolist()


def run(engine: str, parts: list[str]) -> None:
    _patch()
    OUT.mkdir(parents=True, exist_ok=True)
    evs = evaluators()
    e = Engine(engine)
    P = set(parts)
    if "new" in P:
        P |= {"movie", "ecom", "mmqa", "cars"}
    gold: dict = {}
    rows, costs = [], []
    con = e.db.con
    if P & {"movie", "pairwise"}:
        r, m = SB.movie_tables()
        con.register("reviews_df", r)
        con.execute("CREATE TABLE reviews AS SELECT * FROM reviews_df ORDER BY rn")
        g = SB.movie_gold(r, m)
        c2 = duckdb.connect()
        c2.register("Movies", m)
        g["Movie Q10"] = c2.execute((SB.SEMBENCH / "files" / "movie" / "query" / "gold_sql" / "Q10.sql")
                                    .read_text().strip()).df()
        c2.close()
        gold.update(g)
    if P & {"ecom", "ecom_q7"}:
        p, g = ecomm_tables()
        gold.update(ecomm_gold(p, g))
        con.register("p_df", p)
        con.register("g_df", g)
        con.execute("CREATE TABLE products AS SELECT id, title, description, price, text FROM p_df ORDER BY id")
        con.execute("""CREATE TABLE apparel AS SELECT p.* FROM products p JOIN g_df g USING (id) WHERE
                       g.master_category = 'Apparel' AND g.sub_category NOT IN ('Saree', 'Apparel Set',
                       'Loungewear and Nightwear') ORDER BY id""")
        con.execute("CREATE TABLE cheap AS SELECT * FROM products WHERE price <= 500 ORDER BY id")
    if "mmqa" in P:
        lz, tp = mmqa_tables()
        con.register("lz_df", lz)
        con.register("tp_df", tp)
        con.execute("CREATE TABLE lizzy AS SELECT * FROM lz_df ORDER BY row_id")
        con.execute("CREATE TABLE tampa AS SELECT * FROM tp_df ORDER BY row_id")
    if "cars" in P and not e.llm:
        cars, comp, cg = SB.cars_tables()
        con.register("cars_df", cars)
        con.register("comp_df", comp)
        con.execute("CREATE TABLE cars AS SELECT * FROM cars_df")
        con.execute("CREATE TABLE complaints AS SELECT * FROM comp_df")
        gold["Cars Q10"] = (cg[["car_id", "component_class"]].assign(problem_category=cg.component_class.str.lower())
                            [["car_id", "problem_category"]].reset_index(drop=True))
    # ---- decide everything the queries need (chunks with progress; resumable through the store and caches)
    t_start, calls0 = time.time(), e.db.calls
    need: dict[str, list[str]] = {}
    if "movie" in P:
        need["pos"] = con.execute("SELECT DISTINCT reviewText FROM reviews").df().reviewText.astype(str).tolist()
    if "ecom" in P:
        need["ecom_q1"] = con.execute("SELECT text FROM products").df().text.tolist()
        if e.llm:
            ap = con.execute("SELECT text FROM apparel").df().text.tolist()
            for c in ECOM_CLASSES:
                need[f"ecom_q5_{c.lower()}"] = ap
    if "mmqa" in P:
        lt = con.execute("SELECT state FROM lizzy").df().state.tolist()
        tt = con.execute("SELECT state FROM tampa").df().state.tolist()
        need.update({"mmqa_comedy": lt, "mmqa_romcom": lt, "mmqa_frankfurt": tt, "mmqa_germany": tt,
                     "mmqa_europe": tt})
    if "pairwise" in P:
        pt = pair_texts(e)
        need["same"], need["opp"] = pt, pt
    if "ecom_q7" in P:
        need["ecom_q7"] = ecom_pair_texts(e)
    for key, texts in need.items():
        e.prefetch(texts, key)
        e.db.flush()
    if not e.llm:
        if "movie" in P:
            e.scores.get(con.execute("SELECT DISTINCT reviewText FROM reviews").df().reviewText.astype(str).tolist())
        if "ecom" in P:
            e.prefetch_choice(con.execute("SELECT text FROM apparel").df().text.tolist(), "ecom_q5")
        if "cars" in P:
            e.prefetch_choice(con.execute("SELECT summary FROM complaints").df().summary.astype(str).tolist(),
                              "cars_q10")
    fetch_s = time.time() - t_start
    # ---- the queries
    ans = new_answers(e, P)
    if "pairwise" in P:
        for q, df in SB.pairwise_answers(e).items():
            ans[f"Movie {q} pairwise"] = df
    for q, df in ans.items():
        gq = q.replace(" by P(positive)", "").replace(" pairwise", "")
        gk = gq.replace("Movie ", "") if gq in ("Movie Q5", "Movie Q6", "Movie Q7") else gq
        rows.append({"engine": engine, "query": q, "rule": "pairwise" if "pairwise" in q else "raw", "draw": 0,
                     **score(evs, gk, df, gold[gk]), "rows": len(df), "answer": df.head(20).to_json(orient="values")})
    e.db.flush()
    n_dec = {k: len(set(map(h, v))) for k, v in need.items()}
    costs.append({"engine": engine, "parts": "+".join(sorted(parts)), "decisions_needed": n_dec,
                  "new_calls": e.db.calls - calls0, "fetch_s": fetch_s,
                  "choice_fetched": sum(c.fetched for c in getattr(e, "choices", {}).values()),
                  "choice_s": sum(c.fetch_s for c in getattr(e, "choices", {}).values())})
    tag = engine.replace(":", "_") + "_" + "_".join(sorted(parts))
    pd.DataFrame(rows).to_csv(OUT / f"answers_{tag}.csv", index=False)
    (OUT / f"cost_{tag}.json").write_text(json.dumps(costs, indent=1, default=str))
    print(pd.DataFrame(rows)[["query", "rule", "metric", "quality", "rows"]].to_string(index=False))
    print(json.dumps(costs, indent=1, default=str))


# ============================================================================================ report


def report() -> str:
    files = sorted(OUT.glob("answers_*.csv"))
    A = pd.concat([pd.read_csv(f) for f in files]) if files else pd.DataFrame(columns=["engine", "query", "quality"])
    A = A.drop_duplicates(["engine", "query", "rule"], keep="last")
    A["engine"] = A.engine.str.replace("llm-logprob:", "")
    q = A.pivot_table(index="query", columns="engine", values="quality")
    e4 = pd.concat([pd.read_csv(f) for f in sorted(OLD_OUT.glob("answers_*.csv"))])
    e4 = e4[e4.rule == "raw"].assign(engine=lambda d: d.engine.str.replace("llm-logprob:", ""))
    e4["query"] = np.where(e4["query"].str.startswith("Cars"), e4["query"], "Movie " + e4["query"])
    q4 = e4.pivot_table(index="query", columns="engine", values="quality")
    pub = pd.DataFrame({k: {s: v[1] for s, v in d.items()} for k, d in {**PUBLISHED, **{
        ("Movie " + k if not k.startswith("Cars") else k): v for k, v in SB.PUBLISHED.items()}}.items()}).T
    pub["best published"] = pub.max(axis=1)
    order = ["elephant-1", "pplx-decider-v1.2", "pplx-decider-flash-v1.2", "llama-3.1-405b-instruct-fp8"]
    cov = []
    for name, form, op, how in COVERAGE:
        r = {"query": name, "SemBench operator": op, "decision form": form or "none (generation)", "where": how}
        for eng in order:
            v = np.nan
            for src in ([q] if how.startswith("here") else []) + [q4]:
                key = name + (" pairwise" if src is q and name in ("Movie Q5", "Movie Q6", "Movie Q7") else "")
                if key in src.index and eng in src.columns and not np.isnan(src.loc[key, eng]):
                    v = src.loc[key, eng]
                    break
            r[eng] = v
        if name in ("Movie Q5", "Movie Q6", "Movie Q7"):
            for eng in order:
                k = name + " pairwise"
                r[eng + " (pairwise)"] = q.loc[k, eng] if k in q.index and eng in q.columns else np.nan
        r["best published"] = pub.loc[name, "best published"] if name in pub.index else np.nan
        cov.append(r)
    C = pd.DataFrame(cov)
    C.to_csv(OUT / "coverage.csv", index=False)
    n_dec = int((C["decision form"] != "none (generation)").sum())
    dms = order[:3]
    ran = C[C[dms].notna().any(axis=1)]
    best_dm = ran[dms].max(axis=1)
    lines = [f"# SemBench text queries: coverage and quality", "",
             f"{n_dec} of {len(C)} text queries of the SemBench paper can be asked as yes/no, choice or score "
             f"decisions; {len(C) - n_dec} need generated text. Decision-model engines ran {len(ran)} queries "
             f"(raw rule, no labels); the best decision model matches or beats the best published system on "
             f"{int((best_dm >= ran['best published'] - 0.005).sum())} of {len(ran)}.", "",
             SB.md(C.set_index("query").drop(columns=["where", "SemBench operator"]), 2), "",
             "Published systems, quality (SemBench paper Table 4):", "",
             SB.md(pub.reindex([c[0] for c in COVERAGE]), 2), ""]
    rest = A[~A["query"].isin(C["query"])]
    if len(rest):
        lines += ["Variants:", "", SB.md(rest.pivot_table(index="query", columns="engine", values="quality"), 3), ""]
    text = "\n".join(lines)
    (OUT / "report.md").write_text(text + "\n")
    print(text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine")
    ap.add_argument("--part", nargs="+", default=["new"],
                    choices=["new", "movie", "ecom", "ecom_q7", "mmqa", "cars", "pairwise"])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
    else:
        run(a.engine, a.part)
