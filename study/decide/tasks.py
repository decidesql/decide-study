"""Labeled suites for the calibration study.

A suite is a set of items (states) and a set of questions asked of every item, with human gold for each
(item, question) pair. Gold is 0/1 for noul questions, the option name for choice questions, and the level
index for score questions. `attrs` carries structured attributes of an item (for grouping).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

SEMVIEWS = Path(__file__).resolve().parents[2] / "semviews"
PILOT = Path(__file__).resolve().parents[1] / "data" / "pilot"


@dataclass
class Suite:
    name: str
    questions: dict[str, dict]                 # qid -> /v1/systemone question
    items: pd.DataFrame                        # item_id, state, plus attribute columns
    gold: dict[tuple[str, str], object] = field(default_factory=dict)   # (item_id, qid) -> gold

    @property
    def kinds(self) -> dict[str, str]:
        return {q: spec["type"] for q, spec in self.questions.items()}


def noul_from_langex(langex: str) -> dict:
    """'{text} expresses anger' -> 'Answer yes if the text expresses anger, and no otherwise.'"""
    rest = langex.replace("{text}", "").strip()
    return {"type": "noul", "instructions": f"Answer yes if the text {rest}, and no otherwise."}


def _semviews(dataset: str, n: int) -> tuple[pd.DataFrame, list[dict]]:
    df = pd.read_parquet(SEMVIEWS / "data" / "datasets" / f"{dataset}.parquet").head(n).copy()
    preds = yaml.safe_load(open(SEMVIEWS / "configs" / "predicates" / f"{dataset}.yaml"))["predicates"]
    return df, [p for p in preds if p.get("human")]


def _human_true(row: pd.Series, human: dict) -> int:
    for col, values in human.items():
        v = row[col]
        labels = json.loads(v) if isinstance(v, str) and v.startswith("[") else [v]
        if any(x in values for x in labels):
            return 1
    return 0


def semviews_noul(dataset: str, n: int) -> Suite:
    df, preds = _semviews(dataset, n)
    items = df.rename(columns={"row_id": "item_id", "text": "state"})
    suite = Suite(f"{dataset}_noul", {p["id"]: noul_from_langex(p["langex"]) for p in preds}, items)
    for _, row in df.iterrows():
        for p in preds:
            suite.gold[(row.row_id, p["id"])] = _human_true(row, p["human"])
    return suite


def dbpedia_l1_choice(n: int) -> Suite:
    df = pd.read_parquet(SEMVIEWS / "data" / "datasets" / "dbpedia.parquet").head(n).copy()
    classes = sorted(df.l1.unique())
    q = {"type": "choice", "instructions": "What kind of entity does the text describe?",
         "criteria": {c: "" for c in classes}}
    items = df.rename(columns={"row_id": "item_id", "text": "state"})
    suite = Suite("dbpedia_l1_choice", {"l1": q}, items)
    for _, row in df.iterrows():
        suite.gold[(row.row_id, "l1")] = row.l1
    return suite


def reviews_rating(n: int) -> Suite:
    df = pd.read_parquet(SEMVIEWS / "data" / "datasets" / "reviews.parquet").head(n).copy()
    qs = {
        "stars": {"type": "score", "instructions": "How many stars did the reviewer give the product?",
                  "criteria": ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]},
        "positive": {"type": "noul", "instructions":
                     "Answer yes if the reviewer rated the product 4 or 5 stars, and no otherwise."},
        "negative": {"type": "noul", "instructions":
                     "Answer yes if the reviewer rated the product 1 or 2 stars, and no otherwise."},
    }
    items = df.rename(columns={"row_id": "item_id", "text": "state"})
    suite = Suite("reviews_rating", qs, items)
    for _, row in df.iterrows():
        r = int(round(row.rating))
        suite.gold[(row.row_id, "stars")] = r - 1
        suite.gold[(row.row_id, "positive")] = int(r >= 4)
        suite.gold[(row.row_id, "negative")] = int(r <= 2)
    return suite


def rt_sentiment(n: int) -> Suite:
    df = pd.read_parquet(PILOT / "rt10k.parquet").sample(frac=1.0, random_state=20261107).head(n).copy()
    df["item_id"] = df.rid.astype(str)
    items = df.rename(columns={"text": "state"})
    q = {"positive": {"type": "noul", "instructions":
                      "Answer yes if the critic's review of the movie is positive, and no otherwise."}}
    suite = Suite("rt_sentiment", q, items)
    for _, row in df.iterrows():
        suite.gold[(row.item_id, "positive")] = int(row.label == "POSITIVE")
    return suite


def banking77_choice(n: int) -> Suite:
    df = pd.read_parquet(PILOT / "banking77_m.parquet").head(n).copy()
    intents = sorted(df.intent.unique())
    q = {"type": "choice", "instructions": "What does the bank customer want? Choose the intent of the message.",
         "criteria": {i: i.replace("_", " ") for i in intents}}
    df["item_id"] = df.mid.astype(str)
    items = df.rename(columns={"text": "state"})
    suite = Suite("banking77_choice", {"intent": q}, items)
    for _, row in df.iterrows():
        suite.gold[(row.item_id, "intent")] = row.intent
    return suite


def amazon_google_pairs(n: int | None = None) -> Suite:
    a = pd.read_parquet(PILOT / "ag_amazon.parquet")
    g = pd.read_parquet(PILOT / "ag_google.parquet")
    gold = set(map(tuple, pd.read_parquet(PILOT / "ag_gold.parquet")[["l", "r"]].values))
    rows = []
    for _, x in a.iterrows():
        for _, y in g.iterrows():
            state = json.dumps({"record A": {"title": x.title, "manufacturer": x.manufacturer, "price": x.price,
                                             "description": (x.description or "")[:400]},
                                "record B": {"title": y["name"], "manufacturer": y.manufacturer, "price": y.price,
                                             "description": (y.description or "")[:400]}}, ensure_ascii=False)
            rows.append({"item_id": f"{x.id}|{y.id}", "state": state, "a": x.id, "g": y.id,
                         "y": int((x.id, y.id) in gold)})
    items = pd.DataFrame(rows)
    if n:
        items = items.head(n)
    q = {"match": {"type": "noul", "instructions":
                   "Answer yes if record A and record B describe the same product, and no otherwise."}}
    suite = Suite("amazon_google_pairs", q, items)
    for _, row in items.iterrows():
        suite.gold[(row.item_id, "match")] = row.y
    return suite


NHTSA_DB = Path(__file__).resolve().parents[1] / "data" / "bench" / "nhtsa.duckdb"
NHTSA_ATOMS = {
    "fire": "the vehicle was involved in a fire",
    "crash": "the vehicle was involved in a crash",
    "injury": "anyone was injured",
    "death": "anyone died",
    "police": "the incident was reported to the police",
    "medical": "anyone needed medical attention",
    "towed": "the vehicle had to be towed",
}


def _nhtsa(tier: str) -> pd.DataFrame:
    import duckdb
    con = duckdb.connect(str(NHTSA_DB), read_only=True)
    df = con.execute(f"""SELECT c.*, v.make, v.model, v.year FROM complaint c JOIN tier_{tier} USING (vid)
                         JOIN vehicle v USING (vid) ORDER BY cid""").df()
    comps = con.execute("SELECT cid, list(component ORDER BY component) AS components FROM complaint_component "
                        "GROUP BY cid").df()
    con.close()
    df = df.merge(comps, on="cid", how="left")
    df["item_id"] = df.cid.astype(str)
    return df.rename(columns={"state": "us_state"}).rename(columns={"narrative": "state"})


def nhtsa_atoms(tier: str = "s", n: int | None = None) -> Suite:
    df = _nhtsa(tier)
    if n:
        df = df.head(n)
    qs = {a: {"type": "noul", "instructions": f"Answer yes if, according to this vehicle complaint, {t}, "
                                              f"and no otherwise."} for a, t in NHTSA_ATOMS.items()}
    suite = Suite(f"nhtsa_{tier}_atoms", qs, df)
    for row in df.itertuples(index=False):
        for a in NHTSA_ATOMS:
            suite.gold[(row.item_id, a)] = int(getattr(row, f"g_{a}"))
    return suite


def nhtsa_component(tier: str = "s", n: int | None = None) -> Suite:
    df = _nhtsa(tier)
    df = df[df.components.map(lambda x: isinstance(x, (list, np.ndarray)) and len(x) == 1)].copy()
    if n:
        df = df.head(n)
    df["component"] = df.components.map(lambda x: x[0])
    classes = sorted(set(CLASS_NAMES))
    q = {"type": "choice", "instructions": "Which vehicle component does the complaint concern?",
         "criteria": {c: "" for c in classes}}
    suite = Suite(f"nhtsa_{tier}_component", {"component": q}, df)
    for row in df.itertuples(index=False):
        suite.gold[(row.item_id, "component")] = row.component
    return suite


MOVIES_DB = Path(__file__).resolve().parents[1] / "data" / "bench" / "movies.duckdb"


def movies_reviews(tier: str = "s", n: int | None = None) -> Suite:
    import duckdb
    con = duckdb.connect(str(MOVIES_DB), read_only=True)
    df = con.execute(f"""SELECT r.*, m.title FROM review r JOIN tier_{tier} USING (mid) JOIN movie m USING (mid)
                         ORDER BY rid""").df()
    con.close()
    if n:
        df = df.head(n)
    df["item_id"] = df.rid.astype(str)
    df = df.rename(columns={"text": "state"})
    qs = {"positive": {"type": "noul", "instructions":
                       "Answer yes if the critic's review of the movie is positive (fresh), and no otherwise."},
          "score5": {"type": "score", "instructions": "How would the critic rate the movie on a five-point scale?",
                     "criteria": ["1: very bad", "2: bad", "3: mixed", "4: good", "5: excellent"]}}
    suite = Suite(f"movies_{tier}_reviews", qs, df)
    for row in df.itertuples(index=False):
        suite.gold[(row.item_id, "positive")] = int(row.g_positive)
        if row.g_score5 == row.g_score5 and row.g_score5 is not None:   # not NaN
            suite.gold[(row.item_id, "score5")] = int(row.g_score5) - 1
    return suite


PRODUCTS_DB = Path(__file__).resolve().parents[1] / "data" / "bench" / "products.duckdb"


def products_reviews(tier: str = "s", n: int | None = None) -> Suite:
    """Amazon Electronics reviews of the tier's products (decide/bench_products.py). The decided text is the
    reviewer's title and body; the gold is the reviewer's own star rating."""
    import duckdb
    con = duckdb.connect(str(PRODUCTS_DB), read_only=True)
    df = con.execute(f"""SELECT r.* FROM review r JOIN tier_{tier} USING (pid) ORDER BY rid""").df()
    con.close()
    if n:
        df = df.head(n)
    df["item_id"] = df.rid.astype(str)
    df = df.rename(columns={"text": "state"})
    qs = {"positive": {"type": "noul", "instructions": "Answer yes if, judging from this product review, the "
                       "reviewer rated the product 4 or 5 stars, and no otherwise."},
          "negative": {"type": "noul", "instructions": "Answer yes if, judging from this product review, the "
                       "reviewer rated the product 1 or 2 stars, and no otherwise."},
          "stars": {"type": "score", "instructions": "How many stars did the reviewer give the product?",
                    "criteria": ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]}}
    suite = Suite(f"products_{tier}_reviews", qs, df)
    for row in df.itertuples(index=False):
        suite.gold[(row.item_id, "positive")] = int(row.g_positive)
        suite.gold[(row.item_id, "negative")] = int(row.g_negative)
        suite.gold[(row.item_id, "stars")] = int(row.g_stars) - 1
    return suite


from .bench_nhtsa import CLASSES as _NHTSA_CLASSES  # noqa: E402
import numpy as np  # noqa: E402

CLASS_NAMES = sorted(set(_NHTSA_CLASSES.values()))

SUITES = {
    "nhtsa_m_atoms": lambda n: nhtsa_atoms("m", None if n >= 10 ** 6 else n),
    "movies_s_reviews": lambda n: movies_reviews("s", None if n >= 10 ** 5 else n),
    "nhtsa_s_atoms": lambda n: nhtsa_atoms("s", None if n >= 10 ** 5 else n),
    "nhtsa_s_component": lambda n: nhtsa_component("s", None if n >= 10 ** 5 else n),
    "dbpedia_noul": lambda n: semviews_noul("dbpedia", n),
    "goemotions_noul": lambda n: semviews_noul("goemotions", n),
    "dbpedia_l1_choice": dbpedia_l1_choice,
    "reviews_rating": reviews_rating,
    "rt_sentiment": rt_sentiment,
    "banking77_choice": banking77_choice,
    "amazon_google_pairs": amazon_google_pairs,
    "products_s_reviews": lambda n: products_reviews("s", None if n >= 10 ** 5 else n),
    "products_m_reviews": lambda n: products_reviews("m", None if n >= 10 ** 6 else n),
}
