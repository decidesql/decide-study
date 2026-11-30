"""The SemBench headline: a 9B decision model (elephant-1) against gpt-oss-120b, query by query, on SemBench's 21
decision-expressible text queries at the SemBench paper's scales, with the best published system for reference.

    python -m decide.sembench_headline --collect elephant-1 pplx-decider-v1.2 pplx-decider-flash-v1.2
    python -m decide.sembench_headline --collect llm:gpt-oss-120b
    python -m decide.sembench_headline --table          # -> results/rev1/sembench_headline/{headline,wide}.{csv,md}

--collect replays an engine's recorded decisions (no model is called; a missing decision is an error, and parts of
an LLM run that are not finished are skipped): it runs every query's plan in DecideSQL (the plans of
decide/sembench.py and decide/sembench_full.py, rule raw: no labels), scores it with SemBench's own evaluators,
and keeps per-row units (gold and decision per input row) for a paired bootstrap. The decision models' rev1 runs
of sembench_full.py stopped at their scoring step (KeyError on MMQA's gold, which the MMQA evaluator reads from a
file); their decisions were all on file, and are scored here.

Quality is SemBench's metric on the SemBench paper's scale: F1 for retrieval, 1 / (1 + relative error) for
aggregates, Spearman's rho for rankings, ARI for E-com Q5, macro F1 for Cars Q10. Every per-row reimplementation
used by the bootstrap is checked against the evaluator's value on the full data (`check` column).

Cost per query:
    decision models  each decision's prompt tokens (recorded by E4 for Movie and Cars yes/no questions; otherwise
                     from a linear fit of tokens on characters over E4's records) at a decision-model API's list
                     price per input token (cost_rev.DM_LIST_PRICE, checked 2026-11-11; output is free), since
                     2026-11-11. `usd_a100_*`: the same tokens over the model's input-token throughput on one A100
                     with the server kept busy (cost_rev.sat_tokens_per_s, decide/throughput_sat.py, 2026-11-10), at
                     an A100-80GB price of $3.19 per GPU-hour (range $1.79-$3.43, cost_rev.GPU_HOUR), the basis of
                     2026-11-10; `usd_gd2` is the basis used until 2026-11-10, kept for comparison. Wall time: decisions / the decisions per second measured on
                     the runs that fetched them (client concurrency 2-8).
    LLM              recorded prompt and completion tokens (completion includes reasoning) at list prices checked
                     2026-11-09 (cost_rev.PRICES: gpt-oss-120b $0.15 / $0.60 per M, range $0.037-0.35 / $0.17-0.75);
                     wall time: decisions / the decisions per second measured at 8 calls in flight.
    published        the SemBench paper's Table 4 (gemini-2.5-flash, mean of five runs; cost, quality, latency).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import db as DB
from . import sembench as SB
from . import sembench_full as SF
from . import sembench_llm as S
from .census_expressible import MODELS as CENSUS_MODELS
from .db import h

ROOT = Path(__file__).resolve().parents[1]
OUT = S.OUT
LLM = "llm:gpt-oss-120b"
E1 = "elephant-1"
DMS = ["elephant-1", "pplx-decider-v1.2", "pplx-decider-flash-v1.2"]
SHORT = {"elephant-1": "elephant-1", "pplx-decider-v1.2": "pplx-decider", "pplx-decider-flash-v1.2": "pplx-flash",
         LLM: "gpt-oss-120b"}
HEADLINE = ["Movie Q1", "Movie Q2", "Movie Q3", "Movie Q4", "Movie Q5", "Movie Q6", "Movie Q7", "Movie Q8",
            "Movie Q9", "Movie Q10", "E-com Q1", "E-com Q5", "E-com Q7", "MMQA Q3a", "MMQA Q3f", "MMQA Q6a",
            "MMQA Q6b", "MMQA Q6c", "Cars Q1", "Cars Q4", "Cars Q10"]
DTYPE = {**{q: "yes/no" for q in HEADLINE}, "Movie Q5": "yes/no (pair, factorized)",
         "Movie Q6": "yes/no (pair, factorized)", "Movie Q7": "yes/no (pair, factorized)",
         "Movie Q9": "score", "Movie Q10": "score", "E-com Q5": "choice (5)", "E-com Q7": "yes/no (pair)",
         "Cars Q10": "choice (24)"}
METRIC = {"Movie Q1": "F1 (LIMIT 5)", "Movie Q2": "F1 (LIMIT 5)", "Movie Q3": "1/(1+rel. err.)",
          "Movie Q4": "1/(1+rel. err.)", "Movie Q5": "F1 (LIMIT 10)", "Movie Q6": "F1 (LIMIT 10)", "Movie Q7": "F1",
          "Movie Q8": "1/(1+rel. err.)", "Movie Q9": "Spearman", "Movie Q10": "Spearman", "E-com Q1": "F1",
          "E-com Q5": "ARI", "E-com Q7": "F1", "MMQA Q3a": "F1", "MMQA Q3f": "F1", "MMQA Q6a": "F1",
          "MMQA Q6b": "F1", "MMQA Q6c": "F1", "Cars Q1": "F1", "Cars Q4": "1/(1+rel. err.)", "Cars Q10": "macro F1"}
DELTA = 0.02            # "matches": within 0.02 of gpt-oss-120b on SemBench's quality scale
B = 2000                # bootstrap resamples
# question keys whose texts are Movie reviews (alone or in pairs) or Cars complaints, for the measured token rates
MOVIE_KEYS = {"clear", "pos", "score", "same", "opp"}
CARS_KEYS = {"crash", "engine", "cars_q10"}
# decisions per second measured on the runs that fetched them (E4: results/sembench/throughput.json; rev1:
# results/rev1/bench_v11/logs/sembench-<model>.log, decisions / seconds of the key's fetch)
DM_RATE_LOG = ROOT / "results" / "rev1" / "bench_v11" / "logs"


def tag(name: str) -> str:
    return name.replace(":", "_")


# ============================================================================================ engines (replay only)


def dm_engine(model: str):
    """sembench_full's engine for a decision model, replay only: a decision not on file raises, nothing is asked
    and nothing is written."""
    SF._patch()
    e = SF.Engine(model)
    e.db.backend = DB.TapeBackend()

    def guard(cache, attr="data"):
        orig = cache.get

        def get(texts, *a, **k):
            miss = {h(t) for t in texts} - set(getattr(cache, attr))
            if miss:
                raise KeyError(f"{model}: {len(miss)} decisions not on file")
            return orig(texts, *a, **k)
        cache.get = get
    guard(e.scores)
    for c in e.choices.values():
        guard(c)
    return e


def engine(name: str):
    if name.startswith("llm:"):
        e = S.VerbalEngine(name)
        for k in S.YESNO:
            if (e.v.dir / f"{k}.jsonl").exists():
                e.replay(k)
        return e
    return dm_engine(name)


# =========================================================================================================== units


def _sent(e, movie: str) -> pd.DataFrame:
    return e.sql(f"""SELECT DISTINCT reviewId, scoreSentiment, reviewText FROM reviews WHERE id = '{movie}'""")


def units(e, gold: dict, queries: list[str]) -> dict[str, pd.DataFrame]:
    """Per query, one row per resampling unit with its gold and the engine's decision (rule raw)."""
    U = {}
    pos, clear = SB.lit(SB.Q["pos"]), SB.lit(SB.Q["clear"])
    if "Movie Q3" in queries:
        t = e.sql(f"SELECT reviewId, scoreSentiment, decide_raw(reviewText, {pos}) AS p FROM reviews "
                  f"WHERE id = '{SB.TAKEN}'")
        t["g"], t["y"] = (t.scoreSentiment == "POSITIVE").astype(int), (t.p >= 0.5).astype(int)
        U["Movie Q3"] = U["Movie Q4"] = U["Movie Q8"] = t[["reviewId", "g", "y", "p"]]
    if "Movie Q7" in queries:
        a = e.sql(f"""SELECT DISTINCT reviewId, scoreSentiment, decide_raw(reviewText, {pos}) AS p FROM reviews
                      WHERE id = '{SB.ANT}'""")
        a["g"], a["y"] = (a.scoreSentiment == "POSITIVE").astype(int), (a.p >= 0.5).astype(int)
        U["Movie Q7"] = a[["reviewId", "g", "y", "p"]]
    if "Movie Q9" in queries:
        s = e.sql(f"SELECT DISTINCT reviewId, decide_score(reviewText) AS y FROM reviews WHERE id = '{SB.ANT}'")
        g = gold["Q9"].drop_duplicates("reviewId", keep="last")       # the evaluator keeps the last per id
        U["Movie Q9"] = s.merge(g.rename(columns={"reviewScore": "g"}), on="reviewId")
    if "Movie Q10" in queries:
        s = e.sql("SELECT id AS movieId, avg(decide_score(reviewText)) AS y FROM reviews GROUP BY id")
        g = gold["Movie Q10"].set_axis(["movieId", "g"], axis=1).drop_duplicates("movieId", keep="last")
        U["Movie Q10"] = s.merge(g, on="movieId")
    if "E-com Q1" in queries:
        p = e.sql(f"SELECT CAST(id AS VARCHAR) AS id, decide_raw(text, {SB.lit(SF.NEWQ['ecom_q1'])}) AS p "
                  f"FROM products")
        p["y"], p["g"] = (p.p >= 0.5).astype(int), p.id.isin(set(gold["E-com Q1"].id)).astype(int)
        U["E-com Q1"] = p
    if "E-com Q5" in queries:
        p = e.sql("SELECT CAST(id AS VARCHAR) AS id, decide_choice(text, 'ecom_q5') AS y FROM apparel")
        U["E-com Q5"] = p.merge(gold["E-com Q5"].rename(columns={"category": "g"}), on="id")
    if "E-com Q7" in queries:
        p = e.sql(f"""SELECT CAST(a.id AS VARCHAR) AS a, CAST(b.id AS VARCHAR) AS b,
                      decide_raw('Product 1:' || chr(10) || a.text || chr(10) || chr(10) || 'Product 2:' || chr(10)
                                 || b.text, {SB.lit(SF.NEWQ['ecom_q7'])}) AS p FROM cheap a JOIN cheap b ON TRUE""")
        gs = set(gold["E-com Q7"].id)
        p["y"], p["g"] = (p.p >= 0.5).astype(int), (p.a + "-" + p.b).isin(gs).astype(int)
        U["E-com Q7"] = p
    for q, tab, colname, key in [("MMQA Q3a", "lizzy", "title", "mmqa_comedy"),
                                 ("MMQA Q3f", "lizzy", "title", "mmqa_romcom"),
                                 ("MMQA Q6a", "tampa", "airlines", "mmqa_frankfurt"),
                                 ("MMQA Q6b", "tampa", "airlines", "mmqa_germany"),
                                 ("MMQA Q6c", "tampa", "airlines", "mmqa_europe")]:
        if q in queries:
            qid = q.rsplit("Q", 1)[1].lower()
            gt = set(json.loads((SB.SEMBENCH / "files" / "mmqa" / "query" / "natural_language" / f"q{qid}.json")
                                .read_text())["ground_truth"])
            p = e.sql(f"SELECT {colname} AS name, decide_raw(state, {SB.lit(SF.NEWQ[key])}) AS p FROM {tab}")
            p["y"], p["g"] = (p.p >= 0.5).astype(int), p.name.isin(gt).astype(int)
            p.attrs["gold_size"] = len(gt)
            U[q] = p
    if "Cars Q1" in queries or "Cars Q4" in queries or "Cars Q10" in queries:
        _, _, cg = SB.cars_tables()
        cg = cg.set_index("complaint_id")
    if "Cars Q1" in queries:
        p = e.sql(f"SELECT complaint_id, car_id, decide_raw(summary, {SB.lit(SB.Q['crash'])}) AS p FROM complaints")
        p["y"], p["g"] = (p.p >= 0.5).astype(int), cg.loc[p.complaint_id, "crash"].astype(int).values
        U["Cars Q1"] = p
    if "Cars Q4" in queries:
        p = e.sql(f"""SELECT s.complaint_id, c.car_id, 2026 - c.year AS age,
                      decide_raw(s.summary, {SB.lit(SB.Q['engine'])}) AS p FROM cars c JOIN complaints s
                      ON c.car_id = s.car_id""")
        p["y"] = (p.p >= 0.5).astype(int)
        p["g"] = (cg.loc[p.complaint_id, "component_class"] == "ENGINE").astype(int).values
        U["Cars Q4"] = p
    if "Cars Q10" in queries:
        p = e.sql("""SELECT c.complaint_id, c.car_id, decide_choice(c.summary, 'cars_q10') AS y FROM cars p
                     JOIN complaints c ON p.car_id = c.car_id""")
        p["y"] = p.y.astype(str).str.lower()
        p["g"] = cg.loc[p.complaint_id, "component_class"].str.lower().values
        U["Cars Q10"] = p
    return U


# ================================================================================================= metrics (weights)


def _f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else 0.0


def _agg(est, gt):
    return 1 / (1 + abs(est - gt) / abs(gt)) if gt else (1.0 if est == gt else 0.0)


def _rep(x, w):
    return np.repeat(np.asarray(x), w.astype(int))


def cluster_ids(q: str, u: pd.DataFrame) -> np.ndarray:
    """The resampling unit of each row: a review, a movie, a product, a car (with its complaints)."""
    if q.startswith("Cars"):
        return u.car_id.values
    if q == "E-com Q7":
        return np.zeros(len(u))          # handled by product weights in metric()
    return np.arange(len(u))


def metric(q: str, u: pd.DataFrame, w: np.ndarray | None = None) -> float:
    """SemBench's metric for query q from per-unit rows, with multiplicities w over the query's resampling units
    (w=None: the full data)."""
    from scipy.stats import spearmanr
    from sklearn.metrics import adjusted_rand_score, precision_recall_fscore_support
    if q == "E-com Q7":
        ids = sorted(set(u.a))
        ix = {i: k for k, i in enumerate(ids)}
        wp = np.ones(len(ids)) if w is None else w
        ww = wp[u.a.map(ix).values] * wp[u.b.map(ix).values]
        return _f1((ww * u.y * u.g).sum(), (ww * u.y * (1 - u.g)).sum(), (ww * (1 - u.y) * u.g).sum())
    if q == "Movie Q7":
        wv = np.ones(len(u)) if w is None else w
        g, y = u.g.values, u.y.values
        G = (g[:, None] != g[None, :]).astype(float)
        P = (y[:, None] != y[None, :]).astype(float)
        f = lambda M: 0.5 * wv @ M @ wv
        return _f1(f(G * P), f((1 - G) * P), f(G * (1 - P)))
    if q.startswith("Cars"):
        cars = u.car_id.values
        if w is None:
            rw = np.ones(len(u))
        else:
            rw = w[0][np.searchsorted(w[1], cars)]       # (weights, sorted car ids)
    else:
        rw = np.ones(len(u)) if w is None else w
    if q in ("Movie Q3", "Movie Q4", "Movie Q8"):
        g, y = u.g.values, u.y.values
        if q == "Movie Q3":
            return _agg((rw * y).sum(), (rw * g).sum())
        if q == "Movie Q4":
            return _agg((rw * y).sum() / rw.sum(), (rw * g).sum() / rw.sum())
        rel = []
        for ys, gs in [((rw * y).sum(), (rw * g).sum()), ((rw * (1 - y)).sum(), (rw * (1 - g)).sum())]:
            rel.append(abs(ys - gs) / gs if gs else (1.0 if ys else None))
        rel = [r for r in rel if r is not None]
        return 1 / (1 + np.mean(rel))
    if q in ("Movie Q9", "Movie Q10"):
        r = spearmanr(_rep(u.y, rw), _rep(u.g, rw)).statistic
        return 0.0 if np.isnan(r) else float(r)
    if q == "E-com Q5":
        return float(adjusted_rand_score(_rep(u.g, rw), _rep(u.y.fillna("none"), rw)))
    if q == "Cars Q10":
        return float(precision_recall_fscore_support(_rep(u.g, rw), _rep(u.y.fillna("none"), rw), average="macro",
                                                     zero_division=0)[2])
    if q == "Cars Q4":
        a, y, g = u.age.values, u.y.values, u.g.values
        est = (rw * y * a).sum() / (rw * y).sum()
        car = pd.DataFrame({"c": u.car_id, "w": rw, "g": g, "a": a}).groupby("c").agg(w=("w", "first"),
                                                                                      g=("g", "max"), a=("a", "first"))
        gt = (car.w * car.g * car.a).sum() / (car.w * car.g).sum()
        return _agg(est, gt)
    if q == "Cars Q1":
        car = pd.DataFrame({"c": u.car_id, "w": rw, "g": u.g, "y": u.y}).groupby("c").agg(
            w=("w", "first"), g=("g", "max"), y=("y", "max"))
        return _f1((car.w * car.y * car.g).sum(), (car.w * car.y * (1 - car.g)).sum(),
                   (car.w * (1 - car.y) * car.g).sum())
    if q.startswith("MMQA"):               # as the MMQA evaluator: every returned row counts, recall over the list
        tp, fp = (rw * u.y * u.g).sum(), (rw * u.y * (1 - u.g)).sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / u.attrs["gold_size"] if u.attrs.get("gold_size") else 0.0
        return 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return _f1((rw * u.y * u.g).sum(), (rw * u.y * (1 - u.g)).sum(), (rw * (1 - u.y) * u.g).sum())


BOOTABLE = ["Movie Q3", "Movie Q4", "Movie Q7", "Movie Q8", "Movie Q9", "Movie Q10", "E-com Q1", "E-com Q5",
            "E-com Q7", "MMQA Q3a", "MMQA Q3f", "Cars Q1", "Cars Q4", "Cars Q10"]


def bootstrap(q: str, ua: pd.DataFrame, ub: pd.DataFrame, n: int = B, seed: int = 20261109) -> np.ndarray:
    """Paired bootstrap of metric(a) - metric(b): the same resample of the query's units for both engines."""
    rng = np.random.default_rng(seed)
    if q == "E-com Q7":
        k = len(set(ua.a))
        draw = lambda: rng.multinomial(k, np.ones(k) / k).astype(float)
        return np.array([(lambda w: metric(q, ua, w) - metric(q, ub, w))(draw()) for _ in range(n)])
    if q.startswith("Cars"):
        cars = np.sort(ua.car_id.unique())
        assert set(ub.car_id.unique()) == set(cars)
        out = []
        for _ in range(n):
            w = rng.multinomial(len(cars), np.ones(len(cars)) / len(cars)).astype(float)
            out.append(metric(q, ua, (w, cars)) - metric(q, ub, (w, cars)))
        return np.array(out)
    assert len(ua) == len(ub)
    out = []
    for _ in range(n):
        w = rng.multinomial(len(ua), np.ones(len(ua)) / len(ua)).astype(float)
        out.append(metric(q, ua, w) - metric(q, ub, w))
    return np.array(out)


# ========================================================================================================= collect


def collect(name: str) -> None:
    """Answers, SemBench scores and units of every query the engine has decided (no model calls)."""
    e = engine(name)
    gold = S.setup(e)
    N = S.needs(e)
    evs = SF.evaluators()
    rows, done = [], []
    for part in S.PARTS:
        need = S.part_texts(N, part)
        if name.startswith("llm:"):
            miss = {k: len(e.v.missing(k, t)) for k, t in need.items()}
            if any(miss.values()):
                print(f"  {name} {part}: not complete {miss}", flush=True)
                continue
        try:
            ans = S.answers(e, part)
        except Exception as ex:                        # noqa: BLE001 - a part whose decisions are not all on file
            print(f"  {name} {part}: not scored ({type(ex).__name__}: {str(ex)[:160]})", flush=True)
            continue
        for q, df in ans.items():
            rows.append({"engine": name, "query": q, **S.score_query(evs, q, df, gold), "rows": len(df),
                         "answer": df.head(20).to_json(orient="values")})
        done += [q for q in S.PART_QUERIES[part]]
    A = pd.DataFrame(rows)
    U = units(e, gold, done)
    chk = []
    for q, u in U.items():
        if q in A["query"].values:
            ev = float(A.loc[A["query"] == q, "quality"].iloc[0])
            mine = metric(q, u)
            chk.append({"query": q, "evaluator": ev, "per_row": mine, "check": abs(ev - mine) < 1e-6})
    C = pd.DataFrame(chk)
    A = A.merge(C[["query", "per_row", "check"]], on="query", how="left") if len(C) else A
    A.to_csv(OUT / f"scores_{tag(name)}.csv", index=False)
    with open(OUT / f"units_{tag(name)}.pkl", "wb") as f:
        pickle.dump(U, f)
    print(A[["query", "metric", "quality", "rows"] + (["per_row", "check"] if len(C) else [])]
          .to_string(index=False), flush=True)


# ============================================================================================================ costs


def dm_rates(model: str) -> dict[str, float]:
    """Decisions per second per question key, measured on the runs that fetched them."""
    t = json.loads((SB.ROOT / "results" / "sembench" / "throughput.json").read_text())
    r = {"clear": t[f"{model}|movie"], "pos": t[f"{model}|movie"], "crash": t[f"{model}|cars"],
         "engine": t[f"{model}|cars"], "ref": t[f"{model}|movie"]}
    log = DM_RATE_LOG / f"sembench-{model}.log"
    if log.exists():
        last = {}
        for line in log.read_text().splitlines():
            m = re.match(r"\s+\S+ (\w+): (\d+)/(\d+) decided, (\d+)s", line)
            if m:
                last[m.group(1)] = (int(m.group(3)), int(m.group(4)))
        for k, (n, s) in last.items():
            if s > 0 and n >= 100 and k != "pos":
                r[k] = n / s
        if "pos" in last:                      # rev1's movie yes/no fetch (1,617 reviews); E4's rate is kept for pos
            r["pos_rev1"] = last["pos"][0] / max(1, last["pos"][1])
    pw = SB.ROOT / "results" / "sembench" / f"cost_{model}_pairwise.csv"
    if pw.exists() and "same" not in r:        # E4's pairwise run (pplx-decider-v1.2)
        x = pd.read_csv(pw).iloc[0]
        r["same"] = r["opp"] = float(x.decisions_per_s)
    r.setdefault("score", r.get("pos_rev1", r["pos"]))        # scores were not timed: the yes/no rate
    for k in ("ecom_q5", "cars_q10"):
        r.setdefault(k, r.get("ecom_q1", r["pos"]))
    return r


def question_text(key: str) -> str:
    if key in S.CHOICE:
        sp = S.CHOICE[key]
        return sp["instructions"] + " ".join(f"{c}: {d}" for c, d in sp["criteria"].items())
    if key in S.SCORE:
        return S.SCORE[key]["instructions"] + " ".join(S.SCORE[key]["criteria"])
    return S.YESNO[key]


def token_model(model: str, e) -> tuple[dict, tuple[float, float]]:
    """E4's recorded prompt tokens per (question, text), and a linear fit tokens ~ characters (text + question)."""
    u = pd.read_parquet(SB.ROOT / "results" / "sembench" / "usage" / f"{model}.parquet")
    rec = {(a, b): t for a, b, t in zip(u.qh, u.ih, u.input_tokens) if t}
    texts = S.col(e, "SELECT DISTINCT reviewText FROM reviews WHERE reviewText IS NOT NULL") + \
        S.col(e, "SELECT summary FROM complaints")
    xs, ys = [], []
    for k in ("clear", "pos", "crash", "engine"):
        qh = h(S.YESNO[k])
        for t in texts:
            v = rec.get((qh, h(t)))
            if v:
                xs.append(len(t) + len(S.YESNO[k]))
                ys.append(v)
    b, a = np.polyfit(np.array(xs, float), np.array(ys, float), 1)
    return rec, (a, b)


def dm_costs(model: str, e, N: dict) -> pd.DataFrame:
    """Per query: decisions, prompt tokens, dollars and wall time. Dollars (`usd_central`, `usd_low`, `usd_high`): prompt
    tokens at the decision-model API list price (cost_rev.DM_LIST_PRICE, 2026-11-11). `usd_a100_*`: GPU-seconds,
    each decision's prompt tokens over the model's input-token throughput on one A100 with the server kept busy
    (cost_rev.sat_tokens_per_s, measured 2026-11-10 by decide/throughput_sat.py on SemBench's reviews and complaints;
    reviews' rate for Movie questions, complaints' for Cars, the lower of the two otherwise). Prompt tokens are those
    the server reported in E4 for Movie and Cars yes/no questions, otherwise a linear fit on characters.
    `usd_gd2`: the basis used until 2026-11-10 (cost_rev.GD2_RATE times each question's slowdown against E4's Movie
    yes/no fetch), kept for comparison; GD2's elephant-1 rate was measured on a runtime elephant-1 no longer uses."""
    from .cost_rev import DM_LIST_PRICE, GD2_RATE, GPU_HOUR, sat_tokens_per_s
    rec, (a, b) = token_model(model, e)
    rates = dm_rates(model)
    ref = rates["ref"]
    rows = []
    for q in HEADLINE + ["Movie Q5 pairwise", "Movie Q6 pairwise", "Movie Q7 pairwise"]:
        n = tok = 0
        wall = gpu_s = gpu_s_gd2 = 0.0
        est = False
        for k, texts in N[q].items():
            ts = {h(t): t for t in texts}
            n += len(ts)
            qh, ql = h(S.YESNO.get(k, "")), len(question_text(k))
            tk = 0.0
            for i, t in ts.items():
                v = rec.get((qh, i))
                if not v:
                    v, est = a + b * (len(t) + ql), True
                tk += v
            tok += tk
            kind = "movie" if k in MOVIE_KEYS else "cars" if k in CARS_KEYS else "other"
            gpu_s += tk / sat_tokens_per_s(model, kind)
            rk = rates.get(k, rates["pos"])
            wall += len(ts) / rk
            gpu_s_gd2 += len(ts) / GD2_RATE[model] * ref / rk
        r = {"engine": model, "query": q, "decisions": n, "prompt_tokens": tok, "tokens_estimated": est,
             "gpu_s": gpu_s, "gpu_s_gd2": gpu_s_gd2, "wall_s": wall}
        for c, v in GPU_HOUR.items():
            r[f"usd_a100_{c}"] = gpu_s / 3600 * v
        for c in ("central", "low", "high"):
            r[f"usd_{c}"] = tok / 1e6 * DM_LIST_PRICE[model][c]
        r["usd_gd2"] = gpu_s_gd2 / 3600 * GPU_HOUR["central"]
        rows.append(r)
    return pd.DataFrame(rows)


def llm_costs(e, N: dict) -> pd.DataFrame:
    queries = [q for q in HEADLINE + ["Movie Q5 pairwise", "Movie Q6 pairwise", "Movie Q7 pairwise"]
               if all(not e.v.missing(k, t) for k, t in N[q].items())]
    C = pd.DataFrame(S.cost_rows(e, N, queries))
    if C.empty:
        C = pd.DataFrame(columns=["query", "decisions", "usd_central", "usd_low", "usd_high", "wall_s"])
    return C.rename(columns={"wall_s_at_concurrency": "wall_s"})


# ============================================================================================================ table


def published() -> pd.DataFrame:
    P = {**{("Movie " + k if not k.startswith("Cars") else k): v for k, v in SB.PUBLISHED.items()}, **SF.PUBLISHED}
    rows = []
    for q, d in P.items():
        best = max(d.items(), key=lambda kv: (kv[1][1], -kv[1][0]))      # best quality, then cheapest
        rows.append({"query": q, "pub_system": best[0], "pub_quality": best[1][1], "pub_usd": best[1][0],
                     "pub_latency_s": best[1][2],
                     "pub_ties": ", ".join(s for s, v in d.items() if v[1] == best[1][1])})
    return pd.DataFrame(rows).set_index("query")


def fmt_usd(x: float) -> str:
    if x != x:
        return ""
    if x == 0:
        return "$0"
    return f"${x:.2g}" if x < 0.01 else f"${x:.3f}" if x < 1 else f"${x:.2f}"


def fmt_s(x: float) -> str:
    return "" if x != x else f"{x:.0f}s" if x >= 10 else f"{x:.1f}s"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def table() -> dict:
    scores = {n: pd.read_csv(OUT / f"scores_{tag(n)}.csv").set_index("query")
              for n in DMS + [LLM] if (OUT / f"scores_{tag(n)}.csv").exists()}
    U = {}
    for n in scores:
        with open(OUT / f"units_{tag(n)}.pkl", "rb") as f:
            U[n] = pickle.load(f)
    # costs (needs the tables for texts and decisions)
    e = S.VerbalEngine(LLM)
    S.setup(e)
    N = S.needs(e)
    costs = {n: dm_costs(n, e, N).set_index("query") for n in DMS}
    costs[LLM] = llm_costs(e, N).set_index("query")
    pub = published()
    rows, nums = [], {}
    boots = {}
    for q in HEADLINE:
        r = {"query": q, "decision type": DTYPE[q], "metric": METRIC[q],
             "decisions": int(costs[E1].loc[q, "decisions"])}
        for n in [E1, LLM]:
            s = SHORT[n]
            ok = n in scores and q in scores[n].index
            r[f"{s} quality"] = float(scores[n].loc[q, "quality"]) if ok else np.nan
            okc = q in costs[n].index
            r[f"{s} $"] = float(costs[n].loc[q, "usd_central"]) if okc and ok else np.nan
            r[f"{s} wall s"] = float(costs[n].loc[q, "wall_s"]) if okc and ok else np.nan
        for k in ["pub_system", "pub_quality", "pub_usd", "pub_latency_s"]:
            r[k] = pub.loc[q, k] if q in pub.index else np.nan
        a, b = r["elephant-1 quality"], r["gpt-oss-120b quality"]
        r["diff"] = a - b if b == b else np.nan
        r["verdict"] = ("" if b != b else "beats" if a > b + DELTA else "matches" if a >= b - DELTA else "worse")
        if b == b and q in BOOTABLE and q in U.get(E1, {}) and q in U.get(LLM, {}):
            d = bootstrap(q, U[E1][q], U[LLM][q])
            boots[q] = d
            lo, hi = np.percentile(d, [2.5, 97.5])
            r["diff CI95"] = f"[{lo:+.3f}, {hi:+.3f}]"
            r["boot"] = ("better" if lo > 0 else "worse" if hi < 0 else "non-inferior" if lo > -DELTA
                         else "inconclusive")
            r["P(diff >= -delta)"] = float((d >= -DELTA).mean())
        elif b == b:
            r["diff CI95"], r["boot"] = "exact (LIMIT or tiny gold)", ""
        r["cost ratio (gpt/e1)"] = r["gpt-oss-120b $"] / r["elephant-1 $"] if r["gpt-oss-120b $"] == r[
            "gpt-oss-120b $"] else np.nan
        rows.append(r)
    H = pd.DataFrame(rows)
    H.to_csv(OUT / "headline.csv", index=False)
    # wide: every engine, quality and cost
    W = []
    for q in HEADLINE + ["Movie Q5 pairwise", "Movie Q6 pairwise", "Movie Q7 pairwise", "Movie Q9 by P(positive)"]:
        r = {"query": q}
        for n in DMS + [LLM]:
            s = SHORT[n]
            ok = n in scores and q in scores[n].index
            r[f"{s} quality"] = float(scores[n].loc[q, "quality"]) if ok else np.nan
            okc = ok and q in costs[n].index
            r[f"{s} $"] = float(costs[n].loc[q, "usd_central"]) if okc else np.nan
            if n != LLM:
                r[f"{s} $ A100"] = float(costs[n].loc[q, "usd_a100_central"]) if okc else np.nan
                r[f"{s} $ low"] = float(costs[n].loc[q, "usd_low"]) if okc else np.nan
            else:
                r[f"{s} $ low"] = float(costs[n].loc[q, "usd_low"]) if okc else np.nan
                r[f"{s} $ high"] = float(costs[n].loc[q, "usd_high"]) if okc else np.nan
            r[f"{s} wall s"] = float(costs[n].loc[q, "wall_s"]) if okc else np.nan
        qq = q.replace(" pairwise", "").replace(" by P(positive)", "")
        r["best published"] = pub.loc[qq, "pub_quality"] if qq in pub.index else np.nan
        r["best published system"] = pub.loc[qq, "pub_system"] if qq in pub.index else ""
        W.append(r)
    Wd = pd.DataFrame(W)
    Wd.to_csv(OUT / "wide.csv", index=False)
    # consistency checks of the per-row metrics
    checks = {n: scores[n]["check"].dropna().astype(bool).to_dict() for n in scores if "check" in scores[n]}
    # totals
    have = H[H["gpt-oss-120b quality"].notna()]
    tot = {"queries_compared": int(len(have)), "beats": int((have.verdict == "beats").sum()),
           "matches": int((have.verdict == "matches").sum()), "worse": int((have.verdict == "worse").sum()),
           "delta": DELTA}
    tot["matches_or_beats"] = tot["beats"] + tot["matches"]
    if "boot" in have:
        bt = have[have.boot.isin(["better", "worse", "non-inferior", "inconclusive"])]
        tot["boot_queries"] = int(len(bt))
        for k in ["better", "worse", "non-inferior", "inconclusive"]:
            tot[f"boot_{k}"] = int((bt.boot == k).sum())
    e1c, gpc = have["elephant-1 $"].sum(), have["gpt-oss-120b $"].sum()
    tot.update({"e1_usd_total": e1c, "gpt_usd_total": gpc, "cost_ratio_total": gpc / e1c if e1c else np.nan,
                "cost_ratio_median": float(have["cost ratio (gpt/e1)"].median()),
                "cost_ratio_min": float(have["cost ratio (gpt/e1)"].min()),
                "cost_ratio_max": float(have["cost ratio (gpt/e1)"].max()),
                "e1_wall_total_s": float(have["elephant-1 wall s"].sum()),
                "gpt_wall_total_s": float(have["gpt-oss-120b wall s"].sum()),
                "e1_quality_mean": float(have["elephant-1 quality"].mean()),
                "gpt_quality_mean": float(have["gpt-oss-120b quality"].mean()),
                "e1_usd_total_all21": float(H["elephant-1 $"].sum()),
                "pub_usd_total_compared": float(have.pub_usd.sum())})
    from .cost_rev import GPU_HOUR, PRICES
    lo = sum(costs[E1].loc[q, "usd_low"] for q in have["query"])
    hi = sum(costs[E1].loc[q, "usd_high"] for q in have["query"])
    glo = sum(costs[LLM].loc[q, "usd_low"] for q in have["query"])
    ghi = sum(costs[LLM].loc[q, "usd_high"] for q in have["query"])
    tot.update({"e1_usd_total_low": lo, "e1_usd_total_high": hi, "gpt_usd_total_low": glo,
                "gpt_usd_total_high": ghi, "cost_ratio_range": [glo / hi if hi else None, ghi / lo if lo else None],
                "e1_usd_gd2_total": float(sum(costs[E1].loc[q, "usd_gd2"] for q in have["query"])),
                "e1_usd_a100_total": float(sum(costs[E1].loc[q, "usd_a100_central"] for q in have["query"]))})
    json.dump({"totals": tot, "checks": checks}, open(OUT / "headline_totals.json", "w"), indent=1, default=float)
    # markdown
    show = H.copy()
    for s in ["elephant-1", "gpt-oss-120b"]:
        show[f"{s} quality"] = show[f"{s} quality"].map(lambda x: "" if x != x else f"{x:.2f}")
        show[f"{s} $"] = show[f"{s} $"].map(fmt_usd)
        show[f"{s} wall s"] = show[f"{s} wall s"].map(fmt_s)
    show["best published"] = [f"{sy} {qu:.2f}, {fmt_usd(c)}" if qu == qu else "" for sy, qu, c in
                              zip(H.pub_system, H.pub_quality, H.pub_usd)]
    show["cost ratio (gpt/e1)"] = show["cost ratio (gpt/e1)"].map(lambda x: "" if x != x else f"{x:.1f}x")
    show["diff"] = show["diff"].map(lambda x: "" if x != x else f"{x:+.2f}")
    cols = ["query", "decision type", "metric", "decisions", "elephant-1 quality", "elephant-1 $", "elephant-1 wall s",
            "gpt-oss-120b quality", "gpt-oss-120b $", "gpt-oss-120b wall s", "best published", "diff", "verdict",
            "diff CI95", "boot", "cost ratio (gpt/e1)"]
    (OUT / "headline.md").write_text(md_table(show[[c for c in cols if c in show]]) + "\n")
    wshow = Wd.copy()
    for c in wshow.columns:
        if c.endswith("quality") or c == "best published":
            wshow[c] = wshow[c].map(lambda x: "" if x != x else f"{x:.2f}")
        elif c.endswith(" $"):
            wshow[c] = wshow[c].map(fmt_usd)
        elif c.endswith("wall s"):
            wshow[c] = wshow[c].map(fmt_s)
    (OUT / "wide.md").write_text(md_table(wshow) + "\n")
    D = details(U)
    D.to_csv(OUT / "headline_details.csv", index=False)
    print((OUT / "headline.md").read_text())
    print(json.dumps(tot, indent=1, default=float))
    return {"H": H, "W": Wd, "tot": tot, "costs": costs, "U": U, "boots": boots, "D": D}


def details(U: dict) -> pd.DataFrame:
    """Per query and engine, what the decisions did against the gold: for yes/no queries the rows decided yes and
    the true and false positives (per scored unit: car for Cars Q1, pair for Q7 and E-com Q7, row otherwise); the
    per-decision accuracy for choices; Spearman for scores."""
    from scipy.stats import spearmanr
    rows = []
    for n, Un in U.items():
        for q, u in Un.items():
            r = {"engine": n, "query": q, "units": len(u)}
            if q == "Movie Q7":
                g, y = u.g.values, u.y.values
                G, P = g[:, None] != g[None, :], y[:, None] != y[None, :]
                iu = np.triu_indices(len(u), 1)
                G, P = G[iu], P[iu]
                r.update({"units": len(G), "gold_pos": int(G.sum()), "said_yes": int(P.sum()),
                          "tp": int((G & P).sum()), "fp": int((~G & P).sum()), "fn": int((G & ~P).sum()),
                          "decision_acc": float((u.g == u.y).mean()), "decision_yes_rate": float(u.y.mean()),
                          "decision_gold_rate": float(u.g.mean())})
            elif q == "Cars Q1":
                c = u.groupby("car_id").agg(g=("g", "max"), y=("y", "max"))
                r.update({"units": len(c), "gold_pos": int(c.g.sum()), "said_yes": int(c.y.sum()),
                          "tp": int((c.g & c.y).sum()), "fp": int(((1 - c.g) & c.y).sum()),
                          "fn": int((c.g & (1 - c.y)).sum()), "decision_acc": float((u.g == u.y).mean())})
            elif q in ("Movie Q9", "Movie Q10"):
                r.update({"spearman": float(spearmanr(u.y, u.g).statistic), "mean_score": float(u.y.mean())})
            elif q in ("E-com Q5", "Cars Q10"):
                r.update({"decision_acc": float((u.y.astype(str).str.lower() == u.g.astype(str).str.lower()).mean()),
                          "unanswered": int(u.y.isna().sum() + (u.y.astype(str) == "None").sum())})
            elif {"g", "y"} <= set(u.columns):
                g, y = u.g.astype(int).values, u.y.astype(int).values
                r.update({"gold_pos": int(g.sum()), "said_yes": int(y.sum()), "tp": int((g & y).sum()),
                          "fp": int(((1 - g) & y).sum()), "fn": int((g & (1 - y)).sum()),
                          "decision_acc": float((g == y).mean())})
            rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================================ numbers and summary


def numbers_and_summary(res: dict) -> None:
    H, tot, D = res["H"], res["tot"], res["D"]
    cen = pd.read_csv(OUT / "census_expressible.csv") if (OUT / "census_expressible.csv").exists() else None
    agr = json.loads((OUT / "census_agreement.json").read_text()) if (OUT / "census_agreement.json").exists() else {}
    have = H[H["gpt-oss-120b quality"].notna()]
    N: dict[str, dict] = {}

    def add(k, v, desc, src="results/rev1/sembench_headline/headline.csv"):
        N[k] = {"value": (None if isinstance(v, float) and v != v else v), "description": desc, "source": src}
    add("SemHeadQueries", len(H), "SemBench text queries expressible as decisions (all run with elephant-1)")
    add("SemHeadCompared", len(have), "queries with a gpt-oss-120b answer so far")
    add("SemHeadDelta", DELTA, "tolerance for 'matches' on SemBench's quality scale (absolute)")
    for k in ["beats", "matches", "worse", "matches_or_beats"]:
        add(f"SemHead{k.title().replace('_', '')}", tot[k], f"elephant-1 vs gpt-oss-120b: {k} (point estimate, delta)")
    for k in ["better", "worse", "non-inferior", "inconclusive"]:
        if f"boot_{k}" in tot:
            add(f"SemHeadBoot{k.title().replace('-', '')}", tot[f"boot_{k}"],
                f"paired bootstrap over rows (95% CI of elephant-1 minus gpt-oss): {k}; of {tot.get('boot_queries')}")
    for k, d in [("e1_usd_total", "elephant-1, $ for the compared queries (central)"),
                 ("gpt_usd_total", "gpt-oss-120b, $ for the compared queries (list price, central)"),
                 ("cost_ratio_total", "gpt-oss-120b $ / elephant-1 $, compared queries"),
                 ("cost_ratio_median", "median per-query cost ratio"), ("cost_ratio_min", "smallest per-query ratio"),
                 ("cost_ratio_max", "largest per-query ratio"), ("e1_wall_total_s", "elephant-1 wall seconds, total"),
                 ("gpt_wall_total_s", "gpt-oss-120b wall seconds at 8 calls in flight, total"),
                 ("e1_quality_mean", "mean quality, elephant-1"), ("gpt_quality_mean", "mean quality, gpt-oss-120b"),
                 ("e1_usd_total_all21", "elephant-1 $ for all 21 queries"),
                 ("e1_usd_total_low", "elephant-1 $ at $1.79/GPU-h"), ("e1_usd_total_high", "at $3.43/GPU-h"),
                 ("gpt_usd_total_low", "gpt-oss $ at the lowest list price"),
                 ("gpt_usd_total_high", "gpt-oss $ at the highest list price"),
                 ("e1_usd_gd2_total", "elephant-1 $ on the basis used until 2026-11-10 (GD2 rate, reference runtime)"),
                 ("pub_usd_total_compared", "best published system's $ (SemBench Table 4), compared queries")]:
        add("SemHead" + "".join(w.title() for w in k.split("_")), tot.get(k), d,
            "results/rev1/sembench_headline/headline_totals.json")
    for _, r in H.iterrows():
        q = r["query"].replace(" ", "").replace("-", "")
        add(f"SemHead{q}E1", round(r["elephant-1 quality"], 4), f"{r['query']}: elephant-1 quality")
        if r["gpt-oss-120b quality"] == r["gpt-oss-120b quality"]:
            add(f"SemHead{q}Gpt", round(r["gpt-oss-120b quality"], 4), f"{r['query']}: gpt-oss-120b quality")
    if cen is not None:
        key = {"SemBench (paper, text)": "SemBench", "LROBench, one operator": "LROOne",
               "LROBench, several operators": "LROSeveral", "UDA-Bench (text)": "UDA", "all": "All"}
        for _, r in cen.iterrows():
            k = key[r.benchmark]
            add(f"CensusExpr{k}", int(r.expressible), f"{r.benchmark}: decision-expressible queries",
                "results/rev1/sembench_headline/census_expressible.csv")
            add(f"CensusExpr{k}N", int(r.queries), f"{r.benchmark}: text-only queries",
                "results/rev1/sembench_headline/census_expressible.csv")
            add(f"CensusExpr{k}Share", float(r.share), f"{r.benchmark}: share decision-expressible",
                "results/rev1/sembench_headline/census_expressible.csv")
        for k, v in agr.items():
            add("CensusAgree" + "".join(w.title() for w in re.split(r"[_/\-.]", k)), v, k,
                "results/rev1/sembench_headline/census_agreement.json")
    (OUT / "numbers.json").write_text(json.dumps(N, indent=1, default=float))
    write_summary(H, tot, D, cen, agr)


# Causes read from the rows (shown for a query once gpt-oss-120b has answered it)
NOTES = {
    "MMQA Q6a": "The table lists each airline's destinations from Tampa (e.g. 'Airline: Emirates / Destinations: "
                "Dubai-International'). elephant-1 answers about the airline rather than the listed destinations: it says "
                "yes to Emirates and flydubai (whose only listed destination is Dubai) for Frankfurt, Germany and Europe, "
                "and to Delta (Amsterdam, Atlanta, Boston, ...) for Germany. gpt-oss-120b makes no false positive on "
                "Q6a-c; it reads the list and supplies the geography (Frankfurt is in Germany, Amsterdam in Europe).",
    "MMQA Q3f": "'Romantic comedy' from a one-paragraph description: elephant-1 also says yes to Bachelorette, Mean "
                "Girls and That's What She Said, which the gold lists as comedies only; gpt-oss-120b to the last one.",
    "E-com Q7": "One decision per ordered pair of the 89 products priced at most 500 (7,921 pairs, 173 gold). The gold's "
                "'same category' is SemBench's fine-grained article type (T-shirts vs. shirts). elephant-1 finds all 173 "
                "but says yes to 76 other pairs (49 of the same brand and a different article type, 13 of the same type "
                "and a different brand); gpt-oss-120b says yes to 24 other pairs, all of the same brand and a different "
                "type, and misses 3.",
    "Movie Q2": "LIMIT 5 over taken_3, which has 14 positive reviews among 120: elephant-1's five most confident "
                "include one negative review; gpt-oss-120b's five most confident (stated confidence 95 and 90) are all "
                "positive.",
    "Movie Q5": "gpt-oss-120b's confidences come in steps of 5, so its ten most confident pairs are drawn by the hash "
                "tie-break from 420 pairs at the same probability; one of the ten is wrong (likewise Q6).",
}


def write_summary(H, tot, D, cen, agr) -> None:
    have = H[H["gpt-oss-120b quality"].notna()]
    worse = have[have.verdict == "worse"]
    d = D.set_index(["query", "engine"])
    L = ["# SemBench headline: a 9B decision model against gpt-oss-120b, and how many benchmark queries are decisions",
         "",
         f"Status: {len(have)} of {len(H)} decision-expressible SemBench queries have a gpt-oss-120b answer; the rest "
         "are running (`results/rev1/sembench_headline/scripts/run_gptoss.sh`, logs in `logs/`), and "
         "`scripts/post_gptoss.sh` rebuilds every file here when they finish. Regenerate by hand with "
         "`python -m decide.sembench_headline --collect llm:gpt-oss-120b --table`.", "",
         "## What was run", "",
         "- Queries: SemBench's 21 text queries that can be asked as decisions (sembench_full.py COVERAGE), at the "
         "SemBench paper's scales (Movie sf 2,000; E-commerce sf 500; MMQA sf 200; Cars 19,657 complaints). Plans and "
         "decisions per query are those of E4 (decide/sembench.py) and decide/sembench_full.py; Movie Q5-Q7 use E4's "
         "factorized plan (one positivity decision per review, combined per pair). Scored with SemBench's own "
         "evaluators.",
         "- elephant-1 (9B decision model), rule raw (its own probability at 0.5; argmax for choice; expected score), "
         "no labels. Its rev1 sembench_full runs stopped at the scoring step (KeyError on MMQA's gold); every decision "
         "was on file and is replayed here without model calls.",
         "- gpt-oss-120b (watsonx, through the local gateway): new engine `llm:<model>` (decide/sembench_llm.py), one "
         "call per decision, decide/llm.py's `zero` prompt verbatim for yes/no with P(yes) from the stated answer and "
         "confidence (as in DecideBench); choice and score questions with prompts written in the same style "
         "(CHOICE_SYSTEM, SCORE_SYSTEM in sembench_llm.py) carrying the decision models' own question. Temperature 0, "
         "8 calls in flight; every call's tokens (completion includes reasoning) and latency are in `llm/`.",
         "", "## Headline table", "", (OUT / "headline.md").read_text(), "",
         f"Columns: quality is SemBench's metric on the paper's scale. 'matches' = within {DELTA} of gpt-oss-120b, "
         f"'beats' = more than {DELTA} above, 'worse' = more than {DELTA} below. `diff CI95`: paired bootstrap of "
         f"elephant-1 minus gpt-oss-120b over the query's rows ({B} resamples of reviews, products, movies, or cars "
         "with their complaints; both engines on the same resample); `boot`: better or worse when the interval "
         f"excludes 0, non-inferior when its lower end is above -{DELTA}, else inconclusive. LIMIT queries and MMQA Q6 "
         "(one to five gold airlines) are reported without a bootstrap. Cost: decision models at their prompt tokens and a "
         "decision-model API's list price per input token (cost_rev.DM_LIST_PRICE, 2026-11-11: elephant-1 $0.035 per M "
         "on Baseten; pplx-decider, which has no API, at mammoth-1's $0.10; output free); gpt-oss-120b at its "
         "recorded tokens and list price ($0.15 / $0.60 per M); best published: SemBench paper Table 4 (gemini-2.5-flash, "
         "highest quality, cheapest among ties). Wall time: elephant-1 at the client's 2-8 requests in flight on one "
         "decide-server; gpt-oss-120b at 8 calls in flight on a gateway shared with other runs.", "",
         "## Results", ""]
    if len(have):
        L += [f"- elephant-1 matches or beats gpt-oss-120b on {tot['matches_or_beats']} of {len(have)} queries "
              f"(beats {tot['beats']}, matches {tot['matches']}, worse {tot['worse']}; tolerance {DELTA}). Mean quality "
              f"{tot['e1_quality_mean']:.3f} vs {tot['gpt_quality_mean']:.3f}.",
              f"- Paired bootstrap on the {tot.get('boot_queries', 0)} queries that allow one: better "
              f"{tot.get('boot_better', 0)}, worse {tot.get('boot_worse', 0)}, non-inferior "
              f"{tot.get('boot_non-inferior', 0)}, inconclusive {tot.get('boot_inconclusive', 0)}.",
              f"- Cost of the compared queries: elephant-1 ${tot['e1_usd_total']:.2f} (range "
              f"${tot['e1_usd_total_low']:.2f}-${tot['e1_usd_total_high']:.2f} over GPU prices; "
              f"${tot['e1_usd_gd2_total']:.2f} on the basis used until 2026-11-10), gpt-oss-120b "
              f"${tot['gpt_usd_total']:.2f} (list-price range ${tot['gpt_usd_total_low']:.2f}-"
              f"${tot['gpt_usd_total_high']:.2f}). Ratio {tot['cost_ratio_total']:.1f}x in total, per query "
              f"{tot['cost_ratio_min']:.1f}x-{tot['cost_ratio_max']:.1f}x (median {tot['cost_ratio_median']:.1f}x). "
              f"Across the price ranges the total ratio spans {tot['cost_ratio_range'][0]:.2f}x-"
              f"{tot['cost_ratio_range'][1]:.1f}x: at the cheapest gpt-oss provider and the dearest GPU, gpt-oss is "
              "cheaper.",
              f"- Wall time of the compared queries: elephant-1 {tot['e1_wall_total_s']:.0f} s, gpt-oss-120b "
              f"{tot['gpt_wall_total_s']:.0f} s at 8 calls in flight (a shared gateway; a provider would run more calls "
              "in parallel).",
              f"- Best published systems on the compared queries cost ${tot['pub_usd_total_compared']:.2f} in total "
              "(gemini-2.5-flash; they stop early on LIMIT queries, which our plans do not).", ""]
    if len(worse):
        L += ["### Where elephant-1 is worse", ""]
        rows = []
        for _, r in worse.iterrows():
            q = r["query"]
            def desc(n):
                if (q, n) not in d.index:
                    return ""
                x = d.loc[(q, n)]
                if x.get("tp") == x.get("tp") and x.get("said_yes") == x.get("said_yes"):
                    return f"yes on {int(x.said_yes)} of {int(x.units)} (true {int(x.tp)}, false {int(x.fp)})"
                if x.get("spearman") == x.get("spearman"):
                    return f"Spearman {x.spearman:.3f}"
                return f"decision accuracy {x.decision_acc:.3f}" if x.get("decision_acc") == x.get("decision_acc") else ""
            g = d.loc[(q, E1)].get("gold_pos") if (q, E1) in d.index else None
            rows.append({"query": q, "elephant-1": f"{r['elephant-1 quality']:.2f}",
                         "gpt-oss-120b": f"{r['gpt-oss-120b quality']:.2f}", "diff": f"{r['diff']:+.2f}",
                         "gold positives": "" if g is None or g != g else int(g),
                         "elephant-1 decisions": desc(E1), "gpt-oss-120b decisions": desc(LLM)})
        L += [md_table(pd.DataFrame(rows)), ""]
        for q in worse["query"]:
            key = "MMQA Q6a" if q.startswith("MMQA Q6") else q
            if key in NOTES and not (q.startswith("MMQA Q6") and q != worse["query"][worse["query"].str.startswith(
                    "MMQA Q6")].iloc[0]):
                L.append(f"- {'MMQA Q6a-c' if q.startswith('MMQA Q6') else q}: {NOTES[key]}")
        L.append("")
    better = have[have.verdict == "beats"]
    if len(better):
        L += ["### Where elephant-1 is better", "", ", ".join(f"{q} ({a:.2f} vs {b:.2f})" for q, a, b in zip(
            better["query"], better["elephant-1 quality"], better["gpt-oss-120b quality"])), ""]
        for q in better["query"]:
            if q in NOTES:
                L.append(f"- {q}: {NOTES[q]}")
        L.append("")
    L += ["## Wider table (appendix): all three decision models and gpt-oss-120b", "",
          (OUT / "wide.md").read_text(), "",
          "pplx-decider = pplx-decider-v1.2 (27B), pplx-flash = pplx-decider-flash-v1.2 (4B); same plans, rule raw, "
          "costs on the same basis with their own measured token rates (results/rev1/throughput/saturated.json). The pairwise rows decide "
          "each pair of reviews (2 x 8,128 decisions), as the published systems do; gpt-oss-120b was not run on them.",
          ""]
    if cen is not None:
        show = cen.copy()
        show["share"] = show["share"].map(lambda x: f"{100 * x:.1f}%")
        L += ["## Census: queries answerable with decision questions only", "",
              "The 880 text-only queries of the lineage census (SemBench paper, LROBench, UDA-Bench), classified by "
              "decide/census_expressible.py: by rules over operator types and schemas (788 queries), by two frontier "
              "models where a judgment is needed (LROBench's LLM_IMPUTE queries: 91), and by reading the four "
              "disagreements. Files: census_expressible.csv (per benchmark), census_expressible_queries.csv (per "
              "query, with rule, both models' answers, the final label and its source).", "",
              md_table(show), "",
              f"- Frontier models: {', '.join(CENSUS_MODELS)} (reasoning low), allocation 'census' capped at $8; spent "
              f"${agr.get('frontier_usd', 0):.2f} in {agr.get('frontier_calls', 0)} calls.",
              f"- Judgment set (LROBench imputations, 80 one-operator and 11 several-operator): the models agree on "
              f"{agr.get('judgment_models_agree')} of {agr.get('judgment_n')}; the three disagreements were read and "
              "decided (census_expressible.py ADJUDICATED).",
              f"- Validation of the rules on a stratified sample of {agr.get('validation_n')} rule-classified queries "
              f"(all 25 SemBench, 20 LROBench one-operator, 10 several-operator, 40 UDA-Bench): Opus agrees with the rules "
              f"on {agr.get('validation_rule_agree_aws/claude-opus-5-5')}, GPT-6.1 on "
              f"{agr.get('validation_rule_agree_azure/gpt-6.1-sol')}. Of the three disagreements, the rule stands for two "
              "(Cars Q4's ages come from the stored model year; a UDA-Bench AVG over a closed label set) and one UDA-Bench "
              "query is relabeled (its filter fixes both the grouped value and the sum).",
              "- Why UDA-Bench is low: nearly every query projects or aggregates attributes the model must extract "
              "from documents (names, dates, amounts, open labels such as nationality); its only decision-expressible "
              "queries group, count or return attributes whose schema enumerates the options.", ""]
    L += ["## Not verified, and caveats", "",
          "- Decision-model GPU cost (revised 2026-11-10): until then it rested on cost_rev.GD2_RATE, whose elephant-1 "
          "rate (15.7 decisions/s per A100) was measured on server.py's reference runtime, which elephant-1 no longer "
          "uses; since 2026-11-05 15:12 UTC elephant-1 runs on one vLLM replica (GPU 0), from which E4 fetched 35-40 "
          "decisions/s at 8 calls in flight. decide/throughput_sat.py measured every model's single replica with the "
          "server kept busy (results/rev1/throughput/): elephant-1 94 decisions/s on reviews and 48 on complaints "
          "(about 14,400-15,100 input tokens/s), pplx-decider 18.5 and 6.6 (1,900-2,400), pplx-flash 64 and 32 "
          "(8,700-9,400). Costs are now prompt tokens over those rates; the earlier totals are in "
          "results/rev1/throughput/before_saturated/.",
          "- Decision-model dollars (revised 2026-11-11): list prices of decision-model APIs per input token "
          "(cost_rev.DM_LIST_PRICE): elephant-1 $0.035 per M on Baseten (Base Labs' own API); pplx-decider has no API "
          "and is priced as mammoth-1 (27B, $0.10 on Baseten), with Jev 1.14's $0.042 (TypeSafe) as its low end; "
          "pplx-flash as elephant-1. Prompt tokens are each model's own; an API's tokenizer may count differently. "
          "The A100 basis of 2026-11-10 is kept in the `$ A100` columns of wide.csv; the earlier results are in "
          "results/rev1/backups/2026-11-11-listprice/.",
          "- gpt-oss-120b's dollars are list prices of public providers applied to the tokens the watsonx gateway "
          "reported (the gateway reports no reasoning-token detail; completion tokens include the reasoning, about 95% "
          "of them); its wall time is from a gateway shared with other long runs (median call 1.1-3.7 s).",
          "- The published systems' cost, latency and quality are the SemBench paper's (gemini-2.5-flash, mean of five "
          "runs), not re-run; they stop early on LIMIT queries (Movie Q1, Q2, Q5, Q6).",
          "- elephant-1's wall time for scores (Movie Q9, Q10) uses its yes/no rate (score fetches were not timed); "
          "its prompt tokens for queries outside E4 are estimated from characters (only the token-proportional variant "
          "uses them).",
          "- gpt-oss-120b's stated confidences come in steps of 5, so LIMIT queries break many ties by a hash of the row "
          "(as E4 does for every engine); a different tie order changes Movie Q1, Q2, Q5, Q6 by up to 0.2.",
          "- The bootstrap resamples the rows of one benchmark draw; it does not cover prompt wording or model "
          "nondeterminism (one gpt-oss call per decision at temperature 0).",
          "- decide/sembench_full.py's scoring step raises KeyError on MMQA (gold[gk] before the MMQA evaluator reads "
          "its gold file), so the rev1 decision-model runs wrote no answers files, and the Llama 405B run in progress "
          "will stop at the same point; sembench_headline.py scores those decisions without the bug (no file of "
          "results/rev1/bench_v11/ was changed).", "",
          "## Files (results/rev1/sembench_headline/)", "",
          "headline.{csv,md}, wide.{csv,md}, headline_details.csv (decisions against the gold), headline_totals.json, "
          "numbers.json (citable values), scores_<engine>.csv and units_<engine>.pkl (per-row decisions), "
          "answers_/cost_llm_gpt-oss-120b.csv, llm/gpt-oss-120b/<question>.jsonl (every call), "
          "census_*.csv / census_agreement.json, logs/, scripts/. Code: decide/sembench_llm.py, "
          "decide/sembench_headline.py, decide/census_expressible.py (new modules; no existing module changed)."]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", nargs="*", default=[])
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    for n in a.collect:
        collect(n)
    if a.table:
        numbers_and_summary(table())


if __name__ == "__main__":
    main()
