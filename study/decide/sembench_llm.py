"""SemBench with a verbal LLM as the decider (`llm:<model>`): the same plans and the same decisions per query as the
decision-model runs of decide/sembench.py (E4) and decide/sembench_full.py, with one LLM call per decision.

    python -m decide.sembench_llm --engine llm:gpt-oss-120b --plan          # calls left per part
    python -m decide.sembench_llm --engine llm:gpt-oss-120b --part movie mmqa ecom ecom_q7 cars_q1 cars_q4 cars_q10
    python -m decide.sembench_llm --engine llm:gpt-oss-120b --score         # score whatever is decided

Parts (fetched in the order given; each is scored once all its decisions are on file):
    movie     Movie Q1-Q9 (E4's plans: Q5-Q7 factorized into one positivity decision per review) and Movie Q10
    mmqa      MMQA Q3a, Q3f, Q6a-c
    ecom      E-commerce Q1 (yes/no), Q5 (choice among five categories)
    ecom_q7   E-commerce Q7 (one yes/no decision per ordered pair of the 89 products priced <= 500)
    cars_q1   Cars Q1 (crash), cars_q4 Cars Q4 (engine), cars_q10 Cars Q10 (choice among 24 classes); 19,657 each
    pairwise  Movie Q5-Q7 with one decision per pair of reviews (2 x 8,128; not in the headline plan)

Prompts. Yes/no: decide/llm.py's `zero` prompt verbatim (system prompt llm.SYSTEM; user message
"Question: {q}\\n\\nText:\\n{t}"), and P(yes) from the stated answer and confidence as in DecideBench (llm.parse).
decide/llm.py has no choice or score prompt; CHOICE_SYSTEM and SCORE_SYSTEM below are written in the same style, and
the user message carries the decision models' own question (instructions, then the categories with their definitions,
or the score criteria) before the text. Rule raw: P(yes) at 0.5 (LIMIT queries rank by P(yes)); the stated category;
the stated score (the decision models give an expected score). An answer still unparsed after six attempts is stored
as P(yes) = 0.5 (as E4 does for the logprob LLM), no category, or score 3, and counted.

Every call is appended to results/rev1/sembench_headline/llm/<model>/<key>.jsonl (input hash, answer, confidence,
prompt, completion and reasoning tokens summed over attempts, latency, attempts, the reply's tail), so a rerun
resumes. The gateway's usage reports no reasoning-token detail for gpt-oss; completion tokens include the reasoning,
and `reasoning_tokens_est` splits them by the characters of the reasoning and of the answer. At most `--concurrency`
calls are in flight (default 8). Decisions are replayed into DuckDB through a tape store in
data/rev1/sembench_headline/store/ (not written: the JSONL files are the record). Nothing of E4 or of
results/rev1/bench_v11/ is written.

The endpoint and key come from study/.env (LOCAL_LITELLM_ENDPOINT, LOCAL_LITELLM_API_KEY), as in llm.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import aiohttp
import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
from duckdb.sqltypes import DOUBLE, VARCHAR

from . import db as DB
from . import llm as L
from . import sembench as SB
from . import sembench_full as SF
from .db import h

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "sembench_headline"
STORE = ROOT / "data" / "rev1" / "sembench_headline" / "store"

YESNO = {**SB.Q, **SF.NEWQ}
CHOICE = SF.CHOICE                       # ecom_q5, cars_q10: the decision models' choice questions
SCORE = {"score": SB.SCORE_Q}            # Movie Q9, Q10: the decision models' 1-5 score question

CHOICE_SYSTEM = ("You classify a text into one of the given categories. End your reply with exactly two lines:\n"
                 "FINAL: the category, written exactly as in the list\n"
                 "CONFIDENCE: how sure you are of that answer, from 0 (a guess) to 100 (certain)")
SCORE_SYSTEM = ("You score a text on the given scale. End your reply with exactly two lines:\n"
                "FINAL: the score, one whole number from the scale\n"
                "CONFIDENCE: how sure you are of that answer, from 0 (a guess) to 100 (certain)")

PARTS = ["movie", "mmqa", "ecom", "ecom_q7", "cars_q1", "cars_q4", "cars_q10", "pairwise"]
PART_KEYS = {"movie": ["clear", "pos", "score"], "mmqa": ["mmqa_comedy", "mmqa_romcom", "mmqa_frankfurt",
                                                          "mmqa_germany", "mmqa_europe"],
             "ecom": ["ecom_q1", "ecom_q5"], "ecom_q7": ["ecom_q7"], "cars_q1": ["crash"], "cars_q4": ["engine"],
             "cars_q10": ["cars_q10"], "pairwise": ["same", "opp"]}


def safe(model: str) -> str:
    return model.replace("/", "_")


def kind_of(key: str) -> str:
    return "choice" if key in CHOICE else "score" if key in SCORE else "yesno"


# ================================================================================================ prompts, parsing


def user_message(key: str, text: str) -> tuple[str, str]:
    """(system prompt, user message) for one decision."""
    k = kind_of(key)
    if k == "yesno":
        return L.SYSTEM, f"Question: {YESNO[key]}\n\nText:\n{text}"
    if k == "choice":
        spec = CHOICE[key]
        cats = "\n".join(f"- {c}: {d}" if d else f"- {c}" for c, d in spec["criteria"].items())
        return CHOICE_SYSTEM, f"Question: {spec['instructions']}\n\nCategories:\n{cats}\n\nText:\n{text}"
    spec = SCORE[key]
    return SCORE_SYSTEM, (f"Question: {spec['instructions']}\n\nScale:\n" + "\n".join(spec["criteria"])
                          + f"\n\nText:\n{text}")


def _conf(reply: str) -> float | None:
    c = re.findall(r"CONFIDENCE:\s*\**\s*([0-9]+(?:\.[0-9]+)?)", reply, flags=re.I)
    return min(100.0, max(0.0, float(c[-1]))) / 100 if c else None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_choice(reply: str, options: list[str]) -> tuple[str | None, float | None]:
    m = re.findall(r"FINAL:\s*(.+)", reply, flags=re.I)
    if not m:
        # a reply without the FINAL: prefix whose first line is exactly one of the options (gpt-oss-120b on 8 of
        # 19,657 Cars Q10 decisions: "FORWARD COLLISION AVOIDANCE\nCONFIDENCE: 95"); anything else stays unparsed
        first = next((l for l in reply.splitlines() if l.strip()), "")
        a = _norm(first.strip().strip("*").strip())
        hit = [o for o in options if _norm(o) == a]
        return (hit[0], _conf(reply)) if hit else (None, None)
    a = _norm(m[-1].strip().strip("*").strip())
    for o in options:
        if _norm(o) == a:
            return o, _conf(reply)
    hits = [o for o in options if re.search(r"\b" + re.escape(_norm(o)) + r"\b", a)]
    return (max(hits, key=len), _conf(reply)) if hits else (None, None)


def parse_score(reply: str) -> tuple[float | None, float | None]:
    m = re.findall(r"FINAL:\s*\**\s*([0-9]+(?:\.[0-9]+)?)", reply, flags=re.I)
    if not m or not 1 <= float(m[-1]) <= 5:
        return None, None
    return float(m[-1]), _conf(reply)


def parse_any(key: str, reply: str):
    """(answer, confidence): P(yes) for yes/no (confidence = the stated confidence), the category, or the score."""
    k = kind_of(key)
    if k == "yesno":
        ans, p = L.parse(reply)
        return (None, None) if ans is None else (p, _conf(reply))
    if k == "choice":
        return parse_choice(reply, list(CHOICE[key]["criteria"]))
    return parse_score(reply)


# ======================================================================================================== calls


class Verbal:
    """Cached, resumable, concurrency-limited verbal-LLM decisions, one JSONL file per question key."""

    def __init__(self, model: str, concurrency: int = 8):
        self.model, self.concurrency = model, concurrency
        self.dir = OUT / "llm" / safe(model)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, dict[str, dict]] = {}
        env = L._env()
        self.endpoint = env["LOCAL_LITELLM_ENDPOINT"].rstrip("/") + "/v1/chat/completions"
        self.key = env["LOCAL_LITELLM_API_KEY"]

    def load(self, key: str) -> dict[str, dict]:
        """Input hash -> the last record of that decision (a parsed one when there is one)."""
        if key not in self.cache:
            c: dict[str, dict] = {}
            f = self.dir / f"{key}.jsonl"
            if f.exists():
                for line in f.read_text().splitlines():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:          # a line cut by an interrupted write
                        continue
                    self._merge(c, r)
            self.cache[key] = c
        return self.cache[key]

    @staticmethod
    def _merge(c: dict, r: dict) -> None:
        """Keep the last parsed answer of a decision, and the tokens, attempts and time of every call made for it."""
        old = c.get(r["ih"])
        if old is not None:
            summed = {k: (old.get(k) or 0) + (r.get(k) or 0) for k in
                      ("prompt_tokens", "completion_tokens", "reasoning_tokens_est", "attempts", "total_ms")}
            if r.get("answer") is None and old.get("answer") is not None:
                r = old
            r = {**r, **summed}
        c[r["ih"]] = r

    def missing(self, key: str, texts: list[str]) -> list[tuple[str, str]]:
        c = self.load(key)
        return sorted({h(t): t for t in texts if c.get(h(t), {}).get("answer") is None}.items())

    async def _call(self, session, key: str, ih: str, text: str) -> dict:
        system, user = user_message(key, text)
        body = {"model": self.model, "temperature": 0, "max_tokens": 4000,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        ans = conf = None
        reply, reasoning, finish = "", "", None
        tin = tout = tre = 0
        t_start, ms, attempts, err = time.time(), 0, 0, None
        for attempt in range(6):
            attempts += 1
            t1 = time.time()
            try:
                async with session.post(self.endpoint, json=body,
                                        headers={"Authorization": "Bearer " + self.key}) as r:
                    d = await r.json(content_type=None)
                ms = int(1000 * (time.time() - t1))
                msg = d["choices"][0]["message"]
                reply = msg.get("content") or ""
                reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
                finish = d["choices"][0].get("finish_reason")
                u = d.get("usage") or {}
                tin += u.get("prompt_tokens") or 0
                tout += u.get("completion_tokens") or 0
                tre += ((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                ans, conf = parse_any(key, reply)
                err = None
                if ans is not None:
                    break
            except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, TypeError, ValueError, IndexError) as e:
                err = f"{type(e).__name__}: {e}"[:200]
                ms = int(1000 * (time.time() - t1))
            await asyncio.sleep(min(60, 2 ** attempt))
        rc, cc = len(reasoning), len(reply)
        est = tre if tre else (round(tout * rc / (rc + cc)) if rc + cc else 0)
        rec = {"ih": ih, "key": key, "kind": kind_of(key), "answer": ans, "conf": conf,
               "prompt_tokens": tin, "completion_tokens": tout, "reasoning_tokens": tre or None,
               "reasoning_tokens_est": est, "reasoning_chars": rc, "content_chars": cc,
               "ms": ms, "total_ms": int(1000 * (time.time() - t_start)), "attempts": attempts,
               "finish": finish, "error": err, "reply": reply[-200:], "ts": round(t_start, 2)}
        with (self.dir / f"{key}.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        self._merge(self.load(key), rec)
        return rec

    async def fetch(self, key: str, texts: list[str], every: int = 500) -> dict:
        """Decide every distinct text of `texts` not on file; a pool of `concurrency` workers; progress lines."""
        todo = self.missing(key, texts)
        t0 = time.time()
        stats = {"key": key, "model": self.model, "n_new": len(todo), "concurrency": self.concurrency,
                 "start": round(t0, 1)}
        if not todo:
            return {**stats, "seconds": 0.0}
        q: asyncio.Queue = asyncio.Queue()
        for x in todo:
            q.put_nowait(x)
        done = [0, 0]

        async def worker(session):
            while True:
                try:
                    ih, t = q.get_nowait()
                except asyncio.QueueEmpty:
                    return
                rec = await self._call(session, key, ih, t)
                done[0] += 1
                done[1] += rec["answer"] is None
                if done[0] % every == 0 or done[0] == len(todo):
                    el = time.time() - t0
                    print(f"    {self.model} {key}: {done[0]}/{len(todo)} decided, {done[1]} unparsed, {el:.0f}s "
                          f"({done[0] / max(el, 1e-9):.2f}/s)", flush=True)

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
            await asyncio.gather(*(worker(session) for _ in range(min(self.concurrency, len(todo)))))
        stats.update({"seconds": round(time.time() - t0, 1), "unparsed": done[1]})
        with (OUT / "logs" / "fetch_times.jsonl").open("a") as f:
            f.write(json.dumps(stats) + "\n")
        return stats


# ======================================================================================================= engine


class VerbalEngine:
    """DecideSQL over replayed verbal-LLM decisions: decide_raw (yes/no), decide_choice, decide_score, with the
    interface the query builders of sembench.py and sembench_full.py use (`sql`, `db`, `llm` = None so that score
    and choice questions are asked as for decision models)."""

    def __init__(self, name: str, concurrency: int = 8):
        assert name.startswith("llm:"), name
        DB.STORE = STORE
        self.name, self.model, self.llm = name, name[4:], None
        self.v = Verbal(self.model, concurrency)
        self.db = DB.DecideSQL(":memory:", decider=f"tape:sembench-verbal-{safe(self.model)}", read_only=False)
        self.db.con.create_function("decide_score", self._score_udf, [VARCHAR], DOUBLE, type="arrow",
                                    side_effects=False)
        self.db.con.create_function("decide_choice", self._choice_udf, [VARCHAR, VARCHAR], VARCHAR, type="arrow",
                                    side_effects=False)
        self.unparsed: dict[str, int] = {}

    def sql(self, query: str) -> pd.DataFrame:
        return self.db.sql(query).df()

    def replay(self, key: str) -> None:
        """Put the yes/no decisions on file into the tape store (unparsed as 0.5), so decide_raw finds them."""
        c = self.v.load(key)
        ps = [0.5 if r.get("answer") is None else float(r["answer"]) for r in c.values()]
        self.unparsed[key] = sum(r.get("answer") is None for r in c.values())
        self.db.store.put(YESNO[key], list(c), ps)

    def _score_udf(self, texts: pa.Array) -> pa.Array:
        c = self.v.load("score")
        out = []
        for t in texts.to_pylist():
            r = c[h(t)]                                   # a miss is an error: every decision is fetched first
            out.append(3.0 if r.get("answer") is None else float(r["answer"]))
        return pa.array(out, type=pa.float64())

    def _choice_udf(self, texts: pa.Array, keys: pa.Array) -> pa.Array:
        out = []
        for t, k in zip(texts.to_pylist(), keys.to_pylist()):
            out.append(self.v.load(k)[h(t)].get("answer"))
        return pa.array(out, type=pa.string())


# ============================================================================================ tables, needs, gold


def setup(e: VerbalEngine) -> dict:
    """The SemBench tables at the paper's scales (as sembench.py and sembench_full.py build them), and the gold."""
    con, gold = e.db.con, {}
    r, m = SB.movie_tables()
    con.register("reviews_df", r)
    con.execute("CREATE TABLE reviews AS SELECT * FROM reviews_df ORDER BY rn")
    gold.update(SB.movie_gold(r, m))
    c2 = duckdb.connect()
    c2.register("Movies", m)
    gold["Movie Q10"] = c2.execute((SB.SEMBENCH / "files" / "movie" / "query" / "gold_sql" / "Q10.sql")
                                   .read_text().strip()).df()
    c2.close()
    p, g = SF.ecomm_tables()
    gold.update(SF.ecomm_gold(p, g))
    con.register("p_df", p)
    con.register("g_df", g)
    con.execute("CREATE TABLE products AS SELECT id, title, description, price, text FROM p_df ORDER BY id")
    con.execute("""CREATE TABLE apparel AS SELECT p.* FROM products p JOIN g_df g USING (id) WHERE
                   g.master_category = 'Apparel' AND g.sub_category NOT IN ('Saree', 'Apparel Set',
                   'Loungewear and Nightwear') ORDER BY id""")
    con.execute("CREATE TABLE cheap AS SELECT * FROM products WHERE price <= 500 ORDER BY id")
    lz, tp = SF.mmqa_tables()
    con.register("lz_df", lz)
    con.register("tp_df", tp)
    con.execute("CREATE TABLE lizzy AS SELECT * FROM lz_df ORDER BY row_id")
    con.execute("CREATE TABLE tampa AS SELECT * FROM tp_df ORDER BY row_id")
    cars, comp, cg = SB.cars_tables()
    con.register("cars_df", cars)
    con.register("comp_df", comp)
    con.execute("CREATE TABLE cars AS SELECT * FROM cars_df")
    con.execute("CREATE TABLE complaints AS SELECT * FROM comp_df")
    gold.update(SB.cars_gold(cars, cg))
    gold["Cars Q10"] = (cg[["car_id", "component_class"]].assign(problem_category=cg.component_class.str.lower())
                        [["car_id", "problem_category"]].reset_index(drop=True))
    return gold


def col(e, sql: str) -> list[str]:
    return [str(x) for x in e.sql(sql).iloc[:, 0].tolist() if x is not None]


def needs(e) -> dict[str, dict[str, list[str]]]:
    """Per query: question key -> the texts it decides (the same decisions as the decision-model runs)."""
    allr = col(e, "SELECT DISTINCT reviewText FROM reviews WHERE reviewText IS NOT NULL")
    taken = col(e, f"SELECT reviewText FROM reviews WHERE id = '{SB.TAKEN}' AND reviewText IS NOT NULL")
    ant = col(e, f"SELECT reviewText FROM reviews WHERE id = '{SB.ANT}' AND reviewText IS NOT NULL")
    lz, tp = col(e, "SELECT state FROM lizzy"), col(e, "SELECT state FROM tampa")
    summ = col(e, "SELECT summary FROM complaints WHERE summary IS NOT NULL")
    out = {"Movie Q1": {"clear": allr}, "Movie Q2": {"pos": taken}, "Movie Q3": {"pos": taken},
           "Movie Q4": {"pos": taken}, "Movie Q8": {"pos": taken}, "Movie Q5": {"pos": ant},
           "Movie Q6": {"pos": ant}, "Movie Q7": {"pos": ant}, "Movie Q9": {"score": ant},
           "Movie Q10": {"score": allr},
           "MMQA Q3a": {"mmqa_comedy": lz}, "MMQA Q3f": {"mmqa_romcom": lz}, "MMQA Q6a": {"mmqa_frankfurt": tp},
           "MMQA Q6b": {"mmqa_germany": tp}, "MMQA Q6c": {"mmqa_europe": tp},
           "E-com Q1": {"ecom_q1": col(e, "SELECT text FROM products")},
           "E-com Q5": {"ecom_q5": col(e, "SELECT text FROM apparel")},
           "E-com Q7": {"ecom_q7": SF.ecom_pair_texts(e)},
           "Cars Q1": {"crash": summ}, "Cars Q4": {"engine": summ}, "Cars Q10": {"cars_q10": summ}}
    pt = SF.pair_texts(e)
    out["Movie Q5 pairwise"] = {"same": pt}
    out["Movie Q6 pairwise"] = {"opp": pt}
    out["Movie Q7 pairwise"] = {"opp": pt}
    return out


PART_QUERIES = {"movie": [f"Movie Q{i}" for i in range(1, 11)],
                "mmqa": ["MMQA Q3a", "MMQA Q3f", "MMQA Q6a", "MMQA Q6b", "MMQA Q6c"],
                "ecom": ["E-com Q1", "E-com Q5"], "ecom_q7": ["E-com Q7"], "cars_q1": ["Cars Q1"],
                "cars_q4": ["Cars Q4"], "cars_q10": ["Cars Q10"],
                "pairwise": ["Movie Q5 pairwise", "Movie Q6 pairwise", "Movie Q7 pairwise"]}


def part_texts(N: dict, part: str) -> dict[str, list[str]]:
    out: dict[str, set] = {}
    for q in PART_QUERIES[part]:
        for k, t in N[q].items():
            out.setdefault(k, set()).update(t)
    return {k: sorted(v) for k, v in out.items()}


# ========================================================================================================= answers


def answers(e: VerbalEngine, part: str) -> dict[str, pd.DataFrame]:
    if part == "movie":
        a = SB.movie_answers(e, "raw")
        out = {("Movie " + k): v for k, v in a.items()}
        out["Movie Q10"] = e.sql("SELECT id AS movieId, avg(decide_score(reviewText)) AS movieScore FROM reviews "
                                 "GROUP BY id")
        return out
    if part in ("mmqa", "ecom", "ecom_q7"):
        return SF.new_answers(e, {part})
    if part == "cars_q10":
        return SF.new_answers(e, {"cars"})
    if part == "cars_q1":       # sembench.cars_answers, rule raw
        return {"Cars Q1": e.sql(f"SELECT DISTINCT car_id FROM complaints WHERE decide_raw(summary, "
                                 f"{SB.lit(SB.Q['crash'])}) >= 0.5")}
    if part == "cars_q4":
        return {"Cars Q4": e.sql(f"""SELECT 2026 - avg(c.year) AS average_age FROM cars c JOIN complaints s
                                     ON c.car_id = s.car_id WHERE decide_raw(s.summary, {SB.lit(SB.Q['engine'])})
                                     >= 0.5""")}
    if part == "pairwise":
        return {f"Movie {k} pairwise": v for k, v in SB.pairwise_answers(e).items()}
    raise ValueError(part)


def score_query(evs, q: str, df: pd.DataFrame, gold: dict) -> dict:
    gq = q.replace(" by P(positive)", "").replace(" pairwise", "")
    if gq.startswith("Movie Q") and gq != "Movie Q10":
        k = gq.replace("Movie ", "")
        return SB.score(evs[0], evs[1], k, df, gold[k])
    return SF.score(evs, gq, df, gold.get(gq))


def cost_rows(e: VerbalEngine, N: dict, queries: list[str]) -> list[dict]:
    from .cost_rev import PRICES
    pr = PRICES.get(e.model)
    rows = []
    rates = {}
    ft = OUT / "logs" / "fetch_times.jsonl"
    if ft.exists():
        for line in ft.read_text().splitlines():
            x = json.loads(line)
            if x["model"] == e.model and x["n_new"] >= 50 and x.get("seconds"):
                rates.setdefault(x["key"], []).append((x["n_new"], x["seconds"]))
    for q in queries:
        recs = []
        for k, texts in N[q].items():
            c = e.v.load(k)
            recs += [c[i] for i in {h(t) for t in texts} if i in c]
        d = pd.DataFrame(recs)
        n = len(d)
        wall = 0.0
        for k, texts in N[q].items():
            nk = len({h(t) for t in texts})
            if k in rates:
                tot_n, tot_s = map(sum, zip(*rates[k]))
                wall += nk * tot_s / tot_n
            else:
                wall = float("nan")
        r = {"engine": e.name, "query": q, "decisions": n, "calls": int(d.attempts.sum()) if n else 0,
             "unparsed": int(d.answer.isna().sum()) if n else 0,
             "prompt_tokens": int(d.prompt_tokens.sum()) if n else 0,
             "completion_tokens": int(d.completion_tokens.sum()) if n else 0,
             "reasoning_tokens_est": int(d.reasoning_tokens_est.sum()) if n else 0,
             "ms_median": float(d.ms.median()) if n else np.nan, "ms_sum": float(d.total_ms.sum()) if n else np.nan,
             "wall_s_at_concurrency": wall, "concurrency": e.v.concurrency}
        if pr:
            for case in ("central", "low", "high"):
                pi, po = pr[case]
                r[f"usd_{case}"] = (r["prompt_tokens"] * pi + r["completion_tokens"] * po) / 1e6
        rows.append(r)
    return rows


def evaluate(e: VerbalEngine, N: dict, gold: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every part whose decisions are all on file; write answers and cost files."""
    evs = SF.evaluators()
    for k in YESNO:
        if (e.v.dir / f"{k}.jsonl").exists():
            e.replay(k)
    rows, done = [], []
    for part in PARTS:
        need = part_texts(N, part)
        miss = {k: len(e.v.missing(k, t)) for k, t in need.items()}
        if any(miss.values()):
            print(f"  {part}: not scored, decisions missing {miss}", flush=True)
            continue
        for q, df in answers(e, part).items():
            rows.append({"engine": e.name, "query": q, "rule": "pairwise" if "pairwise" in q else "raw", "draw": 0,
                         **score_query(evs, q, df, gold), "rows": len(df),
                         "answer": df.head(20).to_json(orient="values")})
        done += PART_QUERIES[part]
    A = pd.DataFrame(rows)
    C = pd.DataFrame(cost_rows(e, N, done))
    tag = e.name.replace(":", "_")
    if len(A):
        A.to_csv(OUT / f"answers_{tag}.csv", index=False)
        C.to_csv(OUT / f"cost_{tag}.csv", index=False)
        print(A[["query", "metric", "quality", "rows"]].to_string(index=False))
        print(C.round(4).to_string(index=False))
    print("unparsed (stored as 0.5):", {k: v for k, v in e.unparsed.items() if v})
    return A, C


def plan(e: VerbalEngine, N: dict) -> None:
    from .cost_rev import PRICES
    pr = PRICES.get(e.model, {"central": (0.15, 0.60)})["central"]
    rows = []
    for part in PARTS:
        need = part_texts(N, part)
        for k, t in need.items():
            n = len({h(x) for x in t})
            left = len(e.v.missing(k, t))
            chars = np.mean([len(x) for x in t])
            rows.append({"part": part, "key": k, "kind": kind_of(k), "decisions": n, "left": left,
                         "mean_chars": round(chars)})
    P = pd.DataFrame(rows)
    print(P.to_string(index=False))
    tot = P.left.sum()
    print(f"calls left: {tot:,} (headline parts {P[P.part != 'pairwise'].left.sum():,}); "
          f"at 3 s per call and {e.v.concurrency} in flight: {tot * 3 / e.v.concurrency / 3600:.1f} h; "
          f"est. ${tot * (250 * pr[0] + 150 * pr[1]) / 1e6:.2f} at ~250 prompt / 150 completion tokens per call")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="llm:gpt-oss-120b")
    ap.add_argument("--part", nargs="*", default=[], choices=PARTS)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    if a.concurrency > 8:
        sys.exit("at most 8 calls in flight on the shared gateway")
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    e = VerbalEngine(a.engine, a.concurrency)
    gold = setup(e)
    N = needs(e)
    if a.plan:
        plan(e, N)
        return
    for part in a.part:
        need = part_texts(N, part)
        print(f"== {part}: " + ", ".join(f"{k} {len(e.v.missing(k, t))} left" for k, t in need.items()), flush=True)
        for k, t in need.items():
            s = asyncio.run(e.v.fetch(k, t))
            print(f"   {k}: {s}", flush=True)
        print(f"== {part} fetched", flush=True)
    if a.score or a.part:
        evaluate(e, N, gold)


if __name__ == "__main__":
    main()
