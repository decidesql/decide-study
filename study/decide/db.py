"""DecideSQL: a semantic query engine on DuckDB whose semantic predicates are answered by decision models.

    from decide.db import DecideSQL
    db = DecideSQL("data/bench/nhtsa.duckdb", decider="pplx-decider-v1.2")
    db.sql('''SELECT vid, p_any(decide(narrative, 'Answer yes if, according to this vehicle complaint, the vehicle
                                                  was involved in a fire, and no otherwise.')) AS p
              FROM complaint JOIN tier_s USING (vid) GROUP BY vid''').df()

SQL functions (vectorized; one batched backend call per DuckDB chunk of misses):
    decide(text, question)       P(yes), recalibrated when a map is registered for (decider, question)
    decide_raw(text, question)   P(yes) as the decider returns it
Macros for answer probabilities under independent decisions:
    p_any(p)  = 1 - product(1 - p)     an OR over a group (existence)
    p_none(p) = product(1 - p)         negation of that OR
    sum(p) is the expected count.

Deciders:
    <decision model>              e.g. pplx-decider-v1.2, elephant-1: one question per request (isolated)
    llm:<gateway model>           an open-weight LLM through the LiteLLM gateway, same prompt as decide/llm.py
    cascade:<model>|<llm>|lo|hi   the decision model, with decisions whose p is in [lo, hi) sent to the LLM
    tape:<name>                   replay only: recorded decisions, an error on a miss

Every decision is recorded in data/store/<decider>/ (Parquet shards keyed by question and input hash), so a query
that repeats a decision, in this run or a later one, does not ask again. Recorded tapes from decide/run.py and LLM
answers from decide/llm.py can be imported, so experiments replay exactly.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
from duckdb.sqltypes import DOUBLE, VARCHAR

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "data" / "store"
EPS = 1e-4


def h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:20]


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-._@" else "_" for c in name)


class Store:
    """Recorded decisions of one decider: question hash -> {input hash -> p}."""

    def __init__(self, decider: str):
        self.dir = STORE / _safe(decider)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, dict[str, float]] = {}
        self.questions: dict[str, str] = {}
        for f in sorted(self.dir.glob("shard-*.parquet")):
            self._absorb(pd.read_parquet(f))
        self.new: list[dict] = []
        self.lock = threading.Lock()

    def _absorb(self, d: pd.DataFrame) -> None:
        for qh, g in d.groupby("qh"):
            self.data.setdefault(qh, {}).update(zip(g.ih, g.p.astype(float)))
            self.questions[qh] = g.question.iloc[0]

    def get(self, qh: str) -> dict[str, float]:
        return self.data.setdefault(qh, {})

    def put(self, question: str, ihs: list[str], ps: list[float]) -> None:
        qh = h(question)
        with self.lock:
            self.questions[qh] = question
            d = self.get(qh)
            for i, p in zip(ihs, ps):
                if p is not None:
                    d[i] = float(p)
                    self.new.append({"qh": qh, "question": question, "ih": i, "p": float(p)})

    def flush(self) -> int:
        with self.lock:
            if not self.new:
                return 0
            n = len(list(self.dir.glob("shard-*.parquet")))
            pd.DataFrame(self.new).to_parquet(self.dir / f"shard-{n:05d}.parquet", index=False)
            k, self.new = len(self.new), []
            return k


# ------------------------------------------------------------------------------------------------- backends


class DecisionModelBackend:
    def __init__(self, model: str):
        self.model = model

    async def decide(self, texts: list[str], question: str) -> list[float | None]:
        from .client import DecideClient
        q = {"q": {"type": "noul", "instructions": question}}
        async with DecideClient(self.model) as c:
            res = await c.decide_many([{"state": t, "questions": q} for t in texts])
        return [None if isinstance(r, Exception) or "q" not in r.get("answers", {})
                else float(r["answers"]["q"]["noul"]) for r in res]


class LLMBackend:
    def __init__(self, model: str, concurrency: int = 16):
        self.model, self.concurrency = model, concurrency

    async def decide(self, texts: list[str], question: str) -> list[float | None]:
        import aiohttp
        from .judge import _env
        from .llm import SYSTEM, parse
        env = _env()
        url = env["LOCAL_LITELLM_ENDPOINT"].rstrip("/") + "/v1/chat/completions"
        hdr = {"Authorization": "Bearer " + env["LOCAL_LITELLM_API_KEY"]}
        sem = asyncio.Semaphore(self.concurrency)

        async def one(s, t):
            body = {"model": self.model, "temperature": 0, "max_tokens": 4000,
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": f"Question: {question}\n\nText:\n{t}"}]}
            async with sem:
                for attempt in range(6):
                    try:
                        async with s.post(url, json=body, headers=hdr) as r:
                            d = await r.json(content_type=None)
                        _, p = parse(d["choices"][0]["message"].get("content") or "")
                        if p is not None:
                            return p
                    except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, TypeError, ValueError):
                        pass
                    await asyncio.sleep(min(60, 2 ** attempt))
            return None

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as s:
            return list(await asyncio.gather(*(one(s, t) for t in texts)))


class TapeBackend:
    async def decide(self, texts, question):
        raise KeyError(f"decision not on tape for question {question[:60]!r} ({len(texts)} inputs)")


# ----------------------------------------------------------------------------------------------- the engine


class DecideSQL:
    def __init__(self, database: str | Path = ":memory:", decider: str = "pplx-decider-v1.2",
                 read_only: bool = True, threads: int | None = None):
        self.con = duckdb.connect(str(database), read_only=read_only)
        if threads:
            self.con.execute(f"SET threads = {threads}")
        self.decider = decider
        self.maps: dict[tuple[str, str], tuple[float, float]] = {}
        self.calls = 0
        self.call_s = 0.0
        self.cascade = None
        if decider.startswith("cascade:"):
            model, llm, lo, hi = decider[len("cascade:"):].split("|")
            self.cascade = (float(lo), float(hi))
            self.primary_store, self.primary = Store(model), DecisionModelBackend(model)
            self.judge_store, self.judge = Store("llm:" + llm), LLMBackend(llm)
        self.store = Store(decider)
        if decider.startswith("llm:"):
            self.backend = LLMBackend(decider[4:])
        elif decider.startswith("tape:"):
            self.backend = TapeBackend()
        elif not self.cascade:
            self.backend = DecisionModelBackend(decider)
        self.fetch_lock = threading.Lock()
        self.con.create_function("decide", self._udf_cal, [VARCHAR, VARCHAR],
                                 DOUBLE, type="arrow", side_effects=False)
        self.con.create_function("decide_raw", self._udf_raw, [VARCHAR, VARCHAR],
                                 DOUBLE, type="arrow", side_effects=False)
        self.con.execute("CREATE OR REPLACE TEMP MACRO p_any(p) AS 1 - product(1 - p)")
        self.con.execute("CREATE OR REPLACE TEMP MACRO p_none(p) AS product(1 - p)")
        self._load_maps()

    # -- decisions

    def _fetch(self, store: Store, backend, texts: list[str], question: str) -> list[float | None]:
        qh = h(question)
        known = store.get(qh)
        ihs = [h(t) for t in texts]
        miss = sorted({i: t for i, t in zip(ihs, texts) if i not in known}.items())
        if miss:
            with self.fetch_lock:
                miss = [(i, t) for i, t in miss if i not in known]
                if miss:
                    t0 = time.time()
                    ps = asyncio.run(backend.decide([t for _, t in miss], question))
                    self.calls += len(miss)
                    self.call_s += time.time() - t0
                    store.put(question, [i for i, _ in miss], ps)
        return [known.get(i) for i in ihs]

    def raw(self, texts: list[str], question: str) -> list[float | None]:
        if not self.cascade:
            return self._fetch(self.store, self.backend, texts, question)
        lo, hi = self.cascade
        p = self._fetch(self.primary_store, self.primary, texts, question)
        esc = [k for k, x in enumerate(p) if x is not None and lo <= x < hi]
        if esc:
            j = self._fetch(self.judge_store, self.judge, [texts[k] for k in esc], question)
            for k, x in zip(esc, j):
                if x is not None:
                    p[k] = x
        return p

    def _udf(self, texts: pa.Array, questions: pa.Array, calibrated: bool) -> pa.Array:
        t = texts.to_pylist()
        q = questions.to_pylist()
        out = np.full(len(t), np.nan)
        df = pd.DataFrame({"t": t, "q": q})
        ok = df.t.notna() & df.q.notna()
        for question, g in df[ok].groupby("q", sort=False):
            p = np.array([np.nan if x is None else x for x in self.raw(g.t.tolist(), question)], float)
            m = self.maps.get((self.decider, question)) if calibrated else None
            if m is not None:
                p = 1 / (1 + np.exp(-(m[0] * _logit(p) + m[1])))
            out[g.index.values] = p
        return pa.array(out, mask=np.isnan(out), type=pa.float64())

    def _udf_cal(self, texts, questions):
        return self._udf(texts, questions, True)

    def _udf_raw(self, texts, questions):
        return self._udf(texts, questions, False)

    # -- calibration

    def _maps_path(self) -> Path:
        return self.store.dir / "maps.json"

    def _load_maps(self) -> None:
        if self._maps_path().exists():
            for r in json.loads(self._maps_path().read_text()):
                self.maps[(r["decider"], r["question"])] = (r["a"], r["b"])

    def calibrate(self, question: str, texts: list[str], labels, weights=None, save: bool = False) -> tuple:
        """Platt recalibration of the decider on labeled inputs (the same map as decide.metrics.fit_map)."""
        from sklearn.linear_model import LogisticRegression
        p = np.array(self.raw(list(texts), question), float)
        y = np.asarray(labels, int)
        w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
        if y.min() == y.max():
            raise ValueError("calibration labels have one class only")
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(p).reshape(-1, 1), y, sample_weight=w)
        self.maps[(self.decider, question)] = (float(lr.coef_[0, 0]), float(lr.intercept_[0]))
        if save:
            rows = [{"decider": d, "question": q, "a": a, "b": b} for (d, q), (a, b) in self.maps.items()]
            self._maps_path().write_text(json.dumps(rows, indent=1))
        return self.maps[(self.decider, question)]

    # -- queries

    def sql(self, query: str, params: list | None = None):
        return self.con.execute(query, params) if params else self.con.sql(query)

    def flush(self) -> int:
        n = self.store.flush()
        if self.cascade:
            n += self.primary_store.flush() + self.judge_store.flush()
        return n

    def close(self) -> None:
        self.flush()
        self.con.close()


# ---------------------------------------------------------------------------------------- importing tapes


def import_tape(suite_name: str, model: str, mode: str = "packed", decider: str | None = None) -> int:
    """Copy the recorded decisions of decide/run.py into the store as decider `tape:<model>@<mode>` (default)."""
    from .tasks import SUITES
    suite = SUITES[suite_name](10 ** 7)
    text = dict(zip(suite.items.item_id.astype(str), suite.items.state.astype(str)))
    files = list((ROOT / "results" / "raw" / suite_name / model / mode).glob("shard-*.parquet"))
    d = pd.concat([pd.read_parquet(f, columns=["item_id", "qid", "p", "error", "kind"]) for f in files])
    d = d[d.error.isna() & (d.kind == "noul")].drop_duplicates(["item_id", "qid"], keep="last")
    st = Store(decider or f"tape:{model}@{mode}")
    for qid, g in d.groupby("qid"):
        st.put(suite.questions[qid]["instructions"], [h(text[i]) for i in g.item_id], g.p.tolist())
    return st.flush()


def import_llm(suite_name: str, llm: str, variant: str = "zero", decider: str | None = None) -> int:
    """Copy the cached answers of decide/llm.py into the store as decider `tape:llm:<llm>@<variant>` (default)."""
    from .llm import load
    from .tasks import SUITES
    suite = SUITES[suite_name](10 ** 7)
    text = dict(zip(suite.items.item_id.astype(str), suite.items.state.astype(str)))
    st = Store(decider or f"tape:llm:{llm}@{variant}")
    by_q: dict[str, list] = {}
    for (i, q), (a, c) in load(llm, variant, suite_name).items():
        by_q.setdefault(q, []).append((h(text[i]), c))
    for q, rows in by_q.items():
        st.put(suite.questions[q]["instructions"], [r[0] for r in rows], [r[1] for r in rows])
    return st.flush()
