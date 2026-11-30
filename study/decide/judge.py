"""An open-weight LLM judge (gpt-oss-120b through the LiteLLM gateway) as the oracle that resolves decisions.

The judge answers the decision model's own yes/no question on the same input. Answers are cached on disk, one JSON
line per (item, question), in results/judge/<judge>/<suite>.jsonl, so every policy and repetition that resolves the
same decision pays for it once, and the recorded answers can be replayed.

    python -m decide.judge --suite nhtsa_s_atoms --qid fire --n 20         # a quick check
    python -m decide.judge --suite nhtsa_s_atoms --random 300 --seed 1     # judge accuracy on a random sample

The endpoint and key are read from study/.env (LOCAL_LITELLM_ENDPOINT, LOCAL_LITELLM_API_KEY), as the
duckdb-sage benchmarks do.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
OUT = ROOT / "results" / "judge"
JUDGE = "gpt-oss-120b"

SYSTEM = ("You answer a yes/no question about a text. Read the text carefully and answer the question as asked, "
          "using only what the text says. End your reply with a line of the form FINAL: YES or FINAL: NO.")


def _env() -> dict:
    env = {}
    for line in ENV_FILE.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.strip().split("=", 1)
            env[k] = v.strip("\"'")
    return env


def parse(reply: str) -> int | None:
    m = re.findall(r"FINAL:\s*\**\s*(YES|NO)", reply, flags=re.I)
    if m:
        return int(m[-1].upper() == "YES")
    t = reply.strip().lower()
    if t.startswith("yes"):
        return 1
    if t.startswith("no"):
        return 0
    return None


class Judge:
    """Cached, deduplicated, concurrency-limited judge calls. `await judge.answer(pairs)` returns 0/1 per pair
    (None when the judge gave no parseable answer after retries)."""

    def __init__(self, suite, model: str = JUDGE, concurrency: int = 16):
        self.suite = suite
        self.model = model
        self.sem = asyncio.Semaphore(concurrency)
        self.path = OUT / model / f"{suite.name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[tuple[str, str], int | None] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                if r.get("answer") is not None or r.get("final"):
                    self.cache[(r["item_id"], r["qid"])] = r.get("answer")
        self.pending: dict[tuple[str, str], asyncio.Future] = {}
        self.text = dict(zip(suite.items.item_id.astype(str), suite.items.state.astype(str)))
        env = _env()
        self.endpoint = env["LOCAL_LITELLM_ENDPOINT"].rstrip("/") + "/v1/chat/completions"
        self.key = env["LOCAL_LITELLM_API_KEY"]
        self.session: aiohttp.ClientSession | None = None
        self.calls = 0
        self.tokens = [0, 0]

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600))
        return self

    async def __aexit__(self, *exc):
        await self.session.close()

    async def _call(self, item_id: str, qid: str) -> int | None:
        q = self.suite.questions[qid]["instructions"]
        user = f"Question: {q}\n\nText:\n{self.text[item_id]}"
        body = {"model": self.model, "temperature": 0, "max_tokens": 4000,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
        answer, reply, usage, t0 = None, "", {}, time.time()
        async with self.sem:
            for attempt in range(6):
                try:
                    async with self.session.post(self.endpoint, json=body,
                                                 headers={"Authorization": "Bearer " + self.key}) as r:
                        d = await r.json(content_type=None)
                    reply = d["choices"][0]["message"].get("content") or ""
                    usage = d.get("usage", {}) or {}
                    answer = parse(reply)
                    if answer is not None:
                        break
                except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, TypeError, ValueError):
                    pass
                await asyncio.sleep(2 ** attempt)
        self.calls += 1
        self.tokens[0] += usage.get("prompt_tokens", 0)
        self.tokens[1] += usage.get("completion_tokens", 0)
        with self.path.open("a") as f:
            f.write(json.dumps({"item_id": item_id, "qid": qid, "answer": answer, "final": True,
                                "reply": reply[-200:], "prompt_tokens": usage.get("prompt_tokens"),
                                "completion_tokens": usage.get("completion_tokens"),
                                "ms": int(1000 * (time.time() - t0))}) + "\n")
        return answer

    async def _one(self, key: tuple[str, str]) -> int | None:
        if key in self.cache:
            return self.cache[key]
        if key not in self.pending:
            self.pending[key] = asyncio.ensure_future(self._call(*key))
        ans = await self.pending[key]
        self.cache[key] = ans
        self.pending.pop(key, None)
        return ans

    async def answer(self, pairs: list[tuple[str, str]]) -> list[int | None]:
        return list(await asyncio.gather(*(self._one((str(i), q)) for i, q in pairs)))


def balanced_pairs(suite, qids: list[str], k: int, seed: int) -> list[tuple[str, str]]:
    """Per question, up to k gold positives and k gold negatives, drawn in a fixed order from a seeded generator."""
    rng = np.random.default_rng(seed)
    ids = suite.items.item_id.astype(str).values
    pairs = []
    for q in qids:
        g = np.array([suite.gold.get((i, q), -1) for i in ids])
        for c in (0, 1):
            pool = ids[g == c]
            pairs += [(i, q) for i in rng.choice(pool, size=min(k, len(pool)), replace=False)]
    return pairs


def sens_spec(suite, qid: str, k: int, qids: list[str], seed: int = 3, model: str = JUDGE) -> tuple[float, float]:
    """The judge's sensitivity and specificity for one question, on the balanced sample drawn for `qids` (the
    question list of the run that drew it), read from the cache only."""
    path = OUT / model / f"{suite.name}.jsonl"
    ans = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["qid"] == qid and r.get("answer") is not None:
            ans[r["item_id"]] = r["answer"]
    a, g = [], []
    for i, q in balanced_pairs(suite, qids, k, seed):
        if q == qid and i in ans:
            a.append(ans[i])
            g.append(suite.gold[(i, q)])
    a, g = np.array(a), np.array(g)
    return float(a[g == 1].mean()), float(1 - a[g == 0].mean())


async def _main(args) -> None:
    from .tasks import SUITES
    suite = SUITES[args.suite](10 ** 7)
    rng = np.random.default_rng(args.seed)
    qids = args.qid.split(",") if args.qid else [q for q, s in suite.questions.items() if s["type"] == "noul"]
    ids = suite.items.item_id.astype(str).values
    if args.balanced:
        pairs = balanced_pairs(suite, qids, args.balanced, args.seed)
    else:
        pick = ids[:args.n] if args.n else rng.choice(ids, size=min(args.random, len(ids)), replace=False)
        pairs = [(i, q) for i in pick for q in qids]
    t0 = time.time()
    async with Judge(suite, concurrency=args.concurrency) as j:
        ans = await j.answer(pairs)
    gold = np.array([suite.gold.get((i, q), -1) for i, q in pairs])
    a = np.array([-1 if x is None else x for x in ans])
    ok = (a >= 0) & (gold >= 0)
    print(f"{len(pairs)} pairs, {j.calls} new calls in {time.time() - t0:.0f}s, tokens {j.tokens}, "
          f"unparsed {int((a < 0).sum())}, accuracy {(a[ok] == gold[ok]).mean():.3f}")
    for q in qids:
        m = ok & (np.array([p[1] for p in pairs]) == q)
        tp = ((a == 1) & (gold == 1) & m).sum()
        tn = ((a == 0) & (gold == 0) & m).sum()
        print(f"  {q:10s} n={m.sum():5d} acc={(a[m] == gold[m]).mean():.3f} "
              f"prec={tp / max(1, ((a == 1) & m).sum()):.3f} sens={tp / max(1, ((gold == 1) & m).sum()):.3f} "
              f"spec={tn / max(1, ((gold == 0) & m).sum()):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--qid", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--random", type=int, default=300)
    ap.add_argument("--balanced", type=int, default=0, help="per question, k gold positives and k negatives")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=16)
    asyncio.run(_main(ap.parse_args()))
