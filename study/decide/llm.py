"""Open-weight LLMs as deciders: the LLM-only engine (E2) and the judge for escalation (E3).

Each LLM answers the decision model's own question on the same input, with a yes/no answer and a verbalized
confidence in that answer (50–100), stored as the probability that the answer is yes. The confidence lets the LLM be recalibrated with
the same labels as the decision models. Prompt variants:

    zero     the question alone
    few      the question with k labeled examples (4 yes, 4 no) drawn once per question
    logprob  the question alone, a one-word answer, and P(yes) from the token probabilities of YES and NO
             (for gateway models that return logprobs; a stronger probability than verbalized confidence)

Answers are cached per (llm, variant, suite) in results/llm/<llm>/<variant>/<suite>.jsonl, one line per (item,
question), so engines, policies and repetitions that ask the same decision pay for it once.

    python -m decide.llm --suite nhtsa_s_atoms --qid fire --llm gpt-oss-120b --n 32        # a quick check
    python -m decide.llm --suite nhtsa_s_atoms --qid fire,crash,injury,towed --llm qwen3-5-397b-a17b-fp8 --all

The endpoint and key come from study/.env (LOCAL_LITELLM_ENDPOINT, LOCAL_LITELLM_API_KEY).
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

from .judge import _env

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "llm"

SYSTEM = ("You decide a yes/no question about a text. End your reply with exactly two lines:\n"
          "FINAL: YES or FINAL: NO\n"
          "CONFIDENCE: how sure you are of that answer, from 50 (a guess) to 100 (certain)")

LOGPROB_SYSTEM = "You decide a yes/no question about a text. Answer with exactly one word: YES or NO."

FEW_K = 4          # examples per class in the `few` variant
FEW_SEED = 20261108


def parse(reply: str) -> tuple[int | None, float | None]:
    m = re.findall(r"FINAL:\s*\**\s*(YES|NO)", reply, flags=re.I)
    ans = int(m[-1].upper() == "YES") if m else None
    c = re.findall(r"CONFIDENCE:\s*\**\s*([0-9]+(?:\.[0-9]+)?)", reply, flags=re.I)
    if ans is None:
        return None, None
    sure = min(100.0, max(50.0, float(c[-1]))) / 100 if c else 0.75
    return ans, sure if ans == 1 else 1 - sure       # the probability that the answer is yes


def parse_logprobs(choice: dict) -> tuple[int | None, float | None]:
    """P(yes) from the first token's top log-probabilities, renormalized over the YES and NO variants."""
    lp = (choice.get("logprobs") or {}).get("content") or []
    for tok in lp:
        yes = no = 0.0
        for t in tok.get("top_logprobs") or []:
            w = t["token"].strip().strip("*").strip().upper()
            if w in ("YES", "Y"):
                yes += float(np.exp(t["logprob"]))
            elif w in ("NO", "N"):
                no += float(np.exp(t["logprob"]))
        if yes + no > 0:
            p = yes / (yes + no)
            return int(p >= 0.5), p
    return None, None


def few_shot_examples(suite, qid: str, exclude: set[str] | None = None) -> list[tuple[str, int]]:
    """4 yes and 4 no examples for one question, drawn once with a fixed seed, never from `exclude`."""
    rng = np.random.default_rng(FEW_SEED)
    ids = suite.items.item_id.astype(str).values
    text = dict(zip(ids, suite.items.state.astype(str)))
    g = np.array([suite.gold.get((i, qid), -1) for i in ids])
    out = []
    for c in (1, 0):
        pool = [i for i in ids[g == c] if not exclude or i not in exclude]
        for i in rng.choice(pool, size=min(FEW_K, len(pool)), replace=False):
            out.append((str(i), c))
    rng.shuffle(out)
    return [(text[i], c) for i, c in out]


class LLM:
    """Cached, deduplicated, concurrency-limited calls. `await llm.ask(pairs)` returns (answer, confidence) per
    (item_id, qid) pair; answer is None when the reply could not be parsed after retries."""

    def __init__(self, suite, model: str, variant: str = "zero", concurrency: int = 16):
        self.suite, self.model, self.variant = suite, model, variant
        self.sem = asyncio.Semaphore(concurrency)
        self.path = OUT / model / variant / f"{suite.name}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache: dict[tuple[str, str], tuple] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line)
                self.cache[(r["item_id"], r["qid"])] = (r.get("answer"), r.get("conf"))
        self.pending: dict[tuple[str, str], asyncio.Future] = {}
        self.text = dict(zip(suite.items.item_id.astype(str), suite.items.state.astype(str)))
        self.examples: dict[str, list] = {}
        env = _env()
        self.endpoint = env["LOCAL_LITELLM_ENDPOINT"].rstrip("/") + "/v1/chat/completions"
        self.key = env["LOCAL_LITELLM_API_KEY"]
        self.session: aiohttp.ClientSession | None = None
        self.calls, self.failed = 0, 0
        self.tokens = [0, 0]

    async def __aenter__(self):
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600))
        return self

    async def __aexit__(self, *exc):
        await self.session.close()

    def messages(self, item_id: str, qid: str) -> list[dict]:
        q = self.suite.questions[qid]["instructions"]
        msgs = [{"role": "system", "content": LOGPROB_SYSTEM if self.variant == "logprob" else SYSTEM}]
        if self.variant == "few":
            if qid not in self.examples:
                self.examples[qid] = few_shot_examples(self.suite, qid)
            for t, c in self.examples[qid]:
                msgs.append({"role": "user", "content": f"Question: {q}\n\nText:\n{t}"})
                msgs.append({"role": "assistant", "content": f"FINAL: {'YES' if c else 'NO'}\nCONFIDENCE: 90"})
        msgs.append({"role": "user", "content": f"Question: {q}\n\nText:\n{self.text[item_id]}"})
        return msgs

    async def _call(self, item_id: str, qid: str):
        body = {"model": self.model, "temperature": 0, "max_tokens": 4000, "messages": self.messages(item_id, qid)}
        if self.variant == "logprob":
            body.update({"max_tokens": 3, "logprobs": True, "top_logprobs": 10})
        ans, conf, reply, usage, t0 = None, None, "", {}, time.time()
        async with self.sem:
            t1 = time.time()
            for attempt in range(6):
                try:
                    async with self.session.post(self.endpoint, json=body,
                                                 headers={"Authorization": "Bearer " + self.key}) as r:
                        d = await r.json(content_type=None)
                    reply = d["choices"][0]["message"].get("content") or ""
                    usage = d.get("usage", {}) or {}
                    ans, conf = parse_logprobs(d["choices"][0]) if self.variant == "logprob" else parse(reply)
                    if ans is not None:
                        break
                except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, TypeError, ValueError):
                    pass
                await asyncio.sleep(min(60, 2 ** attempt))
        self.calls += 1
        self.failed += ans is None
        self.tokens[0] += usage.get("prompt_tokens", 0) or 0
        self.tokens[1] += usage.get("completion_tokens", 0) or 0
        with self.path.open("a") as f:
            f.write(json.dumps({"item_id": item_id, "qid": qid, "answer": ans, "conf": conf,
                                "reply": reply[-160:], "prompt_tokens": usage.get("prompt_tokens"),
                                "completion_tokens": usage.get("completion_tokens"),
                                "ms": int(1000 * (time.time() - t1)), "wait_ms": int(1000 * (t1 - t0))}) + "\n")
        return ans, conf

    async def _one(self, key):
        if key in self.cache and self.cache[key][0] is not None:
            return self.cache[key]
        if key not in self.pending:
            self.pending[key] = asyncio.ensure_future(self._call(*key))
        out = await self.pending[key]
        self.cache[key] = out
        self.pending.pop(key, None)
        return out

    async def ask(self, pairs) -> list[tuple]:
        return list(await asyncio.gather(*(self._one((str(i), q)) for i, q in pairs)))


def load(model: str, variant: str, suite_name: str) -> dict[tuple[str, str], tuple]:
    """The cached answers of one LLM, variant and suite: (item_id, qid) -> (answer, confidence)."""
    path = OUT / model / variant / f"{suite_name}.jsonl"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("answer") is not None:
                out[(r["item_id"], r["qid"])] = (r["answer"], r.get("conf"))
    return out


async def _main(args) -> None:
    from sklearn.metrics import roc_auc_score
    from .tasks import SUITES
    suite = SUITES[args.suite](10 ** 7)
    qids = args.qid.split(",")
    ids = suite.items.item_id.astype(str).values
    if not args.all:
        ids = np.random.default_rng(args.seed).choice(ids, size=min(args.n, len(ids)), replace=False)
    pairs = [(i, q) for q in qids for i in ids]
    t0 = time.time()
    async with LLM(suite, args.llm, args.variant, args.concurrency) as m:
        res = []
        for k in range(0, len(pairs), 2000):        # progress lines for long runs
            res += await m.ask(pairs[k:k + 2000])
            print(f"  {min(k + 2000, len(pairs))}/{len(pairs)} pairs, {m.calls} calls, {m.failed} unparsed, "
                  f"{time.time() - t0:.0f}s", flush=True)
    a = np.array([-1 if x[0] is None else x[0] for x in res])
    c = np.array([np.nan if x[1] is None else x[1] for x in res])
    g = np.array([suite.gold.get(p, -1) for p in pairs])
    print(f"{args.llm} {args.variant}: {len(pairs)} pairs, {m.calls} new calls in {time.time() - t0:.0f}s "
          f"({m.calls / max(1e-9, time.time() - t0):.1f}/s), tokens {m.tokens}, unparsed {(a < 0).sum()}")
    for q in qids:
        k = (np.array([p[1] for p in pairs]) == q) & (a >= 0) & (g >= 0)
        ok = k & ~np.isnan(c)
        auc = roc_auc_score(g[ok], c[ok]) if ok.any() and len(set(g[ok])) > 1 else float("nan")
        print(f"  {q:10s} n={k.sum():5d} acc={(a[k] == g[k]).mean():.3f} yes-rate={a[k].mean():.3f} "
              f"gold-rate={g[k].mean():.3f} AUROC(conf)={auc:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--qid", required=True)
    ap.add_argument("--llm", default="gpt-oss-120b")
    ap.add_argument("--variant", default="zero", choices=["zero", "few", "logprob"])
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=16)
    asyncio.run(_main(ap.parse_args()))
