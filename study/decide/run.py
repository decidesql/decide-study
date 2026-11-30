"""Run a suite against decision models and record every answer.

    python -m decide.run --suite dbpedia_noul --n 1000 --model pplx-decider-flash-v1.2 --mode packed

Modes: `packed` asks all of a suite's questions about an item in one request (split into requests of at
most --max-questions questions); `isolated` asks one question per request. Answers are written as Parquet
shards under results/raw/<suite>/<model>/<mode>/ and a rerun skips the (item, question) pairs already there.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import pandas as pd

from .client import DecideClient, MODELS
from .tasks import SUITES, Suite

ROOT = Path(__file__).resolve().parents[1] / "results" / "raw"


def _requests(suite: Suite, mode: str, max_q: int, done: set) -> list[tuple[list[tuple[str, str]], dict]]:
    """[(keys, request)] where keys are the (item_id, qid) pairs a request answers."""
    out = []
    qids = list(suite.questions)
    for item in suite.items.itertuples(index=False):
        todo = [q for q in qids if (item.item_id, q) not in done]
        groups = [[q] for q in todo] if mode == "isolated" else [todo[i:i + max_q] for i in range(0, len(todo), max_q)]
        for g in groups:
            if g:
                out.append(([(item.item_id, q) for q in g],
                            {"state": item.state, "questions": {q: suite.questions[q] for q in g}}))
    return out


def _row(suite: Suite, model: str, mode: str, key: tuple[str, str], answer: dict | None, resp: dict | None,
         error: str | None, n_q: int) -> dict:
    item_id, qid = key
    kind = suite.questions[qid]["type"]
    row = {"suite": suite.name, "model": model, "mode": mode, "item_id": item_id, "qid": qid, "kind": kind,
           "gold": json.dumps(suite.gold.get(key)), "p": None, "probs": None, "error": error,
           "input_tokens": None, "server_ms": None, "questions_in_request": n_q, "ts": time.time()}
    if answer is not None:
        if kind == "noul":
            row["p"] = float(answer["noul"])
        else:
            row["probs"] = json.dumps(answer["probabilities"])
            if kind == "score":
                row["p"] = float(answer["score"])
    if resp is not None:
        row["input_tokens"] = (resp.get("usage") or {}).get("input_tokens")
        row["server_ms"] = resp.get("server_ms")
    return row


async def run(suite: Suite, model: str, mode: str, max_q: int, shard_requests: int, tag: str | None = None) -> Path:
    out_dir = ROOT / suite.name / model / (tag or mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    done: set = set()
    for f in out_dir.glob("shard-*.parquet"):
        d = pd.read_parquet(f, columns=["item_id", "qid", "error"])
        done |= set(map(tuple, d[d.error.isna()][["item_id", "qid"]].values))
    reqs = _requests(suite, mode, max_q, done)
    print(f"{suite.name} {model} {mode}: {len(done)} answers on disk, {len(reqs)} requests to send", flush=True)
    shard = len(list(out_dir.glob("shard-*.parquet")))
    async with DecideClient(model) as client:
        for start in range(0, len(reqs), shard_requests):
            part = reqs[start:start + shard_requests]
            t0 = time.time()
            results = await client.decide_many([r for _, r in part])
            rows = []
            for (keys, _), res in zip(part, results):
                for key in keys:
                    if isinstance(res, Exception):
                        rows.append(_row(suite, model, mode, key, None, None, str(res)[:300], len(keys)))
                    else:
                        ans = res["answers"].get(key[1])
                        err = None if ans is not None else "missing answer"
                        rows.append(_row(suite, model, mode, key, ans, res, err, len(keys)))
            pd.DataFrame(rows).to_parquet(out_dir / f"shard-{shard:05d}.parquet", index=False)
            shard += 1
            n_err = sum(r["error"] is not None for r in rows)
            print(f"  {start + len(part)}/{len(reqs)} requests, {len(rows)} answers ({n_err} errors) "
                  f"in {time.time() - t0:.1f}s", flush=True)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=sorted(SUITES))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--model", action="append", required=True, choices=sorted(MODELS))
    ap.add_argument("--mode", default="packed", choices=["packed", "isolated"])
    ap.add_argument("--max-questions", type=int, default=40)
    ap.add_argument("--shard-requests", type=int, default=256)
    ap.add_argument("--tag", help="output directory name instead of the mode (e.g. packed40)")
    args = ap.parse_args()
    suite = SUITES[args.suite](args.n)
    for model in args.model:
        asyncio.run(run(suite, model, args.mode, args.max_questions, args.shard_requests, args.tag))


if __name__ == "__main__":
    main()
