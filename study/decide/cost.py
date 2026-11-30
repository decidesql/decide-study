"""Cost of a decision per decider on DecideBench S: requests, tokens and latency.

    python -m decide.cost        -> results/cost/cost_s.csv

Decision models (results/raw/<suite>/<model>/<mode>/): one row per decision, with the request's input tokens, the
server time and the number of questions in the request; calls count each row as 1/q of a request. LLMs (results/llm/<llm>/<variant>/<suite>.jsonl): one call per decision, with prompt and completion
tokens and the time of the call.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUITES = {"nhtsa_s_atoms": "vehicles", "movies_s_reviews": "movies", "products_s_reviews": "products"}


def dm_rows():
    out = []
    for suite, dom in SUITES.items():
        for mdir in sorted((ROOT / "results" / "raw" / suite).glob("*/*")):
            files = sorted(mdir.glob("shard-*.parquet"))
            if not files:
                continue
            d = pd.concat([pd.read_parquet(f, columns=["item_id", "qid", "error", "input_tokens", "server_ms",
                                                        "questions_in_request", "ts"]) for f in files])
            d = d[d.error.isna()]
            q = d.questions_in_request.astype(float)
            out.append({"domain": dom, "decider": mdir.parent.name, "kind": "decision model", "variant": mdir.name,
                        "decisions": len(d), "calls": float((1 / q).sum()), "questions_per_call": q.mean(),
                        "in_tokens_per_decision": float((d.input_tokens / q).mean()), "out_tokens_per_decision": 0.0,
                        "ms_per_call": d.server_ms.median()})
    return out


def llm_rows():
    out = []
    for suite, dom in SUITES.items():
        for f in sorted(glob.glob(str(ROOT / "results" / "llm" / "*" / "*" / f"{suite}.jsonl"))):
            rows = [json.loads(l) for l in open(f)]
            d = pd.DataFrame(rows)
            if len(d) < 1000:
                continue
            d = d[d.answer.notna()]
            p = Path(f)
            out.append({"domain": dom, "decider": p.parent.parent.name, "kind": "LLM", "variant": p.parent.name,
                        "decisions": len(d), "calls": len(d), "questions_per_call": 1.0,
                        "in_tokens_per_decision": d.prompt_tokens.fillna(0).mean(),
                        "out_tokens_per_decision": d.completion_tokens.fillna(0).mean(),
                        "ms_per_call": d.ms.median() if "ms" in d else float("nan")})
    return out


def main() -> None:
    D = pd.DataFrame(dm_rows() + llm_rows())
    out = ROOT / "results" / "cost"
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "cost_s.csv", index=False)
    pd.set_option("display.width", 220)
    print(D.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
