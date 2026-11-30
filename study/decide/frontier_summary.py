"""Collect the frontier area's results into results/rev1/frontier/summary.json: spend per allocation and model,
the panel and deciders with their vendors and settings, text-reference agreement per atom, refusal rates, and the
decider scores against both references.

    python -m decide.frontier_summary
"""

from __future__ import annotations

import json

import pandas as pd

from .frontier import ALLOC, CAP_TOTAL, OUT, SPEND


def spend() -> dict:
    r = pd.DataFrame([json.loads(x) for x in SPEND.read_text().splitlines()])
    r["cost"] = r.cost.fillna(0.0)
    by = r.groupby(["alloc", "model"]).agg(calls=("cost", "size"), errors=("error", lambda s: int(s.notna().sum())),
                                           prompt_tokens=("prompt_tokens", "sum"),
                                           cached_tokens=("cached_tokens", "sum"),
                                           completion_tokens=("completion_tokens", "sum"), cost=("cost", "sum"))
    tot = r.groupby("alloc").cost.sum()
    return {"by_alloc": {a: round(float(tot.get(a, 0.0)), 3) for a in ALLOC},
            "allocations": ALLOC, "cap_total": CAP_TOTAL, "total": round(float(r.cost.sum()), 3),
            "left_under_cap": round(CAP_TOTAL - float(r.cost.sum()), 3),
            "by_alloc_model": [{"alloc": a, "model": m, **{k: (round(float(v), 4) if k == "cost" else int(v))
                                                          for k, v in row.items()}}
                               for (a, m), row in by.iterrows()]}


def main() -> None:
    out = {"spend": spend()}
    for name in ("annotators.json", "deciders.json"):
        p = OUT / name
        if p.exists():
            out[name.split(".")[0]] = json.loads(p.read_text())
    for name in ("text_reference_agreement.csv", "text_reference_vs_e7.csv", "refusals.csv",
                 "pfinal_vs_logprob.csv", "deciders_eval.csv"):
        p = OUT / name
        if p.exists():
            out[name.split(".")[0]] = json.loads(pd.read_csv(p).to_json(orient="records"))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    s = out["spend"]
    print("spend per allocation:", s["by_alloc"], "total", s["total"], "left under the cap", s["left_under_cap"])


if __name__ == "__main__":
    main()
