"""Where human labels overtake LLM evidence at equal cost, under the checked and the unchecked list prices.

    python scripts/rev1_price_crossover.py   -> results/rev1/escalation/cost_crossover.csv

For each domain and price set, the smallest dollar budget per query (log grid, $0.01-$1,000) at which the best people
configuration (label price $0.05 / $0.25 / $1.00) has a lower error against the gold than the best LLM configuration
that fits the same budget (decide/cost_rev.equal_cost's configurations, 13-query runs, late rule). Price sets:
`checked` (cost_rev.PRICES, GPU_HOUR as of 2026-11-09), `unchecked` (the earlier values written from memory), each
with and without the frontier LLMs (GPT-4.1, Gemini 2.5 Flash) as escalation targets.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decide import cost_rev  # noqa: E402

UNCHECKED = {
    "gpt-oss-120b": {"central": (0.15, 0.60), "low": (0.09, 0.45), "high": (0.15, 0.60), "source": "memory"},
    "llama-4-maverick-17b-128e-fp8": {"central": (0.27, 0.85), "low": (0.15, 0.60), "high": (0.35, 1.40),
                                              "source": "memory"},
    "mistral-large-3-675b-2512-fp4": {"central": (0.50, 1.50), "low": (0.50, 1.50), "high": (0.50, 1.50),
                                           "source": "memory"},
    "llama-3.1-405b-instruct-fp8": {"central": (3.50, 3.50), "low": (2.40, 2.40), "high": (5.00, 16.00),
                                         "source": "memory"},
    "gemini-2.5-flash": {"central": (0.30, 2.50), "low": (0.30, 2.50), "high": (0.30, 2.50), "source": "memory"},
}
GRID = np.round(np.logspace(-2, 3, 51), 4)
checked = dict(cost_rev.PRICES)
out_dir = Path(tempfile.mkdtemp())
real_out = cost_rev.OUT
rows = []
for name, prices in [("checked", checked), ("unchecked", UNCHECKED)]:
    cost_rev.PRICES = prices
    C = pd.DataFrame(cost_rev.dm_rows() + cost_rev.llm_rows() + cost_rev.frontier_rows())
    cost_rev.OUT = out_dir
    cost_rev.equal_cost(C)
    cost_rev.OUT = real_out
    K = pd.read_csv(out_dir / "cost_configs.csv")
    for frontier in (True, False):
        k = K if frontier else K[~K.llm.fillna("").str.startswith(("gemini", "gpt41"))]
        for dom, d in k.groupby("domain"):
            llm = d[d.source == "LLM"]
            for pc in ["low", "central", "high"]:
                ppl = d[(d.source == "people") & (d.price_case == pc)]
                cross = np.nan
                for B in GRID:
                    bl = min(0.0, llm[llm.usd_per_query <= B].rel_change.min()) if (llm.usd_per_query <= B).any() else 0
                    bp = min(0.0, ppl[ppl.usd_per_query <= B].rel_change.min()) if (ppl.usd_per_query <= B).any() else 0
                    if bp < bl:
                        cross = B
                        break
                best_llm = llm.loc[llm.rel_change.idxmin()]
                rows.append({"prices": name, "frontier_targets": frontier, "domain": dom, "label_price": pc,
                             "crossover_usd_per_query": cross, "best_llm_rel_change": best_llm.rel_change,
                             "best_llm_config": f"{best_llm.oracle}/{best_llm['select']}/{best_llm.budget}",
                             "best_llm_usd_per_query": best_llm.usd_per_query})
R = pd.DataFrame(rows)
R.to_csv(real_out / "cost_crossover.csv", index=False)
pd.set_option("display.width", 250)
print(R.to_string(index=False))
