"""Share of escalated decisions on which the references disagree, with two-level bootstrap intervals (esc_report.Boot:
queries within a domain, then (decision model, draw) cells; domains pooled by summing counts).

    python scripts/rev1_refs_disagree_ci.py   -> results/rev1/escalation/refs_disagree_ci.csv

References: metadata gold, the majority of the four open LLMs (ties count as no), the strict text reference (and the
lenient one). Escalated decisions are those of the people (gold-oracle) runs; the band, the zones and Kim's prices
select the same decisions for every oracle, query-aware selection nearly so.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decide.esc_report import OUT, Boot  # noqa: E402

COLS = ["text_vs_gold", "majo_vs_gold", "text_vs_majo", "refs3_disagree", "textlen_vs_gold"]
rows = []
for st in ["esc13", "bench"]:
    for sel, bud in [("band", 400), ("late", 400), ("kim", 400), ("z0.45-0.55", -1), ("z0.3-0.7", -1), ("z0.1-0.9", -1)]:
        num = {c: [] for c in COLS}
        den, tot = [], {c: [0.0, 0.0] for c in COLS}
        for d in ["vehicles", "movies", "products"]:
            f = OUT / f"crossref_{st}_s_{d}.parquet"
            D = pd.read_parquet(f, columns=["query", "dm", "rep", "oracle", "select", "budget", "decide", "text_read"]
                                + COLS)
            x = D[(D.oracle == "gold") & (D["select"] == sel) & (D.budget == bud) & (D.decide == "late")]
            if not len(x):
                continue
            bt = Boot(x)
            X = x.set_index(["query", "dm", "rep"]).fillna(0)
            dv = bt.vec(X.text_read)
            den.append(bt.W @ dv)
            for c in COLS:
                nv = bt.vec(X[c])
                num[c].append(bt.W @ nv)
                tot[c][0] += nv.sum()
                tot[c][1] += dv.sum()
                rows.append({"set": st, "select": sel, "budget": bud, "domain": d, "what": c,
                             "share": nv.sum() / dv.sum(), "lo95": np.nan, "hi95": np.nan})
        for c in COLS:
            b = np.sum(num[c], 0) / np.sum(den, 0)
            rows.append({"set": st, "select": sel, "budget": bud, "domain": "all", "what": c,
                         "share": tot[c][0] / tot[c][1], "lo95": np.percentile(b, 2.5), "hi95": np.percentile(b, 97.5)})
R = pd.DataFrame(rows)
R.to_csv(OUT / "refs_disagree_ci.csv", index=False)
x = R[R.domain == "all"].assign(ci=lambda r: [f"{100 * a:.1f} [{100 * b:.1f}, {100 * c:.1f}]"
                                              for a, b, c in zip(r.share, r.lo95, r.hi95)])
pd.set_option("display.width", 250)
print(x.pivot_table(index=["set", "select"], columns="what", values="ci", aggfunc="first").to_string())
