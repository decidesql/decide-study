"""Escalation when the labels and the people follow the text reference (crossref --truth text --tag truthtext):
relative change of the answer error against the text reference (sd_gold in these runs), the metadata gold
(sd_metagold), the lenient text reference and the other LLMs' majority, with esc_report's two-level bootstrap.

    python scripts/rev1_truthtext_report.py   -> results/rev1/escalation/three_refs_truthtext.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decide.esc_report import OUT, esc_change  # noqa: E402

fs = [OUT / f"crossref_esc13_s_{d}_truthtext.parquet" for d in ("vehicles", "movies", "products")]
D = pd.concat([pd.read_parquet(f) for f in fs if f.exists()], ignore_index=True)
D["set"], D["tier"] = "esc13_truthtext", "s"
D = D[D.decide == "late"]
E = esc_change(D)
E = E[E.budget.isin([400, -1])]
vendor = {"gptoss": "openai", "gpt41": "openai", "gpt41-tok": "openai", "gemini": "google", "gemini-tok": "google"}
rows = []
for (dom, orc, sel, bud), g in E.groupby(["domain", "oracle", "select", "budget"]):
    llm = g.llm.iloc[0] if isinstance(g.llm.iloc[0], str) else ""
    r = {"domain": dom, "oracle": orc, "llm": llm or "people", "mode": g["mode"].iloc[0], "select": sel,
         "budget": bud, "asked": g.asked.iloc[0]}
    lfo = f"textlfo_{vendor[llm]}" if llm in vendor else "gold"
    for name, ref in [("text", "gold"), ("metagold", "metagold"), ("textlen", "textlen"),
                      ("majo", "majo" if llm else "llm_majority"), ("textlfo", lfo)]:
        h = g[g.ref == ref]
        if len(h):
            h = h.iloc[0]
            r.update({f"{name}_err0": h.err0, f"{name}_err": h.err, f"{name}_rel": h.rel_change,
                      f"{name}_lo95": h.lo95, f"{name}_hi95": h.hi95})
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(OUT / "three_refs_truthtext.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
x = T[T["mode"].isin(["final", "people", "calp"]) & T["select"].isin(["band", "late", "z0.3-0.7"])]
x = x.assign(ci=x.apply(lambda r: f"{100 * r.text_rel:+.0f} [{100 * r.text_lo95:+.0f},{100 * r.text_hi95:+.0f}]",
                        axis=1))
print(x.pivot_table(index=["select", "oracle"], columns="domain", values="ci", aggfunc="first").to_string())
