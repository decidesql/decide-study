"""Summaries of DecideBench v1 (results/bench/eval_<domain>_<tier>.csv, from decide/bench_eval.py).

    python -m decide.bench_summary --tier s     # writes results/bench/summary_s.md

Error per template: for sets and HAVING, the symmetric difference pooled over instances and repetitions, divided by
the pooled size of the reference answers (the decision rules minimize the expected symmetric difference); for counts,
the mean relative error; for top-k, 1 - P@k. Each engine is used with its best rule per domain (lowest error averaged
over templates), so no rule is chosen per template.

Tables:
    1. against gold, per template: the best engine of each family, and the share of instances where the best
       decision model beats the best LLM-only engine (ties count half);
    2. cascades against their decision model, same rule and same labels, only the band's decisions change: the
       change in error against gold and against the cascade's own LLM;
    3. the share of decisions a cascade sends to its LLM.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results" / "bench"


def md(df: pd.DataFrame, index: bool = True) -> str:
    """A pipe table (pandas' to_markdown needs tabulate, which is not installed)."""
    d = df.reset_index() if index else df
    def f(x):
        if isinstance(x, float):
            return "" if np.isnan(x) else f"{x:.3f}"
        return str(x)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join(f(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def prep(D: pd.DataFrame) -> pd.DataFrame:
    """num / den per row: sets and HAVING pool the symmetric difference over the reference answers (num = symmetric
    difference, den = reference size); counts and top-k average per instance (den = 1)."""
    sets = D.kind.isin(["set", "having"])
    D["num"] = np.where(sets, D.loss, np.where(D.kind == "count", D.loss, 1 - D.quality))
    D["den"] = np.where(sets, D.ref_size, 1.0)
    return D


def pooled(D: pd.DataFrame, keys: list) -> pd.Series:
    g = D.groupby(keys)[["num", "den"]].sum()
    return (g.num / g.den.clip(lower=1)).rename("err")


def load(tier: str, split_cascades: bool = False) -> pd.DataFrame:
    """split_cascades: name cascade engines by family ("raw:..." and "cal:..."). In eval_*.csv a raw and a
    calibrated cascade over the same decision model, LLM and band share one engine name, so best_rules() picks
    one rule for the pair from their pooled rows. The default (False) keeps the outputs the paper was built from;
    True picks each cascade's rule on its own rows (results/rev1/stats/table7_ci.csv uses this)."""
    parts = [pd.read_csv(f) for f in sorted(OUT.glob(f"eval_*_{tier}.csv"))]
    D = pd.concat(parts, ignore_index=True)
    if split_cascades:
        c = D.family.str.startswith("cascade")
        D.loc[c, "engine"] = D.family[c].str.replace("cascade-", "", regex=False) + ":" + D.engine[c]
    return prep(D)


def best_rules(D: pd.DataFrame) -> pd.DataFrame:
    """Per domain and engine, the rule with the lowest error averaged over templates (against gold)."""
    t = pooled(D[D.ref == "gold"], ["domain", "engine", "rule", "template"]).reset_index()
    g = t.groupby(["domain", "engine", "rule"]).err.mean().reset_index()
    return g.sort_values("err").groupby(["domain", "engine"]).head(1)[["domain", "engine", "rule"]]


def table_families(D: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    br = best_rules(D)
    g = D[D.ref == "gold"].merge(br, on=["domain", "engine", "rule"])
    fam = pooled(g, ["domain", "template", "family", "engine"]).reset_index()
    best_fam = fam.sort_values("err").groupby(["domain", "template", "family"]).head(1)
    T = best_fam.pivot_table(index=["domain", "template"], columns="family", values="err")
    overall = fam.groupby(["domain", "family", "engine"]).err.mean().reset_index()
    dm_best = (overall[overall.family == "decision model"].sort_values("err").groupby("domain").head(1)
               .set_index("domain").engine)
    llm_best = (overall[overall.family.isin(["LLM", "LLM few-shot", "LLM logprob"])].sort_values("err").groupby("domain").head(1)
                .set_index("domain").engine)
    per = g.groupby(["domain", "template", "qid", "engine"]).num.mean().reset_index()   # raw loss per instance
    rows = []
    for (d, t), x in per.groupby(["domain", "template"]):
        if d not in llm_best or d not in dm_best:
            continue
        a = x[x.engine == dm_best[d]].set_index("qid").num
        b = x[x.engine == llm_best[d]].set_index("qid").num
        a, b = a.align(b, join="inner")
        e = {(r.domain, r.template, r.engine): r.err for r in fam.itertuples()}
        rows.append({"domain": d, "template": t, "instances": len(a), "dm": dm_best[d], "llm": llm_best[d],
                     "dm_err": e.get((d, t, dm_best[d])), "llm_err": e.get((d, t, llm_best[d])),
                     "dm_wins": float(((a < b) + 0.5 * (a == b)).mean())})
    return T, pd.DataFrame(rows), overall


def table_rules(D: pd.DataFrame) -> pd.DataFrame:
    """Decision models and LLM-only engines: error against gold per template and rule (as-is, tuned, prob)."""
    g = D[(D.ref == "gold") & D.family.isin(["decision model", "LLM", "LLM few-shot", "LLM logprob"])]
    t = pooled(g, ["domain", "template", "family", "rule"]).unstack("rule")
    return t[[r for r in ["as-is", "tuned", "prob"] if r in t.columns]].reset_index()


def table_cascades(D: pd.DataFrame) -> pd.DataFrame:
    """Cascade (rule r) minus its decision model alone (rule r), r in {tuned, prob}, per reference."""
    c = D[D.family.isin(["cascade-raw", "cascade-cal"]) & D.rule.isin(["tuned", "prob"])]
    dm = D[(D.family == "decision model") & D.rule.isin(["tuned", "prob"])][
        ["domain", "qid", "dm", "rule", "rep", "ref", "num"]].rename(columns={"num": "num_dm"})
    m = c.merge(dm, on=["domain", "qid", "dm", "rule", "rep", "ref"])
    m["ref_kind"] = np.where(m.ref == "gold", "gold", np.where(m.ref == m.llm, "own LLM", "other LLM"))
    keys = ["domain", "template", "family", "band", "ref_kind"]
    a = pooled(m, keys)
    b = pooled(m.drop(columns=["num"]).rename(columns={"num_dm": "num"}), keys)
    return (a - b).rename("delta").unstack("ref_kind").reset_index()


def table_escalated(D: pd.DataFrame) -> pd.DataFrame:
    c = D[D.family == "cascade-raw"].drop_duplicates(["domain", "qid", "engine", "rep"])
    return (c.assign(share=c.esc_events / c.events.clip(lower=1))
            .groupby(["domain", "band"]).share.mean().reset_index())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="s")
    args = ap.parse_args()
    D = load(args.tier)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    T, W, overall = table_families(D)
    lines = [f"# DecideBench v1, tier {args.tier.upper()}: summary", "",
             "Error: pooled symmetric difference / pooled reference size (sets, HAVING), mean relative error "
             "(counts), 1 - P@k (top-k). Each engine with its best rule per domain. Against human gold. "
             "`dm_wins`: share of instances where the best decision model has the lower error (ties count half).", "", "## Best engine per family, per template", "",
             md(T), "", "## Best decision model against the best LLM-only engine, per instance", "",
             md(W, index=False), "", "## Every engine (best rule), error averaged over templates", "",
             md(overall.sort_values(["domain", "err"]), index=False), ""]
    br = best_rules(D)
    lines += ["## Best rule per engine", "", md(br, index=False), "",
              "## Rules: mean error against gold per template (decision models pooled; LLMs pooled)", "",
              md(table_rules(D), index=False), ""]
    if D.family.str.startswith("cascade").any():
        C = table_cascades(D)
        lines += ["## Cascades minus their decision model (same rule, same labels): change in error", "",
                  "Negative is better. `own LLM` scores against the answers of the LLM the cascade escalates to.", "",
                  md(C, index=False), "",
                  "### Pooled over templates", "",
                  md(C.groupby(["domain", "family", "band"])[[x for x in ["gold", "own LLM", "other LLM"] if x in C]]
                     .mean()), "", "## Share of an instance's decisions sent to the LLM", "",
                  md(table_escalated(D), index=False), ""]
    text = "\n".join(lines)
    (OUT / f"summary_{args.tier}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
