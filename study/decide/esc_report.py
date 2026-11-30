"""Summaries of the revision-1 escalation runs, with bootstrap intervals (revision 1).

    python -m decide.esc_report        -> results/rev1/escalation/esc_*.csv, fig2_bands.csv, fig4_bands.csv,
                                          selection_rules.csv, refs_disagree.csv

Inputs: results/rev1/escalation/crossref_<set>_<tier>_<domain>.parquet (decide/crossref.py), and for the Vehicles M
panel of Figure 4 also results/escalate/m/escalate_gold_all3.csv (the paper's run) when the crossref M run is absent.

Intervals: a two-level bootstrap (1,000 resamples). Queries (or DecideBench instances) are resampled with replacement
within a domain, and within each resampled query its (decision model, label draw) cells are resampled with
replacement. A relative change is sum(error) / sum(error at budget 0) - 1 over the resampled cells, paired (the same
cells in numerator and denominator); a mean is the mean error per cell. Percentile intervals (2.5%, 97.5%).

Outputs
    esc_change.csv     per (set, tier, domain, oracle, mode, selection, budget, rule, reference): the relative change
                       of the answer error against that reference from budget 0, with its interval
    fig2_bands.csv     Figure 2 with per-LLM curves: mean error by budget (late selection, late rule) for people and
                       each LLM as final or calibrated, against the gold and against the LLM's own reference
    fig4_bands.csv     Figure 4: mean error by budget for band, Kim's prices and query-aware selection (tuned rule),
                       Movies S (13-query set) and Vehicles M, with intervals
    selection_rules.csv  people as the oracle: per set, tier, domain and budget, every selection rule's mean error,
                       and the paired difference Kim (4 rounds) minus query-aware with its interval and win counts
    refs_disagree.csv  the share of escalated decisions on which the references (gold and the four LLM families; the
                       file reference when present) do not all agree, and on which the target LLM differs from the gold
    selection_rounds.csv  people as the oracle with 1, 4 and 16 adaptive rounds of the lineage-aware rules
    three_refs.csv     escalation against three references (metadata gold, the other LLMs' majority, the text
                       reference, with its lenient and leave-vendor-out variants), and the disagreement shares
    esc_numbers.json   key numbers for the paper (relative changes with intervals, disagreement shares)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "escalation"
B = 1000
CELL = ["dm", "rep"]


def load(set_: str, tier: str) -> pd.DataFrame:
    fs = sorted(OUT.glob(f"crossref_{set_}_{tier}_*.parquet"))
    fs = [f for f in fs if f.stem.split("_")[-1] in ("vehicles", "movies", "products")]
    if not fs:
        return pd.DataFrame()
    D = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    D["set"], D["tier"] = set_, tier
    return D


class Boot:
    """Two-level bootstrap weights over the (query, cell) grid of one domain."""

    def __init__(self, keys: pd.DataFrame, seed: int = 11):
        self.index = pd.MultiIndex.from_frame(keys[["query"] + CELL].drop_duplicates().sort_values(["query"] + CELL))
        q = self.index.get_level_values(0)
        qs = pd.unique(q)
        rng = np.random.default_rng(seed)
        W = np.zeros((B, len(self.index)))
        cq = rng.multinomial(len(qs), np.full(len(qs), 1 / len(qs)), size=B)       # B x queries
        for k, qq in enumerate(qs):
            cols = np.where(q == qq)[0]
            cc = rng.multinomial(len(cols), np.full(len(cols), 1 / len(cols)), size=B)
            W[:, cols] = cq[:, [k]] * cc
        self.W = W

    def vec(self, s: pd.Series) -> np.ndarray:
        return s.reindex(self.index).values.astype(float)

    def ratio(self, num: pd.Series, den: pd.Series) -> tuple[float, float, float]:
        n, d = self.vec(num), self.vec(den)
        ok = ~(np.isnan(n) | np.isnan(d))
        n, d = np.where(ok, n, 0), np.where(ok, d, 0)
        est = n.sum() / d.sum() - 1 if d.sum() > 0 else np.nan
        bn, bd = self.W @ n, self.W @ d
        b = np.where(bd > 0, bn / np.maximum(bd, 1e-12) - 1, np.nan)
        return est, float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))

    def mean(self, x: pd.Series) -> tuple[float, float, float]:
        v = self.vec(x)
        ok = ~np.isnan(v)
        w = self.W * ok
        b = (w @ np.nan_to_num(v)) / np.maximum(w.sum(1), 1e-12)
        return float(np.nanmean(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    def diff(self, a: pd.Series, b_: pd.Series) -> tuple[float, float, float]:
        return self.mean(a.reindex(self.index) - b_.reindex(self.index))


def with_base(D: pd.DataFrame) -> pd.DataFrame:
    """Every selection's rows plus a budget-0 row per selection (the no-escalation state is shared)."""
    z = D[D.budget == 0]
    parts = [D[D.budget != 0]]
    for s in D["select"].unique():
        if s.startswith("z"):
            continue
        parts.append(z.assign(select=s))
    return pd.concat(parts, ignore_index=True)


def esc_change(D: pd.DataFrame) -> pd.DataFrame:
    refs = [c for c in D.columns if c.startswith("sd_")]
    rows = []
    key = ["query"] + CELL
    for (st, tier, dom), d in D.groupby(["set", "tier", "domain"]):
        bt = Boot(d)
        base = d[d.budget == 0]
        for (orc, rule), x in d.groupby(["oracle", "decide"]):
            b0 = base[(base.oracle == orc) & (base.decide == rule)].set_index(key)
            for (sel, bud), y in x[x.budget != 0].groupby(["select", "budget"]):
                y = y.set_index(key)
                r0 = {"set": st, "tier": tier, "domain": dom, "oracle": orc, "llm": y.llm.iloc[0], "mode": y["mode"].iloc[0],
                      "select": sel, "budget": bud, "decide": rule, "asked": y.asked.mean()}
                for rf in refs:
                    if y[rf].isna().all():
                        continue
                    est, lo, hi = bt.ratio(y[rf], b0[rf])
                    rows.append({**r0, "ref": rf[3:], "err0": b0[rf].mean(), "err": y[rf].mean(), "rel_change": est,
                                 "lo95": lo, "hi95": hi})
    return pd.DataFrame(rows)


def fig2(D: pd.DataFrame) -> pd.DataFrame:
    d0 = with_base(D[(D.set == "esc13") & (D.decide == "late")])
    d0 = d0[d0["select"] == "late"]
    rows = []
    for dom, d in d0.groupby("domain"):
        bt = Boot(d)
        for (orc, bud), x in d.groupby(["oracle", "budget"]):
            x = x.set_index(["query"] + CELL)
            for ref, col in [("gold", "sd_gold"), ("own", "sd_own")]:
                if col not in x or x[col].isna().all():
                    continue
                m, lo, hi = bt.mean(x[col])
                rows.append({"domain": dom, "oracle": orc, "llm": x.llm.iloc[0] or "people", "mode": x["mode"].iloc[0],
                             "budget": bud, "ref": ref, "mean": m, "lo95": lo, "hi95": hi})
            if orc == "gold":   # people scored against each LLM's reference
                for col in [c for c in x.columns if c.startswith("sd_") and c not in ("sd_gold", "sd_own", "sd_majo")]:
                    m, lo, hi = bt.mean(x[col])
                    rows.append({"domain": dom, "oracle": orc, "llm": "people", "mode": "people", "budget": bud,
                                 "ref": col[3:], "mean": m, "lo95": lo, "hi95": hi})
    return pd.DataFrame(rows)


def fig4(D: pd.DataFrame, M: pd.DataFrame) -> pd.DataFrame:
    rows = []
    panels = []
    s = D[(D.set == "esc13") & (D.domain == "movies") & (D.oracle == "gold") & (D.decide == "tuned")]
    if len(s):
        panels.append(("Movies S (13-query set)", with_base(s)))
    if len(M):
        panels.append(("Vehicles M", M))
    for name, d in panels:
        bt = Boot(d)
        for (sel, bud), x in d.groupby(["select", "budget"]):
            if sel.startswith("z"):
                continue
            m, lo, hi = bt.mean(x.set_index(["query"] + CELL).sd_gold)
            rows.append({"panel": name, "select": sel, "budget": bud, "mean": m, "lo95": lo, "hi95": hi})
    return pd.DataFrame(rows)


def m_from_paper() -> pd.DataFrame:
    """Vehicles M from the paper's run (decide/escalate.py --tier m), in crossref's column names."""
    f = ROOT / "results" / "escalate" / "m" / "escalate_gold_all3.csv"
    if not f.exists():
        return pd.DataFrame()
    E = pd.read_csv(f)
    E = E[(E.oracle == "gold") & (E.decide == "early")]
    return E.rename(columns={"model": "dm", "symdiff": "sd_gold"})


def selection_rules(D: pd.DataFrame) -> pd.DataFrame:
    rows = []
    G = D[(D.oracle == "gold")]
    for (st, tier, dom, rule), d in G.groupby(["set", "tier", "domain", "decide"]):
        d = with_base(d)
        bt = Boot(d)
        for bud, x in d.groupby("budget"):
            if bud <= 0:
                continue
            piv = {s: y.set_index(["query"] + CELL).sd_gold for s, y in x.groupby("select") if not s.startswith("z")}
            r = {"set": st, "tier": tier, "domain": dom, "decide": rule, "budget": bud,
                 "queries": x["query"].nunique()}
            for s, v in piv.items():
                r[f"mean_{s}"] = v.mean()
            if "kim" in piv and "early" in piv:
                est, lo, hi = bt.diff(piv["kim"], piv["early"])
                r.update({"kim_minus_qa": est, "kim_minus_qa_lo95": lo, "kim_minus_qa_hi95": hi})
                pq = (piv["kim"] - piv["early"]).groupby(level=0).mean()
                r.update({"kim_wins": int((pq < 0).sum()), "qa_wins": int((pq > 0).sum()), "ties": int((pq == 0).sum())})
            if "kim" in piv and "late" in piv:
                est, lo, hi = bt.diff(piv["kim"], piv["late"])
                r.update({"kim_minus_qalate": est, "kim_minus_qalate_lo95": lo, "kim_minus_qalate_hi95": hi})
            if "band" in piv and "kim" in piv:
                est, lo, hi = bt.diff(piv["kim"], piv["band"])
                r.update({"kim_minus_band": est, "kim_minus_band_lo95": lo, "kim_minus_band_hi95": hi})
            rows.append(r)
    return pd.DataFrame(rows)


def refs_disagree(D: pd.DataFrame) -> pd.DataFrame:
    y = D[((D.budget > 0) | D["select"].str.startswith("z")) & (D.decide == "late")]
    y = y[(y.oracle == "gold") | (y["mode"] == "final")]
    cols = [c for c in ["refs_disagree", "llms_split", "gold_vs_llm_majority", "target_vs_gold", "text_read",
                        "text_vs_gold", "text_vs_target", "textlen_vs_gold", "majo_vs_gold", "text_vs_majo",
                        "refs3_disagree"] if c in y]
    g = y.groupby(["set", "tier", "domain", "oracle", "select", "budget"])[cols + ["asked"]].sum().reset_index()
    for c in cols:
        g[f"share_{c}"] = g[c] / g.asked.where(g.asked > 0)
    return g


def three_refs(E: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    """Escalation scored against three references -> three_refs.csv: per (set, domain, oracle, selection, budget or
    zone; late rule) the relative change of the answer error against the metadata gold, the majority of the other open
    LLMs (majo; for people, every open LLM: llm_majority), the strict text reference (text), the lenient one (textlen)
    and the text reference without the target's vendor among its readers (textlfo: OpenAI for gpt-oss and GPT-4.1,
    Google for Gemini; the strict one otherwise), each with its interval; plus the shares of the escalated decisions on
    which the references disagree (refs_disagree.csv)."""
    vendor = {"gptoss": "openai", "gpt41": "openai", "gpt41-tok": "openai", "gemini": "google", "gemini-tok": "google"}
    x = E[(E.decide == "late") & ((E.budget == 400) | (E.budget == -1)) & (E.tier == "s")]
    rows = []
    for (st, dom, orc, sel, bud), g in x.groupby(["set", "domain", "oracle", "select", "budget"]):
        llm = g.llm.iloc[0] if isinstance(g.llm.iloc[0], str) else ""
        r = {"set": st, "domain": dom, "oracle": orc, "llm": llm or "people", "mode": g["mode"].iloc[0],
             "select": sel, "budget": bud, "asked": g.asked.iloc[0]}
        lfo = f"textlfo_{vendor[llm]}" if llm in vendor else "text"
        for name, ref in [("gold", "gold"), ("majo", "majo" if llm else "llm_majority"), ("text", "text"),
                          ("textlen", "textlen"), ("textlfo", lfo)]:
            h = g[g.ref == ref]
            if len(h):
                h = h.iloc[0]
                r.update({f"{name}_err0": h.err0, f"{name}_err": h.err, f"{name}_rel": h.rel_change,
                          f"{name}_lo95": h.lo95, f"{name}_hi95": h.hi95})
        rows.append(r)
    T = pd.DataFrame(rows)
    if len(T) and len(R):
        cols = [c for c in ["asked", "text_read", "text_vs_gold", "majo_vs_gold", "text_vs_majo", "refs3_disagree",
                            "target_vs_gold", "text_vs_target"] if c in R]
        k = ["set", "domain", "oracle", "select", "budget"]
        D = R[(R.tier == "s")].groupby(k)[cols].sum().reset_index()
        for c in cols[1:]:
            D[f"share_{c}"] = D[c] / (D.text_read if c.startswith("text") or c == "refs3_disagree" else D.asked)
        T = T.merge(D[k + [c for c in D if c.startswith("share_")]], on=k, how="left")
    T.to_csv(OUT / "three_refs.csv", index=False)
    return T


def rounds() -> pd.DataFrame:
    """People as the oracle on the 13 queries, with 1, 4 and 16 adaptive rounds (crossref --rounds, tags rounds1 and
    rounds16; 4 is the main run): mean error (tuned rule) per selection rule and budget -> selection_rounds.csv."""
    rows = []
    for tag, suffix in [("1", "_rounds1"), ("4", ""), ("16", "_rounds16")]:
        for dom in ["vehicles", "movies", "products"]:
            f = OUT / f"crossref_esc13_s_{dom}{suffix}.parquet"
            if not f.exists():
                continue
            d = pd.read_parquet(f)
            d = d[(d.oracle == "gold") & (d.decide == "tuned") & (d.budget > 0)]
            for (s, b), v in d.groupby(["select", "budget"]).sd_gold.mean().items():
                rows.append({"rounds": int(tag), "domain": dom, "select": s, "budget": b, "err": v})
    R = pd.DataFrame(rows)
    if len(R):
        R.to_csv(OUT / "selection_rounds.csv", index=False)
    return R


def numbers() -> dict:
    """Key numbers for the paper, from the CSVs this module and its siblings write -> esc_numbers.json."""
    import json
    out = {}
    E = pd.read_csv(OUT / "esc_change.csv")

    def cell(d):
        return {"rel_change": round(float(d.rel_change), 4), "lo95": round(float(d.lo95), 4),
                "hi95": round(float(d.hi95), 4), "err0": round(float(d.err0), 2), "err": round(float(d.err), 2),
                "asked": round(float(d.asked), 1)}

    e = E[(E.set == "esc13") & (E.decide == "late")]
    for _, r in e[(e.ref == "gold") & (e.budget.isin([400, -1]))].iterrows():
        out[f"esc13|{r.domain}|{r.oracle}|{r['select']}|vs_gold"] = cell(r)
    for _, r in e[(e.ref.isin(["own", "majo", "llm_majority"])) & (e["mode"] == "final")
                  & (e.budget.isin([400, -1]))].iterrows():
        out[f"esc13|{r.domain}|{r.oracle}|{r['select']}|vs_{r.ref}"] = cell(r)
    for _, r in e[(e.oracle == "gold") & (e.budget == 400) & (~e.ref.isin(["gold", "own", "majo"]))].iterrows():
        out[f"esc13|{r.domain}|people|{r['select']}|vs_{r.ref}"] = cell(r)
    b = E[(E.set == "bench") & (E.tier == "s") & (E.decide == "late") & (E.ref == "gold") & (E.budget.isin([400, -1]))]
    for _, r in b.iterrows():
        out[f"benchS|{r.domain}|{r.oracle}|{r['select']}|vs_gold"] = cell(r)
    R = pd.read_csv(OUT / "refs_disagree.csv")
    for (st, sel), g in R[(R.budget.isin([400, -1]))].groupby(["set", "select"]):
        out[f"refs_disagree|{st}|{sel}"] = round(float(g.refs_disagree.sum() / g.asked.sum()), 4)
        if "gold_vs_llm_majority" in g and g.gold_vs_llm_majority.notna().any():
            out[f"gold_vs_llm_majority|{st}|{sel}"] = round(float(g.gold_vs_llm_majority.sum() / g.asked.sum()), 4)
    # the text reference (results/rev1/frontier/text_reference_*.parquet), when the runs scored against it
    text_refs = ["text", "textlen", "textlfo_openai", "textlfo_google", "textlfo_anthropic", "majo_all"]
    for _, r in e[e.ref.isin(text_refs) & (e.oracle != "gold") & (e.budget.isin([400, -1]))].iterrows():
        out[f"esc13|{r.domain}|{r.oracle}|{r['select']}|vs_{r.ref}"] = cell(r)
    for _, r in e[e.ref.isin(text_refs) & (e.oracle == "gold") & (e.budget == -1)].iterrows():
        out[f"esc13|{r.domain}|people|{r['select']}|vs_{r.ref}"] = cell(r)
    b = E[(E.set == "bench") & (E.tier == "s") & (E.decide == "late") & E.ref.isin(["text", "textlen"])
          & (E.budget.isin([400, -1]))]
    for _, r in b.iterrows():
        out[f"benchS|{r.domain}|{r.oracle}|{r['select']}|vs_{r.ref}"] = cell(r)
    for c in ["text_vs_gold", "textlen_vs_gold", "majo_vs_gold", "text_vs_majo", "refs3_disagree"]:
        if c not in R:
            continue
        for (st, sel, who), g in (R[R.budget.isin([400, -1])].assign(who=lambda x: np.where(x.oracle == "gold",
                                  "people", "llm")).groupby(["set", "select", "who"])):
            den = g.text_read.sum() if c.startswith("text") or c == "refs3_disagree" else g.asked.sum()
            if den > 0 and g[c].notna().any():
                out[f"{c}|{st}|{sel}|{who}"] = round(float(g[c].sum() / den), 4)
    with open(OUT / "esc_numbers.json", "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    return out


def main() -> None:
    parts = [load("esc13", "s"), load("bench", "s"), load("bench", "m")]
    D = pd.concat([p for p in parts if len(p)], ignore_index=True)
    E = esc_change(D)
    E.to_csv(OUT / "esc_change.csv", index=False)
    F2 = fig2(D)
    F2.to_csv(OUT / "fig2_bands.csv", index=False)
    Mm = D[(D.set == "bench") & (D.tier == "m") & (D.domain == "vehicles") & (D.decide == "tuned")]
    Mm = with_base(Mm) if len(Mm) else pd.DataFrame()
    F4 = fig4(D, m_from_paper())
    if len(Mm):
        F4 = pd.concat([F4, fig4(D.iloc[:0], Mm).assign(panel="Vehicles M (all T2-T4 instances)")])
    F4.to_csv(OUT / "fig4_bands.csv", index=False)
    S = selection_rules(D)
    S.to_csv(OUT / "selection_rules.csv", index=False)
    R = refs_disagree(D)
    R.to_csv(OUT / "refs_disagree.csv", index=False)
    three_refs(E, R)
    rounds()
    numbers()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.max_columns", 40)
    x = E[(E.ref == "gold") & (E.decide == "late") & (E.budget.isin([400, -1])) & (E.set == "esc13")]
    x = x.assign(ci=x.apply(lambda r: f"{100 * r.rel_change:+.0f} [{100 * r.lo95:+.0f},{100 * r.hi95:+.0f}]", axis=1))
    print(x.pivot_table(index=["domain", "oracle"], columns="select", values="ci", aggfunc="first").to_string())
    print(S.round(2).to_string())


if __name__ == "__main__":
    main()
