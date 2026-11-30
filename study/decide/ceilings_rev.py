"""Gold ceilings from the text reference (rev1): per atom over every tier-S decision, and per DecideBench template.

    python -m decide.ceilings_rev atoms       # per-atom ceilings with bootstrap intervals; comparison with E7
    python -m decide.ceilings_rev templates   # per-template ceilings: a perfect reader of the text against the gold
    python -m decide.ceilings_rev all

Everything is written to results/rev1/ceilings/. No model calls. Reads results/rev1/frontier/text_reference_<domain>
.parquet (the panel's final labels), the recorded decisions of decide/bench_eval.Data (pplx-decider's packed
probability and gpt-oss-120b's zero-shot answer, for E7's strata), and, for the comparison only, the earlier blind
reading (E7: notes/steps/E7-gold/{labels,strata,ceilings}.csv of the paper repository).

Per atom (ceilings_atoms.csv). The text reference's class of every decision is yes, no (no or silent) or ambiguous.
As in E7, the text disagrees with the gold when the gold is 1 and the class is no, or the gold is 0 and the class is
yes; ambiguous decisions count as agreeing and are reported apart. pos_unsup and neg_yes are the two directions of
disagreement (shares of gold positives and gold negatives), ceiling their share of all decisions, recall_ceiling and
precision_ceiling those of a perfect reader of the text, i.e. one that answers what the text says and resolves every
ambiguous text as the gold does (E7's definition). recall_strict and precision_strict read the reference's strict value
(ambiguous = no) as a decider. Intervals: 2.5 and 97.5 percentiles of 2,000 bootstrap replicates of the decisions
(multinomial over the six gold-by-class cells, which is exact for these statistics). Band counts (C_*): E7's stratum C
over the whole tier, decisions with 0.2 < p < 0.8 whose LLM answer differs from the gold, by whether the text's class
sides with the LLM, with the gold, or is ambiguous.

Comparison with E7 (ceilings_e7_strata.csv, ceilings_e7_compare.csv). E7's strata are recomputed for every decision
(their populations must equal E7's strata.csv). Per stratum: E7's sample rates of disagreement and ambiguity and the
text reference's rates over the whole stratum. Three estimates per atom separate the reader from the sample:
(1) E7 as published (its reader, its sample, weighted to the tier), (2) the same weighting with the panel's labels of
the same sampled decisions, (3) the panel over every decision (this module's ceilings).

Per template (ceilings_templates.csv, ceilings_instances.parquet). The text reference is treated as an engine whose
probabilities are its 0/1 values, answered with the as-is rule (bench_eval.Compiled.answer, 'hard') and scored
against the gold exactly as the engines of Table 7 (stats.template_err: pooled loss over pooled gold size). Engines:
    reader     a perfect reader of the text: the text's value where the panel is not ambiguous, the gold's where it
               is (textref_eval's `clear_text`); the floor that Table 3's ceilings define
    strict     the reference's strict value (ambiguous = no)
    lenient    the reference's lenient value (ambiguous = yes)
and the converse, the gold as an engine scored against the strict text reference (`gold_vs_text`) and against the
ambiguity-tolerant one (`gold_vs_text_tol`, textref_eval.tol_loss). Intervals: stats.Boot over instances within
templates (one draw; 2,000 replicates; the same resample for every engine).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as ST

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "ceilings"
FRONT = ROOT / "results" / "rev1" / "frontier"
E7 = Path(__file__).resolve().parents[2] / "notes" / "steps" / "E7-gold"
DOMAINS = ["vehicles", "movies", "products"]
ATOMS = {"vehicles": ["fire", "crash", "injury", "towed"], "movies": ["positive"], "products": ["positive", "negative"]}
DM = "pplx-decider-v1.2"
LLM = ("gpt-oss-120b", "zero")
NB = 2000
SEED = 20261110
CELLS = [(g, c) for g in (1, 0) for c in ("yes", "no", "amb")]


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def text_ref(domain: str, ids: np.ndarray, atoms: list[str]) -> dict[str, pd.DataFrame]:
    """Per atom, the panel's final label aligned with bench_eval's items: columns cls (yes/no/amb), value, lenient,
    gold_meta."""
    T = pd.read_parquet(FRONT / f"text_reference_{domain}.parquet",
                        columns=["item_id", "atom", "final_label", "value", "value_lenient", "ambiguous", "gold_meta"])
    out = {}
    for a in atoms:
        r = T[T.atom == a].set_index("item_id").reindex(ids.astype(str))
        if r.value.isna().any():
            raise ValueError(f"{domain} {a}: decisions without a text reference")
        cls = np.where(r.ambiguous.astype(bool), "amb", np.where(r.value.astype(int) == 1, "yes", "no"))
        assert ((r.final_label == "yes") == (cls == "yes")).all()
        out[a] = pd.DataFrame({"cls": cls, "value": r.value.astype(int).values,
                               "lenient": r.value_lenient.astype(int).values,
                               "gold_meta": r.gold_meta.astype(int).values})
    return out


# ======================================================================================== per atom


def cell_stats(n: np.ndarray) -> dict:
    """Statistics from counts of the six (gold, class) cells, in CELLS order; n may be (6,) or (B, 6)."""
    n = np.asarray(n, float)
    g1y, g1n, g1a, g0y, g0n, g0a = (n[..., i] for i in range(6))
    N1, N0 = g1y + g1n + g1a, g0y + g0n + g0a
    N = N1 + N0
    tp = N1 - g1n                        # a perfect reader: ambiguous resolved as the gold
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"pos_unsup": g1n / N1, "pos_amb": g1a / N1, "neg_yes": g0y / N0, "neg_amb": g0a / N0,
                "ceiling": (g1n + g0y) / N, "recall_ceiling": tp / N1, "precision_ceiling": tp / (tp + g0y),
                "amb_all": (g1a + g0a) / N, "ceil_amb_as_dis": (g1n + g0y + g1a + g0a) / N,
                "recall_strict": g1y / N1, "precision_strict": g1y / (g1y + g0y),
                "text_yes": (g1y + g0y) / N, "gold_yes": N1 / N}


def e7_stratum(gold: np.ndarray, p: np.ndarray, llm: np.ndarray) -> np.ndarray:
    """E7's strata (notes/steps/E7-gold/sample.py) for every decision; llm is -1 where the LLM gave no answer."""
    s = np.full(len(p), "", object)
    has = llm >= 0
    rest = np.ones(len(p), bool)
    for name, m in [("A", (gold == 1) & (p < 0.1)), ("B", (gold == 0) & (p > 0.9)),
                    ("C", (p > 0.2) & (p < 0.8) & has & (llm != gold)), ("D1", (gold == 1) & (p > 0.9)),
                    ("D0", (gold == 0) & (p < 0.1)), ("RA", (gold == 1) & (p >= 0.1) & (p <= 0.2)),
                    ("RB", (gold == 0) & (p >= 0.8) & (p <= 0.9)), ("RD1", gold == 1), ("RD0", gold == 0)]:
        take = m & rest
        s[take] = name
        rest &= ~take
    assert not rest.any()
    return s


def run_atoms() -> None:
    from .bench_eval import Data
    rows, strata_rows = [], []
    rng = np.random.default_rng(SEED)
    for domain in DOMAINS:
        D = Data(domain, "s")
        atoms = ATOMS[domain]
        R = text_ref(domain, D.ids, atoms)
        for a in atoms:
            g = D.gold[a].astype(int)
            r = R[a]
            if not (r.gold_meta.values == g).all():
                raise ValueError(f"{domain} {a}: gold_meta differs from bench_eval gold")
            cnt = np.array([((g == gg) & (r.cls.values == cc)).sum() for gg, cc in CELLS], float)
            point = cell_stats(cnt)
            boot = cell_stats(rng.multinomial(int(cnt.sum()), cnt / cnt.sum(), size=NB))
            row = {"domain": domain, "atom": a, "N": int(cnt.sum()), "gold1": int(cnt[:3].sum()),
                   "gold0": int(cnt[3:].sum()), **{f"n_{gg}_{cc}": int(x) for (gg, cc), x in zip(CELLS, cnt)}}
            for k, v in point.items():
                row[k] = float(v)
                row[f"{k}_lo"], row[f"{k}_hi"] = (float(np.nanpercentile(boot[k], 2.5)),
                                                  float(np.nanpercentile(boot[k], 97.5)))
            # E7's band stratum C over the whole tier: does the text side with the LLM, with the gold, or neither?
            p = D.dm[DM][a]
            llm = D.llm[LLM][a][1]
            st = e7_stratum(g, p, llm)
            c = st == "C"
            cls = r.cls.values
            t01 = np.where(cls == "yes", 1, 0)
            row.update({"C_n": int(c.sum()), "C_llm": int((c & (cls != "amb") & (t01 == llm)).sum()),
                        "C_gold": int((c & (cls != "amb") & (t01 == g)).sum()), "C_amb": int((c & (cls == "amb")).sum())})
            rows.append(row)
            for s in ["A", "B", "C", "D1", "D0", "RA", "RB", "RD1", "RD0"]:
                m = st == s
                dis = ((g == 1) & (cls == "no")) | ((g == 0) & (cls == "yes"))
                strata_rows.append({"domain": domain, "atom": a, "stratum": s, "population": int(m.sum()),
                                    "pop_gold1": int((m & (g == 1)).sum()), "pop_gold0": int((m & (g == 0)).sum()),
                                    "ref_disagree": int((m & dis).sum()), "ref_amb": int((m & (cls == "amb")).sum())})
            log(f"  {domain} {a}: ceiling {point['ceiling']:.4f}, recall {point['recall_ceiling']:.3f}, "
                f"precision {point['precision_ceiling']:.3f}, ambiguous {point['amb_all']:.4f}")
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.DataFrame(rows)
    A.to_csv(OUT / "ceilings_atoms.csv", index=False)
    S = pd.DataFrame(strata_rows)
    e7_compare(A, S)


def e7_ci(x: pd.Series, k: str, kind: str) -> dict:
    """E7's published Jeffreys interval of statistic k (ceilings.csv; none for recall and precision)."""
    col = {"pos_unsup": "pos_unsup", "neg_yes": "neg_yes", "ceiling": "ceil"}.get(k)
    if col is None:
        return {"e7_ci_lo": np.nan, "e7_ci_hi": np.nan}
    return {"e7_ci_lo": x[f"{col}_ci_{kind}_lo"], "e7_ci_hi": x[f"{col}_ci_{kind}_hi"]}


def e7_compare(A: pd.DataFrame, S: pd.DataFrame) -> None:
    """Per stratum: E7's sample rates against the text reference's rates over the whole stratum; per atom: E7 as
    published, E7's weighting with the panel's labels of the same sampled decisions, and the panel over the tier."""
    lab = pd.read_csv(E7 / "labels.csv", dtype={"item_id": str})
    st7 = pd.read_csv(E7 / "strata.csv")
    pub = pd.read_csv(E7 / "ceilings.csv").set_index("atom")
    ref = pd.read_parquet(FRONT / "text_reference_vehicles.parquet", columns=["item_id", "atom", "final_label"])
    ref = pd.concat([ref, pd.read_parquet(FRONT / "text_reference_movies.parquet",
                                          columns=["item_id", "atom", "final_label"])])
    j = lab.merge(ref, on=["item_id", "atom"], how="left", validate="1:1")
    assert j.final_label.notna().all()
    norm = {"yes": "yes", "no": "no", "silent": "no", "ambiguous": "amb"}
    j["e7"] = j.label.map(norm)
    j["panel"] = j.final_label.map(norm)
    S = S[S.domain.isin(["vehicles", "movies"])].copy()
    # E7's strata, recomputed here, must have E7's populations
    chk = S.merge(st7[["atom", "stratum", "population"]], on=["atom", "stratum"], suffixes=("", "_e7"))
    if not (chk.population == chk.population_e7).all():
        bad = chk[chk.population != chk.population_e7]
        raise ValueError(f"E7 strata do not reproduce:\n{bad}")
    # labels.csv merges D1 and D0 into D; split it, and C, by the gold
    j["stratum"] = np.where(j.stratum == "D", np.where(j.gold == 1, "D1", "D0"), j.stratum)
    j["sub"] = np.where(j.stratum == "C", np.where(j.gold == 1, "C1", "C0"), j.stratum)
    impute = {"RA": "A", "RB": "B", "RD1": "D1", "RD0": "D0"}
    gold_of = {"A": 1, "RA": 1, "C1": 1, "D1": 1, "RD1": 1, "B": 0, "RB": 0, "C0": 0, "D0": 0, "RD0": 0}
    srows, crows = [], []
    for (dom, a), s in S.groupby(["domain", "atom"]):
        d = j[j.atom == a]
        for _, x in s.iterrows():
            g = d[d.stratum == x.stratum]
            def dis(col, g=g):
                return int((((g.gold == 1) & (g[col] == "no")) | ((g.gold == 0) & (g[col] == "yes"))).sum())
            srows.append({"domain": dom, "atom": a, "stratum": x.stratum, "population": x.population,
                          "read": len(g), "e7_disagree": dis("e7") if len(g) else np.nan,
                          "e7_amb": int((g.e7 == "amb").sum()) if len(g) else np.nan,
                          "panel_sample_disagree": dis("panel") if len(g) else np.nan,
                          "panel_sample_amb": int((g.panel == "amb").sum()) if len(g) else np.nan,
                          "e7_rate": dis("e7") / len(g) if len(g) else np.nan,
                          "panel_sample_rate": dis("panel") / len(g) if len(g) else np.nan,
                          "ref_rate": x.ref_disagree / x.population if x.population else np.nan,
                          "ref_disagree": x.ref_disagree, "ref_amb": x.ref_amb})
        # weighted estimate of E7 (point) with a given label column, as estimate.py
        pops = {k: int(s.set_index("stratum").loc[k, "population"]) for k in ["A", "B", "D1", "D0", "RA", "RB", "RD1",
                                                                             "RD0"]}
        sc = s.set_index("stratum").loc["C"]
        pops["C1"], pops["C0"] = int(sc.pop_gold1), int(sc.pop_gold0)
        N1 = sum(v for k, v in pops.items() if gold_of[k] == 1)
        N0 = sum(v for k, v in pops.items() if gold_of[k] == 0)

        def weighted(col):
            rate = {}
            for k in ["A", "B", "C1", "C0", "D1", "D0"]:
                g = d[d["sub"] == k]
                if len(g) == 0:
                    rate[k] = 0.0
                    continue
                rate[k] = float((((g.gold == 1) & (g[col] == "no")) | ((g.gold == 0) & (g[col] == "yes"))).mean())
            t = {0: 0.0, 1: 0.0}
            for k, nk in pops.items():
                t[gold_of[k]] += nk * rate[impute.get(k, k)]
            tp = N1 - t[1]
            return {"pos_unsup": t[1] / N1, "neg_yes": t[0] / N0, "ceiling": (t[0] + t[1]) / (N0 + N1),
                    "recall_ceiling": tp / N1, "precision_ceiling": tp / (tp + t[0])}
        full = A[(A.domain == dom) & (A.atom == a)].iloc[0]
        e7w, pw = weighted("e7"), weighted("panel")
        for k in ["pos_unsup", "neg_yes", "ceiling", "recall_ceiling", "precision_ceiling"]:
            assert abs(e7w[k] - pub.loc[a, k]) < 1e-9, f"{a} {k}: E7 weighting does not reproduce ceilings.csv"
            crows.append({"domain": dom, "atom": a, "stat": k, "e7": pub.loc[a, k], "panel_on_e7_sample": pw[k],
                          "panel_full": full[k], "panel_full_lo": full[f"{k}_lo"], "panel_full_hi": full[f"{k}_hi"],
                          **e7_ci(pub.loc[a], k, "full" if a == "positive" else "fixedD")})
    pd.DataFrame(srows).to_csv(OUT / "ceilings_e7_strata.csv", index=False)
    C = pd.DataFrame(crows)
    C.to_csv(OUT / "ceilings_e7_compare.csv", index=False)
    log("E7 comparison:\n" + C.round(4).to_string(index=False))


# ======================================================================================== per template


def run_templates() -> None:
    from .textref_eval import tol_loss
    rows, inst_rows = [], []
    for domain in DOMAINS:
        t0 = time.time()
        B = ST.Bench(domain)
        atoms = B.data.atoms
        R = text_ref(domain, B.data.ids, atoms)
        gold = {a: B.data.gold[a].astype(float) for a in atoms}
        for a in atoms:
            if not (R[a].gold_meta.values == gold[a]).all():
                raise ValueError(f"{domain} {a}: gold_meta differs from bench_eval gold")
        amb = {a: (R[a].cls.values == "amb") for a in atoms}
        states = {"reader": {a: np.where(amb[a], gold[a], R[a].value.values).astype(float) for a in atoms},
                  "strict": {a: R[a].value.values.astype(float) for a in atoms},
                  "lenient": {a: R[a].lenient.values.astype(float) for a in atoms},
                  "gold": gold}
        Rt = [c.ref(states["strict"]) for c in B.comp]
        Rl = [c.ref(states["lenient"]) for c in B.comp]
        den_t = np.array([float(r.sum()) if c.kind in ("set", "having") else 1.0 for c, r in zip(B.comp, Rt)])
        den_tol = np.array([float((rs & rl).sum()) if c.kind in ("set", "having") else 1.0
                            for c, rs, rl in zip(B.comp, Rt, Rl)])
        num, den = {}, {}
        for name in ["reader", "strict", "lenient", "gold"]:
            ans = [c.answer(states[name], "hard") for c in B.comp]
            num[name] = np.array([c.score(x, r)[0] for c, x, r in zip(B.comp, ans, B.ref)])
            den[name] = B.den
            if name == "gold":
                assert np.allclose(num[name], 0), f"{domain}: the gold as an engine is not exact against the gold"
                num["gold_vs_text"] = np.array([c.score(x, r)[0] for c, x, r in zip(B.comp, ans, Rt)])
                den["gold_vs_text"] = den_t
                num["gold_vs_text_tol"] = np.array([tol_loss(c, x, rs, rl) for c, x, rs, rl in
                                                    zip(B.comp, ans, Rt, Rl)])
                den["gold_vs_text_tol"] = den_tol
        del num["gold"], den["gold"]
        boot = ST.Boot(B.tidx, 1, NB, SEED)
        for name in num:
            bt = boot.templates(num[name][:, None], den[name][:, None])
            for t, tpl in enumerate(B.templates + ["mean"]):
                v = bt.mean(1) if tpl == "mean" else bt[:, t]
                pnt, lo, hi = ST.ci(v)
                rows.append({"domain": domain, "template": tpl, "engine": name,
                             "instances": int(len(B.tidx) if tpl == "mean" else (B.tidx == t).sum()),
                             "err": pnt, "lo": lo, "hi": hi})
            for i, c in enumerate(B.comp):
                inst_rows.append({"domain": domain, "qid": B.qid[i], "template": B.templates[B.tidx[i]],
                                  "kind": c.kind, "engine": name, "num": num[name][i], "den": den[name][i]})
        log(f"{domain}: {len(B.comp)} instances ({time.time() - t0:.0f}s)")
    OUT.mkdir(parents=True, exist_ok=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "ceilings_templates.csv", index=False)
    pd.DataFrame(inst_rows).to_parquet(OUT / "ceilings_instances.parquet", index=False)
    piv = T.pivot_table(index=["domain", "template"], columns="engine", values="err").round(3)
    log("per-template errors against the gold (reader, strict, lenient) and of the gold against the text:\n"
        + piv.to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["atoms", "templates", "all"])
    args = ap.parse_args()
    if args.what in ("atoms", "all"):
        run_atoms()
    if args.what in ("templates", "all"):
        run_templates()


if __name__ == "__main__":
    main()
