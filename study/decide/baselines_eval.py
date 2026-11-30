"""The same-label baselines of decide/baselines.py as engines on DecideBench S, scored like every other engine.

    python -m decide.baselines_eval                      # every baseline with a tape -> results/rev1/baselines/
    python -m decide.baselines_eval --engines nli lr-e5  # a subset (other engines' rows are kept)

Per domain, this builds bench_eval.Data and the compiled instances (bench_eval.Compiled), and scores each baseline
against human gold with bench_eval's own answer and score functions and rules:
    as-is   the baseline's own decisions at p >= 0.5, no labels (trained baselines: their model of that draw)
    tuned   calibrated, then the set threshold of escalate.best_threshold; counts, HAVING and top-k at 0.5
    prob    calibrated, then answer marginals, expected counts, Poisson-binomial tails, expected-count ranking
Calibration uses pplx-decider's label draws (data/rev1/baselines/draws_s.parquet; the same 200 items, weights and
repetitions as that decision model): zero-shot baselines get a Platt map on them (metrics.fit_map, as
bench_eval.calibrate does); trained baselines carry their cross-fitted Platt probabilities (`p_cal` in the tape).
In both, labeled decisions take their gold value, as for every engine.

Outputs (results/rev1/baselines/):
    eval_<domain>_s.csv     rows in the schema of results/bench/eval_<domain>_s.csv (ref = gold only)
    decisions_s.csv         per (domain, atom, decider): the columns of results/decisions/decisions_s.csv
    engines_s.csv           per (domain, engine): AUROC (mean over atoms) and answer error with the best rule, for
                            the baselines and for the paper's Table 6 engines (bench_summary.table_families)
    templates_s.csv         per (domain, template): error of the best decision model, the best LLM engine and each
                            baseline (best rule per engine and domain)
    bootstrap_s.csv         best baseline minus best decision model, paired bootstrap over instances
    summary_s.md            the tables above
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import bench_eval as BE
from . import bench_summary as BS
from . import metrics as M
from .baselines import ATOMS, DRAW_DM, OUT, REPS, SUITE, TAPES, all_draws, compile_instances, draw, load_tape, log

FAMILY = {"nli": "zero-shot + Platt", "nli-deberta": "zero-shot + Platt", "gliclass": "zero-shot + Platt"}
NAMES = {"nli": "NLI zero-shot (BART-large-MNLI)", "nli-deberta": "NLI zero-shot (DeBERTa-v3-large zeroshot-v2.0)",
         "gliclass": "GLiClass (modern-base-v3.0)", "lr-minilm": "LR on MiniLM-L6 embeddings",
         "lr-e5": "LR on e5-base-v2 embeddings", "lr-qwen3": "LR on Qwen3-Embedding-0.6B embeddings",
         "setfit-minilm": "SetFit (MiniLM-L6)", "setfit-e5": "SetFit (e5-base-v2)",
         "ft-modernbert": "ModernBERT-base fine-tuned"}
LLM_FAMS = ["LLM", "LLM few-shot", "LLM logprob"]


def engines_on_disk(domain: str) -> list[str]:
    d = TAPES / SUITE[domain]
    return sorted(p.name for p in d.iterdir() if p.is_dir() and any(p.glob("shard-*.parquet"))) if d.exists() else []


def dm_reference(name: str) -> bool:
    """`<decision model>@<n>`: that decision model's recorded tape, Platt-calibrated on the same n-label draws as the
    trained baselines' label curve (a reference at equal label budget; with n = 200 it reproduces results/bench)."""
    return name.split("@")[0] in BE.DMS


def states(domain: str, name: str, data, D: pd.DataFrame):
    """Yields (rep, rules, per-atom (raw, calibrated, labeled idx)) for one baseline."""
    if dm_reference(name):
        P = data.dm[name.split("@")[0]]
        T = pd.concat([pd.DataFrame({"item_id": data.ids, "qid": a, "p": P[a]}) for a in data.atoms])
    else:
        T = load_tape(domain, name)
    T["item_id"] = T.item_id.astype(np.int64)
    trained = "rep" in T.columns
    source = f"{DRAW_DM}@{name.split('@')[1]}" if "@" in name else DRAW_DM
    reps = sorted(int(r) for r in T.rep.unique()) if trained else list(range(REPS))
    if len(reps) < REPS:
        log(f"  {name} {domain}: draws {reps} only")
    for rep in reps:
        raw, cal, lab = {}, {}, {}
        for a in data.atoms:
            idx, w = draw(D, domain, a, rep, source)
            y = data.gold[a]
            x = T[(T.qid == a) & ((T.rep == rep) if trained else True)].set_index("item_id")
            p = x.p.reindex(data.ids).values.astype(float)
            if np.isnan(p).any():
                raise ValueError(f"{name} {domain} {a} r{rep}: {int(np.isnan(p).sum())} decisions missing")
            q = x.p_cal.reindex(data.ids).values.astype(float) if trained else M.fit_map(p, y, idx, w, "platt")
            q = q.copy()
            q[idx] = y[idx]
            raw[a], cal[a], lab[a] = p, q, idx
        rules = {"tuned": (cal, "tuned"), "prob": (cal, "prob")}
        if trained or rep == reps[0]:
            rules["as-is"] = (raw, "hard")
        yield rep, rules, {a: (raw[a], cal[a], lab[a]) for a in data.atoms}, trained


def decision_rows(domain: str, name: str, per_rep: list, data) -> list[dict]:
    """The columns of results/decisions/decisions_s.csv. Zero-shot: AUROC, accuracy, raw ECE and uncertain share
    over every decision (as for the decision models); trained: over the unlabeled decisions of each draw, averaged.
    ece_cal: on the unlabeled decisions, after calibration on the draw, averaged over draws (ten bins)."""
    rows = []
    for a in data.atoms:
        y = data.gold[a]
        acc, auc, er, ec, unc = [], [], [], [], []
        for raw, cal, idx, trained in per_rep[a]:
            un = np.ones(len(y), bool)
            un[idx] = False
            ev = un if trained else np.ones(len(y), bool)
            acc.append(float(((raw[ev] >= 0.5).astype(int) == y[ev]).mean()))
            auc.append(float(roc_auc_score(y[ev], raw[ev])))
            er.append(M.ece(raw[ev], y[ev].astype(float), bins=10))
            unc.append(float(((raw[ev] > 0.1) & (raw[ev] < 0.9)).mean()))
            ec.append(M.ece(cal[un], y[un].astype(float), bins=10))
        rows.append({"domain": domain, "atom": a, "decider": name,
                     "kind": "decision model" if dm_reference(name) else "baseline", "variant": FAMILY.get(name, "trained"),
                     "n": len(y), "accuracy": np.mean(acc), "auroc": np.mean(auc), "ece_raw": np.mean(er),
                     "ece_cal": np.mean(ec), "uncertain": np.mean(unc)})
    return rows


def run(domain: str, names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    data = BE.Data(domain, "s")
    comp = compile_instances(domain, data)
    gold = {a: data.gold[a].astype(float) for a in data.atoms}
    R = [c.ref(gold) for c in comp]
    D = all_draws()
    D = D[(D.domain == domain) & D.source.str.startswith(DRAW_DM)]
    rows, drows = [], []
    for name in names:
        per_rep = {a: [] for a in data.atoms}
        fam = "decision model (label curve)" if dm_reference(name) else FAMILY.get(name, "trained + Platt")
        for rep, rules, st, trained in states(domain, name, data, D):
            for a, (raw, cal, idx) in st.items():
                per_rep[a].append((raw, cal, idx, trained))
            for rule, (S, how) in rules.items():
                for ci, c in enumerate(comp):
                    loss, qual = c.score(c.answer(S, how), R[ci])
                    rows.append({"domain": domain, "tier": "s", "qid": c.inst.qid, "template": c.inst.template,
                                 "kind": c.kind, "family": fam, "engine": name, "dm": "", "llm": "", "variant": "",
                                 "band": "", "rule": rule, "rep": rep, "ref": "gold", "loss": loss, "quality": qual,
                                 "ref_size": int(R[ci].sum()) if c.kind in ("set", "having") else c.G})
        drows += decision_rows(domain, name, per_rep, data)
        log(f"  {domain} {name} done ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows), pd.DataFrame(drows)


# ======================================================================================== summaries


def paper_rows() -> pd.DataFrame:
    """Gold rows of the decision models and LLM-only engines from results/bench (the paper's Table 6 engines)."""
    parts = []
    for f in sorted((BE.OUT).glob("eval_*_s.csv")):
        E = pd.read_csv(f)
        parts.append(E[(E.ref == "gold") & E.family.isin(["decision model"] + LLM_FAMS)])
    return pd.concat(parts, ignore_index=True)


def bootstrap(G: pd.DataFrame, a: str, b: str, domain: str, B: int = 2000, seed: int = 7) -> dict:
    """Error of engine a minus engine b (each with its best rule), averaged over templates; instances resampled within
    templates (all draws of an instance move together)."""
    x = G[(G.domain == domain) & G.engine.isin([a, b])]
    agg = x.groupby(["template", "qid", "engine"])[["num", "den"]].sum().unstack("engine")
    agg = agg.dropna()
    rng = np.random.default_rng(seed)
    temps = {t: g for t, g in agg.groupby(level="template")}

    def err(sample: dict) -> float:
        out = []
        for t, g in sample.items():
            na, nb = g[("num", a)].values, g[("num", b)].values
            da, db = g[("den", a)].values, g[("den", b)].values
            out.append(na.sum() / max(da.sum(), 1) - nb.sum() / max(db.sum(), 1))
        return float(np.mean(out))

    point = err(temps)
    boots = []
    for _ in range(B):
        boots.append(err({t: g.iloc[rng.integers(0, len(g), len(g))] for t, g in temps.items()}))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # per instance: raw loss averaged over draws (and rules' draws), as bench_summary's dm_wins
    per = x.groupby(["qid", "engine"]).num.mean().unstack("engine").dropna()
    wins_b = float(((per[b] < per[a]) + 0.5 * (per[b] == per[a])).mean())
    return {"domain": domain, "a": a, "b": b, "diff": point, "lo": float(lo), "hi": float(hi),
            "boot_share_a_better": float(np.mean(np.array(boots) < 0)), "instances": len(per),
            "instance_share_b_better": wins_b}


def summarize(E: pd.DataFrame, Dd: pd.DataFrame) -> None:
    P = BS.prep(pd.concat([paper_rows(), E], ignore_index=True))
    T, _, overall = BS.table_families(P)
    br = BS.best_rules(P)
    # per-decision AUROC (mean over atoms): paper deciders from results/decisions, baselines from Dd
    dd = pd.read_csv(BE.ROOT / "results" / "decisions" / "decisions_s.csv")
    key = {"elephant-1": ("elephant-1", "packed"), "pplx-decider-v1.2": ("pplx-decider-v1.2", "packed"),
           "pplx-decider-flash-v1.2": ("pplx-decider-flash-v1.2", "packed")}
    for llm, short in BE.SHORT.items():
        for v, suf in BE.SUFFIX.items():
            key[short + suf] = (llm, v)
    auc = {}
    for (dom, dec, var), g in dd.groupby(["domain", "decider", "variant"]):
        if g.atom.nunique() == len(ATOMS[dom]):
            auc[(dom, dec, var)] = g.auroc.mean()
    eng = overall.merge(br, on=["domain", "engine"])
    eng["auroc"] = [auc.get((r.domain, *key[r.engine]), np.nan) if r.engine in key else
                    Dd[(Dd.domain == r.domain) & (Dd.decider == r.engine)].auroc.mean() for r in eng.itertuples()]
    eng["name"] = eng.engine.map(lambda e: NAMES.get(e, NAMES.get(e.split("@")[0], e) + (f", {e.split('@')[1]} labels" if "@" in e else "")))
    eng = eng.sort_values(["domain", "err"])
    eng.to_csv(OUT / "engines_s.csv", index=False)
    # Table 6 layout: one row per engine, AUROC and error per domain
    W = eng.pivot_table(index=["family", "engine", "name"], columns="domain", values=["auroc", "err"])
    W.columns = [f"{d}_{m}" for m, d in W.columns]
    W = W[[f"{d}_{m}" for d in ["movies", "vehicles", "products"] for m in ["auroc", "err"]
           if f"{d}_{m}" in W.columns]].reset_index()
    order = {"decision model": 0, "LLM": 1, "LLM few-shot": 1, "LLM logprob": 1, "zero-shot + Platt": 2,
             "trained + Platt": 3, "decision model (label curve)": 4}
    W["_o"] = W.family.map(order).fillna(5)
    W = W.sort_values(["_o", "engine"]).drop(columns="_o")
    W.to_csv(OUT / "table6_s.csv", index=False)
    # per template: best DM, best LLM engine, every baseline
    t = BS.pooled(P.merge(br, on=["domain", "engine", "rule"]), ["domain", "template", "family", "engine"]).reset_index()
    best_dm = t[t.family == "decision model"].groupby(["domain", "template"]).err.min().rename("best DM")
    best_llm = t[t.family.isin(LLM_FAMS)].groupby(["domain", "template"]).err.min().rename("best LLM")
    base = t[~t.family.isin(["decision model"] + LLM_FAMS)].pivot_table(index=["domain", "template"], columns="engine",
                                                                         values="err")
    TT = pd.concat([best_dm, best_llm, base], axis=1).reset_index()
    TT["_t"] = TT.template.str[1:].astype(int)
    TT = TT.sort_values(["domain", "_t"]).drop(columns="_t")
    TT.to_csv(OUT / "templates_s.csv", index=False)
    # bootstrap: best baseline against best DM and best LLM engine per domain
    G = P.merge(br, on=["domain", "engine", "rule"])
    bs = []
    for dom in sorted(set(E.domain)):
        o = overall[overall.domain == dom]
        dm = o[o.family == "decision model"].sort_values("err").engine.iloc[0]
        ll = o[o.family.isin(LLM_FAMS)].sort_values("err").engine.iloc[0]
        bl = o[~o.family.isin(["decision model"] + LLM_FAMS) & ~o.engine.str.contains("@")].sort_values("err").engine.iloc[0]
        bs.append(bootstrap(G, bl, dm, dom))
        bs.append(bootstrap(G, bl, ll, dom))
    BSf = pd.DataFrame(bs)
    BSf.to_csv(OUT / "bootstrap_s.csv", index=False)
    pd.set_option("display.width", 250)
    lines = ["# Same-label baselines on DecideBench S", "",
             "Error: answer error against human gold, averaged over templates, each engine with its best rule per "
             "domain (bench_summary.table_families). AUROC: per decision, mean over the domain's atoms (trained "
             "baselines: on the unlabeled decisions, mean over the five draws).", "",
             "## Table 6 layout (AUROC, error per domain)", "", BS.md(W, index=False), "",
             "## Every engine", "", BS.md(eng[["domain", "family", "engine", "name", "rule", "auroc", "err"]], index=False),
             "", "## Per template (best rule per engine)", "", BS.md(TT, index=False), "",
             "## Best baseline minus best decision model / best LLM engine (paired bootstrap over instances, 95%)", "",
             BS.md(BSf, index=False), "", "## Per decision", "",
             BS.md(Dd.round(4), index=False), ""]
    (OUT / "summary_s.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=list(SUITE))
    ap.add_argument("--engines", nargs="+", default=None)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    OUT.mkdir(parents=True, exist_ok=True)
    allE, allD = [], []
    for domain in args.domains:
        fE, fD = OUT / f"eval_{domain}_s.csv", OUT / f"decisions_{domain}_s.csv"
        oldE = pd.read_csv(fE) if fE.exists() else pd.DataFrame(columns=["engine"])
        oldD = pd.read_csv(fD) if fD.exists() else pd.DataFrame(columns=["decider"])
        if not args.summary_only:
            names = args.engines or engines_on_disk(domain)
            names = [n for n in names if n in engines_on_disk(domain) or dm_reference(n)]
            if names:
                E, Dd = run(domain, names)
                oldE = pd.concat([oldE[~oldE.engine.isin(names)], E], ignore_index=True)
                oldD = pd.concat([oldD[~oldD.decider.isin(names)], Dd], ignore_index=True)
                oldE.to_csv(fE, index=False)
                oldD.to_csv(fD, index=False)
        allE.append(oldE)
        allD.append(oldD)
    E = pd.concat(allE, ignore_index=True)
    cols = ["domain", "atom", "decider", "kind", "variant", "n", "accuracy", "auroc", "ece_raw", "ece_cal", "uncertain"]
    Dd = pd.concat(allD, ignore_index=True)[cols]
    Dd.to_csv(OUT / "decisions_s.csv", index=False)
    if len(E):
        summarize(E, Dd)


if __name__ == "__main__":
    main()
