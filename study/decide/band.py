"""Where escalation goes: on the decisions a decision model is unsure of, who is right more often, the decision
model or the LLM?

    python -m decide.band

For every domain, atom, decision model and LLM of the S tier: recalibrate the decision model with Platt on 200
stratified labels (five draws), bin the decisions by the calibrated probability q, and report per bin the share of
decisions, the accuracy of the decision model's own decision (q >= 0.5), the accuracy of the LLM's answer, and how
often the two agree. Escalation to the LLM replaces the first with the second inside the band. Writes
results/band/band_s.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .bench_products import ATOMS as PRODUCT_ATOMS, load as load_products
from .engines import ATOMS, LLMS
from .llm import load as load_llm
from .late_vs_early import load_tapes
from .late_vs_early_movies import load as load_movies

OUT = Path(__file__).resolve().parents[1] / "results" / "band"
EDGES = [0.0, 0.1, 0.3, 0.7, 0.9, 1.0001]
LABELS = ["[0,.1)", "[.1,.3)", "[.3,.7)", "[.7,.9)", "[.9,1]"]


def rows_for(domain, atom, model, p, y, llms, rng, reps=5):
    out = []
    p = np.where(np.isnan(p), 0.5, p)
    for rep in range(reps):
        idx, w = M._sample(p, 200, rng, stratified=True)
        q = M.fit_map(p, y, idx, w, "platt")
        test = np.ones(len(p), bool)
        test[idx] = False                     # score only decisions without a label
        b = np.digitize(q, EDGES) - 1
        dm = (q >= 0.5).astype(int)
        for llm, a in llms.items():
            ok = test & ~np.isnan(a)
            for k, lab in enumerate(LABELS):
                s = ok & (b == k)
                if not s.any():
                    continue
                out.append({"domain": domain, "atom": atom, "model": model, "llm": llm, "rep": rep, "bin": lab,
                            "n": int(s.sum()), "share": s.sum() / ok.sum(), "positives": float(y[s].mean()),
                            "mean_q": float(q[s].mean()), "acc_dm": float((dm[s] == y[s]).mean()),
                            "acc_llm": float((a[s] == y[s]).mean()), "agree": float((a[s] == dm[s]).mean())})
    return out


VARIANTS = [(m, v) for v in ("zero", "few") for m in LLMS] + [
    ("llama-3.1-405b-instruct-fp8", "logprob"), ("mistral-large-3-675b-2512-fp4", "logprob")]


def answers(suite: str, ids, atoms) -> dict:
    """(llm|variant) -> {atom: 0/1 answers aligned with ids}, for LLMs that answered at least 98% of the decisions."""
    out = {}
    for m, v in VARIANTS:
        L = load_llm(m, v, suite)
        if sum(1 for (i, q) in L if q in atoms) < 0.98 * len(ids) * len(atoms):
            continue
        out[f"{m}|{v}"] = {a: np.array([L.get((str(i), a), (np.nan, None))[0] for i in ids], float) for a in atoms}
    return out


def main() -> None:
    rng = np.random.default_rng(23)
    items, tapes = load_tapes("s")
    rev, _, mtapes = load_movies("s")
    n_a = answers("nhtsa_s_atoms", items.item_id.astype(str).values, ATOMS)
    m_a = answers("movies_s_reviews", rev.index.astype(str).values, ["positive"])
    rows = []
    for model, t in tapes.items():
        for atom in ATOMS:
            y = items[f"g_{atom}"].astype(int).values
            llms = {l: n_a[l][atom] for l in n_a}
            rows += rows_for("vehicles", atom, model, t[atom].values.astype(float), y, llms, rng)
    y = rev.g_positive.astype(int).values
    for model, t in mtapes.items():
        llms = {l: m_a[l]["positive"] for l in m_a}
        rows += rows_for("movies", "positive", model, t.values.astype(float), y, llms, rng)
    prev, ptapes = load_products("s")
    if ptapes:
        p_a = answers("products_s_reviews", prev.index.astype(str).values, PRODUCT_ATOMS)
        for model, t in ptapes.items():
            for atom in PRODUCT_ATOMS:
                y = prev[f"g_{atom}"].astype(int).values
                llms = {l: p_a[l][atom] for l in p_a}
                rows += rows_for("products", atom, model, t[atom].values.astype(float), y, llms, rng)
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "band_s.csv", index=False)
    # decisions weighted by count: pool reps, atoms, models and LLMs per domain and bin
    D["c_dm"] = D.acc_dm * D.n
    D["c_llm"] = D.acc_llm * D.n
    D["c_agree"] = D.agree * D.n
    g = D.groupby(["domain", "bin"])[["n", "c_dm", "c_llm", "c_agree"]].sum()
    tot = D.groupby("domain").n.sum()
    g["share"] = g.n / g.index.get_level_values(0).map(tot)
    for c in ["dm", "llm", "agree"]:
        g[c] = g[f"c_{c}"] / g.n
    pd.set_option("display.width", 200)
    print("Pooled over decision models, LLMs, atoms and label draws:\n",
          g[["share", "dm", "llm", "agree"]].round(3).to_string())
    h = D[D.bin.isin(["[.1,.3)", "[.3,.7)", "[.7,.9)"])].groupby(["domain", "llm"])[["n", "c_dm", "c_llm"]].sum()
    h["dm"], h["llm"] = h.c_dm / h.n, h.c_llm / h.n
    print("\nInside the band (0.1, 0.9), per LLM:\n", h[["n", "dm", "llm"]].round(3).to_string())


if __name__ == "__main__":
    main()
