"""E2: engines that use only decision models against engines that use only LLMs, on DecideBench S, against human gold.

    python -m decide.engines

Every engine answers every decision of the S tier: Vehicles (fire, crash, injury, towed on 5,968 complaints) and
Movies (positive on 9,800 reviews), and Products (positive and negative on 9,460 Amazon reviews) once its tapes are
recorded. Engines:
    decision models   elephant-1, pplx-decider-v1.2, pplx-decider-flash-v1.2: P(yes) from the recorded tapes
    LLMs              open-weight LLMs through the gateway (decide/llm.py, `zero` prompt): a yes/no answer and a
                      verbalized confidence, stored as P(yes)
Every engine gets the same 200 stratified human labels per literal (fairness: the LLM gets the labels too).
Decision rules per engine:
    as-is      the engine's own decisions: P(yes) >= 0.5 for decision models, the yes/no answer for LLMs
    tuned      Platt on the 200 labels, then the single threshold that minimizes the answer's expected error
    late       Platt on the 200 labels, then answer marginals > 0.5
Per-decision metrics (accuracy, AUROC, ECE before and after recalibration) and answer metrics (symmetric
difference, F1) on the nine queries of decide/escalate.py.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import metrics as M
from .bench_products import ATOMS as PRODUCT_ATOMS, load as load_products
from .escalate import (answer_prob, best_threshold, early_answers, lit_stats, movies_queries, nhtsa_queries,
                       products_queries)
from .late_vs_early import load_tapes, set_scores
from .late_vs_early_movies import load as load_movies
from .llm import load as load_llm

OUT = Path(__file__).resolve().parents[1] / "results" / "engines"
LLMS = ["gpt-oss-120b", "llama-4-maverick-17b-128e-fp8", "mistral-large-3-675b-2512-fp4"]
ATOMS = ["fire", "crash", "injury", "towed"]
COVER = 0.98


def llm_tapes(tier: str, variant: str = "zero"):
    """LLM answers as tapes aligned with the recorded decision-model tapes: P(yes) and the yes/no answer."""
    items, _ = load_tapes(tier)
    rev, _, _ = load_movies(tier)
    n_p, n_a, m_p, m_a = {}, {}, {}, {}
    for llm in LLMS:
        L = load_llm(llm, variant, f"nhtsa_{tier}_atoms")
        if sum(1 for (i, q) in L if q in ATOMS) >= COVER * len(items) * len(ATOMS):
            ids = items.item_id.astype(str).values
            n_p[llm] = pd.DataFrame({a: [L.get((i, a), (None, np.nan))[1] for i in ids] for a in ATOMS},
                                    index=items.cid.values).astype(float)
            n_a[llm] = pd.DataFrame({a: [L.get((i, a), (np.nan, None))[0] for i in ids] for a in ATOMS},
                                    index=items.cid.values).astype(float)
        else:
            print(f"skipping {llm} on vehicles: {len(L)} answers")
        L = load_llm(llm, variant, f"movies_{tier}_reviews")
        if len(L) >= COVER * len(rev):
            ids = rev.index.astype(str).values
            m_p[llm] = pd.Series([L.get((i, "positive"), (None, np.nan))[1] for i in ids], index=rev.index, dtype=float)
            m_a[llm] = pd.Series([L.get((i, "positive"), (np.nan, None))[0] for i in ids], index=rev.index, dtype=float)
        else:
            print(f"skipping {llm} on movies: {len(L)} answers")
    return n_p, n_a, m_p, m_a


def llm_tapes_products(tier: str, variant: str = "zero"):
    """LLM answers on the Products domain, aligned with its reviews: P(yes) and the yes/no answer for positive and
    negative. LLMs with under 98% of the decisions are skipped."""
    rev, _ = load_products(tier)
    ids = rev.index.astype(str).values
    p_p, p_a = {}, {}
    for llm in LLMS:
        L = load_llm(llm, variant, f"products_{tier}_reviews")
        if sum(1 for (i, q) in L if q in PRODUCT_ATOMS) >= COVER * len(rev) * len(PRODUCT_ATOMS):
            p_p[llm] = pd.DataFrame({a: [L.get((i, a), (None, np.nan))[1] for i in ids] for a in PRODUCT_ATOMS},
                                    index=rev.index).astype(float)
            p_a[llm] = pd.DataFrame({a: [L.get((i, a), (np.nan, None))[0] for i in ids] for a in PRODUCT_ATOMS},
                                    index=rev.index).astype(float)
        else:
            print(f"skipping {llm} on products: {len(L)} answers")
    return p_p, p_a


def fill(p: np.ndarray) -> np.ndarray:
    """Missing answers (unparsed after retries) count as P(yes) = 0.5."""
    return np.where(np.isnan(p), 0.5, p)


def decision_rows(name, kind, Q, rng, reps) -> list[dict]:
    rows = []
    for li in range(len(Q.pos)):
        ev = np.where(Q.lit == li)[0]
        p, y = fill(Q.p[ev]), Q.y[ev]
        eces = []
        for _ in range(reps):
            idx, w = M._sample(p, 200, rng, stratified=True)
            eces.append(M.ece(M.fit_map(p, y, idx, w, "platt"), y.astype(float), bins=10))
        rows.append({"engine": name, "kind": kind, "query": Q.name, "literal": li, "n": len(ev),
                     "accuracy": ((p >= 0.5) == y).mean(), "auroc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                     "ece_raw": M.ece(p, y.astype(float), bins=10), "ece_cal": float(np.mean(eces)),
                     "uncertain_share": ((p > 0.1) & (p < 0.9)).mean()})
    return rows


def answer_rows(name, kind, Q, answers, rng, reps) -> list[dict]:
    """answers: the engine's own yes/no decisions per event (None for decision models: p >= 0.5)."""
    _, _, _, Py = lit_stats(Q, Q.y.astype(float))
    truth = set(np.where(answer_prob(Q, Py) > 0.5)[0])
    p = fill(Q.p)
    own = (p >= 0.5).astype(float) if answers is None else np.where(np.isnan(answers), 0, answers)
    _, _, acc, _ = lit_stats(Q, own)
    rows = [{"engine": name, "kind": kind, "query": Q.name, "rule": "as-is", "rep": 0,
             **set_scores(set(np.where(early_answers(Q, acc))[0]), truth)}]
    for rep in range(reps):
        q = np.empty(len(p))
        for li in range(len(Q.pos)):
            ev = np.where(Q.lit == li)[0]
            idx, w = M._sample(p[ev], 200, rng, stratified=True)
            q[ev] = M.fit_map(p[ev], Q.y[ev], idx, w, "platt")
            q[ev[idx]] = Q.y[ev[idx]]          # the labeled decisions are known
        _, _, acc_t, P = lit_stats(Q, q, best_threshold(Q, q))
        rows.append({"engine": name, "kind": kind, "query": Q.name, "rule": "tuned", "rep": rep,
                     **set_scores(set(np.where(early_answers(Q, acc_t))[0]), truth)})
        rows.append({"engine": name, "kind": kind, "query": Q.name, "rule": "late", "rep": rep,
                     **set_scores(set(np.where(answer_prob(Q, P) > 0.5)[0]), truth)})
    return rows


def main(tier: str = "s", reps: int = 5) -> None:
    rng = np.random.default_rng(17)
    n_p, n_a, m_p, m_a = llm_tapes(tier)
    domains = [("vehicles", nhtsa_queries, n_p, n_a), ("movies", movies_queries, m_p, m_a)]
    if load_products(tier)[1]:
        domains.append(("products", products_queries, *llm_tapes_products(tier)))
    dec, ans = [], []
    for domain, build, probs, answers in domains:
        _, dm = build(tier)
        _, lm = build(tier, probs)
        _, la = build(tier, answers)
        own = {(m, Q.name): Q.p for m, Q in la}
        for kind, qs in [("decision model", dm), ("LLM", lm)]:
            for name, Q in qs:
                for r in decision_rows(name, kind, Q, rng, reps):
                    dec.append({"domain": domain, **r})
                for r in answer_rows(name, kind, Q, own.get((name, Q.name)), rng, reps):
                    ans.append({"domain": domain, **r})
    OUT.mkdir(parents=True, exist_ok=True)
    D, A = pd.DataFrame(dec), pd.DataFrame(ans)
    D.to_csv(OUT / f"decisions_{tier}.csv", index=False)
    A.to_csv(OUT / f"answers_{tier}.csv", index=False)
    pd.set_option("display.width", 250)
    single = D[D["query"].str.startswith("exists")]
    print("PER DECISION (existence-query literals)\n",
          single.groupby(["domain", "kind", "engine"])[["accuracy", "auroc", "ece_raw", "ece_cal", "uncertain_share"]]
          .mean().round(3).to_string())
    print("\nANSWERS: mean symmetric difference over queries and repetitions\n",
          A.groupby(["domain", "kind", "engine", "rule"]).symdiff.mean().unstack("rule").round(1).to_string())
    print("\nANSWERS: mean F1\n",
          A.groupby(["domain", "kind", "engine", "rule"]).f1.mean().unstack("rule").round(3).to_string())


if __name__ == "__main__":
    main()
