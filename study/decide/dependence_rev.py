"""Q4, dependence within answers: does a dependence-aware answer marginal help the late rule (revision 1)?

    python -m decide.dependence_rev       -> results/rev1/escalation/dependence_exist.csv, dependence_t1.csv,
                                             dependence_exist_diffs.csv (paired differences, bootstrap intervals)

Part A, existence queries (the single-literal queries of Section 8: exists fire / crash / injury / towed on Vehicles,
exists negative top review on Movies, exists negative verified / helpful review on Products), every decision model,
five label draws. Each draw compares, at 200 labels:

    strat_platt     Platt on 200 labels from five quantile strata of p (the paper's design); independent events
    cluster_platt   Platt on 200 cluster-sampled labels (40 answers x 5 decisions, answers drawn with probability
                    proportional to their size among answers with at least 5 events; decide/dependence.py)
    cluster_re      the random-effects model of decide/dependence.py on the cluster sample, answer marginals
                    integrated over the answer effect (prior)
    cluster_re_post the same, with each labeled answer's effect conditioned on its labeled events (posterior)

The random-effects model (decide/dependence.fit_re): y_e ~ Bernoulli(sigmoid(a + b logit(p_e) + tau u_g)),
u_g ~ N(0, 1) per answer g; logit link; weak Gaussian priors a ~ N(0, 5^2), b ~ N(1, 5^2), flat on log tau; fit by
maximizing the penalized marginal likelihood (31-node Gauss-Hermite quadrature over u, Nelder-Mead from (0, 1,
log 0.5)). Answer marginal: P(g) = E_u[1 - prod_e (1 - sigmoid(a + b z_e + tau u))] by the same quadrature; with the
posterior, the quadrature weights of a labeled answer are multiplied by the likelihood of its labeled events.

In every variant labeled events are set to their gold (as in the paper's other experiments). Reported per variant:
late-rule error (symmetric difference against the gold answer), the tuned threshold's error (escalate.best_threshold,
for the Platt variants), the answer marginals' ECE (10 equal-mass bins) and Brier score, and the error the marginals
predict for themselves (sum of min(P, 1 - P)).

Part B, same-text conjunctions (T1: complaints that report a and b, Vehicles S and M). The labels are 200 complaints
labeled on both atoms, drawn from five quantile strata of p_a * p_b. Compared: the product of two Platt maps (each
fit on the 200 complaints; independent decisions), and a joint map, a logistic regression of y_a AND y_b on
(logit p_a, logit p_b, their product), fit on the same complaints; late rule (P > 0.5) and the decision model's own
decisions (as-is), scored against the gold of every T1 instance.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from . import metrics as M
from .crossref import stable_seed
from .dependence import GH_W, GH_X, cluster_sample, fit_re, logit
from .escalate import answer_prob, best_threshold, early_answers, lit_stats, movies_queries, nhtsa_queries, \
    products_queries

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "escalation"
REPS = 5


def re_marginal(Q, z, a, b, tau, lab, y, post: bool):
    """Answer marginals under the random-effects model; labeled events are set to their gold; with `post`, each
    answer's quadrature weights are multiplied by the likelihood of its labeled events."""
    eta = a + b * z[:, None] + tau * GH_X[None, :]
    pe = expit(eta)
    pe[lab] = y[lab][:, None]                                    # known events
    lg = np.log(np.clip(1 - pe, 1e-300, 1))
    s = np.zeros((Q.n_groups, len(GH_X)))
    np.add.at(s, Q.group, lg)
    W = np.tile(GH_W, (Q.n_groups, 1))
    if post and lab.any():
        pl = expit(eta[lab])
        ll = np.where(y[lab][:, None] == 1, np.log(pl + 1e-300), np.log(1 - pl + 1e-300))
        L = np.zeros((Q.n_groups, len(GH_X)))
        np.add.at(L, Q.group[lab], ll)
        L -= L.max(1, keepdims=True)
        W = W * np.exp(L)
        W /= W.sum(1, keepdims=True)
    return ((1 - np.exp(s)) * W).sum(1)


def score(P, T):
    return {"late_err": int(((P > 0.5) != T).sum()), "answer_ece": M.ece(P, T.astype(float), bins=10),
            "brier": float(np.mean((P - T) ** 2)), "pred_err": float(np.minimum(P, 1 - P).sum())}


def part_a() -> pd.DataFrame:
    rows = []
    for dom, fn in [("vehicles", nhtsa_queries), ("movies", movies_queries), ("products", products_queries)]:
        _, qs = fn("s")
        for model, Q in qs:
            if len(Q.pos) != 1:
                continue
            Q.p = np.where(np.isnan(Q.p), 0.5, Q.p)
            T = answer_prob(Q, lit_stats(Q, Q.y.astype(float))[3]) > 0.5
            z = logit(Q.p)
            y = Q.y.astype(int)
            for rep in range(REPS):
                rng = np.random.default_rng(stable_seed("dep", dom, Q.name, model, rep))
                out = {}
                # stratified Platt
                idx, w = M._sample(Q.p, 200, rng, True)
                q = M.fit_map(Q.p, y, idx, w, "platt")
                q[idx] = y[idx]
                out["strat_platt"] = q
                # cluster sample: Platt and random effects
                cidx = cluster_sample(Q, rng)
                lab = np.zeros(len(Q.p), bool)
                lab[cidx] = True
                q2 = M.fit_map(Q.p, y, cidx, np.ones(len(cidx)), "platt")
                q2[cidx] = y[cidx]
                out["cluster_platt"] = q2
                a, b, lt = fit_re(z[cidx], y[cidx].astype(float), Q.group[cidx])
                tau = float(np.exp(lt))
                for name, q_ in out.items():
                    P = answer_prob(Q, lit_stats(Q, q_)[3])
                    t = best_threshold(Q, q_)
                    tuned = early_answers(Q, lit_stats(Q, q_, t)[2])
                    rows.append({"domain": dom, "query": Q.name, "dm": model, "rep": rep, "variant": name,
                                 "tau": np.nan, **score(P, T), "tuned_err": int((tuned != T).sum()),
                                 "answers": Q.n_groups, "true_answers": int(T.sum())})
                for name, post in [("cluster_re", False), ("cluster_re_post", True)]:
                    P = re_marginal(Q, z, a, b, tau, lab, y, post)
                    rows.append({"domain": dom, "query": Q.name, "dm": model, "rep": rep, "variant": name,
                                 "tau": tau, **score(P, T), "tuned_err": np.nan, "answers": Q.n_groups,
                                 "true_answers": int(T.sum())})
            print(f"A: {dom} {Q.name} {model} done", flush=True)
    return pd.DataFrame(rows)


def part_b() -> pd.DataFrame:
    from .bench_eval import Compiled, Data
    from .bench_queries import DOMAIN_DB, generate
    rows = []
    for tier in ["s", "m"]:
        data = Data("vehicles", tier)
        insts = [x for x in generate("vehicles", tier) if x.template == "T1"]
        con = duckdb.connect(str(DOMAIN_DB["vehicles"]), read_only=True)
        comp = [Compiled(x, con.execute(x.lineage_sql()).df(), data) for x in insts]
        con.close()
        gold = {a: data.gold[a] for a in data.atoms}
        for m, P in data.dm.items():
            for rep in range(REPS):
                rng = np.random.default_rng(stable_seed("dep_t1", tier, m, rep))
                for c in comp:
                    a_, b_ = c.inst.lits[0].atom, c.inst.lits[1].atom
                    pa, pb = P[a_], P[b_]
                    ya, yb = gold[a_], gold[b_]
                    # the instance's complaints (answers are complaints; lineage items per answer)
                    it = np.unique(c.item)
                    idx, w = M._sample((pa * pb)[it], 200, rng, True)
                    li = it[idx]
                    qa = M.fit_map(pa[it], ya[it], idx, w, "platt")
                    qb = M.fit_map(pb[it], yb[it], idx, w, "platt")
                    X = np.c_[M.logit(pa[it]), M.logit(pb[it]), M.logit(pa[it]) * M.logit(pb[it])]
                    yab = (ya[it] & yb[it]).astype(int)
                    if yab[idx].min() == yab[idx].max():
                        qj = np.full(len(it), float(np.average(yab[idx], weights=w)))
                    else:
                        qj = LogisticRegression(C=1.0, max_iter=2000).fit(X[idx], yab[idx], sample_weight=w) \
                            .predict_proba(X)[:, 1]
                    known = np.zeros(len(it), bool)
                    known[idx] = True
                    prod = np.where(known, yab, qa * qb)
                    joint = np.where(known, yab, qj)
                    asis = np.where(known, yab, (pa[it] >= 0.5) & (pb[it] >= 0.5)).astype(float)
                    truth = yab.astype(bool)
                    for name, Pv in [("product", prod), ("joint", joint), ("as-is", asis)]:
                        dec = Pv > 0.5
                        rows.append({"tier": tier, "qid": c.inst.qid, "atoms": f"{a_}&{b_}", "dm": m, "rep": rep,
                                     "variant": name, "answers": len(it), "true_answers": int(truth.sum()),
                                     "late_err": int((dec != truth).sum()),
                                     "pred_true": float(Pv.sum()), "answer_ece": M.ece(Pv, truth.astype(float), bins=10)})
            print(f"B: {tier} {m} done", flush=True)
    return pd.DataFrame(rows)


def diffs(A: pd.DataFrame, B: pd.DataFrame) -> pd.DataFrame:
    """Paired differences between variants with bootstrap intervals (decide.esc_report.Boot: queries, then
    (decision model, draw) cells) -> dependence_exist_diffs.csv; T1 differences printed."""
    from .esc_report import Boot
    rows = []
    for dom, d in A.groupby("domain"):
        bt = Boot(d)
        piv = {v: x.set_index(["query", "dm", "rep"]) for v, x in d.groupby("variant")}
        for a, b in [("cluster_re", "cluster_platt"), ("cluster_re_post", "cluster_platt"),
                     ("cluster_re", "strat_platt"), ("strat_platt", "cluster_platt")]:
            for m in ["late_err", "answer_ece", "brier"]:
                est, lo, hi = bt.diff(piv[a][m], piv[b][m])
                rows.append({"domain": dom, "a": a, "b": b, "metric": m, "diff": est, "lo95": lo, "hi95": hi})
        for v in ["strat_platt", "cluster_platt"]:
            est, lo, hi = bt.diff(piv[v]["late_err"], piv[v]["tuned_err"])
            rows.append({"domain": dom, "a": v + ":late", "b": v + ":tuned", "metric": "err", "diff": est,
                         "lo95": lo, "hi95": hi})
        for v in piv:
            est, lo, hi = bt.diff(piv[v]["pred_err"], piv[v]["late_err"])
            rows.append({"domain": dom, "a": v + ":pred", "b": v + ":actual", "metric": "err", "diff": est,
                         "lo95": lo, "hi95": hi})
    for tier, d in B.assign(query=B.qid).groupby("tier"):
        bt = Boot(d)
        piv = {v: x.set_index(["query", "dm", "rep"]).late_err for v, x in d.groupby("variant")}
        for a, b in [("joint", "product"), ("as-is", "product"), ("as-is", "joint")]:
            est, lo, hi = bt.diff(piv[a], piv[b])
            rows.append({"domain": f"vehicles T1 {tier}", "a": a, "b": b, "metric": "late_err", "diff": est,
                         "lo95": lo, "hi95": hi})
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "dependence_exist_diffs.csv", index=False)
    return R


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    A = part_a()
    A.to_csv(OUT / "dependence_exist.csv", index=False)
    pd.set_option("display.width", 250)
    print(A.groupby(["domain", "variant"])[["tau", "late_err", "tuned_err", "answer_ece", "brier", "pred_err"]]
          .mean().round(3).to_string())
    B = part_b()
    B.to_csv(OUT / "dependence_t1.csv", index=False)
    print(B.groupby(["tier", "variant"])[["late_err", "true_answers", "pred_true", "answer_ece"]].mean().round(3)
          .to_string())
    print(diffs(A, B).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
