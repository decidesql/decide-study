"""Q4, dependence within answers: random-effects calibration of event probabilities from cluster-sampled labels, and answer marginals
that integrate over the shared answer-level effect. Existence queries only.

    python -m decide.dependence        -> results/dependence/dependence_s.csv

For each existence query of the S tier, five label draws compare Platt on 200 stratified labels, Platt on 200
cluster-sampled labels (40 answers x 5 decisions), and a random-effects model fit on the cluster sample (tau is the
scale of the shared answer effect on the logit scale), by answer ECE, Brier score, late-rule error and predicted error.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from . import metrics as M
from .escalate import movies_queries, nhtsa_queries, lit_stats, answer_prob
pd.set_option("display.width", 250)
EPS = 1e-4
def logit(p): p = np.clip(p, EPS, 1 - EPS); return np.log(p / (1 - p))
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(31); GH_W = GH_W / GH_W.sum()   # standard normal nodes

def cluster_sample(Q, rng, clusters=40, per=5):
    sizes = np.bincount(Q.group, minlength=Q.n_groups)
    # answers with at least `per` events, sampled with probability proportional to their size (over-represents fan-out)
    elig = np.where(sizes >= per)[0]
    gs = rng.choice(elig, size=min(clusters, len(elig)), replace=False, p=sizes[elig] / sizes[elig].sum())
    idx = np.concatenate([rng.choice(np.where(Q.group == g)[0], size=per, replace=False) for g in gs])
    return idx

def fit_re(z, y, grp):
    """y ~ Bernoulli(sigmoid(a + b z + tau u_g)), u_g ~ N(0,1); marginal likelihood by Gauss-Hermite."""
    ug, gi = np.unique(grp, return_inverse=True)
    def nll(th):
        a, b, lt = th; tau = np.exp(lt)
        eta = a + b * z[:, None] + tau * GH_X[None, :]            # events x nodes
        ll = y[:, None] * np.log(expit(eta) + 1e-12) + (1 - y[:, None]) * np.log(1 - expit(eta) + 1e-12)
        per_group = np.zeros((len(ug), len(GH_X)))
        np.add.at(per_group, gi, ll)
        m = per_group.max(1, keepdims=True)
        return -(m[:, 0] + np.log((np.exp(per_group - m) * GH_W).sum(1))).sum() + 0.5 * (a**2 + (b-1)**2) / 25
    r = minimize(nll, x0=[0.0, 1.0, np.log(0.5)], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6})
    return r.x

def re_answer_prob(Q, z, a, b, tau):
    eta = a + b * z[:, None] + tau * GH_X[None, :]
    lg = np.log(np.clip(1 - expit(eta), 1e-12, 1))             # events x nodes
    s = np.zeros((Q.n_groups, len(GH_X))); np.add.at(s, Q.group, lg)
    return ((1 - np.exp(s)) * GH_W).sum(1)

def main():
  rng = np.random.default_rng(7)
  rows = []
  for dom, fn in [("movies", movies_queries), ("nhtsa", nhtsa_queries)]:
      _, qs = fn("s")
      for model, Q in qs:
          if len(Q.pos) != 1: continue
          _, _, _, Py = lit_stats(Q, Q.y.astype(float)); T = answer_prob(Q, Py) > 0.5
          z = logit(Q.p)
          for rep in range(5):
              # (1) Platt on 200 stratified labels (as before)
              idx, w = M._sample(Q.p, 200, rng, True)
              q1 = M.fit_map(Q.p, Q.y, idx, w, "platt")
              P1 = answer_prob(Q, lit_stats(Q, q1)[3])
              # (2) Platt on 200 cluster-sampled labels (same labels as RE)
              cidx = cluster_sample(Q, rng)
              q2 = M.fit_map(Q.p, Q.y, cidx, np.ones(len(cidx)), "platt")
              P2 = answer_prob(Q, lit_stats(Q, q2)[3])
              # (3) random-effects fit on the cluster sample, answer marginal integrated over the effect
              a, b, lt = fit_re(z[cidx], Q.y[cidx].astype(float), Q.group[cidx])
              P3 = re_answer_prob(Q, z, a, b, np.exp(lt))
              for name, P in [("platt_strat", P1), ("platt_cluster", P2), ("random_effect", P3)]:
                  rows.append({"dom": dom, "model": model, "query": Q.name, "rep": rep, "calib": name,
                               "tau": np.exp(lt) if name == "random_effect" else np.nan,
                               "answer_ece": M.ece(P, T.astype(float), bins=10), "brier": np.mean((P - T) ** 2),
                               "late_symdiff": int(((P > .5) != T).sum()), "pred_symdiff": float(np.minimum(P, 1 - P).sum())})
  D = pd.DataFrame(rows)
  print(D.groupby(["dom", "calib"])[["tau", "answer_ece", "brier", "late_symdiff", "pred_symdiff"]].mean().round(3).to_string())
  print(D.groupby(["dom", "model", "calib"])[["tau", "answer_ece", "late_symdiff", "pred_symdiff"]].mean().round(3).to_string())
  out = Path(__file__).resolve().parents[1] / "results" / "dependence"
  out.mkdir(parents=True, exist_ok=True)
  D.to_csv(out / "dependence_s.csv", index=False)


if __name__ == "__main__":
  main()
