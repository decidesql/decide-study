"""DecideBench v1.1, tier S: Table 6 analogue for every engine, with the paper's method.

Reads the per-instance results that `python -m decide.postcutoff eval` wrote for tier S, v1.1, against gold
(results/rev1/postcutoff/inst/S_v1.1_gold.parquet: every decision model and open-LLM variant, including few-shot and
token-probability variants; 200 stratified labels per atom, 25 draws). Each engine takes its rule chosen
leave-one-instance-out, as in the paper's Table 6 (decide/textref_eval.engine_table); intervals are paired bootstraps
over instances within templates and draws. No model calls.

Writes results/rev1/bench_v11/table6_v11_s.csv (every engine) and gaps_v11_s.csv (best decision model minus best
LLM-only engine, and pplx-decider minus Llama 3.1 405B with token probabilities). Also cascades_v11_s.csv: each
cascade minus its decision model under the same rule and labels, against gold, the cascade's own LLM and the other
LLMs (decide/bench_summary.table_cascades on eval_vehicles_v11_s.csv, averaged over templates, as in summary_s.md),
with the share of decisions escalated.

    cd decide && OMP_NUM_THREADS=1 python results/rev1/bench_v11/scripts/table6_v11.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from decide import stats as ST  # noqa: E402
from decide.textref_eval import TCells, best, compare, engine_table  # noqa: E402

INST = ROOT / "results" / "rev1" / "postcutoff" / "inst" / "S_v1.1_gold.parquet"
OUT = ROOT / "results" / "rev1" / "bench_v11"
DM = ["decision model"]
LLM = ["LLM", "LLM few-shot", "LLM logprob"]


def main() -> None:
    X = pd.read_parquet(INST)
    X = X[(X.config == "gold") & X.family.isin(DM + LLM)]
    C = TCells(X)
    bt = ST.Boot(C.tidx, C.R, ST.NB, ST.SEED)
    tag = {"version": "v1.1", "set": "S", "config": "gold", "draws": C.R, "instances": len(C.tidx)}
    T, vec = engine_table(C, bt, tag)
    T = T.sort_values("err")
    T.to_csv(OUT / "table6_v11_s.csv", index=False)
    dm, ll = best(vec, DM), best(vec, LLM)
    rows = [compare(vec, dm, ll, C, {**tag, "pair": "best DM - best LLM"})]
    if "llama405b-lp" in vec and (dm, ll) != ("pplx-decider-v1.2", "llama405b-lp"):
        rows.append(compare(vec, "pplx-decider-v1.2", "llama405b-lp", C, {**tag, "pair": "pplx - llama405b-lp"}))
    G = pd.DataFrame(rows)
    G["rel_gain"] = 1 - G.a_err / G.b_err
    G.to_csv(OUT / "gaps_v11_s.csv", index=False)
    from decide import bench_summary as BS
    D = BS.prep(pd.read_csv(OUT / "eval_vehicles_v11_s.csv"))
    K = BS.table_cascades(D)
    K = K.groupby(["family", "band"])[[c for c in ["gold", "own LLM", "other LLM"] if c in K]].mean()
    K = K.join(BS.table_escalated(D).groupby("band").share.mean(), on="band").reset_index()
    K.to_csv(OUT / "cascades_v11_s.csv", index=False)
    pd.set_option("display.width", 220)
    print(K.round(3).to_string(index=False))
    print(T[["engine", "family", "rule_loo", "err", "lo", "hi", "err_oracle"]].round(3).to_string(index=False))
    print(G.round(3).T.to_string())


if __name__ == "__main__":
    main()
