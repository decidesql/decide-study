"""Cost per 1,000 decisions, and the escalation comparison at equal cost (revision 1).

    python -m decide.cost_rev          -> results/rev1/escalation/cost_per_1000.csv, cost_equal_budget.csv

1. Per decider and domain of DecideBench S, per 1,000 decisions:
   decision models (results/raw/<suite>/<model>/packed, one row per decision):
     gpu_s_server   GPU-seconds from the servers' timings: the sum over requests of `server_ms` (the replica's wall
                    time for its coalesced forward pass divided among the requests in it, i.e. the GPU occupancy of
                    one replica per request), per decision. (On the reference runtime elephant-1 ran three
                    processes per GPU, hence PROCS_PER_GPU; on vLLM it reports no server time and uses gpu_s_bench.)
     gpu_s_bench    GPU-seconds at the model's input-token throughput on one A100 with the server kept busy
                    (decide/throughput_sat.py, 2026-11-10; SemBench reviews and complaints), times the decision's
                    prompt tokens; the basis for elephant-1, whose vLLM runtime reports no server time. (Until
                    2026-11-10: decide-server notes GD2, 15.7 decisions/s per GPU at ~131 tokens, measured on the
                    reference runtime elephant-1 no longer uses; kept as gpu_s_gd2.)
     usd            since 2026-11-11: the decision's prompt tokens (its share of a packed request's) at a
                    decision-model API's list price per input token (DM_LIST_PRICE; output is free)
     usd_a100       until 2026-11-11 the dollars: gpu_s_server (else gpu_s_bench) at an A100-80GB price of
                    $1.79-$3.43 per GPU-hour (central $3.19); kept as the cost of running the model on one's own GPU
     wall_s         wall-clock seconds of our recorded runs, over the periods with activity (gaps over 120 s
                    removed), at the low client concurrency of decide/client.py (2-8 calls in flight)
   LLMs (results/llm/<llm>/<variant>/<suite>.jsonl, one call per decision):
     tokens in / out per decision, usd at list prices per model (PRICES; central and a low-high range across
     public providers), median seconds per call, and the wall-clock of 1,000 calls at 16 calls in flight.
2. The price of the 200 labels per atom, at a human label price h in $0.05-$1.00 (central $0.25): $10-$200 per atom.
3. Escalation at equal cost (from results/rev1/escalation/crossref_esc13_s_*.parquet): every configuration's evidence
   costs (resolutions per query) x (price per resolution): a human label at h, or an LLM call at that LLM's central
   price per decision. cost_configs.csv lists every configuration (source, selection, budget or zone, mode) with its
   cost per query and its relative change in answer error against the gold (late rule; pooled over queries,
   decision models and draws). cost_equal_budget.csv gives, per domain and dollar budget per query ($0.01-$1,000),
   the best configuration of each source that fits: people (any rule, budgets 25-400 and zones) at each label price,
   and LLMs (any LLM, mode, rule, budget or zone). Both are chosen on the same gold, so both frontiers are
   optimistic in the same way. The 200 labels per atom are common to every configuration and not counted.

List prices (USD per 1M tokens, input / output) are those the providers published for serverless inference, checked on
2026-11-09 (results/rev1/escalation/prices_checked.csv: provider, URL and date per price). Frontier LLMs (GPT-4.1,
Gemini 2.5 Flash) are priced at the proxy's list prices (results/rev1/frontier/prices.json; central and high, uncached
input) and, as the low case, at the cost recorded per call in their tapes (which the recorder computed from usage at
the same list prices, so the two agree); they are escalation targets in the equal-cost comparison like the open LLMs.
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "escalation"
SUITES = {"nhtsa_s_atoms": "vehicles", "movies_s_reviews": "movies", "products_s_reviews": "products"}
# A100-80GB on demand, checked 2026-11-09 (results/rev1/escalation/prices_checked.csv): RunPod A100 SXM 80GB $1.79,
# Lambda 8x HGX A100 80GB $3.19 per GPU-hour, AWS p4de.24xlarge $27.447 / 8 = $3.43.
# Before the check (from memory): {"low": 1.20, "central": 2.00, "high": 4.00}
GPU_HOUR = {"low": 1.79, "central": 3.19, "high": 3.43}
HUMAN_LABEL = {"low": 0.05, "central": 0.25, "high": 1.00}                     # per label
GD2_RATE = {"elephant-1": 15.7, "pplx-decider-v1.2": 17.0, "pplx-decider-flash-v1.2": 86.5}   # decisions/s per GPU
# GD2_RATE is kept for the record only. elephant-1's 15.7/s was measured on server.py's reference runtime (three
# processes per GPU, one request per forward pass); since 2026-10-31 elephant-1 runs on vLLM, which batches across
# requests, and every recorded elephant-1 decision used here was fetched from vLLM. The basis is now the throughput
# of each model's single replica on one A100 with the server kept busy, on SemBench's own texts and questions
# (decide/throughput_sat.py, results/rev1/throughput/saturated.json, 2026-11-10): input tokens per second, so that
# GPU time is proportional to a decision's prompt tokens (the rate barely depends on text length at full load:
# elephant-1 14.4k tok/s on reviews, 15.1k on complaints). `kind` picks the measured texts: reviews ("movie"),
# complaints ("cars"), or anything else ("other": the lower of the two rates).
SAT_JSON = ROOT / "results" / "rev1" / "throughput" / "saturated.json"
SAT_KIND = {"movies": "movie", "vehicles": "cars", "products": "other"}


def sat_tokens_per_s(model: str, kind: str) -> float:
    s = json.loads(SAT_JSON.read_text())
    if kind == "other":
        return min(s[f"{model}|movie"]["input_tokens_per_s"], s[f"{model}|cars"]["input_tokens_per_s"])
    return s[f"{model}|{kind}"]["input_tokens_per_s"]

PROCS_PER_GPU = {"elephant-1": 3, "pplx-decider-v1.2": 1, "pplx-decider-flash-v1.2": 1}
PARAMS = {"elephant-1": "9B", "pplx-decider-v1.2": "27B", "pplx-decider-flash-v1.2": "4B"}
# (input, output) USD per 1M tokens: central, low, high. Checked 2026-11-09 against public price lists; sources and
# URLs in results/rev1/escalation/prices_checked.csv.
PRICES = {
    "gpt-oss-120b": {"central": (0.15, 0.60), "low": (0.037, 0.17), "high": (0.35, 0.75),
                             "source": "Together AI and Amazon Bedrock list price; DeepInfra low; Cerebras high"},
    "llama-4-maverick-17b-128e-fp8": {"central": (0.24, 0.97), "low": (0.188, 0.652), "high": (0.35, 1.15),
                                              "source": "Amazon Bedrock list price; DigitalOcean low; Google Vertex high"},
    "mistral-large-3-675b-2512-fp4": {"central": (0.50, 1.50), "low": (0.50, 1.50), "high": (0.55, 1.65),
                                           "source": "Mistral La Plateforme and Amazon Bedrock list price"},
    "llama-3.1-405b-instruct-fp8": {"central": (2.40, 2.40), "low": (0.80, 0.80), "high": (3.00, 3.00),
                                         "source": "Amazon Bedrock list price; DeepInfra low (deprecated 2026-11-02); "
                                                   "Bedrock latency-optimized high"},
    "gemini-2.5-flash": {"central": (0.30, 2.50), "low": (0.30, 2.50), "high": (0.30, 2.50),
                         "source": "Google list price (the model of the published systems in SemBench)"},
}
# Before the check (written from memory):
# PRICES_UNCHECKED = {
#     "gpt-oss-120b": {"central": (0.15, 0.60), "low": (0.09, 0.45), "high": (0.15, 0.60),
#                              "source": "Together AI / Fireworks serverless list price; DeepInfra low"},
#     "llama-4-maverick-17b-128e-fp8": {"central": (0.27, 0.85), "low": (0.15, 0.60), "high": (0.35, 1.40),
#                                               "source": "Together AI list price; range across providers"},
#     "mistral-large-3-675b-2512-fp4": {"central": (0.50, 1.50), "low": (0.50, 1.50), "high": (0.50, 1.50),
#                                            "source": "Mistral La Plateforme list price"},
#     "llama-3.1-405b-instruct-fp8": {"central": (3.50, 3.50), "low": (2.40, 2.40), "high": (5.00, 16.00),
#                                          "source": "Together AI Turbo; AWS Bedrock low; watsonx high"},
#     "gemini-2.5-flash": {"central": (0.30, 2.50), "low": (0.30, 2.50), "high": (0.30, 2.50), ...},
# }
# Decision-model API list prices, USD per 1M input tokens (decision models generate nothing, so output is free), checked
# 2026-11-11 (rows in results/rev1/escalation/prices_checked.csv): elephant-1 at Base Labs' own Baseten Model API price.
# pplx-decider (26B) and pplx-decider-flash (4.5B) have open weights but no API: pplx-decider at the price of Base Labs'
# mammoth-1 (27B, same price list), with Jev 1.14's price (TypeSafe) as its low end; pplx-flash at elephant-1's (9B).
DM_LIST_PRICE = {
    "elephant-1": {"central": 0.035, "low": 0.035, "high": 0.035,
                   "source": "Baseten Model APIs, elephant-1 (Base Labs)"},
    "pplx-decider-v1.2": {"central": 0.10, "low": 0.042, "high": 0.10,
                          "source": "no API; Baseten mammoth-1 (27B) central and high, TypeSafe Jev 1.14 low"},
    "pplx-decider-flash-v1.2": {"central": 0.035, "low": 0.035, "high": 0.035,
                                "source": "no API; Baseten elephant-1 (9B)"},
}
SHORT = {"gpt-oss-120b": "gptoss", "llama-4-maverick-17b-128e-fp8": "maverick",
         "mistral-large-3-675b-2512-fp4": "mistral", "llama-3.1-405b-instruct-fp8": "llama405b"}


def active_seconds(ts: np.ndarray, gap: float = 120.0) -> float:
    t = np.sort(ts[~np.isnan(ts)])
    if len(t) < 2:
        return float("nan")
    d = np.diff(t)
    return float(d[d <= gap].sum())


def dm_rows() -> list[dict]:
    out = []
    for suite, dom in SUITES.items():
        for mdir in sorted((ROOT / "results" / "raw" / suite).glob("*/*")):
            files = sorted(mdir.glob("shard-*.parquet"))
            if not files:
                continue
            d = pd.concat([pd.read_parquet(f, columns=["item_id", "qid", "error", "input_tokens", "server_ms",
                                                        "questions_in_request", "ts"]) for f in files])
            d = d[d.error.isna()]
            model, mode = mdir.parent.name, mdir.name
            q = d.questions_in_request.astype(float)
            n = len(d)
            srv_s = float((d.server_ms / q).sum()) / 1000        # each request's server time counted once
            gpu_s = srv_s / PROCS_PER_GPU[model] if srv_s > 0 else float("nan")   # elephant-1 (vLLM) reports none
            wall = active_seconds(d.ts.values.astype(float))
            tok = float((d.input_tokens / q).mean())
            r = {"domain": dom, "decider": model, "kind": "decision model", "variant": mode, "params": PARAMS[model],
                 "decisions": n, "questions_per_request": float(q.mean()),
                 "tokens_in_per_decision": tok, "tokens_out_per_decision": 0.0,
                 "gpu_s_server_per_1000": 1000 * gpu_s / n,
                 "gpu_s_bench_per_1000": 1000 * tok / sat_tokens_per_s(model, SAT_KIND[dom]),
                 "gpu_s_gd2_per_1000": 1000 / GD2_RATE[model],
                 "server_ms_median_per_request": float(d.drop_duplicates(["item_id", "ts"]).server_ms.median()),
                 "wall_s_per_1000": 1000 * wall / n}
            gs = r["gpu_s_server_per_1000"] if not np.isnan(r["gpu_s_server_per_1000"]) else r["gpu_s_bench_per_1000"]
            r["gpu_s_basis"] = "server" if not np.isnan(r["gpu_s_server_per_1000"]) else "bench"
            for k, v in GPU_HOUR.items():
                r[f"usd_a100_per_1000_{k}"] = gs / 3600 * v
            for k in ("low", "central", "high"):
                r[f"usd_per_1000_{k}"] = tok * DM_LIST_PRICE[model][k] / 1e6 * 1000
            out.append(r)
    return out


def llm_rows() -> list[dict]:
    out = []
    for suite, dom in SUITES.items():
        for f in sorted(glob.glob(str(ROOT / "results" / "llm" / "*" / "*" / f"{suite}.jsonl"))):
            p = Path(f)
            model, variant = p.parent.parent.name, p.parent.name
            if model not in PRICES:
                continue
            rows = [json.loads(l) for l in open(f)]
            d = pd.DataFrame(rows)
            if len(d) < 1000:
                continue
            ok = d[d.answer.notna()]
            tin = float(ok.prompt_tokens.fillna(0).mean())
            tout = float(ok.completion_tokens.fillna(0).mean())
            ms = float(ok.ms.median()) if "ms" in ok else float("nan")
            r = {"domain": dom, "decider": model, "short": SHORT.get(model, model), "kind": "LLM", "variant": variant,
                 "decisions": len(ok), "unparsed_share": 1 - len(ok) / len(d),
                 "tokens_in_per_decision": tin, "tokens_out_per_decision": tout,
                 "s_per_call_median": ms / 1000, "wall_s_per_1000": 1000 * ms / 1000 / 16}
            for k in ("central", "low", "high"):
                pi, po = PRICES[model][k]
                r[f"usd_per_1000_{k}"] = (tin * pi + tout * po) / 1e6 * 1000
            r["price_source"] = PRICES[model]["source"]
            out.append(r)
    return out


def frontier_rows() -> list[dict]:
    """Frontier LLM tapes (results/rev1/frontier/llm/<model>/<variant>/<suite>.jsonl, decide/frontier_deciders.py),
    priced with the proxy's per-token prices (results/rev1/frontier/prices.json); only tapes with at least 98% of a
    domain's decisions."""
    fr = ROOT / "results" / "rev1" / "frontier"
    pf = fr / "prices.json"
    if not pf.exists():
        return []
    prices = json.loads(pf.read_text())
    need = {"vehicles": 4 * 5968, "movies": 9800, "products": 2 * 9460}
    out = []
    for suite, dom in SUITES.items():
        for f in sorted(fr.glob(f"llm/*/*/{suite}.jsonl")):
            model = f.parent.parent.name.replace("_", "/", 1)
            variant = f.parent.name
            d = pd.DataFrame([json.loads(l) for l in open(f)])
            ok = d[d.answer.notna()]
            if len(ok) < 0.98 * need[dom] or model not in prices:
                continue
            pi, po = prices[model]["in"], prices[model]["out"]
            tin, tout = float(ok.prompt_tokens.fillna(0).mean()), float(ok.completion_tokens.fillna(0).mean())
            r = {"domain": dom, "decider": model, "short": model, "kind": "LLM (frontier)", "variant": variant,
                 "decisions": len(ok), "unparsed_share": 1 - len(ok) / len(d), "tokens_in_per_decision": tin,
                 "tokens_out_per_decision": tout, "price_source": "proxy prices.json (list prices)"}
            for k in ("central", "low", "high"):
                r[f"usd_per_1000_{k}"] = (tin * pi + tout * po) * 1000
            if "cost" in ok and ok.cost.notna().mean() > 0.98:      # recorded cost per call
                r["usd_per_1000_low"] = float(ok.cost.mean()) * 1000
            if "attempts" in d:
                r["retry_share"] = float((d.attempts.fillna(1) > 1).mean())
            out.append(r)
    return out


def equal_cost(C: pd.DataFrame) -> pd.DataFrame:
    """Error against the gold (late rule) of every escalation configuration of the 13-query runs, with its evidence
    cost per query, and per dollar budget the best configuration of each source (people at three label prices, any
    LLM) whose cost fits. Both sources are chosen on the same gold (an optimistic frontier for both); `fixed` rows
    give pre-specified configurations."""
    files = [f for f in sorted((ROOT / "results" / "rev1" / "escalation").glob("crossref_esc13_s_*.parquet"))
             if f.stem.split("_")[-1] in ("vehicles", "movies", "products")]       # not the tagged variants
    if not files:
        return pd.DataFrame()
    D = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    D = D[D.decide == "late"]
    llm_price = (C[C.kind.isin(["LLM", "LLM (frontier)"])]
                 .assign(per_call=lambda x: x.usd_per_1000_central / 1000)
                 .groupby(["domain", "short", "variant"]).per_call.mean())
    name_of = {"gptoss": ("gptoss", "zero"), "maverick": ("maverick", "zero"), "mistral": ("mistral", "zero"),
               "llama405b-tok": ("llama405b", "logprob"), "mistral-tok": ("mistral", "logprob"),
               "gemini": ("gemini-2.5-flash", "zero"), "gemini-tok": ("gemini-2.5-flash", "logprob"),
               "gpt41": ("gpt-4.1", "zero"), "gpt41-tok": ("gpt-4.1", "logprob")}
    key = ["domain", "query", "dm", "rep"]
    base = D[(D.budget == 0) & (D.oracle == "gold")].set_index(key).sd_gold
    X = D[D.budget != 0].copy()
    X["err0"] = base.reindex(pd.MultiIndex.from_frame(X[key])).values
    cfg = X.groupby(["domain", "oracle", "llm", "mode", "select", "budget"]).agg(
        err=("sd_gold", "sum"), err0=("err0", "sum"), asked=("asked", "mean")).reset_index()
    cfg["rel_change"] = cfg.err / cfg.err0 - 1
    rows = []
    for _, r in cfg.iterrows():
        if r.oracle == "gold":
            for hk, hv in HUMAN_LABEL.items():
                rows.append({**r.to_dict(), "source": "people", "price_per_resolution": hv, "price_case": hk})
        else:
            sh, var = name_of[r.llm]
            rows.append({**r.to_dict(), "source": "LLM", "price_per_resolution": llm_price.get((r.domain, sh, var)),
                         "price_case": "central"})
    K = pd.DataFrame(rows)
    K["usd_per_query"] = K.asked * K.price_per_resolution
    out = []
    for dom, d in K.groupby("domain"):
        for B in [0.01, 0.1, 1, 10, 100, 1000]:
            for (src, pc), y in d.groupby(["source", "price_case"]):
                f = y[y.usd_per_query <= B]
                if not len(f):
                    out.append({"domain": dom, "usd_budget": B, "source": src, "price_case": pc, "rel_change": 0.0,
                                "config": "none"})
                    continue
                b = f.loc[f.rel_change.idxmin()]
                out.append({"domain": dom, "usd_budget": B, "source": src, "price_case": pc,
                            "rel_change": min(0.0, b.rel_change), "usd_spent": b.usd_per_query,
                            "resolutions": b.asked,
                            "config": f"{b.oracle}/{b['mode']}/{b['select']}/{b.budget}" if b.rel_change < 0 else "none"})
    R = pd.DataFrame(out)
    K.to_csv(OUT / "cost_configs.csv", index=False)
    return R


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    C = pd.DataFrame(dm_rows() + llm_rows() + frontier_rows())
    C.to_csv(OUT / "cost_per_1000.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    cols = ["domain", "decider", "variant", "params", "decisions", "tokens_in_per_decision", "tokens_out_per_decision",
            "gpu_s_server_per_1000", "gpu_s_bench_per_1000", "usd_per_1000_low", "usd_per_1000_central",
            "usd_per_1000_high", "wall_s_per_1000", "s_per_call_median", "unparsed_share"]
    print(C[[c for c in cols if c in C]].round(4).to_string(index=False))
    R = equal_cost(C)
    if len(R):
        R.to_csv(OUT / "cost_equal_budget.csv", index=False)
        print(R.pivot_table(index=["domain", "source", "price_case"], columns="usd_budget", values="rel_change")
              .round(3).to_string())


if __name__ == "__main__":
    main()
