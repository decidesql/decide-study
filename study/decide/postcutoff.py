"""A post-cutoff slice of the Vehicles domain: NHTSA complaints received after the release of every model in the
study, as a contamination check.

    python -m decide.postcutoff cutoffs                  # results/rev1/postcutoff/cutoffs.csv
    python -m decide.postcutoff db                       # data/rev1/postcutoff/nhtsa.duckdb, survey.csv
    python -m decide.postcutoff instances                # instances_pc.jsonl, census_pc.csv (v1 and v1.1 templates)
    python -m decide.postcutoff dm --model elephant-1    # a decision model, packed as in v1 and v1.1 (resumable)
    python -m decide.postcutoff textref --model azure/gpt-6.1-sol --items pilot|all|refused|adjudicate
    python -m decide.postcutoff textref --build          # text_reference_vehicles_pc.parquet, agreement csv
    python -m decide.postcutoff deciders --model gemini-2.5-flash --variant zero --items pilot|all
    python -m decide.postcutoff project                  # projected frontier cost of the remaining items
    python -m decide.postcutoff llm --llm gpt-oss-120b --variant zero
    python -m decide.postcutoff eval                     # per-decision metrics and Table 6, S against the slice

Slice. The 2025-2026 complaints file (data/rev1/postcutoff/SOURCE.md) in the layout of the 2020-2024 file used for
tier S, read line by line. Complaints received (LDATE) on or after CUTOFF, the day after the last release of any
model (cutoffs.csv: elephant-1's weights, 2026-10-19); the filters of decide/bench_nhtsa.py (model year present and
not 9999, narrative of at least 50 characters, make present); vehicles (make, model, year) ranked by tier S's scheme
(stratified by complaints per vehicle, interleaved so that every prefix is stratified) with their own seed; the tier
is the longest prefix within --max-complaints (default: every vehicle). Gold as in v1 (form fields fire, crash,
injury, towed; also police, medical) and v1.1 (component classes brakes, airbags, steering).

Decisions. Decision models: the seven form questions packed in one request (as nhtsa_s_atoms) and the three
component questions in another (as nhtsa_s_v11_components), tapes under results/rev1/postcutoff/raw/. Open LLMs:
decide/llm.py unchanged (prompts, temperature, max_tokens), cache under results/rev1/postcutoff/llm/. Frontier:
decide/annotate.py (text reference, the tier-S panel and rules) and decide/frontier_deciders.py (GPT-4.1, Gemini 2.5
Flash; the four v1 atoms, as on tier S), unchanged, with their response cache under results/rev1/postcutoff/cache/
and their spend in the shared ledger under a new allocation `postcutoff` ($45; total cap $151.22).
No existing module is edited; module-level paths and tables of the reused modules are set here at run time.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .bench_nhtsa import CLASSES
from .tasks import NHTSA_ATOMS, Suite

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rev1" / "postcutoff"
OUT = ROOT / "results" / "rev1" / "postcutoff"
RAWFILE = DATA / "raw" / "COMPLAINTS_RECEIVED_2025-2026.txt"
DB = DATA / "nhtsa.duckdb"
TIER = "pc"
DOM = "vehicles_pc"                     # domain name in the annotate / frontier_deciders tables

CUTOFF = "20261020"         # received on or after: the day after elephant-1's weights (2026-10-19 19:39 UTC)
STRICT = "20261023"         # robustness: after the last commit of any served revision (elephant-1 b3f8a93, 10-22)
SEED = 20261120             # vehicle ranking of the slice (tier S: bench_nhtsa.SEED)
V1_OFFSET, V11_OFFSET = 21, 31   # instance seeds: bench_queries.SEED + offset (S: +1 for v1, +11 for v1.1)

V1_ATOMS = ["fire", "crash", "injury", "towed"]
FORM_ATOMS = ["police", "medical"]
COMPONENTS = {"brakes": ("SERVICE BRAKES", "the complaint concerns the vehicle's brakes"),
              "airbags": ("AIR BAGS", "the complaint concerns the vehicle's air bags"),
              "steering": ("STEERING", "the complaint concerns the vehicle's steering")}
V11_ATOMS = FORM_ATOMS + list(COMPONENTS)
ALL_ATOMS = V1_ATOMS + V11_ATOMS

SUITE7 = f"nhtsa_{TIER}_atoms"                    # the seven form questions (decision models, text reference)
SUITE_COMP = f"nhtsa_{TIER}_v11_components"       # the three component questions (decision models)
SUITE_ALL = f"nhtsa_{TIER}"                       # the nine atoms of v1 and v1.1 (LLMs, frontier deciders)

ALLOC, ALLOC_USD, CAP_TOTAL = "postcutoff", 45.0, 151.22
READERS = {"a1": "azure/gpt-6.1-sol", "a2": "gcp/gemini-3.8-flash", "sub": "aws/claude-sonnet-5-5",
           "adj": "aws/claude-opus-5-5"}
DECIDERS = [("gemini-2.5-flash", "zero"), ("gemini-2.5-flash", "logprob"), ("gpt-4.1", "logprob"),
            ("gpt-4.1", "zero")]          # priority order after the text reference


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================================ cutoff dates


CUTOFFS = [
    # model, role, served as, release (or weights) date, stated training cutoff, source, note
    ("pplx-decider-v1.2", "decision model", "revision cce0f3f80033e9d89d80831d5281fd72124aacce", "2026-10-19",
     "", "https://huggingface.co/api/models/perplexity-ai/pplx-decider-v1.2/commits/main (read 2026-11-09)",
     "repo created 2026-10-15; weights commit 225c913 2026-10-16T16:07Z; pinned revision 2026-10-19T10:25Z (tag only, "
     "non-doc files identical); no training cutoff stated on the card"),
    ("pplx-decider-flash-v1.2", "decision model", "revision 9ff7cf9838e59df461c276b7699d56b244d2af58", "2026-10-19",
     "", "https://huggingface.co/api/models/perplexity-ai/pplx-decider-flash-v1.2/commits/main (read 2026-11-09)",
     "weights commit 6d771ad 2026-10-16T16:07Z; pinned revision 2026-10-19T10:26Z (tag only, non-doc files "
     "identical); no training cutoff stated"),
    ("elephant-1", "decision model", "baselabs/elephant-1 (vLLM; PAPER-PLANS.md records b3f8a93)", "2026-10-19", "",
     "https://huggingface.co/api/models/baselabs/elephant-1/commits/main (read 2026-11-09)",
     "repo created and weights committed 2026-10-19T19:39Z (14537f08); later commits through b3f8a93 "
     "(2026-10-22T18:40Z) change only README, .gitattributes and a banner (same model.safetensors); no training "
     "cutoff stated"),
    ("gpt-oss-120b", "open LLM", "gpt-oss-120b", "2025-08-05", "2024-06",
     "https://huggingface.co/openai/gpt-oss-120b (created 2025-08-04, last modified 2025-08-26); OpenAI gpt-oss "
     "model card (knowledge cutoff June 2024)", ""),
    ("Llama 4 Maverick", "open LLM", "llama-4-maverick-17b-128e-fp8", "2025-04-05", "2024-08",
     "https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8 (created 2025-04-01, last modified "
     "2025-05-22); model card: pretraining data cutoff August 2024", ""),
    ("Mistral Large 3 (2512)", "open LLM", "mistral-large-3-675b-2512-fp4", "2025-12-02", "",
     "https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512 (created 2025-11-28); NVFP4 repo last "
     "modified 2026-09-11", "no training cutoff stated; latest repo modification 2026-09-11 used as the bound"),
    ("Llama 3.1 405B", "open LLM", "llama-3.1-405b-instruct-fp8", "2024-07-23", "2023-12",
     "https://huggingface.co/meta-llama/Llama-3.1-405B-Instruct (created 2024-07-16, last modified 2024-09-25); "
     "model card: pretraining data cutoff December 2023", ""),
    ("GPT-4.1", "hosted LLM", "azure/gpt-4.1-2025-04-14", "2025-04-14", "2024-06",
     "https://platform.openai.com/docs/models/gpt-4.1 (snapshot gpt-4.1-2025-04-14; knowledge cutoff 2024-06-01)", ""),
    ("Gemini 2.5 Flash", "hosted LLM", "vertex_ai/gemini-2.5-flash", "2025-06-17", "2025-01",
     "https://cloud.google.com/vertex-ai/generative-ai/docs/models/gemini/2-5-flash (GA 2025-06-17; knowledge "
     "cutoff January 2025)", ""),
]


def write_cutoffs() -> pd.DataFrame:
    D = pd.DataFrame(CUTOFFS, columns=["model", "role", "served_as", "release_date", "stated_training_cutoff",
                                       "source", "note"])
    bound = {"Mistral Large 3 (2512)": "2026-09-11"}
    D["latest_date_used"] = [bound.get(m, r) for m, r in zip(D.model, D.release_date)]
    D["slice_received_from"] = f"{CUTOFF[:4]}-{CUTOFF[4:6]}-{CUTOFF[6:]}"
    D["robustness_received_from"] = f"{STRICT[:4]}-{STRICT[4:6]}-{STRICT[6:]}"
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "cutoffs.csv", index=False)
    latest = D.latest_date_used.max()
    log(f"latest date over all models {latest}; slice: complaints received on or after {CUTOFF}")
    return D


# ============================================================================================ the slice


def _int(x: str) -> int | None:
    x = x.strip()
    return int(x) if x.isdigit() else None


def load_raw(start: str = CUTOFF) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Complaints received on or after `start` (one row per complaint, as bench_nhtsa.load) and their component
    classes, read line by line; plus counts for the survey."""
    rows: dict[str, dict] = {}
    comps: dict[str, set] = defaultdict(set)
    tops: dict[str, int] = defaultdict(int)
    n_lines, n_short, all_ids, h = 0, 0, set(), hashlib.sha256()
    with open(RAWFILE, "rb") as fb:
        for chunk in iter(lambda: fb.read(1 << 20), b""):
            h.update(chunk)
    with open(RAWFILE, encoding="latin-1") as fh:
        for line in fh:
            n_lines += 1
            f = line.rstrip("\n").split("\t")
            if len(f) < 51:
                n_short += 1
                continue
            odino = f[1]
            all_ids.add(odino)
            if f[16].strip() < start:
                continue
            top = f[11].split(":", 1)[0].strip()
            tops[top] += 1
            if top in CLASSES:
                comps[odino].add(CLASSES[top])
            if odino in rows:
                continue
            rows[odino] = {
                "cid": int(odino), "make": f[3].strip(), "model": f[4].strip(), "year": _int(f[5]),
                "fail_date": f[7].strip() or None, "received": f[16].strip() or None, "state": f[13].strip() or None,
                "miles": _int(f[17]), "narrative": f[19].strip(),
                "g_crash": f[6] == "Y", "g_fire": f[8] == "Y", "injured": _int(f[9]) or 0, "deaths": _int(f[10]) or 0,
                "g_police": f[21] == "Y", "g_medical": f[47] == "Y", "g_towed": f[48] == "Y", "speed": _int(f[31]),
            }
    c = pd.DataFrame(rows.values())
    info = {"lines": n_lines, "short_lines": n_short, "complaints_in_file": len(all_ids), "sha256_txt": h.hexdigest(),
            "received_from": start, "complaints_received_from": len(c),
            "received_max": c.received.max() if len(c) else None,
            "unmapped_components": {k: v for k, v in sorted(tops.items(), key=lambda kv: -kv[1]) if k not in CLASSES}}
    c["g_injury"] = c.injured > 0
    c["g_death"] = c.deaths > 0
    keep = (c.year.notna()) & (c.year != 9999) & (c.narrative.str.len() >= 50) & (c.make != "")
    info["dropped_by_filters"] = int((~keep).sum())
    c = c[keep].copy()
    cc = pd.DataFrame([(int(k), v) for k, vs in comps.items() for v in sorted(vs)], columns=["cid", "component"])
    cc = cc[cc.cid.isin(c.cid)]
    return c, cc, info


def build_db(max_complaints: int | None = None) -> None:
    c, cc, info = load_raw()
    veh = (c.groupby(["make", "model", "year"]).size().rename("complaints").reset_index()
           .sort_values(["make", "model", "year"]).reset_index(drop=True))
    veh["vid"] = np.arange(len(veh))
    c = c.merge(veh[["make", "model", "year", "vid"]], on=["make", "model", "year"]).drop(columns=["make", "model", "year"])
    rng = np.random.default_rng(SEED)
    strata = pd.qcut(veh.complaints.rank(method="first"), 5, labels=False)   # bench_nhtsa.build's ranking
    ranks = pd.Series(np.empty(len(veh)), index=veh.index)
    for s in range(5):
        idx = rng.permutation(veh.index[strata == s])
        ranks[idx] = np.arange(len(idx)) * 5 + s
    veh["tier_rank"] = ranks.values
    order = veh.sort_values("tier_rank")
    cum = order.complaints.cumsum().values
    k = len(order) if max_complaints is None else int(np.searchsorted(cum, max_complaints, side="right"))
    tier = order.vid.values[:k]
    for a, (cls, _) in COMPONENTS.items():
        c[f"g_{a}"] = c.cid.isin(cc.cid[cc.component == cls])
    DATA.mkdir(parents=True, exist_ok=True)
    if DB.exists():
        DB.unlink()
    con = duckdb.connect(str(DB))
    con.register("veh_df", veh)
    con.register("c_df", c)
    con.register("cc_df", cc)
    con.register("t_df", pd.DataFrame({"vid": tier}))
    con.execute("CREATE TABLE vehicle AS SELECT vid, make, model, year, complaints, tier_rank FROM veh_df")
    gcols = ", ".join(f"g_{a}" for a in COMPONENTS)
    con.execute(f"""CREATE TABLE complaint AS SELECT cid, vid, fail_date, received, state, miles, narrative,
                    g_fire, g_crash, g_injury, g_death, g_police, g_medical, g_towed, injured, deaths, speed, {gcols}
                    FROM c_df ORDER BY cid""")
    con.execute("CREATE TABLE complaint_component AS SELECT cid, component FROM cc_df ORDER BY cid, component")
    con.execute(f"CREATE TABLE tier_{TIER} AS SELECT vid FROM t_df")
    n_v, n_c = con.execute(f"SELECT count(*), sum(complaints) FROM vehicle JOIN tier_{TIER} USING (vid)").fetchone()
    con.close()
    info.update({"vehicles": int(len(veh)), "tier_vehicles": int(n_v), "tier_complaints": int(n_c),
                 "max_complaints": max_complaints, "seed": SEED, "built": time.strftime("%Y-%m-%d %H:%M")})
    (DATA / "manifest.json").write_text(json.dumps(info, indent=1, default=str))
    log(f"wrote {DB}: {n_v} of {len(veh)} vehicles, {n_c} complaints (received {info['received_from']}.."
        f"{info['received_max']}); dropped by filters {info['dropped_by_filters']}")
    survey()


def items(tier: str = TIER) -> pd.DataFrame:
    """The tier's complaints: item_id, state (the narrative), received, components, and every gold column."""
    con = duckdb.connect(str(DB), read_only=True)
    df = con.execute(f"""SELECT c.*, v.make, v.model, v.year FROM complaint c JOIN tier_{tier} USING (vid)
                         JOIN vehicle v USING (vid) ORDER BY cid""").df()
    comps = con.execute("SELECT cid, list(component ORDER BY component) AS components FROM complaint_component "
                        "GROUP BY cid").df()
    con.close()
    df = df.merge(comps, on="cid", how="left")
    df["item_id"] = df.cid.astype(str)
    return df.rename(columns={"state": "us_state"}).rename(columns={"narrative": "state"})


def question(atom: str) -> dict:
    clause = NHTSA_ATOMS[atom] if atom in NHTSA_ATOMS else COMPONENTS[atom][1]
    return {"type": "noul", "instructions": f"Answer yes if, according to this vehicle complaint, {clause}, "
                                            f"and no otherwise."}


def suite(atoms: list[str], name: str) -> Suite:
    """The slice with the given atoms' questions (the v1 / v1.1 wording, in the given order) and gold."""
    df = items()
    s = Suite(name, {a: question(a) for a in atoms}, df)
    for row in df.itertuples(index=False):
        for a in atoms:
            s.gold[(row.item_id, a)] = int(getattr(row, f"g_{a}"))
    return s


def suite7() -> Suite:
    return suite(list(NHTSA_ATOMS), SUITE7)          # fire, crash, injury, death, police, medical, towed (v1 order)


def suite_comp() -> Suite:
    return suite(list(COMPONENTS), SUITE_COMP)


def suite_all() -> Suite:
    return suite(ALL_ATOMS, SUITE_ALL)


def register_suites() -> None:
    from . import tasks as T
    T.SUITES[SUITE7] = lambda n: suite7()
    T.SUITES[SUITE_COMP] = lambda n: suite_comp()
    T.SUITES[SUITE_ALL] = lambda n: suite_all()


def survey() -> pd.DataFrame:
    """Positive rates per atom, complaints per vehicle and received dates: the slice against tier S."""
    from .bench_v11 import V11_DB
    rows = []
    for name, db, tier in [("S", V11_DB, "s"), ("post-cutoff", DB, TIER)]:
        con = duckdb.connect(str(db), read_only=True)
        n = con.execute(f"SELECT count(*) FROM complaint JOIN tier_{tier} USING (vid)").fetchone()[0]
        for a in ALL_ATOMS + ["death"]:
            k = con.execute(f"SELECT sum(g_{a}::INT) FROM complaint JOIN tier_{tier} USING (vid)").fetchone()[0]
            rows.append({"set": name, "what": f"positives {a}", "value": int(k), "rate": k / n})
        fan = con.execute(f"""SELECT count(*) AS k FROM complaint JOIN tier_{tier} USING (vid) GROUP BY vid""").df().k
        rows += [{"set": name, "what": "complaints", "value": n},
                 {"set": name, "what": "vehicles", "value": len(fan)},
                 {"set": name, "what": "complaints per vehicle, mean", "value": float(fan.mean())},
                 {"set": name, "what": "vehicles with >= 2 complaints", "value": int((fan >= 2).sum())},
                 {"set": name, "what": "vehicles with >= 5 complaints", "value": int((fan >= 5).sum())},
                 {"set": name, "what": "narrative length, mean characters",
                  "value": con.execute(f"SELECT avg(length(narrative)) FROM complaint JOIN tier_{tier} USING (vid)")
                  .fetchone()[0]},
                 {"set": name, "what": "received, first", "value": con.execute(
                     f"SELECT min(received) FROM complaint JOIN tier_{tier} USING (vid)").fetchone()[0]},
                 {"set": name, "what": "received, last", "value": con.execute(
                     f"SELECT max(received) FROM complaint JOIN tier_{tier} USING (vid)").fetchone()[0]}]
        if tier == TIER:
            k = con.execute(f"SELECT count(*) FROM complaint JOIN tier_{tier} USING (vid) WHERE received >= '{STRICT}'"
                            ).fetchone()[0]
            rows.append({"set": name, "what": f"complaints received >= {STRICT}", "value": int(k)})
        con.close()
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "survey.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.pivot_table(index="what", columns="set", values="value", aggfunc="first").to_string())
    return D


# ============================================================================================ instances


def generate() -> list:
    """v1 instances (bench_queries' Vehicles generator over fire, crash, injury, towed) and v1.1 instances
    (bench_v11.generate's rules over police, medical and the components), over the slice, with their own seeds."""
    from . import bench_queries as bq
    from . import bench_v11 as bv
    saved = bq.VEHICLES_ATOMS, bq.BENCH
    try:
        bq.BENCH = DATA
        bq.VEHICLES_ATOMS = list(V1_ATOMS)
        v1 = bq.vehicles(TIER, np.random.default_rng(bq.SEED + V1_OFFSET))
        bq.VEHICLES_ATOMS = list(V11_ATOMS)
        gen = bq.vehicles(TIER, np.random.default_rng(bq.SEED + V11_OFFSET))
    finally:
        bq.VEHICLES_ATOMS, bq.BENCH = saved
    for x in v1:
        x.params = {**x.params, "version": "v1"}
    v11 = [x for x in gen if x.template != "T10" and not (x.template == "T5" and set(x.atoms) & set(COMPONENTS))]
    v11 += bv.t10(TIER)
    for t in sorted({x.template for x in v11}, key=lambda s: int(s[1:])):
        for i, x in enumerate([y for y in v11 if y.template == t]):
            x.qid = f"W{t[1:]}.{i + 1:02d}"
            x.params = {**x.params, "version": "v1.1"}
    return v1 + v11


def write_instances() -> pd.DataFrame:
    from .bench_queries import census, lineage
    insts = generate()
    con = duckdb.connect(str(DB), read_only=True)
    recs, cen = [], []
    for x in insts:
        recs.append(x.record())
        cen.append({**census(x, lineage(con, x)), "version": x.params["version"]})
    con.close()
    with open(OUT / "instances_pc.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    C = pd.DataFrame(cen)
    C.to_csv(OUT / "census_pc.csv", index=False)
    pd.set_option("display.width", 220)
    print(C.groupby(["version", "template"]).agg(n=("qid", "size"), answers=("answers", "mean"),
                                                 ev_mean=("events_per_answer_mean", "mean"),
                                                 multi=("share_answers_multi", "mean"),
                                                 empty=("answers", lambda s: int((s == 0).sum())),
                                                 nonmono=("non_monotone", "mean")).round(2).to_string())
    return C


# ============================================================================================ decision models


def run_dm(model: str) -> None:
    """The seven form questions packed in one request (v1: --max-questions 8) and the three component questions in
    another (v1.1), under results/rev1/postcutoff/raw/ (resumable)."""
    from . import run as R
    R.ROOT = OUT / "raw"
    asyncio.run(R.run(suite7(), model, "packed", 8, 256))
    asyncio.run(R.run(suite_comp(), model, "packed", 8, 256))


# ============================================================================================ open LLMs


async def _run_llm(model: str, variant: str, concurrency: int, atoms: list[str]) -> None:
    """bench_v11._run_llm over the slice: decide/llm.py's prompts and settings, cache under results/rev1/postcutoff/llm."""
    from sklearn.metrics import roc_auc_score
    from . import llm as L
    L.OUT = OUT / "llm"
    s = suite_all()
    ids = s.items.item_id.astype(str).values
    pairs = [(i, q) for q in atoms for i in ids]
    t0 = time.time()
    async with L.LLM(s, model, variant, concurrency) as m:
        res = []
        for k in range(0, len(pairs), 2000):
            res += await m.ask(pairs[k:k + 2000])
            print(f"  {min(k + 2000, len(pairs))}/{len(pairs)} pairs, {m.calls} calls, {m.failed} unparsed, "
                  f"{time.time() - t0:.0f}s", flush=True)
    a = np.array([-1 if x[0] is None else x[0] for x in res])
    c = np.array([np.nan if x[1] is None else x[1] for x in res])
    g = np.array([s.gold[p] for p in pairs])
    log(f"{model} {variant}: {len(pairs)} pairs, {m.calls} new calls in {time.time() - t0:.0f}s, tokens {m.tokens}, "
        f"unparsed {(a < 0).sum()}")
    qs = np.array([p[1] for p in pairs])
    for q in atoms:
        k = (qs == q) & (a >= 0)
        ok = k & ~np.isnan(c)
        auc = roc_auc_score(g[ok], c[ok]) if ok.any() and len(set(g[ok])) > 1 else float("nan")
        print(f"  {q:10s} n={k.sum():5d} acc={(a[k] == g[k]).mean():.3f} yes-rate={a[k].mean():.3f} "
              f"gold-rate={g[k].mean():.3f} AUROC={auc:.3f}", flush=True)


# ============================================================================================ frontier


def frontier_setup() -> None:
    """The new allocation in frontier.py's budget, and this slice's own response cache (the ledger stays shared)."""
    from . import frontier as F
    F.ALLOC[ALLOC] = ALLOC_USD
    F.CAP_TOTAL = CAP_TOTAL
    F.CACHE = OUT / "cache"
    register_suites()


def annotate_setup():
    from . import annotate as A
    frontier_setup()
    A.ANNOT = OUT / "annot"
    A.DOMAINS[DOM] = {"suite": SUITE7, "atoms": list(NHTSA_ATOMS)}
    A.SYSTEM[DOM] = A.SYSTEM["vehicles"]
    A.NOUN[DOM] = A.NOUN["vehicles"]
    return A


def deciders_setup():
    from . import frontier_deciders as FD
    frontier_setup()
    FD.TAPES = OUT / "frontier"
    FD.SUITE_ATOMS = {SUITE_ALL: list(V1_ATOMS)}
    FD.DOMAIN = {SUITE_ALL: DOM}
    FD.manifest = _manifest
    return FD


def _manifest(model: str, variant: str, spec, extra, max_tokens: int) -> None:
    """frontier_deciders.manifest, written to this slice's results (results/rev1/frontier stays untouched)."""
    from .frontier import OUT as FOUT, safe, vendor
    p = OUT / "deciders.json"
    m = json.loads(p.read_text()) if p.exists() else {}
    info = json.loads((FOUT / "models.json").read_text())
    prov = {r["model"]: r["provider_model"] for r in info["info"]}
    m[f"{model}|{variant}"] = {"model": model, "provider_model": prov.get(model), "vendor": vendor(model),
                               "variant": variant, "tape_dir": f"frontier/{safe(model)}/{variant}",
                               "params": spec.params, "extra": extra, "max_tokens": max_tokens, "atoms": V1_ATOMS,
                               "system_prompt": "llm.LOGPROB_SYSTEM" if variant == "logprob" else "llm.SYSTEM",
                               "date": time.strftime("%Y-%m-%d")}
    p.write_text(json.dumps(m, indent=1))


def spend() -> dict:
    """The ledger: this allocation per model and tag, and the cumulative total."""
    from .frontier import SPEND
    tot, per = 0.0, defaultdict(float)
    for line in SPEND.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        c = float(r.get("cost") or 0.0)
        tot += c
        if r.get("alloc") == ALLOC:
            per[(r["model"], r.get("tag"))] += c
    out = {"total_all_allocations": round(tot, 4), "postcutoff": round(sum(per.values()), 4),
           "by_model_tag": {f"{m} | {t}": round(v, 4) for (m, t), v in sorted(per.items())}}
    return out


def _mean_cost(path: Path) -> tuple[float | None, int]:
    if not path.exists():
        return None, 0
    c = [r["cost"] for r in map(json.loads, path.read_text().splitlines()) if r.get("cost") and not r.get("from_cache")]
    return (float(np.mean(c)) if c else None), len(c)


def project() -> pd.DataFrame:
    """Projected cost of what is left of each frontier item, from this slice's pilots (x1.15), in priority order;
    the adjudicator's texts are projected as the tier-S share (16%) of disagreements plus the 500-text sample."""
    A = annotate_setup()
    FD = deciders_setup()
    n = len(items())
    rows = []
    for role in ["a1", "a2", "adj"]:
        m = READERS[role]
        per, k = _mean_cost(A.label_path(DOM, m))
        done = len(A.read_labels(DOM, m))
        if role == "adj":
            dis = len(A.disagreements(DOM)) if A.label_path(DOM, READERS["a2"]).exists() else int(0.08 * n)
            todo = max(0, min(n, dis + 500) - done)
        else:
            todo = n - done
        rows.append({"item": f"text reference {role}", "model": m, "per_unit": per, "pilot_calls": k, "left": todo,
                     "projected": None if per is None else 1.15 * per * todo})
    for model, variant in DECIDERS:
        per, k = _mean_cost(FD.tape_path(model, variant, SUITE_ALL))
        done = len(FD.read_tape(model, variant, SUITE_ALL, with_refusals=True))
        todo = n * len(V1_ATOMS) - done
        rows.append({"item": f"decider {variant}", "model": model, "per_unit": per, "pilot_calls": k, "left": todo,
                     "projected": None if per is None else 1.15 * per * todo})
    D = pd.DataFrame(rows)
    D["cumulative"] = D.projected.fillna(0).cumsum()
    s = spend()
    print(D.round(5).to_string(index=False))
    print(f"spent so far in {ALLOC}: ${s['postcutoff']:.3f}; cumulative all allocations ${s['total_all_allocations']:.3f}")
    return D


async def _textref(model: str, which: str, concurrency: int, max_tokens: int) -> None:
    A = annotate_setup()
    await A.annotate(DOM, model, which, ALLOC, concurrency, max_tokens, "low")


def build_textref() -> pd.DataFrame:
    A = annotate_setup()
    df = A.build(DOM)
    df.to_parquet(OUT / "text_reference_vehicles_pc.parquet", index=False)
    S = A.stats(df)
    S.to_csv(OUT / "text_reference_agreement.csv", index=False)
    log(f"{DOM}: {len(df)} decisions, sources {df.final_source.value_counts().to_dict()}")
    cols = ["atom", "read_by_both", "agree_class", "kappa_class", "kappa_binary", "sample_n", "fleiss_class",
            "alpha_binary", "ref_yes", "ref_ambiguous", "gold_yes", "ref_vs_gold_agree", "recall_vs_gold",
            "precision_vs_gold"]
    pd.set_option("display.width", 250)
    print(S[cols].round(3).to_string(index=False))
    return df


async def _deciders(model: str, variant: str, which: str, concurrency: int) -> None:
    FD = deciders_setup()
    await FD.run(model, variant, which, ALLOC, concurrency, [SUITE_ALL])


# ============================================================================================ main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cutoffs", "db", "survey", "instances", "dm", "llm", "textref", "deciders",
                                    "project", "spend", "eval"])
    ap.add_argument("--max-complaints", type=int)
    ap.add_argument("--model")
    ap.add_argument("--llm")
    ap.add_argument("--variant", default="zero", choices=["zero", "few", "logprob"])
    ap.add_argument("--atoms", default=",".join(ALL_ATOMS))
    ap.add_argument("--items", default="pilot")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--draws", type=int, default=25)
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    if a.cmd == "cutoffs":
        print(write_cutoffs()[["model", "release_date", "stated_training_cutoff", "latest_date_used"]].to_string())
    elif a.cmd == "db":
        build_db(a.max_complaints)
    elif a.cmd == "survey":
        survey()
    elif a.cmd == "instances":
        write_instances()
    elif a.cmd == "dm":
        run_dm(a.model)
    elif a.cmd == "llm":
        asyncio.run(_run_llm(a.llm, a.variant, a.concurrency, a.atoms.split(",")))
    elif a.cmd == "textref":
        if a.build:
            build_textref()
        else:
            asyncio.run(_textref(a.model, a.items, a.concurrency, a.max_tokens))
    elif a.cmd == "deciders":
        asyncio.run(_deciders(a.model, a.variant, a.items, a.concurrency))
    elif a.cmd == "project":
        project()
    elif a.cmd == "spend":
        print(json.dumps(spend(), indent=1))
    elif a.cmd == "eval":
        from .postcutoff_eval import run_all
        run_all(a.draws)


if __name__ == "__main__":
    main()
