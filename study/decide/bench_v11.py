"""DecideBench v1.1: more Vehicles atoms (two form fields and three components), their decisions, query instances
from the v1 templates, and every engine on them.

    python -m decide.bench_v11 survey                  # positive rates of the form and component atoms per tier
    python -m decide.bench_v11 db                      # data/rev1/bench_v11/nhtsa.duckdb (adds component gold columns)
    python -m decide.bench_v11 dm --model elephant-1   # a decision model on the component atoms (packed, 3 per request)
    python -m decide.bench_v11 llm --llm gpt-oss-120b --variant zero --concurrency 16
    python -m decide.bench_v11 instances               # results/rev1/bench_v11/instances_s.jsonl, census_s.csv
    python -m decide.bench_v11 eval                    # eval_vehicles_v11_s.csv, decisions_v11_s.csv, summary_s.md

Atoms. The decision models were asked seven questions per complaint (decide/tasks.py NHTSA_ATOMS); DecideBench v1
uses four (fire, crash, injury, towed). v1.1 adds
    police, medical    complaint-form fields (POLICE_RPT_YN, MEDICAL_ATTN), asked with the v1 wording; the decision
                       models' answers are already on the v1 tapes (results/raw/nhtsa_<tier>_atoms, packed seven to a
                       request)
    brakes, airbags,   NHTSA's component field (complaint_component: SERVICE BRAKES, AIR BAGS, STEERING; a complaint
    steering           can list several), asked as yes/no questions in the v1 form; the decision models answer them
                       in new requests that pack the three component questions
`death` is dropped: 3 of 5,968 tier-S complaints report a death.

Instances come from decide/bench_queries.py's Vehicles generator (templates T0-T8, same tier, same gold computation),
called with the new atoms and a separate seed, except
    T5 (components as answers) is kept only for police and medical: for a component atom the answer key is the
       atom's own gold field;
    T10 pairs are listed here, because the v1 generator fixes its pairs to the v1 atoms.
The derived database (data/rev1/bench_v11/nhtsa.duckdb) is nhtsa.duckdb plus g_brakes, g_airbags and g_steering in
`complaint`; the generator reads it only for T7's per-make threshold. Instance SQL and lineage use the same tables as
nhtsa.duckdb.

Evaluation imports decide/bench_eval.py (engines, rules, cascades, labels, checks) and decide/bench_summary.py
(tables) unchanged; only the domain data (atoms, tapes, LLM answers) is assembled here.
LLM answers are cached in results/rev1/bench_v11/llm/<llm>/<variant>/nhtsa_<tier>_v11.jsonl.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import tasks as T
from .tasks import NHTSA_ATOMS, Suite

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "bench_v11"
DATA = ROOT / "data" / "rev1" / "bench_v11"
SRC_DB = ROOT / "data" / "bench" / "nhtsa.duckdb"
V11_DB = DATA / "nhtsa.duckdb"
RAW_V1 = ROOT / "results" / "raw"

V1_ATOMS = ["fire", "crash", "injury", "towed"]
FORM_ATOMS = ["police", "medical"]
COMPONENTS = {   # atom -> (NHTSA component class in complaint_component, the question's clause)
    "brakes": ("SERVICE BRAKES", "the complaint concerns the vehicle's brakes"),
    "airbags": ("AIR BAGS", "the complaint concerns the vehicle's air bags"),
    "steering": ("STEERING", "the complaint concerns the vehicle's steering"),
}
NEW_ATOMS = FORM_ATOMS + list(COMPONENTS)
T10_PAIRS = [("police", "police"), ("medical", "medical"), ("brakes", "brakes"), ("airbags", "airbags"),
             ("steering", "steering"), ("police", "medical"), ("brakes", "police"), ("airbags", "medical")]
SEED_OFFSET = 11          # bench_queries.SEED + 11 (v1 Vehicles uses + 1)


def question(atom: str) -> dict:
    clause = NHTSA_ATOMS[atom] if atom in NHTSA_ATOMS else COMPONENTS[atom][1]
    return {"type": "noul", "instructions": f"Answer yes if, according to this vehicle complaint, {clause}, "
                                            f"and no otherwise."}


def suite(tier: str = "s", atoms: list[str] | None = None, name: str | None = None) -> Suite:
    """The tier's complaints with the given atoms' questions and gold (form field, or the component listed)."""
    atoms = list(atoms or NEW_ATOMS)
    df = T._nhtsa(tier)
    s = Suite(name or f"nhtsa_{tier}_v11", {a: question(a) for a in atoms}, df)
    for row in df.itertuples(index=False):
        comps = set(row.components) if isinstance(row.components, (list, np.ndarray)) else set()
        for a in atoms:
            s.gold[(row.item_id, a)] = (int(getattr(row, f"g_{a}")) if a in NHTSA_ATOMS
                                        else int(COMPONENTS[a][0] in comps))
    return s


# ============================================================================================ survey and database


def survey() -> pd.DataFrame:
    """Positive rates of the seven form atoms and of every component class, per tier."""
    con = duckdb.connect(str(SRC_DB), read_only=True)
    rows = []
    for tier in ["s", "m"]:
        n = con.execute(f"SELECT count(*) FROM complaint JOIN tier_{tier} USING (vid)").fetchone()[0]
        for a in NHTSA_ATOMS:
            k = con.execute(f"SELECT sum(g_{a}::INT) FROM complaint JOIN tier_{tier} USING (vid)").fetchone()[0]
            rows.append({"tier": tier, "field": "form", "atom": a, "positives": int(k), "complaints": n,
                         "rate": k / n, "in_v1": a in V1_ATOMS, "in_v11": a in NEW_ATOMS})
        comp = con.execute(f"""SELECT component, count(DISTINCT cid) AS k FROM complaint_component
                               JOIN complaint USING (cid) JOIN tier_{tier} USING (vid) GROUP BY 1""").df()
        inv = {v[0]: a for a, v in COMPONENTS.items()}
        for r in comp.itertuples(index=False):
            rows.append({"tier": tier, "field": "component", "atom": inv.get(r.component, r.component),
                         "positives": int(r.k), "complaints": n, "rate": r.k / n, "in_v1": False,
                         "in_v11": r.component in inv})
        none = con.execute(f"""SELECT count(*) FROM complaint c JOIN tier_{tier} USING (vid) WHERE NOT EXISTS
                               (SELECT 1 FROM complaint_component cc WHERE cc.cid = c.cid)""").fetchone()[0]
        rows.append({"tier": tier, "field": "component", "atom": "(no mapped class)", "positives": int(none),
                     "complaints": n, "rate": none / n, "in_v1": False, "in_v11": False})
    con.close()
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "atoms.csv", index=False)
    return D


def component_check() -> pd.DataFrame:
    """How clean the component gold is: the decision models' recorded choice decisions (nhtsa_s_component: one
    question over the component classes, single-component complaints only) against the component field, per class."""
    import glob
    from sklearn.metrics import roc_auc_score
    rows = []
    for m in ["elephant-1", "pplx-decider-v1.2", "pplx-decider-flash-v1.2"]:
        fs = glob.glob(str(RAW_V1 / "nhtsa_s_component" / m / "packed" / "shard-*.parquet"))
        if not fs:
            continue
        d = pd.concat([pd.read_parquet(f) for f in fs])
        d = d[d.error.isna()].copy()
        g = d.gold.map(json.loads)
        P = d.probs.map(json.loads)
        top = P.map(lambda x: max(x.items(), key=lambda kv: kv[1])[0])
        for a, (cls, _) in COMPONENTS.items():
            p = P.map(lambda x: x.get(cls, 0.0)).values
            y = (g == cls).astype(int).values
            rows.append({"model": m, "atom": a, "class": cls, "n": len(y), "positives": int(y.sum()),
                         "auroc": roc_auc_score(y, p), "precision": float(y[top.values == cls].mean()),
                         "recall": float((top.values[y == 1] == cls).mean())})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "component_choice_check.csv", index=False)
    return D


def build_db() -> Path:
    """nhtsa.duckdb plus g_<component atom> columns in `complaint` (never overwrites an existing file)."""
    DATA.mkdir(parents=True, exist_ok=True)
    if V11_DB.exists():
        print("exists:", V11_DB)
        return V11_DB
    con = duckdb.connect(str(V11_DB))
    con.execute(f"ATTACH '{SRC_DB}' AS src (READ_ONLY)")
    for t in ["vehicle", "complaint_component", "tier_s", "tier_m", "tier_l"]:
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM src.{t}")
    cols = ", ".join(f"c.cid IN (SELECT cid FROM src.complaint_component WHERE component = '{cls}') AS g_{a}"
                     for a, (cls, _) in COMPONENTS.items())
    con.execute(f"CREATE TABLE complaint AS SELECT c.*, {cols} FROM src.complaint c ORDER BY c.cid")
    print(con.execute("SELECT count(*), " + ", ".join(f"sum(g_{a}::INT)" for a in COMPONENTS)
                      + " FROM complaint JOIN tier_s USING (vid)").fetchall())
    con.close()
    print("wrote", V11_DB)
    return V11_DB


# ============================================================================================ decisions


def run_dm(model: str, tier: str) -> None:
    """The component questions on decide-server, written under results/rev1/bench_v11/raw/ (resumable)."""
    from . import run as R
    R.ROOT = OUT / "raw"
    s = suite(tier, list(COMPONENTS), name=f"nhtsa_{tier}_v11_components")
    asyncio.run(R.run(s, model, "packed", 8, 256))


async def _run_llm(model: str, variant: str, concurrency: int, tier: str, atoms: list[str]) -> None:
    from sklearn.metrics import roc_auc_score
    from . import llm as L
    L.OUT = OUT / "llm"                         # cache under results/rev1/bench_v11/llm/
    s = suite(tier, NEW_ATOMS)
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
    print(f"{model} {variant}: {len(pairs)} pairs, {m.calls} new calls in {time.time() - t0:.0f}s, tokens {m.tokens}, "
          f"unparsed {(a < 0).sum()}", flush=True)
    qs = np.array([p[1] for p in pairs])
    for q in atoms:
        k = (qs == q) & (a >= 0)
        ok = k & ~np.isnan(c)
        auc = roc_auc_score(g[ok], c[ok]) if ok.any() and len(set(g[ok])) > 1 else float("nan")
        print(f"  {q:10s} n={k.sum():5d} acc={(a[k] == g[k]).mean():.3f} yes-rate={a[k].mean():.3f} "
              f"gold-rate={g[k].mean():.3f} AUROC={auc:.3f}", flush=True)


# ============================================================================================ instances


def t10(tier: str, start: int = 0) -> list:
    from .bench_queries import Instance, Lit, q
    T_ = f"tier_{tier}"
    small = f"(SELECT vid FROM complaint JOIN {T_} USING (vid) GROUP BY vid HAVING count(*) <= 25)"
    out = []
    for a, b in T10_PAIRS:
        cmp = "<" if a == b else "<>"
        j = (f"complaint c1 JOIN {small} s ON s.vid = c1.vid JOIN complaint c2 ON c2.vid = c1.vid "
             f"AND c1.cid {cmp} c2.cid")
        key = "CAST(c1.cid AS VARCHAR) || '|' || CAST(c2.cid AS VARCHAR)"
        out.append(Instance(
            f"W10.{len(out) + 1:02d}", "T10", "vehicles", tier, "set",
            f"pairs of complaints about the same vehicle, one reporting {a} and the other {b}", {"atoms": [a, b]},
            [Lit(f"SELECT {key} AS ans, c1.cid AS item_id FROM {j}", a),
             Lit(f"SELECT {key} AS ans, c2.cid AS item_id FROM {j}", b)],
            f"SELECT {key} AS ans FROM {j} WHERE decide(c1.narrative, {q(a)}) AND decide(c2.narrative, {q(b)})"))
    return out


def generate(tier: str = "s") -> list:
    """v1.1 instances: the v1 Vehicles generator over the new atoms (T0-T8), plus T10 over new pairs."""
    from . import bench_queries as bq
    if not V11_DB.exists():
        build_db()
    saved = bq.VEHICLES_ATOMS, bq.BENCH
    bq.VEHICLES_ATOMS, bq.BENCH = list(NEW_ATOMS), DATA
    try:
        gen = bq.vehicles(tier, np.random.default_rng(bq.SEED + SEED_OFFSET))
    finally:
        bq.VEHICLES_ATOMS, bq.BENCH = saved
    keep = [x for x in gen if x.template != "T10" and not (x.template == "T5" and set(x.atoms) & set(COMPONENTS))]
    keep += t10(tier)
    for t in sorted({x.template for x in keep}, key=lambda s: int(s[1:])):
        for i, x in enumerate([y for y in keep if y.template == t]):
            x.qid = f"W{t[1:]}.{i + 1:02d}"
            x.params = {**x.params, "version": "v1.1"}
    return keep


def write_instances(tier: str = "s") -> pd.DataFrame:
    from .bench_queries import census, lineage
    insts = generate(tier)
    con = duckdb.connect(str(SRC_DB), read_only=True)
    recs, cen = [], []
    for x in insts:
        recs.append(x.record())
        cen.append(census(x, lineage(con, x)))
    con.close()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"instances_{tier}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    C = pd.DataFrame(cen)
    C.to_csv(OUT / f"census_{tier}.csv", index=False)
    print(f"vehicles v1.1 {tier}: {len(insts)} instances")
    print(C.groupby("template").agg(n=("qid", "size"), answers=("answers", "mean"),
                                    ev_mean=("events_per_answer_mean", "mean"), ev_max=("events_per_answer_max", "max"),
                                    multi=("share_answers_multi", "mean"), shared=("share_decisions_shared", "mean"),
                                    nonmono=("non_monotone", "mean")).round(2).to_string())
    return C


# ============================================================================================ evaluation


def _data_class():
    from . import bench_eval as be

    class DataV11(be.Data):
        """bench_eval.Data for the v1.1 atoms: gold from the derived database, decision-model tapes from the v1 runs
        (police, medical) and the v1.1 runs (components), LLM answers from results/rev1/bench_v11/llm."""

        def __init__(self, tier: str = "s", atoms: list[str] | None = None):
            self.domain, self.tier = "vehicles", tier
            self.atoms = list(atoms or NEW_ATOMS)
            self.suite = f"nhtsa_{tier}_v11"
            con = duckdb.connect(str(V11_DB), read_only=True)
            df = con.execute(f"SELECT cid AS item_id, {', '.join('g_' + a for a in self.atoms)} FROM complaint "
                             f"JOIN tier_{tier} USING (vid) ORDER BY cid").df()
            con.close()
            self.ids = df.item_id.values.astype(np.int64)
            self.pos = pd.Series(np.arange(len(df)), index=self.ids)
            self.gold = {a: df[f"g_{a}"].astype(int).values for a in self.atoms}
            self.dm = self._tapes()
            self.llm = self._llms()

        def _tapes(self) -> dict:
            out = {}
            for m in be.DMS:
                dirs = [RAW_V1 / f"nhtsa_{self.tier}_atoms" / m / "packed",
                        OUT / "raw" / f"nhtsa_{self.tier}_v11_components" / m / "packed"]
                files = [f for d in dirs for f in d.glob("shard-*.parquet")]
                if not files:
                    continue
                d = pd.concat([pd.read_parquet(f, columns=["item_id", "qid", "p", "error"]) for f in files])
                d = d[d.error.isna() & d.qid.isin(self.atoms)].drop_duplicates(["item_id", "qid"], keep="last")
                d["item_id"] = d.item_id.astype(np.int64)
                P = d.pivot(index="item_id", columns="qid", values="p").reindex(index=self.ids, columns=self.atoms)
                if P.notna().all(axis=1).mean() < be.COVER:
                    print(f"  skipping {m}: {P.notna().all(axis=1).sum()} of {len(self.ids)} items with every atom")
                    continue
                out[m] = {a: P[a].fillna(0.5).values.astype(float) for a in self.atoms}
            return out

        def _llms(self) -> dict:
            out = {}
            for m in list(be.LLMS) + ["llama-3.1-405b-instruct-fp8"]:
                for v in be.VARIANTS:
                    L = load_llm(m, v, self.tier)
                    n = sum(1 for (i, q) in L if q in self.atoms)
                    if n < be.COVER * len(self.ids) * len(self.atoms):
                        continue
                    st = {}
                    for a in self.atoms:
                        ans = np.array([L.get((str(i), a), (np.nan, None))[0] for i in self.ids], float)
                        conf = np.array([np.nan if (x := L.get((str(i), a), (None, None))[1]) is None else x
                                         for i in self.ids], float)
                        conf = np.where(np.isnan(conf), 0.5, conf)
                        a01 = np.where(np.isnan(ans), 0, ans)
                        st[a] = (np.where(a01 == 1, np.maximum(conf, 0.5), np.minimum(conf, 0.5 - 1e-9)),
                                 np.where(np.isnan(ans), -1, ans).astype(int))
                    out[(m, v)] = st
            return out

    return DataV11


def load_llm(model: str, variant: str, tier: str = "s") -> dict:
    path = OUT / "llm" / model / variant / f"nhtsa_{tier}_v11.jsonl"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("answer") is not None:
                out[(r["item_id"], r["qid"])] = (r["answer"], r.get("conf"))
    return out


def per_decision(data, tier: str) -> pd.DataFrame:
    """Per atom and decider: accuracy, AUROC, ECE before and after Platt (decide/decisions.py's metrics)."""
    from .decisions import metrics
    rng = np.random.default_rng(31)
    rows = []
    for m, P in data.dm.items():
        for a in data.atoms:
            p = P[a]
            rows.append({"domain": "vehicles-v11", "atom": a, "decider": m, "kind": "decision model",
                         "variant": "packed", "positive_rate": float(data.gold[a].mean()),
                         **metrics(p, (p >= 0.5).astype(int), data.gold[a], rng)})
    for (m, v), L in data.llm.items():
        for a in data.atoms:
            p, ans = L[a]
            k = ans >= 0
            rows.append({"domain": "vehicles-v11", "atom": a, "decider": m, "kind": "LLM", "variant": v,
                         "positive_rate": float(data.gold[a].mean()),
                         **metrics(p[k], ans[k], data.gold[a][k], rng)})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / f"decisions_v11_{tier}.csv", index=False)
    return D


def evaluate(tier: str = "s", reps: int = 5) -> pd.DataFrame:
    """bench_eval.run's loop on the v1.1 instances (domain label `vehicles-v11`)."""
    from . import bench_eval as be
    t0 = time.time()
    data = _data_class()(tier)
    print(f"vehicles v1.1 {tier}: {len(data.ids)} items; decision models {list(data.dm)}; LLMs {list(data.llm)}",
          flush=True)
    insts = generate(tier)
    want = [json.loads(l)["qid"] for l in open(OUT / f"instances_{tier}.jsonl")]
    assert [x.qid for x in insts] == want, "regenerated instances differ from instances_<tier>.jsonl"
    con = duckdb.connect(str(SRC_DB), read_only=True)
    comp = [be.Compiled(x, con.execute(x.lineage_sql()).df(), data) for x in insts]
    con.close()
    print(f"  {len(comp)} instances compiled in {time.time() - t0:.0f}s", flush=True)
    st = be.check(data, comp)
    print(f"  checks: {st}", flush=True)
    with open(OUT / f"checks_vehicles_v11_{tier}.json", "w") as f:
        json.dump({"sql": st}, f, indent=1, default=str)
    per_decision(data, tier)
    refs = {"gold": {a: data.gold[a].astype(float) for a in data.atoms}}
    for (m, v), L in data.llm.items():
        if v == "zero" or (v == "logprob" and (m, "zero") not in data.llm):
            refs[be.SHORT[m]] = {a: (L[a][1] == 1).astype(float) for a in data.atoms}
    R = {r: [c.ref(S) for c in comp] for r, S in refs.items()}
    rows = []
    for meta, rep, rules, esc in be.engines(data, reps):
        for rule, (S, how) in rules.items():
            for ci, c in enumerate(comp):
                ans = c.answer(S, how)
                base = {"domain": "vehicles-v11", "tier": tier, "qid": c.inst.qid, "template": c.inst.template,
                        "kind": c.kind, **meta, "rule": rule, "rep": rep, "atoms": "+".join(c.inst.atoms)}
                if esc is not None:
                    e = np.zeros(len(c.item), bool)
                    for a in np.unique(c.atom):
                        mk = c.atom == a
                        e[mk] = esc[a][c.item[mk]]
                    base["esc_events"] = int(e.sum())
                    base["events"] = len(e)
                for r in refs:
                    loss, qual = c.score(ans, R[r][ci])
                    rows.append({**base, "ref": r, "loss": loss, "quality": qual,
                                 "ref_size": int(R[r][ci].sum()) if c.kind in ("set", "having") else c.G})
        if rep == 0 and meta["family"] in ("decision model", "LLM", "LLM few-shot", "LLM logprob"):
            print(f"  {meta['engine']} done ({time.time() - t0:.0f}s)", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / f"eval_vehicles_v11_{tier}.csv", index=False)
    print(f"  {len(D)} rows in {time.time() - t0:.0f}s", flush=True)
    return D


# ============================================================================================ summary


def _bootstrap(D: pd.DataFrame, dm: str, llm: str, B: int = 2000, seed: int = 5) -> tuple[float, float, float]:
    """Paired bootstrap over instances (resampled within templates, label draws kept) of the difference in error
    averaged over templates: best decision model minus best LLM-only engine, each with its best rule."""
    from . import bench_summary as BS
    rng = np.random.default_rng(seed)
    g = D[D.engine.isin([dm, llm])]
    per = g.groupby(["template", "qid", "engine"])[["num", "den"]].sum().unstack("engine")
    per = per.dropna()
    temps = per.index.get_level_values(0).values
    out = []
    groups = {t: np.flatnonzero(temps == t) for t in np.unique(temps)}
    N, Dn = per["num"].values, per["den"].values
    cols = list(per["num"].columns)
    i_dm, i_ll = cols.index(dm), cols.index(llm)
    for _ in range(B):
        diffs = []
        for t, idx in groups.items():
            s = rng.choice(idx, size=len(idx), replace=True)
            e = N[s].sum(0) / np.clip(Dn[s].sum(0), 1, None)
            diffs.append(e[i_dm] - e[i_ll])
        out.append(np.mean(diffs))
    pt = np.mean([(N[idx].sum(0) / np.clip(Dn[idx].sum(0), 1, None))[i_dm]
                  - (N[idx].sum(0) / np.clip(Dn[idx].sum(0), 1, None))[i_ll] for idx in groups.values()])
    lo, hi = np.percentile(out, [2.5, 97.5])
    _ = BS
    return float(pt), float(lo), float(hi)


def summarize(tier: str = "s") -> str:
    from . import bench_summary as BS
    D = BS.prep(pd.read_csv(OUT / f"eval_vehicles_v11_{tier}.csv"))
    dec = pd.read_csv(OUT / f"decisions_v11_{tier}.csv")
    llm_fams = ["LLM", "LLM few-shot", "LLM logprob"]
    lines = [f"# DecideBench v1.1 (Vehicles, new atoms), tier {tier.upper()}", "",
             "Atoms: police, medical (form fields); brakes, airbags, steering (component field). Error as in "
             "decide/bench_summary.py; each engine with its best rule over all v1.1 templates; against the form and "
             "component gold.", ""]
    rate = dec.groupby("atom").positive_rate.first()
    lines += ["## Positive rates", "", BS.md(rate.to_frame()), ""]
    auc = dec.pivot_table(index=["kind", "decider", "variant"], columns="atom", values="auroc")
    auc["mean"] = auc[[a for a in NEW_ATOMS if a in auc.columns]].mean(axis=1)
    lines += ["## AUROC per atom (Table 6, left columns)", "", BS.md(auc), ""]
    ece = dec.pivot_table(index=["kind", "decider", "variant"], columns="atom", values="ece_cal")
    lines += ["## ECE after Platt on 200 labels (mean of 5 draws)", "", BS.md(ece), ""]
    subsets = {"all v1.1": lambda s: True,
               "form atoms only": lambda s: set(s.split("+")) <= set(FORM_ATOMS),
               "component atoms only": lambda s: set(s.split("+")) <= set(COMPONENTS)}
    for name, f in subsets.items():
        Ds = D[D.atoms.map(f)]
        if not len(Ds):
            continue
        T_, W, overall = BS.table_families(Ds)
        fam = [c for c in llm_fams if c in T_.columns]
        T_["LLM any"] = T_[fam].min(axis=1)
        cols = [c for c in ["decision model", "LLM any", "cascade-raw", "cascade-cal"] if c in T_.columns]
        T7 = T_[cols].copy()
        T7["instances"] = Ds.drop_duplicates("qid").groupby("template").size().reindex(
            T7.index.get_level_values(1)).values
        o = overall.sort_values("err")
        lines += [f"## {name}: best engine per family, per template (Table 7)", "", BS.md(T7), "",
                  f"## {name}: every engine, error averaged over templates (Table 6, right column)", "",
                  BS.md(o[["family", "engine", "err"]], index=False), "",
                  f"## {name}: best decision model against the best LLM-only engine, per instance", "",
                  BS.md(W, index=False), ""]
        dm = o[o.family == "decision model"].iloc[0]
        ll = o[o.family.isin(llm_fams)].iloc[0]
        br = BS.best_rules(Ds)
        g = Ds[Ds.ref == "gold"].merge(br, on=["domain", "engine", "rule"])
        pt, lo, hi = _bootstrap(g, dm.engine, ll.engine)
        lines += [f"Best DM {dm.engine} {dm.err:.3f}; best LLM {ll.engine} {ll.err:.3f}; relative gap "
                  f"{1 - dm.err / ll.err:.1%}; difference {pt:+.3f}, 95% paired bootstrap interval "
                  f"[{lo:+.3f}, {hi:+.3f}] over instances (within templates).", ""]
    C = BS.table_cascades(D)
    if len(C):
        lines += ["## Cascades minus their decision model (same rule, same labels), pooled over templates", "",
                  BS.md(C.groupby(["family", "band"])[[x for x in ["gold", "own LLM", "other LLM"] if x in C]].mean()),
                  "", "## Share of an instance's decisions sent to the LLM", "", BS.md(BS.table_escalated(D),
                                                                                       index=False), ""]
    # v1 and v1.1 Vehicles together: every engine present in both, error averaged over all templates of both
    v1 = ROOT / "results" / "bench" / f"eval_vehicles_{tier}.csv"
    if v1.exists():
        A = BS.prep(pd.read_csv(v1))
        both = pd.concat([A.assign(domain="vehicles v1+v1.1", template=A.template + "/v1"),
                          D.assign(domain="vehicles v1+v1.1", template=D.template + "/v11")], ignore_index=True)
        common = set(A.engine) & set(D.engine)
        both = both[both.engine.isin(common)]
        _, _, ov = BS.table_families(both)
        o1 = BS.table_families(A)[2]
        o11 = BS.table_families(D)[2]
        J = (ov.set_index(["family", "engine"]).err.rename("v1+v1.1")
             .to_frame().join(o1.set_index(["family", "engine"]).err.rename("v1"))
             .join(o11.set_index(["family", "engine"]).err.rename("v1.1")))
        J = J[J.index.get_level_values(0).isin(["decision model"] + llm_fams)].sort_values("v1+v1.1")
        lines += ["## Vehicles v1, v1.1, and both (each engine with its best rule over the templates of each set; "
                  "templates of the two versions counted separately)", "", BS.md(J), ""]
    text = "\n".join(lines)
    (OUT / f"summary_{tier}.md").write_text(text + "\n")
    print(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["survey", "db", "dm", "llm", "instances", "eval", "summary"])
    ap.add_argument("--tier", default="s")
    ap.add_argument("--model")
    ap.add_argument("--llm")
    ap.add_argument("--variant", default="zero", choices=["zero", "few", "logprob"])
    ap.add_argument("--atoms", default=",".join(NEW_ATOMS))
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    if a.cmd == "survey":
        print(survey().round(4).to_string())
        print(component_check().round(3).to_string())
    elif a.cmd == "db":
        build_db()
    elif a.cmd == "dm":
        run_dm(a.model, a.tier)
    elif a.cmd == "llm":
        asyncio.run(_run_llm(a.llm, a.variant, a.concurrency, a.tier, a.atoms.split(",")))
    elif a.cmd == "instances":
        write_instances(a.tier)
    elif a.cmd == "eval":
        evaluate(a.tier, a.reps)
        summarize(a.tier)
    else:
        summarize(a.tier)


if __name__ == "__main__":
    main()
