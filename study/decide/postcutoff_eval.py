"""The post-cutoff slice against tier S: does the decision models' lead, or their per-decision AUROC, shrink on
complaints received after every model's release?

    python -m decide.postcutoff eval [--draws 25]       # writes results/rev1/postcutoff/{decisions_*,table6_*}.csv,
                                                        # inst/, summary.md

Per decision (both sets, v1 atoms fire, crash, injury, towed and v1.1 atoms police, medical, brakes, airbags,
steering): accuracy of each decider's own yes/no and AUROC of its probability, against the metadata gold and
against the text reference (decisions the panel calls ambiguous left out; form atoms only), over the decisions the
decider answered (frontier refusals left out); 95% bootstrap intervals over complaints (1,000 replicates); the
slice minus S with intervals from the two independent bootstraps; and the best decision model minus the best LLM
(mean AUROC over the version's atoms), paired within a set.

Table 6 analogue (answer error averaged over templates; each engine with its rule chosen leave-one-instance-out;
200 stratified labels per atom whose values come from the scored reference; 25 draws): on the slice computed here
(decide/bench_eval.Compiled answers and scores, decide/textref_eval's cells, held-out rule and comparisons), on S
read from results/rev1/textref/inst (v1, the paper's 25 draws) or computed here with the same code (v1.1, gold).
Best decision model minus best LLM with paired bootstrap intervals (instances within templates and draws) in each
set, and the change of that gap from S to the slice with an interval from independent bootstraps. LLM pools are
matched: an LLM counts only if it was run on both sets. No model calls.
"""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import metrics as M
from . import stats as ST
from .postcutoff import (DB, OUT, STRICT, SUITE7, SUITE_ALL, SUITE_COMP, TIER, V1_ATOMS, V11_ATOMS, FORM_ATOMS,
                         generate, log)

ROOT = Path(__file__).resolve().parents[1]
FRONT_S = ROOT / "results" / "rev1" / "frontier"
TEXTREF_S = ROOT / "results" / "rev1" / "textref" / "inst"
INST = OUT / "inst"
DMS = ["pplx-decider-v1.2", "pplx-decider-flash-v1.2", "elephant-1"]
DM_FAM = "decision model"
OPEN_FAMS = ["LLM", "LLM few-shot", "LLM logprob"]
FRONT_FAMS = ["frontier LLM", "frontier LLM logprob"]
LLM_FAMS = OPEN_FAMS + FRONT_FAMS
FRONTIER = [("gpt-4.1", "zero", "gpt-4.1", "frontier LLM"),
            ("gpt-4.1", "logprob", "gpt-4.1-lp", "frontier LLM logprob"),
            ("gpt-4.1", "pfinal", "gpt-4.1-pfinal", "frontier LLM logprob"),
            ("gemini-2.5-flash", "zero", "gemini-2.5-flash", "frontier LLM"),
            ("gemini-2.5-flash", "logprob", "gemini-2.5-flash-lp", "frontier LLM logprob")]
OPEN = [("gpt-oss-120b", "zero"), ("llama-4-maverick-17b-128e-fp8", "zero"),
        ("mistral-large-3-675b-2512-fp4", "zero"), ("llama-3.1-405b-instruct-fp8", "logprob")]
LABELS, COVER, NB_DEC, SEED = 200, 0.98, 1000, 20261121
FAMILY = {"zero": "LLM", "few": "LLM few-shot", "logprob": "LLM logprob"}
SUFFIX = {"zero": "", "few": "-few", "logprob": "-lp"}
SHORT = {"gpt-oss-120b": "gpt-oss", "llama-4-maverick-17b-128e-fp8": "maverick",
         "mistral-large-3-675b-2512-fp4": "mistral", "llama-3.1-405b-instruct-fp8": "llama405b"}


# ============================================================================================ deciders of a set


class Decider:
    """One decider on one set: per atom the answered mask, P(yes) as stated (decisions), and the engine state
    (P consistent with the answer, as bench_eval builds it; 0.5 side 'no' when unanswered)."""

    def __init__(self, name: str, family: str):
        self.name, self.family = name, family
        self.ok, self.conf, self.ans, self.P = {}, {}, {}, {}


def from_dm(name: str, P: pd.DataFrame, ids: np.ndarray, atoms: list[str]) -> Decider | None:
    d = Decider(name, DM_FAM)
    for a in atoms:
        if a not in P.columns:
            return None
        p = P[a].reindex(ids).values.astype(float)
        if np.isnan(p).mean() > 1 - COVER:
            return None
        d.ok[a], d.conf[a], d.ans[a] = ~np.isnan(p), np.where(np.isnan(p), 0.5, p), (p >= 0.5).astype(int)
        d.P[a] = np.where(np.isnan(p), 0.5, p)
    return d


def from_answers(name: str, family: str, T: dict, T_engine: dict, ids: np.ndarray, atoms: list[str]) -> Decider | None:
    """T: (item_id, qid) -> (answer, P(yes)) over answered decisions (decisions); T_engine: the same with the
    engine's treatment of refusals (as no, P 0.5)."""
    d = Decider(name, family)
    sid = ids.astype(str)
    for a in atoms:
        ans = np.array([T.get((i, a), (np.nan, None))[0] for i in sid], float)
        if np.isnan(ans).mean() > 1 - COVER:
            return None
        conf = np.array([np.nan if (x := T.get((i, a), (None, None))[1]) is None else x for i in sid], float)
        d.ok[a], d.conf[a], d.ans[a] = ~np.isnan(ans), np.where(np.isnan(conf), 0.5, conf), np.nan_to_num(ans).astype(int)
        ea = np.array([T_engine.get((i, a), (np.nan, None))[0] for i in sid], float)
        ec = np.array([np.nan if (x := T_engine.get((i, a), (None, None))[1]) is None else x for i in sid], float)
        ec = np.where(np.isnan(ec), 0.5, ec)
        a01 = np.where(np.isnan(ea), 0, ea)
        d.P[a] = np.where(a01 == 1, np.maximum(ec, 0.5), np.minimum(ec, 0.5 - 1e-9))   # stats.llm_state
    return d


def read_jsonl_answers(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("answer") is not None:
                out[(str(r["item_id"]), r["qid"])] = (r["answer"], r.get("conf"))
    return out


def frontier_answers(base: Path, model: str, variant: str, suite: str, refusals: str) -> dict:
    from . import frontier_deciders as FD
    saved = FD.TAPES
    FD.TAPES = base
    try:
        return FD.load_frontier(model, variant, suite, refusals)
    finally:
        FD.TAPES = saved


def dm_frame(dirs: list[Path]) -> pd.DataFrame | None:
    files = [f for d in dirs for f in d.glob("shard-*.parquet")]
    if not files:
        return None
    d = pd.concat([pd.read_parquet(f, columns=["item_id", "qid", "p", "error"]) for f in files])
    d = d[d.error.isna()].drop_duplicates(["item_id", "qid"], keep="last")
    d["item_id"] = d.item_id.astype(np.int64)
    return d.pivot(index="item_id", columns="qid", values="p")


class Set:
    """Items, gold, text reference and deciders of one set (S or the slice) and one atom version."""

    def __init__(self, name: str, version: str):
        self.name, self.version = name, version
        self.atoms = list(V1_ATOMS if version == "v1" else V11_ATOMS)
        self.deciders: dict[str, Decider] = {}
        self.text, self.amb = {}, {}
        self.received = None
        if name == "S":
            self._load_s()
        else:
            self._load_pc()
        self.pos = pd.Series(np.arange(len(self.ids)), index=self.ids)

    # ---------------------------------------------------------------- tier S
    def _load_s(self) -> None:
        from .bench_v11 import RAW_V1, OUT as V11OUT, V11_DB, load_llm as load_v11
        con = duckdb.connect(str(V11_DB), read_only=True)
        df = con.execute(f"SELECT cid, {', '.join('g_' + a for a in self.atoms)} FROM complaint JOIN tier_s USING (vid) "
                         f"ORDER BY cid").df()
        con.close()
        self.ids = df.cid.values.astype(np.int64)
        self.gold = {a: df[f"g_{a}"].astype(int).values for a in self.atoms}
        dirs = lambda m: [RAW_V1 / "nhtsa_s_atoms" / m / "packed",  # noqa: E731
                          V11OUT / "raw" / "nhtsa_s_v11_components" / m / "packed"]
        for m in DMS:
            P = dm_frame(dirs(m))
            d = from_dm(m, P, self.ids, self.atoms) if P is not None else None
            if d:
                self.deciders[m] = d
        from .llm import load as load_v1
        for m in SHORT:
            for v in ["zero", "few", "logprob"]:
                if self.version == "v1":
                    T = {k: x for k, x in load_v1(m, v, "nhtsa_s_atoms").items()}
                else:
                    T = load_v11(m, v, "s")
                d = from_answers(SHORT[m] + SUFFIX[v], FAMILY[v], T, T, self.ids, self.atoms)
                if d:
                    self.deciders[d.name] = d
        if self.version == "v1":
            for model, variant, name, fam in FRONTIER:
                T = frontier_answers(FRONT_S / "llm", model, variant, "nhtsa_s_atoms", "exclude")
                Te = frontier_answers(FRONT_S / "llm", model, variant, "nhtsa_s_atoms", "no")
                d = from_answers(name, fam, T, Te, self.ids, self.atoms)
                if d:
                    self.deciders[name] = d
        self._textref(FRONT_S / "text_reference_vehicles.parquet")

    # ---------------------------------------------------------------- the slice
    def _load_pc(self) -> None:
        con = duckdb.connect(str(DB), read_only=True)
        df = con.execute(f"SELECT cid, received, {', '.join('g_' + a for a in self.atoms)} FROM complaint "
                         f"JOIN tier_{TIER} USING (vid) ORDER BY cid").df()
        con.close()
        self.ids = df.cid.values.astype(np.int64)
        self.received = df.received.values
        self.gold = {a: df[f"g_{a}"].astype(int).values for a in self.atoms}
        for m in DMS:
            P = dm_frame([OUT / "raw" / SUITE7 / m / "packed", OUT / "raw" / SUITE_COMP / m / "packed"])
            d = from_dm(m, P, self.ids, self.atoms) if P is not None else None
            if d:
                self.deciders[m] = d
        for m, v in OPEN:
            T = read_jsonl_answers(OUT / "llm" / m / v / f"{SUITE_ALL}.jsonl")
            d = from_answers(SHORT[m] + SUFFIX[v], FAMILY[v], T, T, self.ids, self.atoms)
            if d:
                self.deciders[d.name] = d
        if self.version == "v1":
            for model, variant, name, fam in FRONTIER:
                T = frontier_answers(OUT / "frontier", model, variant, SUITE_ALL, "exclude")
                Te = frontier_answers(OUT / "frontier", model, variant, SUITE_ALL, "no")
                d = from_answers(name, fam, T, Te, self.ids, self.atoms)
                if d:
                    self.deciders[name] = d
        self._textref(OUT / "text_reference_vehicles_pc.parquet")

    def _textref(self, path: Path) -> None:
        if not path.exists():
            return
        T = pd.read_parquet(path, columns=["item_id", "atom", "value", "ambiguous", "gold_meta"])
        for a in self.atoms:
            if a not in FORM_ATOMS + V1_ATOMS:
                continue
            r = T[T.atom == a].set_index("item_id").reindex(self.ids.astype(str))
            if r.value.isna().any():
                log(f"  {self.name} {a}: {int(r.value.isna().sum())} decisions without a text reference; none used")
                self.text, self.amb = {}, {}
                return
            assert (r.gold_meta.astype(int).values == self.gold[a]).all(), f"{self.name} {a}: gold differs"
            self.text[a] = r.value.astype(int).values
            self.amb[a] = r.ambiguous.astype(bool).values


# ============================================================================================ per decision


def boot_weights(n: int, B: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = np.empty((B + 1, n))
    W[0] = 1
    for b in range(1, B + 1):
        W[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return W


def auc_vec(conf: np.ndarray, y: np.ndarray, W: np.ndarray, chunk: int = 250) -> np.ndarray:
    if len(set(y)) < 2:
        return np.full(len(W), np.nan)
    inv, U, yy = ST._auc_prep(conf, y)
    return np.concatenate([ST._auc_w(inv, U, yy, W[s:s + chunk]) for s in range(0, len(W), chunk)])


def per_decision(S: Set, W: np.ndarray, mask: np.ndarray | None, tag: str) -> tuple[list[dict], dict]:
    """Rows and bootstrap vectors (B+1) of accuracy and AUROC per decider and atom (and mean over atoms), against
    gold and against the text reference."""
    rows, vec = [], {}
    keep = np.ones(len(S.ids), bool) if mask is None else mask
    refs = [("gold", S.gold, None)] + ([("text", S.text, S.amb)] if S.text else [])
    for ref, Y, amb in refs:
        for name, d in S.deciders.items():
            per_auc, per_acc = [], []
            for a in S.atoms:
                if a not in Y:
                    continue
                ok = d.ok[a] & keep & (np.ones(len(keep), bool) if amb is None else ~amb[a])
                y = Y[a][ok]
                av = auc_vec(d.conf[a][ok], y, W[:, ok])
                corr = (d.ans[a][ok] == y).astype(float)
                acc = (W[:, ok] @ corr) / W[:, ok].sum(1)
                vec[(tag, ref, name, a, "auroc")], vec[(tag, ref, name, a, "acc")] = av, acc
                per_auc.append(av)
                per_acc.append(acc)
                rows.append({"set": tag, "version": S.version, "ref": ref, "decider": name, "family": d.family,
                             "atom": a, "n": int(ok.sum()), "positives": int(y.sum()),
                             **_ci3("auroc", av), **_ci3("acc", acc)})
            if per_auc:
                am, cm = np.mean(per_auc, 0), np.mean(per_acc, 0)
                vec[(tag, ref, name, "mean", "auroc")], vec[(tag, ref, name, "mean", "acc")] = am, cm
                rows.append({"set": tag, "version": S.version, "ref": ref, "decider": name, "family": d.family,
                             "atom": "mean", **_ci3("auroc", am), **_ci3("acc", cm)})
    return rows, vec


def _ci3(k: str, v: np.ndarray) -> dict:
    if np.isnan(v[0]):
        return {k: np.nan, f"{k}_lo": np.nan, f"{k}_hi": np.nan}
    p, lo, hi = ST.ci(v[~np.isnan(v)] if np.isnan(v[1:]).any() else v)
    return {k: p, f"{k}_lo": lo, f"{k}_hi": hi}


def decisions(sets: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, vec = [], {}
    for (name, version), S in sets.items():
        W = boot_weights(len(S.ids), NB_DEC, SEED + (0 if name == "S" else 1) + (10 if version == "v1.1" else 0))
        r, v = per_decision(S, W, None, f"{name}/{version}")
        rows += r
        vec.update(v)
        if name == "pc":
            m = np.asarray(S.received, dtype=str) >= STRICT
            r, v = per_decision(S, W, m, f"pc-strict/{version}")
            rows += r
            vec.update(v)
    D = pd.DataFrame(rows)
    # slice minus S, per decider, atom and reference (independent bootstraps)
    diffs = []
    for (tag, ref, name, a, met), v in vec.items():
        if not tag.startswith("pc"):
            continue
        version = tag.split("/")[1]
        s = vec.get((f"S/{version}", ref, name, a, met))
        if s is None:
            continue
        d = v - s
        p, lo, hi = ST.ci(d)
        diffs.append({"set": tag, "version": version, "ref": ref, "decider": name, "atom": a, "metric": met,
                      "S": s[0], "slice": v[0], "diff": p, "lo": lo, "hi": hi})
    Dd = pd.DataFrame(diffs)
    # best decision model minus best LLM (mean AUROC over the version's atoms), matched LLM pool
    gaps = []
    for version in ["v1", "v1.1"]:
        for ref in ["gold", "text"]:
            for pool_name, fams in [("all LLMs", LLM_FAMS), ("open LLMs", OPEN_FAMS), ("frontier LLMs", FRONT_FAMS)]:
                g = {}
                for tag in ["S", "pc", "pc-strict"]:
                    key = f"{tag}/{version}"
                    have = {n for (t, r, n, a, m) in vec if t == key and r == ref and a == "mean" and m == "auroc"}
                    other = {n for (t, r, n, a, m) in vec if t == ("pc/" if tag == "S" else "S/") + version
                             and r == ref and a == "mean" and m == "auroc"}
                    fam = D.drop_duplicates("decider").set_index("decider").family
                    dms = [n for n in have if fam[n] == DM_FAM]
                    lls = [n for n in have & other if fam[n] in fams]
                    if not dms or not lls:
                        continue
                    get = lambda n: vec[(key, ref, n, "mean", "auroc")]  # noqa: E731
                    dm, ll = max(dms, key=lambda n: get(n)[0]), max(lls, key=lambda n: get(n)[0])
                    g[tag] = get(dm) - get(ll)
                    p, lo, hi = ST.ci(g[tag])
                    gaps.append({"version": version, "ref": ref, "pool": pool_name, "set": tag, "dm": dm, "llm": ll,
                                 "dm_auroc": get(dm)[0], "llm_auroc": get(ll)[0], "gap": p, "lo": lo, "hi": hi})
                for tag in ["pc", "pc-strict"]:
                    if tag in g and "S" in g:
                        p, lo, hi = ST.ci(g[tag] - g["S"])
                        gaps.append({"version": version, "ref": ref, "pool": pool_name, "set": f"{tag} minus S",
                                     "gap": p, "lo": lo, "hi": hi})
    return D, Dd, pd.DataFrame(gaps)


# ============================================================================================ Table 6 analogue


class Items:
    def __init__(self, ids: np.ndarray):
        self.ids = ids
        self.pos = pd.Series(np.arange(len(ids)), index=ids)


def compiled(S: Set):
    from .bench_eval import Compiled
    if S.name == "S":
        from . import bench_v11 as bv
        from .bench_queries import BENCH, generate as gen_v1
        insts = gen_v1("vehicles", "s") if S.version == "v1" else bv.generate("s")
        db = BENCH / "nhtsa.duckdb"
    else:
        insts = [x for x in generate() if x.params["version"] == S.version]
        db = DB
    con = duckdb.connect(str(db), read_only=True)
    comp = [Compiled(x, con.execute(x.lineage_sql()).df(), Items(S.ids)) for x in insts]
    con.close()
    return comp


def _rng(name: str, k: int, tag: str) -> np.random.Generator:
    return np.random.default_rng([SEED, k, zlib.crc32(f"{tag}|{name}".encode())])


def run_table6(S: Set, configs: list[str], K: int, engines: list[str] | None = None) -> pd.DataFrame:
    """Per-instance results of every engine of the set: (config = label reference = scored reference, engine,
    rule, draw, qid) -> (num, den); resumable per (version, config) file."""
    INST.mkdir(parents=True, exist_ok=True)
    comp = compiled(S)
    tmpl = np.array([c.inst.template for c in comp])
    qid = np.array([c.inst.qid for c in comp])
    out = []
    for cfg in configs:
        Y = S.gold if cfg == "gold" else S.text
        if not Y or any(a not in Y for a in S.atoms):
            continue
        f = INST / f"{S.name}_{S.version}_{cfg}.parquet"
        old = pd.read_parquet(f) if f.exists() else None
        if old is not None and old.draw.max() + 1 < K:
            old = None                                       # fewer draws than asked: recompute
        yfp = zlib.crc32(b"".join(np.ascontiguousarray(Y[a], dtype=np.int8).tobytes() for a in S.atoms))
        fps = {name: str(zlib.crc32(b"".join(np.ascontiguousarray(d.P[a], dtype=float).tobytes() for a in S.atoms),
                                    yfp) + K) for name, d in S.deciders.items()}
        if old is not None and "fp" in old.columns:      # recompute engines whose decisions or reference changed
            stale = {e for e, f in old.groupby("engine").fp.first().items() if fps.get(e) != f}
            old = old[~old.engine.isin(stale)] if stale else old
        elif old is not None:
            old = None
        done = set(old.engine) if old is not None else set()
        Yf = {a: Y[a].astype(float) for a in S.atoms}
        R = [c.ref(Yf) for c in comp]
        den = np.array([float(r.sum()) if c.kind in ("set", "having") else 1.0 for c, r in zip(comp, R)])
        parts = [old] if old is not None else []
        t0 = time.time()
        for name, d in S.deciders.items():
            if name in done or (engines and name not in engines):
                continue
            for k in range(K):
                rng = _rng(name, k, f"{S.name}/{S.version}")
                Q = {}
                for a in S.atoms:
                    idx, w = M._sample(d.P[a], LABELS, rng, stratified=True)
                    q = M.fit_map(d.P[a], Y[a], idx, w, "platt")
                    q[idx] = Y[a][idx]
                    Q[a] = q
                rules = {"tuned": (Q, "tuned"), "prob": (Q, "prob")}
                if k == 0:
                    rules["as-is"] = (d.P, "hard")
                for rule, (St, how) in rules.items():
                    num = np.array([c.score(c.answer(St, how), r)[0] for c, r in zip(comp, R)])
                    parts.append(pd.DataFrame({"domain": "vehicles", "set": S.name, "version": S.version,
                                               "config": cfg, "score": cfg, "engine": name, "family": d.family,
                                               "rule": rule, "draw": k, "qid": qid, "template": tmpl, "num": num,
                                               "den": den, "fp": fps[name]}))
            log(f"  table6 {S.name} {S.version} {cfg} {name} ({time.time() - t0:.0f}s)")
            pd.concat(parts, ignore_index=True).to_parquet(f, index=False)
        X = pd.concat(parts, ignore_index=True) if parts else None
        if X is not None:
            out.append(X[X.engine.isin(S.deciders)])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def s_v1_inst(cfg: str) -> pd.DataFrame | None:
    """Tier S, v1: the per-instance results of decide/textref_eval (25 draws), config = score = cfg."""
    f = TEXTREF_S / f"{cfg}_vehicles.parquet"
    if not f.exists():
        return None
    X = pd.read_parquet(f)
    X = X[(X.score == cfg) & X.family.isin([DM_FAM] + LLM_FAMS)].copy()
    X["set"], X["version"] = "S", "v1"
    return X


def cells(X: pd.DataFrame, engines: set, templates: list[str] | None = None):
    from .textref_eval import TCells
    Y = X[X.engine.isin(engines)]
    if templates:
        Y = Y[Y.template.isin(templates)]
    return TCells(Y)


def table6_compare(XS: pd.DataFrame, XP: pd.DataFrame, version: str, cfg: str, subset: str,
                   templates: list[str] | None) -> tuple[list[dict], list[dict], list[dict]]:
    """Engine errors on both sets (matched engines), best DM minus best LLM per set and pool, and the change."""
    from .textref_eval import compare, engine_table
    rows, gaps, temps = [], [], []
    common = set(XS.engine) & set(XP.engine)
    vecs = {}
    for name, X, seed in [("S", XS, ST.SEED), ("pc", XP, ST.SEED + 7)]:
        C = cells(X, common, templates)
        bt = ST.Boot(C.tidx, C.R, ST.NB, seed)
        tag = {"version": version, "config": cfg, "templates": subset, "set": name, "draws": C.R,
               "instances": len(C.tidx)}
        T, vec = engine_table(C, bt, tag)
        rows += T.to_dict("records")
        vecs[name] = (vec, C)
        # per-template errors of every engine (held-out rule arrays)
        from .textref_eval import loo_arrays
        for e in vec:
            num, den, _, _ = loo_arrays(C, e)
            te = ST.template_err(num, den, C.tidx)
            for t, v in zip(C.templates, te):
                temps.append({**tag, "engine": e, "family": C.family[e], "template": t, "err": v})
    for pool, fams in [("all LLMs", LLM_FAMS), ("open LLMs", OPEN_FAMS), ("frontier LLMs", FRONT_FAMS)]:
        g = {}
        for name in ["S", "pc"]:
            vec, C = vecs[name]
            dm = min((e for e in vec if vec[e]["family"] == DM_FAM), key=lambda e: vec[e]["v"][0], default=None)
            ll = min((e for e in vec if vec[e]["family"] in fams), key=lambda e: vec[e]["v"][0], default=None)
            if not dm or not ll:
                continue
            c = compare(vec, dm, ll, C, {"version": version, "config": cfg, "templates": subset, "pool": pool,
                                         "set": name})
            gaps.append(c)
            g[name] = vec[dm]["v"] - vec[ll]["v"]
            g[name + "_rel"] = 1 - vec[dm]["v"] / vec[ll]["v"]
        if "S" in g and "pc" in g:
            p, lo, hi = ST.ci(g["pc"] - g["S"])
            r, rlo, rhi = ST.ci(g["pc_rel"] - g["S_rel"])
            gaps.append({"version": version, "config": cfg, "templates": subset, "pool": pool,
                         "set": "pc minus S", "diff": p, "diff_lo": lo, "diff_hi": hi,
                         "gain": r, "gain_lo": rlo, "gain_hi": rhi})
    return rows, gaps, temps


STRUCT_TEMPLATES = ["T0", "T1", "T5", "T6"]     # answers are complaints, makes or components, not vehicles


def table6(sets: dict, K: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, gaps, temps = [], [], []
    for version in ["v1", "v1.1"]:
        S, P = sets[("S", version)], sets[("pc", version)]
        cfgs = ["gold", "text"] if version == "v1" else ["gold"]
        XPall = run_table6(P, cfgs, K)
        XSall = None if version == "v1" else run_table6(S, cfgs, K)
        for cfg in cfgs:
            XP = XPall[XPall.config == cfg] if len(XPall) else XPall
            XS = s_v1_inst(cfg) if version == "v1" else XSall[XSall.config == cfg]
            if XS is None or not len(XP) or not len(XS):
                continue
            for subset, tl in [("all", None), ("complaint/make-level (T0 T1 T5 T6)", STRUCT_TEMPLATES)]:
                r, g, t = table6_compare(XS, XP, version, cfg, subset, tl)
                rows += r
                gaps += g
                temps += t
    return pd.DataFrame(rows), pd.DataFrame(gaps), pd.DataFrame(temps)


# ============================================================================================ report


def md(df: pd.DataFrame, digits: int = 3) -> str:
    return ST.md(df, digits)


def _f(x, d=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _ci(p, lo, hi, d=3, sign=False):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    s = "+" if sign else ""
    return f"{p:{s}.{d}f} [{lo:{s}.{d}f}, {hi:{s}.{d}f}]"


def report(D: pd.DataFrame, Dd: pd.DataFrame, G: pd.DataFrame, T6: pd.DataFrame, T6g: pd.DataFrame,
           T6t: pd.DataFrame) -> str:
    sv = pd.read_csv(OUT / "survey.csv")
    man = json.loads((OUT.parents[2] / "data" / "rev1" / "postcutoff" / "manifest.json").read_text())
    L = ["# Post-cutoff slice: contamination check (generated by `python -m decide.postcutoff eval`)", "",
         f"Slice: complaints received {man['received_from']}..{man['received_max']} (after every model's release; "
         f"`cutoffs.csv`), {man['tier_complaints']} complaints, {man['tier_vehicles']} vehicles; tier S: 5,968 "
         f"complaints received 2020-2024. Robustness subset `pc-strict`: received on or after {STRICT}.", ""]
    pv = sv[sv.what.str.startswith("positives")].pivot_table(index="what", columns="set", values="value",
                                                             aggfunc="first")
    L += ["## Positives per atom", "", md(pv.astype(int).reset_index()), ""]
    # per-decision AUROC and accuracy, mean over atoms
    for ref, met in [("gold", "auroc"), ("text", "auroc"), ("gold", "acc"), ("text", "acc")]:
        x = D[(D.ref == ref) & (D.atom == "mean")]
        if not len(x):
            continue
        what = "AUROC" if met == "auroc" else "accuracy (own yes/no)"
        note = " (text: police and medical only for v1.1; ambiguous decisions left out)" if ref == "text" else ""
        L += [f"## Per-decision {what}, mean over atoms, against {ref}{note} (95% bootstrap over complaints)", ""]
        rows = []
        for (version, name), g in x.groupby(["version", "decider"], sort=False):
            r = {"version": version, "decider": name, "family": g.family.iloc[0]}
            for tag in ["S", "pc", "pc-strict"]:
                y = g[g.set == f"{tag}/{version}"]
                r[tag] = _ci(y[met].iloc[0], y[met + "_lo"].iloc[0], y[met + "_hi"].iloc[0]) if len(y) else "—"
            dd = Dd[(Dd.ref == ref) & (Dd.decider == name) & (Dd.atom == "mean") & (Dd.metric == met)
                    & (Dd.set == f"pc/{version}")]
            r["pc minus S"] = _ci(dd["diff"].iloc[0], dd.lo.iloc[0], dd.hi.iloc[0], sign=True) if len(dd) else "—"
            rows.append(r)
        L += [md(pd.DataFrame(rows)), ""]
        if met == "acc":
            continue
        a = Dd[(Dd.ref == ref) & (Dd.metric == "auroc") & (Dd.atom != "mean") & (Dd.set.str.startswith("pc/"))]
        if len(a):
            P = a.assign(cell=[_ci(p, l, h, sign=True) for p, l, h in zip(a["diff"], a.lo, a.hi)]) \
                .pivot_table(index=["version", "decider"], columns="atom", values="cell", aggfunc="first")
            L += [f"Per atom, slice minus S (AUROC against {ref}):", "", md(P.reset_index()), ""]
    if len(G):
        L += ["## Best decision model minus best LLM, mean per-decision AUROC (matched LLM pool)", ""]
        g = G.copy()
        g["value"] = [_ci(p, l, h, sign=True) for p, l, h in zip(g.gap, g.lo, g.hi)]
        L += [md(g[["version", "ref", "pool", "set", "dm", "llm", "dm_auroc", "llm_auroc", "value"]]), ""]
    if len(T6g):
        L += ["## Table 6 analogue: best decision model minus best LLM, answer error (held-out rule, 200 labels)", ""]
        g = T6g.copy()
        g["gap"] = [_ci(p, l, h, sign=True) for p, l, h in zip(g["diff"], g.diff_lo, g.diff_hi)]
        g["relative gain"] = [_ci(p, l, h) if p == p else "—" for p, l, h in zip(g.gain, g.gain_lo, g.gain_hi)]
        g["win rate"] = [_ci(p, l, h) if p == p else "—" for p, l, h in
                         zip(g.get("win_rate", np.nan), g.get("win_lo", np.nan), g.get("win_hi", np.nan))]
        cols = ["version", "config", "templates", "pool", "set", "a", "b", "a_err", "b_err", "gap", "relative gain",
                "win rate"]
        L += [md(g[[c for c in cols if c in g.columns]]), ""]
    if len(T6):
        x = T6[T6.templates == "all"]
        P = x.assign(cell=[_ci(p, l, h) for p, l, h in zip(x.err, x.lo, x.hi)]) \
            .pivot_table(index=["version", "config", "engine"], columns="set", values="cell", aggfunc="first")
        L += ["## Table 6 analogue, every matched engine (error averaged over templates)", "", md(P.reset_index()), ""]
    if len(T6t) and len(T6g):
        x = T6t[(T6t.templates == "all") & (T6t.config == "gold")]
        best = T6g[(T6g.templates == "all") & (T6g.config == "gold") & (T6g.pool == "all LLMs")
                   & T6g.set.isin(["S", "pc"])]
        keep = set(best.a) | set(best.b)
        x = x[x.engine.isin(keep)]
        if len(x):
            P = x.pivot_table(index=["version", "template"], columns=["set", "engine"], values="err")
            P.columns = [f"{s}:{e}" for s, e in P.columns]
            L += ["## Per template, against gold: the best DM and best LLM of each set", "", md(P.reset_index()), ""]
    return "\n".join(L)


def run_all(K: int = 25) -> None:
    t0 = time.time()
    sets = {}
    for name in ["S", "pc"]:
        for version in ["v1", "v1.1"]:
            S = Set(name, version)
            sets[(name, version)] = S
            log(f"{name} {version}: {len(S.ids)} items; deciders {list(S.deciders)}; text reference "
                f"{sorted(S.text)}")
    D, Dd, G = decisions(sets)
    D.to_csv(OUT / "decisions_s_vs_pc.csv", index=False)
    Dd.to_csv(OUT / "decisions_diff.csv", index=False)
    G.to_csv(OUT / "decisions_gap.csv", index=False)
    log(f"per-decision metrics done ({time.time() - t0:.0f}s)")
    T6, T6g, T6t = table6(sets, K)
    T6.to_csv(OUT / "table6_engines.csv", index=False)
    T6g.to_csv(OUT / "table6_gaps.csv", index=False)
    T6t.to_csv(OUT / "table6_templates.csv", index=False)
    log(f"Table 6 done ({time.time() - t0:.0f}s)")
    text = report(D, Dd, G, T6, T6g, T6t)
    (OUT / "summary.md").write_text(text + "\n")
    print(text)
