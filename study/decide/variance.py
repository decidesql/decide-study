"""Run-to-run variance of the open LLM deciders.

The LLM decisions of DecideBench S were recorded once, at temperature 0 (decide/llm.py). This module asks the same
LLMs the same questions again, with the same prompts, on a stratified subset of each domain's decisions, and measures
how often the answer or the stated confidence changes and what that does to answer error.

    python -m decide.variance subset                                   # draw the subsets (once; fixed seed)
    python -m decide.variance run --llm gpt-oss-120b --rep 1   # one rerun of one LLM over every domain
    python -m decide.variance analyze                                  # flip rates and the effect on answer error

Subset: per domain about 3,000 decisions, split equally over the domain's atoms. Within an atom, decisions are
split into two strata by the original verbal answers of the three verbal LLMs: `unsettled` (the three disagree, or
one of them is less than 90% sure) and `settled` (the rest); half the atom's budget is drawn from each stratum
(capped by its size), with inverse inclusion weights so that population rates can be estimated.

Reruns are written to results/rev1/stats/variance/raw/<llm>/<variant>/<suite>.rep<k>.jsonl, one line per decision,
with the number of attempts the reply needed (a reply that does not parse is retried, up to six attempts, exactly as
in decide/llm.py). The recorded caches of decide/llm.py are read, never written.

Answer error: the recorded run is r0. For each rerun r1, r2 a `mixed` tape replaces the subset's decisions by the
rerun's and keeps r0 elsewhere (an observed, but diluted, effect). An `imputed` full rerun also replaces every other
decision: a decision outside the subset takes the outcome (new answer and confidence) of a random subset decision of
the same atom, stratum, original answer and original confidence (hot-deck imputation), 20 times. Both are scored on
every DecideBench S instance with the same label draws as the recorded run, so only the LLM's answers change.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp
import numpy as np
import pandas as pd

from .llm import LLM, load as load_llm, parse, parse_logprobs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "stats" / "variance"
VERBAL = ["gpt-oss-120b", "llama-4-maverick-17b-128e-fp8", "mistral-large-3-675b-2512-fp4"]
SUITES_ATOMS = {"movies_s_reviews": ("movies", ["positive"]),
                "nhtsa_s_atoms": ("vehicles", ["fire", "crash", "injury", "towed"]),
                "products_s_reviews": ("products", ["positive", "negative"])}
PER_DOMAIN = 3000
SEED = 20261109


# ======================================================================================== subset


def _sure(conf: float, ans: int) -> float:
    return conf if ans == 1 else 1 - conf


def draw_subsets() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for suite, (dom, atoms) in SUITES_ATOMS.items():
        L = {m: load_llm(m, "zero", suite) for m in VERBAL}
        keys = sorted(set.intersection(*[set(k for k in x if k[1] in atoms) for x in L.values()]))
        per_atom = PER_DOMAIN // len(atoms)
        for a in atoms:
            ks = [k for k in keys if k[1] == a]
            ans = np.array([[L[m][k][0] for m in VERBAL] for k in ks])
            sure = np.array([[_sure(L[m][k][1] if L[m][k][1] is not None else 0.75, L[m][k][0]) for m in VERBAL]
                             for k in ks])
            unsettled = (ans.min(1) != ans.max(1)) | (sure.min(1) < 0.9 - 1e-9)
            for name, mask in [("unsettled", unsettled), ("settled", ~unsettled)]:
                pool = np.flatnonzero(mask)
                take = min(len(pool), per_atom // 2)
                if name == "settled":      # the settled stratum takes what the unsettled one could not fill
                    take = min(len(pool), per_atom - min(int(unsettled.sum()), per_atom // 2))
                pick = rng.choice(pool, size=take, replace=False)
                w = len(pool) / max(1, take)
                for i in pick:
                    rows.append({"suite": suite, "domain": dom, "item_id": ks[i][0], "qid": a, "stratum": name,
                                 "weight": w, "stratum_size": len(pool)})
    S = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "subset.csv", index=False)
    print(S.groupby(["domain", "qid", "stratum"]).agg(n=("item_id", "size"), N=("stratum_size", "first")).to_string())
    return S


def subsets() -> pd.DataFrame:
    f = OUT / "subset.csv"
    S = pd.read_csv(f, dtype={"item_id": str}) if f.exists() else draw_subsets()
    S["item_id"] = S.item_id.astype(str)
    return S


# ======================================================================================== reruns


def _lines(f: Path) -> list[dict]:
    """The JSON lines of a rerun file; a line cut short by an interrupted run is skipped."""
    out = []
    if f.exists():
        for line in f.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


class RerunLLM(LLM):
    """decide/llm.py's LLM with the same prompts and retries, writing to a rerun file instead of the recorded cache,
    and recording how many attempts each reply needed."""

    def __init__(self, suite, model: str, variant: str, rep: int, concurrency: int):
        super().__init__(suite, model, variant, concurrency)   # reads the recorded cache; never writes it
        self.path = OUT / "raw" / model / variant / f"{suite.name}.rep{rep}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        for r in _lines(self.path):
            self.cache[(r["item_id"], r["qid"])] = (r.get("answer"), r.get("conf"))

    async def _call(self, item_id: str, qid: str):
        body = {"model": self.model, "temperature": 0, "max_tokens": 4000, "messages": self.messages(item_id, qid)}
        if self.variant == "logprob":
            body.update({"max_tokens": 3, "logprobs": True, "top_logprobs": 10})
        ans, conf, reply, usage, attempts = None, None, "", {}, 0
        async with self.sem:
            t1 = time.time()
            for attempt in range(6):
                attempts = attempt + 1
                try:
                    async with self.session.post(self.endpoint, json=body,
                                                 headers={"Authorization": "Bearer " + self.key}) as r:
                        d = await r.json(content_type=None)
                    reply = d["choices"][0]["message"].get("content") or ""
                    usage = d.get("usage", {}) or {}
                    ans, conf = parse_logprobs(d["choices"][0]) if self.variant == "logprob" else parse(reply)
                    if ans is not None:
                        break
                except (aiohttp.ClientError, asyncio.TimeoutError, KeyError, TypeError, ValueError):
                    pass
                await asyncio.sleep(min(60, 2 ** attempt))
        self.calls += 1
        self.failed += ans is None
        with self.path.open("a") as f:
            f.write(json.dumps({"item_id": item_id, "qid": qid, "answer": ans, "conf": conf, "attempts": attempts,
                                "prompt_tokens": usage.get("prompt_tokens"),
                                "completion_tokens": usage.get("completion_tokens"),
                                "ms": int(1000 * (time.time() - t1))}) + "\n")
        return ans, conf


async def rerun(llm: str, variant: str, rep: int, concurrency: int, limit: int | None) -> None:
    from .tasks import SUITES
    S = subsets()
    for suite_name, (dom, _) in SUITES_ATOMS.items():
        x = S[S.suite == suite_name]
        if limit:
            x = x.head(limit)
        suite = SUITES[suite_name](10 ** 7)
        pairs = list(zip(x.item_id, x.qid))
        t0 = time.time()
        async with RerunLLM(suite, llm, variant, rep, concurrency) as m:
            todo = [p for p in pairs if not (p in m.cache and m.cache[p][0] is not None)]
            print(f"{llm} {variant} rep{rep} {suite_name}: {len(pairs)} pairs, {len(todo)} to ask", flush=True)
            async def progress():       # a sliding window: stragglers do not hold up the rest
                while True:
                    await asyncio.sleep(120)
                    print(f"  {m.calls}/{len(todo)} calls, {m.failed} unparsed, {time.time() - t0:.0f}s", flush=True)
            rep_task = asyncio.ensure_future(progress())
            await m.ask(todo)
            rep_task.cancel()
            print(f"  done: {m.calls}/{len(todo)} calls, {m.failed} unparsed, {time.time() - t0:.0f}s", flush=True)


# ======================================================================================== analysis


def load_rerun(llm: str, variant: str, suite: str, rep: int) -> dict:
    out = {}
    for r in _lines(OUT / "raw" / llm / variant / f"{suite}.rep{rep}.jsonl"):
        if r.get("answer") is not None:
            out[(r["item_id"], r["qid"])] = (r["answer"], r.get("conf"), r.get("attempts", 1))
    return out


def attempts_table(llms: list[str], variant: str) -> pd.DataFrame:
    rows = []
    for llm in llms:
        for suite in SUITES_ATOMS:
            for rep in (1, 2):
                f = OUT / "raw" / llm / variant / f"{suite}.rep{rep}.jsonl"
                if not f.exists():
                    continue
                d = pd.DataFrame(_lines(f))
                rows.append({"llm": llm, "variant": variant, "suite": suite, "rep": rep, "calls": len(d),
                             "unparsed": int(d.answer.isna().sum()),
                             "retried": float((d.attempts > 1).mean()), "mean_attempts": float(d.attempts.mean()),
                             "median_ms": float(d.ms.median()),
                             "out_tokens": float(d.completion_tokens.dropna().mean()) if d.completion_tokens.notna().any() else np.nan})
    return pd.DataFrame(rows)


def flip_table(llms: list[str], variant: str) -> pd.DataFrame:
    """Per LLM, domain, atom and stratum: the share of decisions whose answer differs between two runs (r0 vs r1,
    r0 vs r2, r1 vs r2), the share whose verbal confidence changes, and the mean |change| of P(yes); population
    estimates use the inverse inclusion weights."""
    S = subsets()
    rows = []
    for llm in llms:
        for suite, (dom, atoms) in SUITES_ATOMS.items():
            r0 = load_llm(llm, variant, suite)
            r = {k: load_rerun(llm, variant, suite, k) for k in (1, 2)}
            x = S[S.suite == suite]
            for (a, st), g in list(x.groupby(["qid", "stratum"])) + [((q, "all"), x[x.qid == q]) for q in atoms] + \
                    [(("all", "all"), x)]:
                keys = list(zip(g.item_id, g.qid))
                w = g.weight.values
                runs = []
                for k in (0, 1, 2):
                    src = r0 if k == 0 else r[k]
                    runs.append(np.array([[src[kk][0], src[kk][1] if src[kk][1] is not None else np.nan]
                                          if kk in src else [np.nan, np.nan] for kk in keys], float))
                for (i, j) in [(0, 1), (0, 2), (1, 2)]:
                    ok = ~np.isnan(runs[i][:, 0]) & ~np.isnan(runs[j][:, 0])
                    if ok.sum() == 0:
                        continue
                    ww = w[ok]
                    flip = runs[i][ok, 0] != runs[j][ok, 0]
                    dp = np.abs(runs[i][ok, 1] - runs[j][ok, 1])
                    rows.append({"llm": llm, "variant": variant, "domain": dom, "atom": a, "stratum": st,
                                 "pair": f"r{i}-r{j}", "n": int(ok.sum()),
                                 "flip": float(np.average(flip, weights=ww)),
                                 "flip_unweighted": float(flip.mean()),
                                 "conf_change": float(np.average(dp > 1e-9, weights=ww)),
                                 "mean_abs_dp": float(np.average(dp, weights=ww))})
    return pd.DataFrame(rows)


_VERBAL: dict = {}


def _verbal(suite: str) -> dict:
    if suite not in _VERBAL:
        _VERBAL[suite] = {m: load_llm(m, "zero", suite) for m in VERBAL}
    return _VERBAL[suite]


BINS = np.array([0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98])


def _ckey(c, variant: str):
    """Donor key of an original P(yes): the stated value for verbal confidences (a few distinct values), a bin
    for token probabilities (continuous)."""
    c = 0.5 if c is None else c
    return int(np.digitize(c, BINS)) if variant == "logprob" else round(c, 3)


def _impute(r0: dict, rr: dict, S: pd.DataFrame, suite: str, atoms: list[str], ids: np.ndarray, rng,
            variant: str = "zero") -> dict:
    """A full rerun tape: subset decisions take the rerun; every other decision takes the change observed on a
    random subset decision of the same atom, stratum, original answer and original confidence (or, if none, of the
    same atom, stratum and original answer). Returns {(item_id, qid): (answer, conf)}."""
    x = S[S.suite == suite]
    st = dict(zip(zip(x.item_id, x.qid), x.stratum))
    out = dict(r0)
    # strata of every decision of the domain (recomputed exactly as in draw_subsets)
    L = _verbal(suite)
    donors: dict = {}
    for k, s in st.items():
        if k in rr and k in r0:
            a0, c0 = r0[k]
            donors.setdefault((k[1], s, a0, _ckey(c0, variant)), []).append(rr[k][:2])
            donors.setdefault((k[1], s, a0), []).append(rr[k][:2])
    for a in atoms:
        for i in ids:
            k = (str(i), a)
            if k not in r0:
                continue
            if k in st:
                if k in rr:
                    out[k] = rr[k][:2]
                continue
            v = [L[m].get(k) for m in VERBAL]
            if any(z is None for z in v):
                s = "unsettled"
            else:
                ans = [z[0] for z in v]
                sure = [_sure(z[1] if z[1] is not None else 0.75, z[0]) for z in v]
                s = "unsettled" if (min(ans) != max(ans) or min(sure) < 0.9 - 1e-9) else "settled"
            a0, c0 = r0[k]
            pool = donors.get((a, s, a0, _ckey(c0, variant))) or donors.get((a, s, a0))
            if pool:
                out[k] = pool[rng.integers(len(pool))]
    return out


def answer_effect(llms: list[str], variant: str, sims: int, reps: int) -> pd.DataFrame:
    """Answer error (DecideBench S, against gold) of each LLM engine under r0, mixed r1/r2 and imputed full reruns,
    as-is and with the engine's rules on the same label draws."""
    from . import stats as ST
    S = subsets()
    rows = []
    for suite, (dom, atoms) in SUITES_ATOMS.items():
        B = ST.Bench(dom)
        for llm in llms:
            r0 = load_llm(llm, variant, suite)
            tapes = {"r0": r0}
            n_sub = int((S.suite == suite).sum())
            for k in (1, 2):
                rr = load_rerun(llm, variant, suite, k)
                if len(rr) < 0.98 * n_sub:          # a rerun still in progress is left out of the answer effect
                    continue
                mixed = dict(r0)
                for kk, v in rr.items():
                    mixed[kk] = v[:2]
                tapes[f"mixed-r{k}"] = mixed
                rng = np.random.default_rng(SEED + k)
                for s in range(sims):
                    tapes[f"imputed-r{k}-{s}"] = _impute(r0, rr, S, suite, atoms, B.data.ids, rng, variant)
            strata = ST.llm_state(B.data, r0)[0]       # the same labeled events for every tape
            for name, T in tapes.items():
                P, A = ST.llm_state(B.data, T)
                for rule, err in B.engine_errors(P, A, reps=reps, strata=strata).items():
                    rows.append({"domain": dom, "llm": llm, "variant": variant, "tape": name, "rule": rule,
                                 "err": err})
            print(f"  {dom} {llm}: {len(tapes)} tapes", flush=True)
    return pd.DataFrame(rows)


def analyze(llms: list[str], variant: str, sims: int, reps: int) -> None:
    A = attempts_table(llms, variant)
    A.to_csv(OUT / f"attempts_{variant}.csv", index=False)
    F = flip_table(llms, variant)
    F.to_csv(OUT / f"flips_{variant}.csv", index=False)
    pd.set_option("display.width", 220)
    print(A.round(3).to_string(index=False))
    print(F[(F.atom == "all") & (F.stratum == "all")].round(4).to_string(index=False))
    E = answer_effect(llms, variant, sims, reps)
    E.to_csv(OUT / f"answer_effect_{variant}.csv", index=False)
    E["kind"] = E.tape.str.extract(r"^(r0|mixed|imputed)")[0]
    r0 = E[E.kind == "r0"].set_index(["domain", "llm", "rule"]).err.rename("r0")
    S_ = E[E.kind != "r0"].groupby(["domain", "llm", "rule", "kind"]).err.agg(["mean", "std", "min", "max"])
    S_ = S_.unstack("kind")
    S_.columns = [f"{k}_{s}" for s, k in S_.columns]
    S_ = S_.join(r0).reset_index()
    for k in ["mixed", "imputed"]:
        if f"{k}_mean" in S_:
            S_[f"{k}_max_abs_change"] = np.maximum((S_[f"{k}_max"] - S_.r0).abs(), (S_[f"{k}_min"] - S_.r0).abs())
    S_.to_csv(OUT / f"answer_effect_summary_{variant}.csv", index=False)
    print(S_.round(4).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["subset", "run", "analyze"])
    ap.add_argument("--llm", nargs="+", default=VERBAL)
    ap.add_argument("--variant", default="zero")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sims", type=int, default=20)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    if args.cmd == "subset":
        draw_subsets()
    elif args.cmd == "run":
        for llm in args.llm:
            asyncio.run(rerun(llm, args.variant, args.rep, args.concurrency, args.limit))
    else:
        analyze(args.llm, args.variant, args.sims, args.reps)


if __name__ == "__main__":
    main()
