"""Frontier LLMs as deciders on every tier-S decision of the seven DecideBench atoms, with the protocol and prompts
of the open-weight LLM engines (decide/llm.py): one call per decision, zero-shot, the question and the text,
temperature 0, and

    zero     llm.SYSTEM; the reply ends with FINAL: YES|NO and CONFIDENCE 50-100, parsed by llm.parse
    logprob  llm.LOGPROB_SYSTEM; a one-word answer, max_tokens 3, P(yes) from the first token's top log-probabilities
             (llm.parse_logprobs); only for models whose API returns logprobs

The calls differ from llm.py only in transport (decide/frontier.py: cache, ledger, budget), in reasoning set as low
as the model allows (Gemini 2.5 Flash: thinking off), and in max_tokens 1000 instead of 4000 for `zero`. For
models that return logprobs, `zero` calls also ask for them; this does not change the generated reply, and the
probability of the answer token after "FINAL:" is stored as `p_final` (a by-product, not the logprob variant).

Tapes have the format of results/llm/<llm>/<variant>/<suite>.jsonl, under results/rev1/frontier/llm/, so
llm.load and the evaluation code read them once pointed there (see REPORT.md).

    python -m decide.frontier_deciders --model gemini-2.5-flash --variant zero --items pilot
    python -m decide.frontier_deciders --model gpt-4.1 --variant zero --items all
    python -m decide.frontier_deciders --report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .frontier import OUT as FOUT, Budget, BudgetExceeded, Frontier, Spec, check_batch, is_refusal, safe, spec_for, vendor
from .llm import LOGPROB_SYSTEM, SYSTEM, parse, parse_logprobs
from .tasks import SUITES

TAPES = FOUT / "llm"
SUITE_ATOMS = {"nhtsa_s_atoms": ["fire", "crash", "injury", "towed"],
               "movies_s_reviews": ["positive"],
               "products_s_reviews": ["positive", "negative"]}
DOMAIN = {"nhtsa_s_atoms": "vehicles", "movies_s_reviews": "movies", "products_s_reviews": "products"}
PILOT_SEED, PILOT_N = 20261111, 50
LOGPROB_MODELS = ("gpt-4.1", "gemini-2.5-flash", "gemini-2.5-flash")


def decider_spec(model: str, variant: str) -> Spec:
    s = spec_for(model)
    p = dict(s.params)
    p["temperature"] = 0
    if model.split("/")[-1].startswith("gpt-4"):
        p.pop("reasoning_effort", None)
    return Spec(model, p, anthropic_cache=False)


def msgs(variant: str, question: str, text: str) -> list[dict]:
    return [{"role": "system", "content": LOGPROB_SYSTEM if variant == "logprob" else SYSTEM},
            {"role": "user", "content": f"Question: {question}\n\nText:\n{text}"}]


def p_final(logprobs: dict | None) -> float | None:
    """P(YES) at the answer token after 'FINAL:', renormalized over YES and NO, from a zero-variant reply."""
    toks = (logprobs or {}).get("content") or []
    seen = ""
    for t in toks:
        if seen.rstrip().upper().endswith("FINAL:") or seen.rstrip().upper().endswith("FINAL: **"):
            yes = no = 0.0
            for c in t.get("top_logprobs") or []:
                w = c["token"].strip().strip("*").strip().upper()
                if w in ("YES", "Y"):
                    yes += float(np.exp(c["logprob"]))
                elif w in ("NO", "N"):
                    no += float(np.exp(c["logprob"]))
            if yes + no > 0:
                return yes / (yes + no)
        seen += t.get("token", "")
    return None


def tape_path(model: str, variant: str, suite: str) -> Path:
    return TAPES / safe(model) / variant / f"{suite}.jsonl"


def read_tape(model: str, variant: str, suite: str, with_refusals: bool = False) -> dict:
    """(item_id, qid) -> the last answered line; with_refusals also keeps lines the provider refused."""
    out, p = {}, tape_path(model, variant, suite)
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r.get("answer") is not None or (with_refusals and r.get("refused")):
                out[(r["item_id"], r["qid"])] = r
    return out


SUBSET_SEED, SUBSET_PER_CLASS = 20261112, 400


def pairs_for(suite: str, which: str, S) -> list[tuple[str, str]]:
    """all: every decision; pilot: 50 items with all their atoms; subset: per atom, up to 400 decisions with
    metadata gold yes and 400 with gold no, drawn at random (seed SUBSET_SEED), 4,929 decisions in all; used
    to compare the one-word logprob prompt with p_final of the zero-shot calls on the same decisions."""
    ids = S.items.item_id.astype(str).tolist()
    if which == "pilot":
        ids = sorted(np.random.default_rng(PILOT_SEED).choice(ids, size=PILOT_N, replace=False))
    if which == "subset":
        rng, out = np.random.default_rng(SUBSET_SEED), []
        for q in SUITE_ATOMS[suite]:
            for c in (1, 0):
                pool = [i for i in ids if S.gold[(i, q)] == c]
                out += [(str(i), q) for i in sorted(rng.choice(pool, size=min(SUBSET_PER_CLASS, len(pool)),
                                                                replace=False))]
        return out
    return [(i, q) for q in SUITE_ATOMS[suite] for i in ids]


def projected_per_decision(model: str, variant: str) -> float | None:
    c = []
    for suite in SUITE_ATOMS:
        p = tape_path(model, variant, suite)
        if p.exists():
            c += [r["cost"] for r in map(json.loads, p.read_text().splitlines())
                  if r.get("cost") and not r.get("from_cache")]
    return float(np.mean(c)) if len(c) >= 50 else None


async def run(model: str, variant: str, which: str, alloc: str, concurrency: int, suites: list[str],
              project_only: bool = False) -> None:
    spec = decider_spec(model, variant)
    extra = {"logprobs": True, "top_logprobs": 10} if (variant == "logprob" or model in LOGPROB_MODELS) else None
    max_tokens = 3 if variant == "logprob" else 1000
    loaded = {s: SUITES[s](10 ** 7) for s in suites}
    todo = {}
    for s, S in loaded.items():
        done = read_tape(model, variant, s, with_refusals=True)
        todo[s] = [p for p in pairs_for(s, which, S) if p not in done]
    n = sum(map(len, todo.values()))
    print(f"{model} ({vendor(model)}) {variant} items={which}: {n} decisions to make", flush=True)
    per = projected_per_decision(model, variant)
    if per is not None:
        check_batch(Budget(), alloc, 1.15 * per * n, f"{model} {variant} ({n} decisions at ${per:.6f})")
    if project_only or n == 0:
        return
    t0 = time.time()
    async with Frontier(concurrency=concurrency, timeout=45) as fr:
        for s, S in loaded.items():
            if not todo[s]:
                continue
            text = dict(zip(S.items.item_id.astype(str), S.items.state.astype(str)))
            path = tape_path(model, variant, s)
            path.parent.mkdir(parents=True, exist_ok=True)
            f = path.open("a")
            stats = {"ok": 0, "bad": 0}

            async def one(i, q):
                m = msgs(variant, S.questions[q]["instructions"], text[i])
                ans, conf, rec, tw = None, None, {}, time.time()
                for attempt in range(3):
                    rec = await fr.chat(spec, m, max_tokens=max_tokens, alloc=alloc, tag=f"decide/{variant}/{s}",
                                        extra=extra, salt="" if attempt == 0 else f"reask{attempt}")
                    if rec.get("error") or rec.get("finish") == "content_filter":
                        break
                    if variant == "logprob":
                        ans, conf = parse_logprobs({"logprobs": rec.get("logprobs")})
                    else:
                        ans, conf = parse(rec["content"])
                    if ans is not None:
                        break
                u = rec.get("usage") or {}
                row = {"item_id": i, "qid": q, "answer": ans, "conf": conf,
                       "reply": (rec.get("content") or str(rec.get("error") or ""))[-160:],
                       "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                       "ms": None, "wait_ms": None, "cost": rec.get("cost"), "from_cache": rec.get("cached"),
                       "attempts": attempt + 1, "refused": bool(ans is None and (is_refusal(rec.get("error"))
                                                                    or rec.get("finish") == "content_filter"))}
                if variant == "zero" and extra:
                    row["p_final"] = p_final(rec.get("logprobs"))
                f.write(json.dumps(row) + "\n")
                f.flush()
                stats["ok" if ans is not None else "bad"] += 1

            try:
                for k in range(0, len(todo[s]), 5000):
                    await asyncio.gather(*(one(i, q) for i, q in todo[s][k:k + 5000]))
                    print(f"  {s}: {min(k + 5000, len(todo[s]))}/{len(todo[s])}, parsed {stats['ok']}, "
                          f"unparsed {stats['bad']}, new calls {fr.stats['calls']}, ${fr.stats['cost']:.3f}, "
                          f"{time.time() - t0:.0f}s", flush=True)
            except BudgetExceeded as e:
                print("  STOPPED:", e, flush=True)
                f.close()
                return
            f.close()
    manifest(model, variant, spec, extra, max_tokens)


def manifest(model: str, variant: str, spec: Spec, extra, max_tokens: int) -> None:
    p = FOUT / "deciders.json"
    m = json.loads(p.read_text()) if p.exists() else {}
    info = json.loads((FOUT / "models.json").read_text())
    prov = {r["model"]: r["provider_model"] for r in info["info"]}
    m[f"{model}|{variant}"] = {"model": model, "provider_model": prov.get(model), "vendor": vendor(model),
                               "variant": variant, "tape_dir": str((TAPES / safe(model) / variant).relative_to(FOUT)),
                               "params": spec.params, "extra": extra, "max_tokens": max_tokens,
                               "system_prompt": "llm.LOGPROB_SYSTEM" if variant == "logprob" else "llm.SYSTEM",
                               "date": time.strftime("%Y-%m-%d")}
    p.write_text(json.dumps(m, indent=1))


# ======================================================================================== evaluation


def load_frontier(model: str, variant: str, suite: str, refusals: str = "exclude") -> dict:
    """The tape as llm.load returns it, (item_id, qid) -> (answer, P(yes)). Decisions the provider refused are
    left out (refusals="exclude") or answered no with P(yes) = 0.5 (refusals="no", what an engine that treats a
    failed call as false would return). variant "pfinal" reads the zero tape and uses p_final as P(yes)."""
    base = "zero" if variant == "pfinal" else variant
    out = {}
    for (i, q), r in read_tape(model, base, suite, with_refusals=True).items():
        if r.get("answer") is None:
            if refusals == "no" and (r.get("refused") or is_refusal(r.get("reply"))):
                out[(i, q)] = (0, 0.5)
            continue
        if variant == "pfinal":
            p = r.get("p_final")
            out[(i, q)] = (int(p >= 0.5), p) if p is not None else (r["answer"], r.get("conf"))
        else:
            out[(i, q)] = (r["answer"], r.get("conf"))
    return out


def refusal_table() -> pd.DataFrame:
    """Per frontier decider, variant and atom: decisions attempted, refused by the provider, unparsed."""
    rows = []
    for d in sorted(TAPES.glob("*/*")):
        for suite, atoms in SUITE_ATOMS.items():
            T = read_tape_all(d / f"{suite}.jsonl")
            for a in atoms:
                rs = [r for (i, q), r in T.items() if q == a]
                if not rs:
                    continue
                ref = sum(1 for r in rs if r.get("answer") is None and (r.get("refused") or is_refusal(r.get("reply"))))
                rows.append({"decider": d.parent.name, "variant": d.name, "domain": DOMAIN[suite], "atom": a,
                             "decisions": len(rs), "refused": ref,
                             "unparsed": sum(1 for r in rs if r.get("answer") is None) - ref,
                             "refusal_rate": ref / len(rs)})
    return pd.DataFrame(rows)


def read_tape_all(path: Path) -> dict:
    """(item_id, qid) -> the last line, answered or not."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[(str(r["item_id"]), r["qid"])] = r
    return out


def _auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) > 1 else float("nan")


def evaluate() -> pd.DataFrame:
    """Per decider and atom, against the metadata gold and the text reference (strict value, decisions whose final
    class is not ambiguous): accuracy of the decider's own yes/no and AUROC of its P(yes). Frontier deciders with
    refusals appear twice (refusals as no; refusals excluded); GPT-4.1's p_final appears as variant pfinal. The
    open-weight tapes of results/llm are included for context."""
    from .llm import OUT as LLM_OUT
    rows = []
    for suite, atoms in SUITE_ATOMS.items():
        S = SUITES[suite](10 ** 7)
        ids = S.items.item_id.astype(str).tolist()
        refp = FOUT / f"text_reference_{DOMAIN[suite]}.parquet"
        ref = pd.read_parquet(refp) if refp.exists() else None
        engines = []
        for d in sorted(TAPES.glob("*/*")):
            if not (d / f"{suite}.jsonl").exists():
                continue
            for rule in ("no", "exclude"):
                engines.append((d.parent.name, d.name, "frontier", rule,
                                lambda m=d.parent.name, v=d.name, r=rule: load_frontier(m.replace("_", "/", 1), v,
                                                                                        suite, r)))
                if d.name == "zero" and d.parent.name == safe("gpt-4.1"):
                    engines.append((d.parent.name, "pfinal", "frontier", rule,
                                    lambda m=d.parent.name, r=rule: load_frontier(m.replace("_", "/", 1), "pfinal",
                                                                                  suite, r)))
        for d in sorted(LLM_OUT.glob("*/*")):
            if (d / f"{suite}.jsonl").exists():
                from .llm import load
                engines.append((d.parent.name, d.name, "open-weight", "-",
                                lambda m=d.parent.name, v=d.name: load(m, v, suite)))
        from .decisions import dm_tapes                  # decision models' recorded probabilities (raw, no labels)
        for (m, mode), P in dm_tapes(suite).items():
            P.index = P.index.astype(str)
            engines.append((m, mode, "decision model", "-",
                            lambda P=P: {(i, q): (int(p >= 0.5), float(p)) for q in P.columns
                                         for i, p in P[q].dropna().items()}))
        for model, variant, kind, rule, loader in engines:
            T = loader()
            for a in atoms:
                ans = np.array([T[(i, a)][0] if (i, a) in T else np.nan for i in ids], float)
                if np.isnan(ans).mean() > 0.05:          # partial tapes (pilots, subsets) are evaluated elsewhere
                    continue
                conf = np.array([np.nan if (i, a) not in T or T[(i, a)][1] is None else T[(i, a)][1] for i in ids],
                                float)
                conf = np.where(np.isnan(conf), 0.5, conf)
                g = np.array([S.gold[(i, a)] for i in ids])
                k = ~np.isnan(ans)
                row = {"domain": DOMAIN[suite], "atom": a, "decider": model, "variant": variant, "kind": kind,
                       "refusals": rule, "n": int(k.sum()), "coverage": float(k.mean()),
                       "yes_rate": float(ans[k].mean()), "acc_gold": float((ans[k] == g[k]).mean()),
                       "auroc_gold": _auroc(g[k], conf[k])}
                if ref is not None:
                    r = ref[ref.atom == a].set_index("item_id").reindex(ids)
                    ok = k & r.value.notna().values & ~r.ambiguous.astype("boolean").fillna(True).values
                    v = r.value.astype(float).values
                    row.update({"n_ref": int(ok.sum()), "acc_ref": float((ans[ok] == v[ok]).mean()),
                                "auroc_ref": _auroc(v[ok], conf[ok])})
                    V = vendor(model.replace("_", "/", 1))
                    row["vendor"] = V
                    if V in ("OpenAI", "Google", "Anthropic"):    # leave the decider's family out of the reference
                        c = r[f"lfo_{V.lower()}_class"]
                        ok2 = k & c.notna().values & (c != "ambiguous").values
                        v2 = (c == "yes").astype(float).values
                        row.update({"n_ref_lfo": int(ok2.sum()), "acc_ref_lfo": float((ans[ok2] == v2[ok2]).mean()),
                                    "auroc_ref_lfo": _auroc(v2[ok2], conf[ok2])})
                rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(FOUT / "deciders_eval.csv", index=False)
    R = refusal_table()
    R.to_csv(FOUT / "refusals.csv", index=False)
    pd.set_option("display.width", 220)
    print(R.to_string(index=False))
    print(D.round(4).to_string(index=False))
    return D


def compare_pfinal(model: str = "gpt-4.1", reps: int = 2000) -> pd.DataFrame:
    """On the stratified subset: the one-word logprob prompt's P(yes) against p_final of the zero-shot call and the
    verbal confidence, on the same decisions (answered by all three). AUROC against the metadata gold with a paired
    bootstrap interval of (logprob - p_final), and answer error at 0.5 reweighted to the tier (the subset samples
    gold classes at known rates); the same against the text reference where it exists."""
    rng = np.random.default_rng(5)
    rows = []
    for suite, atoms in SUITE_ATOMS.items():
        S = SUITES[suite](10 ** 7)
        Z = read_tape(model, "zero", suite)
        L = read_tape(model, "logprob", suite)
        sub = set(pairs_for(suite, "subset", S))
        refp = FOUT / f"text_reference_{DOMAIN[suite]}.parquet"
        ref = pd.read_parquet(refp).set_index(["item_id", "atom"]) if refp.exists() else None
        for a in atoms:
            P = [p for p in sub if p[1] == a and p in Z and p in L and Z[p].get("p_final") is not None]
            if not P:
                continue
            g = np.array([S.gold[p] for p in P])
            s_lp = np.array([L[p]["conf"] for p in P], float)
            s_pf = np.array([Z[p]["p_final"] for p in P], float)
            s_vb = np.array([Z[p]["conf"] if Z[p]["conf"] is not None else 0.5 for p in P], float)
            N1 = sum(1 for i in S.items.item_id.astype(str) if S.gold[(i, a)] == 1)
            N0 = len(S.items) - N1
            w = np.where(g == 1, N1 / max(1, (g == 1).sum()), N0 / max(1, (g == 0).sum()))

            def werr(s, y=g, ww=w):
                return float(np.sum(ww * ((s >= 0.5).astype(int) != y)) / np.sum(ww))

            diffs = []
            for _ in range(reps):
                k = rng.integers(0, len(P), len(P))
                if len(set(g[k])) > 1:
                    diffs.append(_auroc(g[k], s_lp[k]) - _auroc(g[k], s_pf[k]))
            row = {"domain": DOMAIN[suite], "atom": a, "n": len(P), "gold_yes": int(g.sum()),
                   "auroc_logprob": _auroc(g, s_lp), "auroc_pfinal": _auroc(g, s_pf), "auroc_verbal": _auroc(g, s_vb),
                   "diff_lp_minus_pf": _auroc(g, s_lp) - _auroc(g, s_pf),
                   "diff_ci_lo": float(np.percentile(diffs, 2.5)), "diff_ci_hi": float(np.percentile(diffs, 97.5)),
                   "err_logprob_w": werr(s_lp), "err_pfinal_w": werr(s_pf), "err_verbal_w": werr(s_vb),
                   "answer_agree_lp_pf": float(((s_lp >= 0.5) == (s_pf >= 0.5)).mean()),
                   "spearman_lp_pf": float(pd.Series(s_lp).corr(pd.Series(s_pf), method="spearman"))}
            if ref is not None:
                rr = ref.reindex(P)
                ok = rr.value.notna().values & ~rr.ambiguous.astype("boolean").fillna(True).values
                v = rr.value.astype(float).values
                row.update({"n_ref": int(ok.sum()), "auroc_ref_logprob": _auroc(v[ok], s_lp[ok]),
                            "auroc_ref_pfinal": _auroc(v[ok], s_pf[ok]), "auroc_ref_verbal": _auroc(v[ok], s_vb[ok])})
            rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(FOUT / "pfinal_vs_logprob.csv", index=False)
    pd.set_option("display.width", 220)
    print(D.round(4).to_string(index=False))
    return D


def write_pfinal_tape(model: str = "gpt-4.1") -> None:
    """A derived tape, variant logprob-pfinal: P(yes) = p_final of each zero-shot call (the answer token after
    FINAL:), answer = p_final >= 0.5; decisions without p_final keep the verbal answer and confidence, marked."""
    for suite in SUITE_ATOMS:
        rows = []
        for (i, q), r in read_tape_all(tape_path(model, "zero", suite)).items():
            p = r.get("p_final")
            rows.append({"item_id": i, "qid": q,
                         "answer": None if r.get("answer") is None else (int(p >= 0.5) if p is not None else r["answer"]),
                         "conf": p if p is not None else r.get("conf"), "reply": r.get("reply"),
                         "from_verbal": p is None and r.get("answer") is not None, "refused": r.get("refused"),
                         "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens"),
                         "ms": None, "wait_ms": None})
        out = tape_path(model, "logprob-pfinal", suite)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(f"  {out}: {len(rows)} decisions, {sum(x['from_verbal'] for x in rows)} without p_final")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--variant", default="zero", choices=["zero", "logprob"])
    ap.add_argument("--items", default="pilot", choices=["pilot", "all", "subset"])
    ap.add_argument("--alloc", default="deciders")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--suites", nargs="*", default=list(SUITE_ATOMS))
    ap.add_argument("--project", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--compare-pfinal", action="store_true")
    ap.add_argument("--write-pfinal", action="store_true")
    a = ap.parse_args()
    if a.report:
        evaluate()
    elif a.compare_pfinal:
        compare_pfinal()
    elif a.write_pfinal:
        write_pfinal_tape()
    else:
        asyncio.run(run(a.model, a.variant, a.items, a.alloc, a.concurrency, a.suites, a.project))
