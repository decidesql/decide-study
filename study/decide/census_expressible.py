"""Which queries of existing semantic-query benchmarks can be answered with decision questions only.

    python -m decide.census_expressible --rules           # rule classification, and the items for frontier models
    python -m decide.census_expressible --frontier        # two frontier models judge (allocation "census", $8 cap)
    python -m decide.census_expressible --final           # -> results/rev1/sembench_headline/census_expressible*.csv

The 880 text-only queries of the lineage census (notes/steps/census/census.csv in decide-engine: SemBench paper 25,
LROBench single-operator 290 and multi-operator 60, UDA-Bench 505). A query is decision-expressible if every model
call it needs can be asked as a decision question about a given input (a row, a document, a pair of rows, a column):
    yes/no                       a predicate; also a predicate over a value the model would otherwise extract
                                 ("age > 30", "born in Europe"), and a pair question (semantic join)
    choice                       among a closed set listed in advance without the answers (at most about 50 options:
                                 the query's or schema's own categories, continents, seasons, gender), or a
                                 multi-label over such a set (one yes/no per option); a partition (clustering) is a
                                 choice when its groups are named, otherwise pair yes/no decisions ("same group")
    score / comparison           a bounded score, or a yes/no comparison of two inputs; covers ranking and top-k
and SQL over stored values and decisions does the rest. It needs generated text when its answer contains, or is
computed from, a value the model must write: an open extraction (a name or string; a number or date), a number the
model computes, a generated row or table, free text, or a label from an open or very large set.

Rules (no model): SemBench from decide/sembench_full.py COVERAGE (by hand from SemBench's operators); LROBench
single-operator by operator type (LLM_SELECT yes/no, LLM_MATCH pair yes/no, LLM_ORDER comparison/score,
LLM_CLUSTER choice or pair yes/no), multi-operator queries without LLM_IMPUTE likewise; UDA-Bench from each SQL
statement and the attribute schema (*_attributes.json): every attribute whose value the answer needs (projected,
grouped, or aggregated other than COUNT(*)) must be closed (its description enumerates the options, or it is a 1/0
flag); attributes in WHERE comparisons and JOIN conditions are yes/no and pair decisions.
Judgment (two frontier models, then adjudicated by reading): LROBench LLM_IMPUTE queries (single-operator, and
multi-operator queries that use it). A validation sample of rule-classified queries is judged the same way, to
measure agreement between the rules and the models.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import frontier as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "sembench_headline"
CENSUS = Path(__file__).resolve().parents[2] / "notes" / "steps" / "census" / "census.csv"
LRO = Path(__file__).resolve().parents[2] / "downloads" / "LROBench"
UDA = Path(__file__).resolve().parents[2] / "downloads" / "UDA-Bench" / "Query"
ALLOC, CAP = "census", 8.0
MODELS = ["aws/claude-opus-5-5", "azure/gpt-6.1-sol"]
GROUPS = {"SemBench": "SemBench (paper, text)", "single-LRO": "LROBench, one operator",
          "multi-LRO": "LROBench, several operators", "UDA-Bench": "UDA-Bench (text)"}
CATS = ["decision", "open extraction (name or string)", "open extraction (number or date)", "computed number",
        "generated row or table", "free text or summary", "open-label classification"]


def group_of(r) -> str:
    if r.benchmark == "SemBench":
        return GROUPS["SemBench"]
    if r.benchmark == "LROBench":
        return GROUPS[r.subset]
    return GROUPS["UDA-Bench"]


# ============================================================================================================ rules


def sembench_rules(d: pd.DataFrame) -> list[dict]:
    from .sembench_full import COVERAGE
    names = {"Movie": "Movie", "E-commerce": "E-com", "Ecommerce": "E-com", "E-com": "E-com", "MMQA": "MMQA",
             "Cars": "Cars"}
    cov = {c[0]: c for c in COVERAGE}
    why = {"E-com Q3": "open extraction (name or string)", "MMQA Q1": "open extraction (name or string)",
           "MMQA Q4": "open-label classification", "MMQA Q5": "open extraction (name or string)"}
    out = []
    for _, r in d.iterrows():
        qid = re.sub(r"^q", "Q", str(r.query_id))           # MMQA ids are q1, q3a, ... in the census
        key = f"{names.get(r.scenario, r.scenario)} {qid}"
        c = cov[key]
        out.append({"uid": f"SemBench/{key}", "rule_expressible": c[1] is not None,
                    "rule_form": c[1] or "none", "rule_category": "decision" if c[1] else why[key],
                    "rule": f"COVERAGE: {c[2]}; {c[3]}"})
    return out


def lro_pipelines(task: str) -> dict[str, str]:
    src = (LRO / "eval" / f"{task}_eval.py").read_text()
    out = {}
    for p in re.split(r"\n(?=def pipeline_)", src):
        if p.startswith("def pipeline_"):
            out[p.split("(")[0][len("def pipeline_"):]] = p
    return out


LRO_FORM = {"LLM_SELECT": "yes/no", "LLM_MATCH": "pair yes/no", "LLM_ORDER": "comparison/score",
            "LLM_CLUSTER": "choice or pair yes/no"}


def lro_items() -> dict[str, dict]:
    """uid -> question, operators, operand, pipeline code (single and multi)."""
    items = {}
    for task in ["select", "match", "impute", "cluster", "order"]:
        meta = json.loads((LRO / f"{task}_metadata.json").read_text())["queries"]
        pipes = lro_pipelines(task)
        for q in meta:
            qid = str(q["query_id"])
            ref = q.get("query_plan_reference", "")
            pname = ref.split("pipeline_")[-1] if "pipeline_" in ref else qid
            items[f"LROBench/single-{task}/{qid}"] = {
                "question": q["question"], "ops": q["attributes"]["operators used"],
                "operand": q["attributes"].get("operand_type", ""), "code": pipes.get(pname, "")}
    meta = json.loads((LRO / "multi_metadata.json").read_text())["queries"]
    src = (LRO / "eval" / "multi_eval.py").read_text()
    pipes = {}
    for p in re.split(r"\n(?=def pipeline_)", src):
        if p.startswith("def pipeline_"):
            pipes[p.split("(")[0][len("def pipeline_"):]] = p
    for q in meta:
        i = str(q["query_id"])
        items[f"LROBench/multi-LRO/{i}"] = {"question": q["question"], "ops": q["attributes"]["operators used"],
                                            "operand": q["attributes"].get("expected_output_type", ""),
                                            "code": pipes.get(i, "")}
    return items


def lro_rules(d: pd.DataFrame, items: dict) -> list[dict]:
    out = []
    for _, r in d.iterrows():
        uid = f"LROBench/{r.scenario}/{r.query_id}"
        it = items[uid]
        ops = it["ops"]
        if "LLM_IMPUTE" in ops:
            out.append({"uid": uid, "rule_expressible": None, "rule_form": "", "rule_category": "",
                        "rule": "LLM_IMPUTE: judged"})
            continue
        forms = sorted({LRO_FORM[o] for o in ops})
        out.append({"uid": uid, "rule_expressible": True, "rule_form": " + ".join(forms), "rule_category": "decision",
                    "rule": "operators " + "+".join(o.replace("LLM_", "") for o in ops)})
    return out


def uda_statements() -> dict[str, dict]:
    """query_id (as in the census) -> SQL, dataset and the attribute schema (the census builder's parser)."""
    out = {}
    for ds in ["Art", "CSPaper", "Finan", "Legal", "Med", "Player"]:
        attrs = json.loads(open(glob.glob(f"{UDA}/{ds}/*_attributes.json")[0]).read())
        flat = {}
        for t, a in attrs.items():
            for name, spec in a.items():
                flat[(t.lower(), name.lower())] = spec
                flat.setdefault(("*", name.lower()), spec)
        for f in sorted(glob.glob(f"{UDA}/{ds}/*/*.sql")):
            cat_dir, stem = f.split("/")[-2], os.path.basename(f)[:-4]
            header, buf, stmts = None, [], []
            for line in open(f):
                s = line.strip()
                mh = re.match(r"--\s*Query\s+(\d+):\s*(.*)", s)
                if mh:
                    header = (mh.group(1), mh.group(2))
                    continue
                if s.startswith("--") or not s:
                    continue
                buf.append(s)
                if s.endswith(";"):
                    stmts.append((header, " ".join(buf)))
                    buf = []
            for (qn, _), sql in stmts:
                out[f"{cat_dir}/{stem}#{qn}"] = {"sql": sql, "ds": ds, "flat": flat}
    return out


def closed(spec: dict) -> bool:
    d = spec.get("description", "")
    return bool(re.search(r"(choose|select)[^\[]{0,40}\[", d, re.I) or re.search(r"1 if yes", d, re.I))


def _split_top(s: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return [x.strip() for x in out + [cur] if x.strip()]


def _spec(ident: str, flat: dict):
    ident = ident.lower().strip()
    if "." in ident:
        t, a = ident.split(".", 1)
        return flat.get((t.replace("med_", ""), a)) or flat.get(("*", a)), a
    return flat.get(("*", ident)), ident


def uda_rule(sql: str, flat: dict) -> dict:
    nq = re.sub(r"'[^']*'", "''", sql)
    m = re.search(r"\bSELECT\b(.*?)\bFROM\b", nq, re.I | re.S)
    sel = _split_top(m.group(1)) if m else []
    gb = re.search(r"\bGROUP BY\b(.*?)(\bHAVING\b|\bORDER BY\b|\bLIMIT\b|;|$)", nq, re.I | re.S)
    group = _split_top(gb.group(1)) if gb else []
    need, cats, forms = [], set(), set()
    for item in sel + group:
        item = re.sub(r"\s+AS\s+\w+$", "", item.strip(), flags=re.I)
        fm = re.match(r"(COUNT|SUM|AVG|MIN|MAX)\s*\((.*)\)$", item, re.I)
        if fm:
            fn, arg = fm.group(1).upper(), fm.group(2).strip()
            if arg == "*":
                continue
            distinct = arg.upper().startswith("DISTINCT ")
            arg = re.sub(r"^DISTINCT\s+", "", arg, flags=re.I)
            spec, a = _spec(arg, flat)
            if spec is None:
                continue
            if fn == "COUNT" and not distinct:
                forms.add("yes/no")              # presence of a value: one yes/no per document
                continue
            need.append((a, spec, fn))
        else:
            spec, a = _spec(item, flat)
            if spec is not None:
                need.append((a, spec, "value"))
    openv = []
    for a, spec, role in need:
        if closed(spec):
            forms.add("choice")
            continue
        vt, usage, desc = spec.get("value_type"), spec.get("usage"), spec.get("description", "").lower()
        if vt in ("int", "float") or re.search(r"\b(year|date|yyyy|number of|amount|enter a number|percentage|"
                                               r"gdp|population|area|fees?|age)\b", desc):
            cats.add("open extraction (number or date)")
        elif usage == "categorical":
            cats.add("open-label classification")
        else:
            cats.add("open extraction (name or string)")
        openv.append(f"{a} ({role})")
    if re.search(r"\bWHERE\b", nq, re.I):
        forms.add("yes/no")
    if re.search(r"\bJOIN\b", nq, re.I):
        forms.add("pair yes/no")
    if openv:
        order = ["open extraction (name or string)", "open-label classification", "open extraction (number or date)"]
        cat = next(c for c in order if c in cats)
        return {"rule_expressible": False, "rule_form": "none", "rule_category": cat,
                "rule": "open values needed: " + ", ".join(openv[:6])}
    return {"rule_expressible": True, "rule_form": " + ".join(sorted(forms)) or "yes/no",
            "rule_category": "decision", "rule": "every needed value is closed or a predicate"}


def rules() -> tuple[pd.DataFrame, dict, dict]:
    d = pd.read_csv(CENSUS)
    d = d[(d.text_only == "yes") & (((d.benchmark == "SemBench") & (d.subset == "paper")) |
                                    (d.benchmark.isin(["LROBench", "UDA-Bench"])))].copy()
    items = lro_items()
    uda = uda_statements()
    rows = []
    rows += [{**x, "group": GROUPS["SemBench"]} for x in sembench_rules(d[d.benchmark == "SemBench"])]
    for sub in ["single-LRO", "multi-LRO"]:
        rows += [{**x, "group": GROUPS[sub]} for x in lro_rules(d[(d.benchmark == "LROBench") & (d.subset == sub)],
                                                                 items)]
    for _, r in d[d.benchmark == "UDA-Bench"].iterrows():
        st = uda[r.query_id]
        rows.append({"uid": f"UDA-Bench/{r.scenario}/{r.query_id}", "group": GROUPS["UDA-Bench"],
                     **uda_rule(st["sql"], st["flat"])})
    R = pd.DataFrame(rows)
    assert len(R) == len(d) == 880, (len(R), len(d))
    return R, items, uda


# ======================================================================================================== frontier


SYSTEM = """You classify queries of semantic-query benchmarks for a study of decision models: small models that answer one question about one input (a row, a document, a pair of rows, or a column) with a probability, a choice or a score, but never write text.

A query is DECISION-EXPRESSIBLE if every model call it needs can be asked as one of these decision questions:
- yes/no about an input, including a predicate over a value the model would otherwise extract ("age > 30", "born in Europe", "released after World War II") and a yes/no question about a pair of inputs (a semantic join or match);
- a choice among a closed set of options that the query writer can list in advance without looking at the answers, at most about 50 options (the categories named in the query or schema, continents, seasons, gender, zodiac signs, US states), or several yes/no questions, one per option of such a set (multi-label);
- a partition (clustering) whose groups are named by such a set, or otherwise built from yes/no questions "are these two in the same group?";
- a score on a fixed bounded scale, or a yes/no comparison of two inputs ("is A larger than B?"), which covers ranking, top-k, argmax and argmin.
Stored values may be returned, filtered, joined, counted, grouped, sorted and aggregated by SQL on top of the decisions.

A query NEEDS GENERATED TEXT if its answer contains, or is computed from, a value the model has to write: a name or string (open extraction), a number or date it extracts or knows, a number it computes (arithmetic, a conversion, a ratio, an average of model-produced values), a generated row or table, free text or a summary, or a label from an open or very large set that the query does not enumerate (any country, any language, any genre, any city).

Reply with one JSON object and nothing else:
{"expressible": true or false, "form": "yes/no | choice | score/comparison | pair yes/no | several of these joined by +, or none", "category": "decision | open extraction (name or string) | open extraction (number or date) | computed number | generated row or table | free text or summary | open-label classification", "reason": "one sentence"}"""


def strip_answers(code: str) -> str:
    """Drop the answer lists (`truth = [...]`, `answer = ...`) from a reference pipeline: the judgment is whether the
    options could be listed without looking at the answers."""
    out, depth, skip = [], 0, False
    for line in code.splitlines():
        if not skip and re.match(r"\s*(truth|answer|ground_truth|expected)\s*=", line):
            skip, depth = True, 0
        if skip:
            depth += sum(line.count(c) for c in "([{") - sum(line.count(c) for c in ")]}")
            if depth <= 0:
                skip = False
            continue
        out.append(line)
    return "\n".join(out)


def item_text(uid: str, items: dict, uda: dict) -> str:
    b = uid.split("/", 1)[0]
    if b == "SemBench":
        sub, qid = "", uid.split("/", 1)[1]
    else:
        _, sub, qid = uid.split("/", 2)
    if b == "LROBench":
        it = items[uid]
        code = strip_answers(it["code"])
        code = re.sub(r"\n\s*print\(.*", "", code)
        return (f"Benchmark: LROBench ({sub}), query {qid}\nQuestion: {it['question']}\n"
                f"LLM operators used: {', '.join(it['ops'])}; operand or output type: {it['operand']}\n"
                f"Reference pipeline (Python; Logical* operators are LLM calls, `condition` is the prompt):\n"
                f"{code[:3500]}")
    if b == "UDA-Bench":
        st = uda[qid]
        idents = {x.lower() for x in re.findall(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)\b", st["sql"])}
        specs = []
        for i in sorted(idents):
            sp, a = _spec(i, st["flat"])
            if sp and a not in [s[0] for s in specs]:
                specs.append((a, sp))
        sch = "\n".join(f"- {a} ({s.get('value_type')}, {s.get('usage')}): {s.get('description')}" for a, s in specs)
        return (f"Benchmark: UDA-Bench ({st['ds']}), query {qid}. Every attribute below is extracted by the model "
                f"from one document per row (there are no stored columns).\nSQL: {st['sql']}\n"
                f"Attributes:\n{sch}")
    from .sembench_full import COVERAGE
    c = {x[0]: x for x in COVERAGE}[qid]
    nl = ""
    sc, q = qid.split(" ", 1)
    d = {"Movie": "movie", "E-com": "ecomm", "MMQA": "mmqa", "Cars": "cars"}[sc]
    base = Path(__file__).resolve().parents[2] / "downloads" / "SemBench" / "files" / d
    for p in [base / "query" / "natural_language" / f"{q}.txt", base / "query" / "natural_language" /
              f"{q.lower()}.json", base / "queries" / f"{q.lower()}.toml"]:
        if p.exists():
            nl = p.read_text()
            if p.suffix == ".json":
                x = json.loads(nl)
                x.pop("ground_truth", None)
                nl = json.dumps(x, indent=1)
            nl = nl[:1500]
            break
    return f"Benchmark: SemBench ({sc}), query {q}\nSemBench operator: {c[2]}\nQuery definition:\n{nl}"


def parse_reply(s: str | None) -> dict:
    if not s:
        return {}
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {}
    try:
        x = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return x if isinstance(x, dict) else {}


def judge_set(R: pd.DataFrame, seed: int = 20261109) -> pd.DataFrame:
    """Every query the rules leave to judgment, and a validation sample of rule-classified ones."""
    rng = np.random.default_rng(seed)
    J = R[R.rule_expressible.isna()].assign(role="judgment")
    parts = [R[R.group == GROUPS["SemBench"]]]
    s = R[(R.group == GROUPS["single-LRO"]) & R.rule_expressible.notna()]
    for op in ["select", "match", "cluster", "order"]:
        x = s[s.uid.str.contains(f"single-{op}/")]
        parts.append(x.iloc[rng.permutation(len(x))[:5]])
    m = R[(R.group == GROUPS["multi-LRO"]) & R.rule_expressible.notna()]
    parts.append(m.iloc[rng.permutation(len(m))[:10]])
    u = R[R.group == GROUPS["UDA-Bench"]]
    for v in (True, False):
        x = u[u.rule_expressible == v]
        parts.append(x.iloc[rng.permutation(len(x))[:20]])
    V = pd.concat(parts).assign(role="validation")
    return pd.concat([J, V], ignore_index=True)


async def _ask(S: pd.DataFrame, items: dict, uda: dict) -> list[dict]:
    F.ALLOC.setdefault(ALLOC, CAP)          # this study's allocation for the census judgments ($8 cap)
    out = []
    async with F.Frontier(concurrency=6, timeout=180) as fr:
        specs = [F.spec_for(m, "low") for m in MODELS]
        proj = 0.0
        for sp in specs:
            for uid in S.uid:
                body = fr._body(sp, [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": item_text(uid, items, uda)}], 1500, None)
                chars = len(json.dumps(body["messages"]))
                p = F.price_of(sp.model, fr.prices)
                proj += chars / 3.5 * p["in"] + 400 * p["out"]
        F.check_batch(fr.budget, ALLOC, proj, "census judgments")

        async def one(sp, uid):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item_text(uid, items, uda)}]
            r = await fr.chat(sp, msgs, max_tokens=1500, alloc=ALLOC, tag="census-expressible")
            x = parse_reply(r.get("content"))
            return {"uid": uid, "model": sp.model, "expressible": x.get("expressible"), "form": x.get("form"),
                    "category": x.get("category"), "reason": x.get("reason"), "cost": r.get("cost"),
                    "cached": r.get("cached"), "error": r.get("error"), "raw": (r.get("content") or "")[:600]}
        out = await asyncio.gather(*(one(sp, uid) for sp in specs for uid in S.uid))
        print(f"  frontier: {fr.stats}", flush=True)
    return list(out)


# ===================================================================================================== adjudication

# Disagreements between the two models (and between the models and the rules) read by hand; uid -> (expressible,
# form, category, reason). Read 2026-11-09 from census_frontier.csv. Where a model disagreed with a rule and the
# rule stands, the reason is recorded here too (the rule's answer is kept).
ADJUDICATED: dict[str, tuple] = {
    "LROBench/single-impute/impute203": (
        True, "choice", "decision",
        "opus yes, gpt no: the pipeline loads the database's publisher table (about 25 publishers), so the "
        "publisher is a choice among stored rows, not an open name"),
    "LROBench/multi-LRO/48": (
        True, "score/comparison + pair yes/no", "decision",
        "opus yes, gpt no: the ratio is only used for an argmax over years, which pairwise comparisons decide; the "
        "release-date-to-year match is a pair yes/no"),
    "LROBench/multi-LRO/54": (
        True, "yes/no + score/comparison", "decision",
        "gpt yes, opus no: the density is only used for an argmin, which pairwise comparisons decide (as for 48)"),
    "UDA-Bench/Player/Mixed/mixed_queries_filter_agg_player#2": (
        True, "yes/no", "decision",
        "rule no, both models: opus yes, gpt no: WHERE nationality = 'Bahamian' AND olympic_gold_medals <= 0 fixes "
        "the grouped value and makes the sum 0, so yes/no decisions determine the answer (the only such query)"),
}
RULE_STANDS = {
    "SemBench/Cars Q4": "gpt no (ages need extraction): the age is 2026 minus the stored model year; the rule stands",
    "UDA-Bench/Healthcare/Mixed/mixed_queries_filter_agg#5": (
        "gpt no (AVG of model-produced values): AVG(storage_conditions) averages a closed multi-label attribute, "
        "whose labels a choice produces exactly; the rule stands"),
}


def final() -> None:
    R = pd.read_csv(OUT / "census_rules.csv")
    Fj = pd.read_csv(OUT / "census_frontier.csv")
    S = pd.read_csv(OUT / "census_judge_set.csv")
    piv = Fj.pivot_table(index="uid", columns="model", values="expressible", aggfunc="first")
    cat = Fj.pivot_table(index="uid", columns="model", values="category", aggfunc="first")
    form = Fj.pivot_table(index="uid", columns="model", values="form", aggfunc="first")
    a, b = MODELS
    rows = []
    for _, r in R.iterrows():
        x = r.to_dict()
        x["m1"] = piv.loc[r.uid, a] if r.uid in piv.index else None
        x["m2"] = piv.loc[r.uid, b] if r.uid in piv.index else None
        x["role"] = S.set_index("uid").role.get(r.uid, "")
        if r.uid in ADJUDICATED:
            e, f, c, why = ADJUDICATED[r.uid]
            x.update({"expressible": e, "form": f, "category": c, "source": "adjudicated", "note": why})
        elif pd.isna(r.rule_expressible):
            if x["m1"] == x["m2"] and x["m1"] is not None:
                c = cat.loc[r.uid, a] if cat.loc[r.uid, a] == cat.loc[r.uid, b] else f"{cat.loc[r.uid, a]}"
                x.update({"expressible": bool(x["m1"]), "form": form.loc[r.uid, a], "category": c,
                          "source": "models agree", "note": ""})
            else:
                x.update({"expressible": None, "form": "", "category": "", "source": "UNADJUDICATED", "note": ""})
        else:
            x.update({"expressible": bool(r.rule_expressible), "form": r.rule_form, "category": r.rule_category,
                      "source": "rule", "note": RULE_STANDS.get(r.uid, r.rule)})
        rows.append(x)
    Q = pd.DataFrame(rows)
    Q.to_csv(OUT / "census_expressible_queries.csv", index=False)
    out = []
    for g in list(GROUPS.values()) + ["all"]:
        x = Q if g == "all" else Q[Q.group == g]
        e = x[x.expressible == True]                          # noqa: E712
        r = {"benchmark": g, "queries": len(x), "expressible": len(e),
             "share": round(len(e) / len(x), 4) if len(x) else np.nan,
             "needs_generated_text": int((x.expressible == False).sum()),        # noqa: E712
             "unadjudicated": int(x.expressible.isna().sum())}
        for c in CATS[1:]:
            r[c] = int(((x.expressible == False) & (x.category == c)).sum())     # noqa: E712
        for f, pat in [("yes/no", "yes/no"), ("choice", "choice"), ("pair", "pair"),
                       ("score or comparison", "score|comparison")]:
            r[f"uses {f}"] = int(e.form.astype(str).str.contains(pat).sum())
        out.append(r)
    C = pd.DataFrame(out)
    C.to_csv(OUT / "census_expressible.csv", index=False)
    print(C.to_string(index=False))
    # agreement
    ag = {}
    J = Q[Q.role == "judgment"]
    ag["judgment_n"] = int(len(J))
    ag["judgment_models_agree"] = int((J.m1 == J.m2).sum())
    V = Q[Q.role == "validation"]
    ag["validation_n"] = int(len(V))
    for k, m in [("m1", a), ("m2", b)]:
        ag[f"validation_rule_agree_{m}"] = int((V[k].astype(object) == V.rule_expressible.astype(object)).sum())
    ag["validation_models_agree"] = int((V.m1 == V.m2).sum())
    ag["validation_both_agree_with_rule"] = int(((V.m1 == V.rule_expressible) & (V.m2 == V.rule_expressible)).sum())
    ag["adjudicated"] = int((Q.source == "adjudicated").sum())
    sp = [json.loads(l) for l in open(F.SPEND)] if F.SPEND.exists() else []
    ag["frontier_usd"] = round(sum(float(x.get("cost") or 0) for x in sp if x.get("alloc") == ALLOC), 4)
    ag["frontier_calls"] = sum(1 for x in sp if x.get("alloc") == ALLOC)
    (OUT / "census_agreement.json").write_text(json.dumps(ag, indent=1))
    print(json.dumps(ag, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", action="store_true")
    ap.add_argument("--frontier", action="store_true")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.rules or a.frontier:
        R, items, uda = rules()
        R.to_csv(OUT / "census_rules.csv", index=False)
        js = OUT / "census_judge_set.csv"
        if js.exists():                       # the judged set is frozen once drawn (rules may be refined later)
            S = pd.read_csv(js)
        else:
            S = judge_set(R)
            S.to_csv(js, index=False)
        print(R.groupby("group").rule_expressible.value_counts(dropna=False).to_string())
        print(f"judge set: {len(S)} ({(S.role == 'judgment').sum()} judgment, {(S.role == 'validation').sum()} "
              f"validation)")
        if a.frontier:
            res = asyncio.run(_ask(S, items, uda))
            pd.DataFrame(res).to_csv(OUT / "census_frontier.csv", index=False)
    if a.final:
        final()


if __name__ == "__main__":
    main()
