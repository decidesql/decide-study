"""Rebuild this artifact from the study's working directory (for maintainers).

    python maint/export.py --study PATH/TO/decide --papers PATH/TO/decide-engine [--out .]

--study is the research directory (package `decide/`, `results/`, `data/`); --papers is the folder of the papers
(paper-eab/ and notes/steps/). The script replaces study/decide, study/scripts, study/results, study/data, analysis/,
notes/ and paper/ under --out, then writes release/MANIFEST.sha256. It never copies credentials (.env) or caches.

What it changes on the way:
  * model routes of the study's LLM gateways become public model names, in file contents and in file and
    folder names (the mapping is in maint/local/subs.json, which stays out of the public repository);
  * the GPU server's host name, personal paths and the private key file are replaced by neutral placeholders;
  * for Movies and Products, whose texts we may not redistribute, the LLMs' free-text replies and the text reference's
    reasons (which quote the texts) are dropped; their answers and probabilities stay.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------------------------------- names
# Name and path substitutions live in maint/local/subs.json, which stays out of the public repository: it names the
# study's gateway routes, its GPU server and the authors' folders. Format: {"names": [[from, to], ...], "prefix": regex
# of gateway prefixes to drop, "code": [[regex, replacement], ...]}. maint/local/layer1.txt lists the result files the
# paper's generators read, as paths of the study's working directory (traced from analysis/make_numbers.py).
LOCAL = HERE / "local"
_SUBS = json.loads((LOCAL / "subs.json").read_text()) if (LOCAL / "subs.json").exists() else {"names": [], "prefix": "(?!)", "code": []}
NAMES = [tuple(x) for x in _SUBS["names"]]
PREFIX = re.compile(_SUBS["prefix"])


def public(s: str) -> str:
    for a, b in NAMES:
        s = s.replace(a, b)
    return PREFIX.sub("", s)


CODE_SUBS = [tuple(x) for x in _SUBS["code"]]


def scrub(text: str) -> str:
    text = public(text)
    for p, r in CODE_SUBS:
        text = re.sub(p, r, text)
    return text


# ---------------------------------------------------------------------------------------------------- what to export
# The study package: every module the paper's results come from (see INVENTORY.md), their imports, and the drivers that
# recorded the decisions. The early prototypes (acquire.py, the first demo interface) stay out.
MODULES_EXCLUDE = {"acquire.py", "throughput_sat.py"}
DIRS_EXCLUDE = {"ui", "__pycache__"}
SCRIPTS = ["scripts/rev1_price_crossover.py", "scripts/rev1_refs_disagree_ci.py", "scripts/rev1_truthtext_report.py",
           "results/rev1/bench_v11/scripts/table6_v11.py"]
SHELL = ["scripts/*.sh"]

# Recorded decisions (tapes) that the offline analyses replay. Layer 1 (the generators' inputs) is maint/layer1.txt.
TAPES = [
    "results/raw/nhtsa_s_atoms/**/*.parquet", "results/raw/nhtsa_m_atoms/**/*.parquet",
    "results/raw/nhtsa_s_component/**/*.parquet", "results/raw/movies_s_reviews/**/*.parquet",
    "results/raw/products_s_reviews/**/*.parquet",
    "results/llm/*/*/*.jsonl",                        # kept only for the LLMs of the paper (PAPER_LLMS)
    "results/rev1/frontier/llm/*/*/*.jsonl",
    "results/bench/instances_*.jsonl", "results/bench/census_*.csv", "results/bench/checks_*.json",
    "results/rev1/baselines/tapes/**/*.parquet",      # small models: zero-shot, and trained per label draw
]
RECORDS = [  # how the recordings were made: hosted-LLM settings, the reference panel, prompts, prices checked
    "results/rev1/frontier/deciders.json", "results/rev1/frontier/annotators.json",
    "results/rev1/frontier/prompts/*.txt", "results/rev1/escalation/prices_checked.csv",
]
PAPER_LLMS = {"llama-3.1-405b-instruct-fp8", "mistral-large-3-675b-2512-fp4", "gpt-oss-120b", "llama-4-maverick-17b-128e-fp8"}
DATA = ["data/bench/nhtsa.duckdb", "data/rev1/baselines/draws_s.parquet", "data/rev1/baselines/draws_s_more.parquet"]      # public domain (NHTSA); Movies and Products are rebuilt from the downloads
NOT_REDISTRIBUTABLE = ("movies", "products")
TEXT_FIELDS = ("reply", "reason", "text", "prompt", "raw", "content", "a1_reason", "a2_reason", "adj_reason")


def restricted(rel: str) -> bool:
    return any(d in rel for d in NOT_REDISTRIBUTABLE)


# ---------------------------------------------------------------------------------------------------- copying
def write_text(dst: Path, text: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)


def copy_jsonl(src: Path, dst: Path, rel: str) -> None:
    out = []
    drop = restricted(rel)
    for line in src.read_text().splitlines():
        if not line.strip():
            continue
        x = json.loads(line)
        if drop:
            for k in TEXT_FIELDS:
                if k in x and isinstance(x[k], str):
                    x[k] = None
        out.append(public(json.dumps(x, ensure_ascii=False)))
    write_text(dst, "\n".join(out) + ("\n" if out else ""))


def copy_parquet(src: Path, dst: Path, rel: str) -> None:
    d = pd.read_parquet(src)
    for c in d.columns:
        if d[c].dtype == object:
            if restricted(rel) and c in TEXT_FIELDS:
                d[c] = None
            else:
                d[c] = d[c].map(lambda v: public(v) if isinstance(v, str) else v)
    d.columns = [public(c) for c in d.columns]
    dst.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(dst, index=False)


def copy_file(src: Path, dst: Path, rel: str) -> None:
    if src.suffix == ".jsonl":
        copy_jsonl(src, dst, rel)
    elif src.suffix == ".parquet":
        copy_parquet(src, dst, rel)
    elif src.suffix in (".csv", ".json", ".md", ".txt", ".tex"):
        write_text(dst, scrub(src.read_text()))
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def tier_counts(study: Path, out: Path) -> None:
    """Item and root counts per domain and tier, so the generators need no domain database (Movies and Products hold
    texts we may not redistribute)."""
    rows = []
    specs = [("Vehicles", "nhtsa.duckdb", "complaint", "vid"), ("Movies", "movies.duckdb", "review", "mid"),
             ("Products", "products.duckdb", "review", None)]
    for name, db, table, key in specs:
        con = duckdb.connect(str(study / "data" / "bench" / db), read_only=True)
        tabs = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        for tier in ["s", "m"]:
            if f"tier_{tier}" not in tabs:
                continue
            cols = [r[0] for r in con.execute(f"DESCRIBE tier_{tier}").fetchall()]
            k = key if key in cols else cols[0]
            items = con.execute(f"SELECT count(*) FROM {table} JOIN tier_{tier} USING ({k})").fetchone()[0]
            roots = con.execute(f"SELECT count(*) FROM tier_{tier}").fetchone()[0]
            rows.append({"domain": name, "db": db, "table": table, "tier": tier, "items": items, "roots": roots})
        con.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, type=Path)
    ap.add_argument("--papers", required=True, type=Path)
    ap.add_argument("--out", default=HERE.parent, type=Path)
    ap.add_argument("--skip-data", action="store_true", help="code, docs inputs and paper outputs only")
    a = ap.parse_args()
    study, papers, out = a.study.expanduser().resolve(), a.papers.expanduser().resolve(), a.out.resolve()
    eab = papers / "paper-eab"

    # the study package and scripts
    pkg = out / "study" / "decide"
    shutil.rmtree(pkg, ignore_errors=True)
    for src in sorted((study / "decide").rglob("*.py")):
        rel = src.relative_to(study / "decide")
        if rel.parts[0] in DIRS_EXCLUDE or rel.name in MODULES_EXCLUDE or "__pycache__" in rel.parts:
            continue
        write_text(pkg / rel, scrub(src.read_text()))
    scripts = out / "study" / "scripts"
    shutil.rmtree(scripts, ignore_errors=True)
    for s in SCRIPTS:
        write_text(scripts / Path(s).name, scrub((study / s).read_text()))
    for pat in SHELL:
        for src in sorted(study.glob(pat)):
            if src.name == "demo.sh":
                continue
            write_text(scripts / src.name, scrub(src.read_text()))

    # the generators of the paper's numbers, tables and figures (outputs go to paper/, inputs come from study/)
    ana = out / "analysis"
    for name in ["make_numbers.py", "make_figures.py"]:
        text = (eab / name).read_text()
        text = text.replace('HERE = os.path.dirname(os.path.abspath(__file__))',
                            'HERE = os.path.dirname(os.path.abspath(__file__))\n'
                            'PAPER = os.path.join(HERE, "..", "out")            # outputs; analysis/verify.py compares them with paper/')
        text = text.replace('DEFAULT_RESULTS = os.path.normpath(os.path.join(HERE, "..", "..", "..", "sqpe-research", "decide", "results"))',
                            'DEFAULT_RESULTS = os.path.normpath(os.path.join(HERE, "..", "study", "results"))')
        text = text.replace("The results directory is --results, else $DECIDE_RESULTS, else ../../../sqpe-research/decide/results.",
                            "The results directory is --results, else $DECIDE_RESULTS, else ../study/results.")
        text = text.replace('os.path.join(HERE, "numbers.tex")', 'os.path.join(PAPER, "numbers.tex")')
        text = text.replace('os.path.join(HERE, "numbers.json")', 'os.path.join(PAPER, "numbers.json")')
        text = text.replace('os.path.join(HERE, "tables", "gen", f"{k}.tex")', 'os.path.join(PAPER, "tables", "gen", f"{k}.tex")')
        text = text.replace('OUT = os.path.join(HERE, "figures", "gen")', 'OUT = os.path.join(PAPER, "figures", "gen")')
        text = text.replace("os.path.relpath(p, HERE)", "os.path.relpath(p, PAPER)")
        if name == "make_numbers.py":
            text = patch_numbers(text)
        write_text(ana / name, scrub(text))

    # inputs from the papers' notes (an earlier blind reading of a sample; the census of benchmark queries)
    notes = out / "notes" / "steps"
    shutil.rmtree(out / "notes", ignore_errors=True)
    for rel in ["E7-gold/ceilings.csv", "census/census.csv"]:
        write_text(notes / rel, scrub((papers / "notes" / "steps" / rel).read_text()))
    lab = pd.read_csv(papers / "notes" / "steps" / "E7-gold" / "labels.csv", dtype=str, keep_default_na=False)
    lab.loc[lab.atom.isin(["positive", "negative"]), "reason"] = ""     # Movies and Products notes may quote reviews
    (notes / "E7-gold").mkdir(parents=True, exist_ok=True)
    lab.to_csv(notes / "E7-gold" / "labels.csv", index=False)
    census = pd.read_csv(notes / "census" / "census.csv", dtype=str, keep_default_na=False)
    if "source_file" in census.columns:
        census["source_file"] = census.source_file.map(lambda s: re.sub(r"^.*/(SemBench|LROBench|UDA-Bench|sembench|lrobench|uda-bench)/", r"\1/", s))
    census.to_csv(notes / "census" / "census.csv", index=False)

    # the paper's generated files as the paper has them: what out/ must reproduce (analysis/verify.py)
    paper = out / "paper"
    shutil.rmtree(paper, ignore_errors=True)
    (paper / "figures" / "gen").mkdir(parents=True)
    shutil.copy2(eab / "numbers.tex", paper / "numbers.tex")
    write_text(paper / "numbers.json", scrub((eab / "numbers.json").read_text()))
    shutil.copytree(eab / "tables" / "gen", paper / "tables" / "gen")
    for f in (eab / "figures" / "gen").iterdir():
        if f.suffix == ".pdf":
            shutil.copy2(f, paper / "figures" / "gen" / f.name)
    write_text(paper / "figures" / "gen" / "data.json", public((eab / "figures" / "gen" / "data.json").read_text()))

    if a.skip_data:
        return 0
    # data: layer 1 (the generators' inputs), the tapes, the public domain database, the tier counts
    res, dat = out / "study" / "results", out / "study" / "data"
    shutil.rmtree(res, ignore_errors=True)
    shutil.rmtree(dat, ignore_errors=True)
    files = [l.strip() for l in (LOCAL / "layer1.txt").read_text().splitlines() if l.strip()]
    rels = ["results/" + f for f in files]
    for pat in TAPES + RECORDS:
        rels += [str(p.relative_to(study)) for p in sorted(study.glob(pat))
                 if not pat.startswith("results/llm/") or public(p.relative_to(study).parts[2]) in PAPER_LLMS]
    seen = set()
    for rel in rels:
        if rel in seen:
            continue
        seen.add(rel)
        copy_file(study / rel, out / "study" / public(rel), rel)
    for rel in DATA:
        copy_file(study / rel, out / "study" / rel, rel)
    tier_counts(study, res / "domains" / "tier_counts.csv")
    # list prices of the hosted models the study used (the gateway's price list covers many more)
    used = json.loads((study / "results/rev1/frontier/deciders.json").read_text())
    ann = json.loads((study / "results/rev1/frontier/annotators.json").read_text())
    models = {v["model"] for v in used.values()} | {ann[k] for k in ("a1", "a1_substitute", "a2", "adj")}
    prices = json.loads((study / "results/rev1/frontier/prices.json").read_text())
    write_text(res / "rev1" / "frontier" / "prices.json",
               public(json.dumps({k: v for k, v in prices.items() if k in models}, indent=1)) + "\n")
    write_manifest(out)
    return 0


def patch_numbers(text: str) -> str:
    """Two changes to the paper's make_numbers.py: tier counts from results/domains/tier_counts.csv when a domain
    database is absent (Movies and Products are not redistributed), and sources relative to the results folder."""
    old = '        path = os.path.join(base, db)\n        if not os.path.exists(path):\n            continue\n'
    new = ('        path = os.path.join(base, db)\n        if not os.path.exists(path):\n'
           '            tc = os.path.join(R, "domains", "tier_counts.csv")\n'
           '            if not os.path.exists(tc):\n                continue\n'
           '            for r in pd.read_csv(tc).query("db == @db").itertuples():\n'
           '                T = r.tier.upper()\n'
           '                n.add(f"Stat{name}Items{T}", f"{r.items:,}", int(r.items), f"data/bench/{db}", f"{table} rows in tier {T}")\n'
           '                n.add(f"Stat{name}Roots{T}", f"{r.roots:,}", int(r.roots), f"data/bench/{db}", f"root entities in tier {T}")\n'
           '            continue\n')
    assert old in text, "bench_stats changed; update maint/export.py"
    text = text.replace(old, new)
    old = "        step(n, R)\n"
    new = ("        step(n, R)\n"
           "    for v in n.items.values():          # sources relative to the results folder, not this machine\n"
           "        v[\"source\"] = v[\"source\"].replace(os.path.abspath(R) + os.sep, \"\").replace(R.rstrip(os.sep) + os.sep, \"\")\n")
    assert old in text
    text = text.replace(old, new)
    # The band step reports the decision model's accuracy over the decisions of the first LLM in the order of the
    # study's gateway route names (Llama 3.1 405B, token probabilities). Renamed, that LLM is no longer first.
    # The literal below is mapped by public() like the rest of the generator.
    old = 'n.add(f"BandDM{cap}", fixed(x.dm.iloc[0], 2), x.dm.iloc[0],'
    new = ('first = "llama-3.1-405b-instruct-fp8|logprob"   # first in the order of the route names\n'
           '        n.add(f"BandDM{cap}", fixed(x.dm.loc[first], 2), x.dm.loc[first],')
    assert old in text
    text = text.replace(old, new)
    old = "        dm = x.dm.iloc[0]\n"
    new = "        dm = x.dm.loc[first]\n"
    assert old in text
    return text.replace(old, new)


def write_manifest(out: Path) -> None:
    lines = []
    for p in sorted((out / "study" / "results").rglob("*")) + sorted((out / "study" / "data").rglob("*")):
        if p.is_file():
            lines.append(f"{sha256(p)}  {p.relative_to(out)}")
    write_text(out / "release" / "MANIFEST.sha256", "\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
