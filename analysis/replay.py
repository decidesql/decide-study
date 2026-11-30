"""Rerun offline analyses from the recordings in a scratch copy of study/, compare their result files with the shipped
ones, then regenerate the paper's numbers, tables and figure data from the rerun results (out/) and compare them with
the paper (analysis/verify.py).

    python analysis/replay.py                        # Vehicles (its texts ship with the artifact)
    python analysis/replay.py --all-domains          # also Movies and Products, after `make domains`
    python analysis/replay.py --all-domains --long   # also the duplicate-narrative analysis

Network connections other than to this machine are refused (maint/offline/sitecustomize.py), so no analysis can call a
model. The scratch copy goes to work/ (about 0.6 GB).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"

RUNS = [  # (module and arguments, result files it rewrites); these need only the Vehicles database
    (["decide.bench_eval", "--tier", "s", "--domains", "vehicles"], ["bench/eval_vehicles_s.csv"]),
]
ALL_DOMAINS = [  # these read all three domain databases (`make domains` rebuilds Movies and Products)
    (["decide.band"], ["band/band_s.csv"]),
    (["decide.dependence"], ["dependence/dependence_s.csv"]),
    (["decide.decisions"], ["decisions/decisions_s.csv", "decisions/packing_s.csv"]),
    (["decide.bench_eval", "--tier", "s", "--domains", "movies", "products"],
     ["bench/eval_movies_s.csv", "bench/eval_products_s.csv"]),
]
LONG = [  # about ten minutes
    (["decide.lineage_check"], ["rev1/escalation/lineage_dups.csv", "rev1/escalation/lineage_t3.csv"]),
]
# Known, documented differences (README.md): one top-k tie on instance V8.01 breaks the other way; the LLM rows of
# decisions_s.csv draw their calibration labels from one random stream in the order of the (renamed) LLM folders.
TOLERATED = {"bench/eval_vehicles_s.csv": lambda d: d.qid.eq("V8.01").all(),
             "decisions/decisions_s.csv": lambda d: d.kind.eq("LLM").all()}


def compare(rel: str, shipped: Path, rerun: Path) -> str:
    a, b = pd.read_csv(shipped), pd.read_csv(rerun)
    if a.equals(b):
        return "identical"
    key = [c for c in a.columns if a[c].dtype == object] + (["rep"] if "rep" in a.columns else [])
    m = a.merge(b, on=key, how="outer", suffixes=("_a", "_b"), indicator=True)
    if not m._merge.eq("both").all():
        return f"DIFFERENT rows ({m._merge.value_counts().to_dict()})"
    num = [c for c in a.columns if c not in key]
    bad = pd.Series(False, index=m.index)
    for c in num:
        bad |= (m[c + "_a"] - m[c + "_b"]).abs().fillna(0) > 1e-9
    d = m[bad]
    if d.empty:
        return "same values (the files differ only in formatting or row order)"
    ok = rel in TOLERATED and TOLERATED[rel](d)
    return f"{len(d)} of {len(m)} rows differ" + (" (known: see README)" if ok else " UNEXPECTED")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-domains", action="store_true")
    ap.add_argument("--long", action="store_true", help="also the duplicate-narrative analysis (about ten minutes)")
    ap.add_argument("--keep", action="store_true", help="reuse work/ instead of copying study/ again")
    a = ap.parse_args()
    if not (a.keep and WORK.exists()):
        shutil.rmtree(WORK, ignore_errors=True)
        WORK.mkdir()
        shutil.copytree(ROOT / "study", WORK / "study")
        shutil.copytree(ROOT / "notes", WORK / "notes")
        if (ROOT / "downloads").exists():
            os.symlink(ROOT / "downloads", WORK / "downloads")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "maint" / "offline")}
    if a.all_domains and not all((ROOT / "study" / "data" / "bench" / f).exists() for f in ("movies.duckdb", "products.duckdb")):
        sys.exit("Movies and Products databases are missing: run `make domains` first (DATA.md)")
    runs = RUNS + (ALL_DOMAINS + (LONG if a.long else []) if a.all_domains else [])
    status = 0
    for args, outs in runs:
        print("running python -m " + " ".join(args), flush=True)
        r = subprocess.run([sys.executable, "-m", *args], cwd=WORK / "study", env=env, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return 1
        for rel in outs:
            res = compare(rel, ROOT / "study" / "results" / rel, WORK / "study" / "results" / rel)
            status |= "UNEXPECTED" in res or "DIFFERENT" in res
            print(f"  {rel}: {res}")
    print("regenerating the paper's files from the rerun results", flush=True)
    for script in ["make_numbers.py", "make_figures.py"]:
        subprocess.run([sys.executable, str(ROOT / "analysis" / script), "--results", str(WORK / "study" / "results")],
                       check=True, env=env, stdout=subprocess.DEVNULL)
    v = subprocess.run([sys.executable, str(ROOT / "analysis" / "verify.py")], env=env)
    return status or v.returncode


if __name__ == "__main__":
    sys.exit(main())
