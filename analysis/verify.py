"""Compare the regenerated outputs (out/) with the paper's own generated files (paper/).

    python analysis/verify.py            exit 1 on any difference

Checked: every macro of numbers.tex (its typeset text), numbers.json (text and value of every macro), every generated
table (tables/gen/*.tex, byte for byte) and the data plotted in each figure (figures/gen/data.json). The figure PDFs are
not compared: their bytes depend on the matplotlib build.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER, OUT = ROOT / "paper", ROOT / "out"


def same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return (math.isnan(a) and math.isnan(b)) or a == b
        except TypeError:
            return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def main() -> int:
    bad = []
    if (PAPER / "numbers.tex").read_text() != (OUT / "numbers.tex").read_text():
        bad.append("numbers.tex")
    pj, oj = (json.loads((d / "numbers.json").read_text()) for d in (PAPER, OUT))
    for k in sorted(set(pj) | set(oj)):
        if k not in pj or k not in oj or pj[k]["text"] != oj[k]["text"] or not same(pj[k]["value"], oj[k]["value"]):
            bad.append(f"numbers.json: {k}")
    tables = sorted(p.name for p in (PAPER / "tables" / "gen").glob("*.tex"))
    for t in tables:
        o = OUT / "tables" / "gen" / t
        if not o.exists() or o.read_text() != (PAPER / "tables" / "gen" / t).read_text():
            bad.append(f"tables/gen/{t}")
    pf, of = (json.loads((d / "figures" / "gen" / "data.json").read_text()) for d in (PAPER, OUT))
    for k in sorted(set(pf) | set(of)):
        if not same(pf.get(k), of.get(k)):
            bad.append(f"figures/gen/data.json: {k}")
    n = len(pj)
    if bad:
        print(f"{len(bad)} differences:")
        for b in bad:
            print("  " + b)
        return 1
    print(f"identical to the paper: {n} macros, {len(tables)} tables, {len(pf)} figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
