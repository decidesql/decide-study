"""Write INVENTORY.md: every table, figure and number of the paper, the generator step that makes it, the result files
that step reads, and the study code that wrote those files.

    python maint/inventory.py            # run from the artifact root, with the data in study/

The file list per step is traced (Python's audit hook on file opens) while analysis/make_numbers.py runs step by step;
the producers below were read from the study's code and its run notes.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = str(ROOT / "study" / "results")

TABLES = {  # generated table -> (label, where, caption)
    "ceilings": ("tab:ceilings", "DecideBench", "Gold ceilings on tier S from the text reference"),
    "calibration": ("tab:calibration", "Q1: Calibration from Few Labels", "Calibration of the decision models over the labeled suites"),
    "engines": ("tab:engines", "Q2: Decision Models Against LLMs", "Every decider on DecideBench tier S as an engine with its best rule (25 label draws)"),
    "bench": ("tab:bench", "Q2: Decision Models Against LLMs", "DecideBench tier S per template: answer error against the gold"),
    "cascades": ("tab:cascades", "Appendix: Statistical Details", "The cascades of the per-template table"),
    "rules": ("tab:rules", "Q4: Answers with Many Decisions", "Decision rules across templates"),
    "ceilci": ("tab:ceilci", "Appendix: Gold Ceilings", "Gold ceilings with intervals"),
    "ceile7": ("tab:ceile7", "Appendix: Gold Ceilings", "Ceilings from the earlier blind reading of a stratified sample"),
    "textref": ("tab:textref", "Appendix: The Text Reference", "Text reference on tier S, per atom"),
    "baselines": ("tab:baselines", "Appendix: Statistical Details", "Small models trained on the same labels"),
    "baselinesmore": ("tab:baselinesmore", "Appendix: Statistical Details", "Further rows of the small-model table"),
    "textsens": ("tab:textsens", "Appendix: Engines Against the Text Reference", "Best decision model minus best open LLM engine, per reference"),
    "textcells": ("tab:textcells", "Appendix: Engines Against the Text Reference", "Movies decisions against both references"),
    "benchtext": ("tab:benchtext", "Appendix: Engines Against the Text Reference", "The per-template table against the text reference"),
    "sembench": ("tab:sembench", "Appendix: SemBench Queries", "SemBench text queries against SemBench's human gold"),
    "semsum": ("tab:semsum", "Appendix: SemBench Queries", "The values of Figure 1: SemBench queries on which elephant-1 matches or beats gpt-oss-120b"),
    "semwide": ("tab:semwide", "Appendix: SemBench Queries", "Every SemBench query that decision questions can answer, without labels"),
    "census": ("tab:census", "Appendix: SemBench Queries", "Lineage shapes of semantic-query benchmarks"),
    "escllm": ("tab:escllm", "Appendix: Escalation and Cost Details", "Escalation to every LLM variant on the 13 queries"),
    "cascadesim": ("tab:cascadesim", "Appendix: Escalation and Cost Details", "Cascades with oracle-relative guarantees"),
    "costs": ("tab:costs", "Appendix: Escalation and Cost Details", "Cost of deciding on DecideBench tier S"),
    "v11engines": ("tab:v11", "Appendix: DecideBench Version 1.1", "DecideBench version 1.1"),
    "postcutoff": ("tab:postcutoff", "Appendix: Complaints Received After the Models' Release", "Complaints received after the models' release"),
}
FIGURES = {  # make_figures.py function -> (file, label, where, caption, inputs)
    "fig_sembench": ("sembench", "fig:semsum", "Introduction", "SemBench queries on which elephant-1 matches or beats gpt-oss-120b without labels: quality, cost and time per query",
                     ["rev1/sembench_headline/wide.csv", "rev1/sembench_headline/headline.csv"]),
    "fig_references": ("references", "fig:references", "Q2: Decision Models Against LLMs", "Answer error of every engine under each reference",
                       ["rev1/textref/table6.csv"]),
    "fig_escalation": ("escalation", "fig:escalation", "Q3: Escalation to an LLM", "Escalation on tier S (query-aware selection, late rule)",
                       ["rev1/escalation/fig2_bands.csv"]),
    "fig_band": ("band", "fig:band", "Q3: Escalation to an LLM", "Accuracy by bin of the decision model's calibrated probability",
                 ["band/band_s.csv"]),
    "fig_selection": ("selection", "fig:selection", "Q4: Answers with Many Decisions", "Errors per query against decisions resolved, by selection rule",
                      ["rev1/escalation/fig4_bands.csv"]),
}
INLINE = [("tab:domains", "DecideBench", "DecideBench domains and atoms (typed in the paper; counts are macros of `bench_stats`)"),
          ("tab:templates", "DecideBench", "DecideBench query templates and the lineage of one answer (typed in the paper)"),
          ("fig:sql", "DecideSQL: The Testbed", "A DecideBench query in DecideSQL (a listing)")]

OFF, LIVE, PART = "offline", "model calls", "offline, inputs partly outside the artifact"
PRODUCERS = [  # (regex on the results path, producer, command, how it runs)
    (r"^pilot/", "decide/analyze.py", "python -m decide.analyze", PART + ": the pilot label sets (data/pilot) are not included"),
    (r"^decisions/", "decide/decisions.py", "python -m decide.decisions", OFF),
    (r"^cost/", "decide/cost.py", "python -m decide.cost", OFF),
    (r"^db_check/", "decide/db_check.py", "python -m decide.db_check", "replay offline; its two live runs call a decision model"),
    (r"^dependence/", "decide/dependence.py", "python -m decide.dependence", OFF),
    (r"^band/", "decide/band.py", "python -m decide.band", OFF),
    (r"^escalate/m/", "decide/escalate.py", "python -m decide.escalate --tier m --oracle gold --budgets 0,100,200,400,800,1600", OFF),
    (r"^bench/instances", "decide/bench_queries.py", "python -m decide.bench_queries --tier s", OFF),
    (r"^bench/eval_.*_m\.csv", "decide/bench_eval.py", "python -m decide.bench_eval --tier m --domains vehicles --reps 3", OFF),
    (r"^bench/eval_", "decide/bench_eval.py", "python -m decide.bench_eval --tier s", OFF),
    (r"^llm/", "decide/llm.py", "scripts/llm_s.sh, scripts/llm_products.sh", LIVE + " (the recordings themselves)"),
    (r"^rev1/baselines/eval_", "decide/baselines_eval.py", "python -m decide.baselines_eval", OFF + " from the small models' recordings"),
    (r"^rev1/baselines/", "decide/baselines_eval.py", "python -m decide.baselines_eval --summary-only", OFF),
    (r"^rev1/bench_v11/sembench/", "decide/sembench_full.py", "python -m decide.sembench_full --engine ... --part ... ecom_q7",
     LIVE + "; scoring needs SemBench"),
    (r"^rev1/bench_v11/(table6|gaps|cascades)_v11", "scripts/table6_v11.py", "python scripts/table6_v11.py",
     PART + ": reads the post-cutoff evaluation's tier-S v1.1 results"),
    (r"^rev1/bench_v11/", "decide/bench_v11.py", "python -m decide.bench_v11 eval (recorded by scripts/rev1_bench_v11_{dm,llm}.sh)",
     PART + ": the v1.1 recordings are not included"),
    (r"^rev1/ceilings/", "decide/ceilings_rev.py", "python -m decide.ceilings_rev all", OFF),
    (r"^rev1/escalation/band_zones", "decide/band_rev.py", "python -m decide.band_rev --text", OFF),
    (r"^rev1/escalation/cascade_sim", "decide/cascade_sim.py", "python -m decide.cascade_sim", OFF),
    (r"^rev1/escalation/cost_crossover", "scripts/rev1_price_crossover.py", "python scripts/rev1_price_crossover.py", OFF),
    (r"^rev1/escalation/cost_", "decide/cost_rev.py", "python -m decide.cost_rev", OFF),
    (r"^rev1/escalation/crossref_", "decide/crossref.py", "python -m decide.crossref --set esc13 --reps 5",
     OFF + " (replays the recorded LLM answers)"),
    (r"^rev1/escalation/lineage_", "decide/lineage_check.py", "python -m decide.lineage_check", OFF),
    (r"^rev1/escalation/refs_disagree", "scripts/rev1_refs_disagree_ci.py", "python scripts/rev1_refs_disagree_ci.py", OFF),
    (r"^rev1/escalation/three_refs_truthtext", "scripts/rev1_truthtext_report.py", "python scripts/rev1_truthtext_report.py", OFF),
    (r"^rev1/escalation/", "decide/esc_report.py", "python -m decide.esc_report", OFF),
    (r"^rev1/frontier/llm/", "decide/frontier_deciders.py", "python -m decide.frontier_deciders --model ... --variant ... --items all",
     LIVE + " (hosted LLMs; the recordings themselves)"),
    (r"^rev1/frontier/text_reference_(movies|products|vehicles)", "decide/annotate.py",
     "python -m decide.annotate --build (readers: scripts/rev1_annotate.sh, scripts/rev1_adjudicate.sh)",
     LIVE + " for the readers; the final labels are recorded here"),
    (r"^rev1/frontier/pfinal", "decide/frontier_deciders.py", "python -m decide.frontier_deciders --report", OFF),
    (r"^rev1/frontier/", "decide/frontier_summary.py", "python -m decide.frontier_summary", OFF),
    (r"^rev1/postcutoff/(cutoffs|text_reference)", "decide/postcutoff.py", "python -m decide.postcutoff cutoffs | python -m decide.postcutoff textref",
     "downloads 2025-2026 complaints; " + LIVE),
    (r"^rev1/postcutoff/", "decide/postcutoff_eval.py", "python -m decide.postcutoff eval",
     PART + ": the post-cutoff recordings are not included"),
    (r"^rev1/sembench_headline/(census|headline_totals)", "decide/census_expressible.py", "python -m decide.census_expressible --final",
     "rules offline; two frontier models judged some queries (recorded)"),
    (r"^rev1/sembench_headline/", "decide/sembench_headline.py", "python -m decide.sembench_headline --table",
     OFF + " from the collected SemBench runs"),
    (r"^rev1/stats/label_curve/", "decide/label_curve.py", "python -m decide.label_curve curve | python -m decide.label_curve design", OFF),
    (r"^rev1/stats/label_design/", "decide/label_curve.py", "python -m decide.label_curve design", OFF),
    (r"^rev1/stats/variance/", "decide/variance.py", "python -m decide.variance analyze",
     PART + ": the LLM reruns are not included"),
    (r"^rev1/stats/", "decide/stats.py", "python -m decide.stats intervals | python -m decide.stats selection | python -m decide.stats calibration", OFF),
    (r"^rev1/textref/", "decide/textref_eval.py", "python -m decide.textref_eval run | python -m decide.textref_eval cascades | python -m decide.textref_eval curve", OFF),
    (r"^rev1/throughput/", "(not included)", "timed on the study's GPU server", "a measurement on the GPU server"),
    (r"^rev1/tierm/", "decide/tierm_rev.py", "python -m decide.tierm_rev decisions | python -m decide.tierm_rev rules | python -m decide.tierm_rev summary", OFF),
    (r"^sembench/", "decide/sembench.py", "python -m decide.sembench --engine ... --part movie cars", LIVE + "; scoring needs SemBench"),
    (r"^domains/", "maint/export.py", "tier counts of the three domain databases", OFF),
]


def producer(rel: str):
    for pat, mod, cmd, how in PRODUCERS:
        if re.search(pat, rel):
            return mod, cmd, how
    return "?", "?", "?"


def trace_steps():
    sys.path.insert(0, str(ROOT / "analysis"))
    cur = {"step": None}
    reads = defaultdict(set)

    def hook(event, a):
        if cur["step"] and event == "open" and a and isinstance(a[0], (str, bytes, os.PathLike)):
            p = os.path.realpath(os.fsdecode(a[0]))
            if p.startswith(os.path.realpath(R)):
                reads[cur["step"]].add(os.path.relpath(p, os.path.realpath(R)))
            elif "/notes/steps/" in p:
                reads[cur["step"]].add("notes/steps/" + p.split("/notes/steps/")[1])
    sys.addaudithook(hook)
    spec = importlib.util.spec_from_file_location("mn", ROOT / "analysis" / "make_numbers.py")
    mn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mn)
    src = (ROOT / "analysis" / "make_numbers.py").read_text()
    steps = re.search(r"for step in \((.*?)\):", src, re.S).group(1)
    steps = [s.strip() for s in steps.replace("\n", " ").split(",") if s.strip()]
    n = mn.Numbers()
    out = {}
    for s in steps:
        m0, t0 = set(n.items), set(n.tables)
        cur["step"] = s
        getattr(mn, s)(n, R)
        cur["step"] = None
        out[s] = {"macros": sorted(set(n.items) - m0), "tables": sorted(set(n.tables) - t0), "reads": sorted(reads[s]),
                  "doc": (getattr(mn, s).__doc__ or "").strip().split("\n")[0]}
    return out


def main() -> None:
    steps = trace_steps()
    table_step = {t: s for s, v in steps.items() for t in v["tables"]}
    files = sorted({f for v in steps.values() for f in v["reads"]} | {f for *_, ins in FIGURES.values() for f in ins})
    L = ["# Inventory", "",
         "Every table, figure and number of the paper \"Do Semantic Query Engines Need LLMs? An Experimental Study of "
         "Decision Models\", traced to the files it is computed from and to the study code that wrote those files. "
         "Generated by `python maint/inventory.py`.", "",
         "The study runs in three layers:", "",
         "1. **Recordings.** Every decision a model made (decision models, open and hosted LLMs, small models, the "
         "text-reference panel), recorded once. Recording them needs the models; this artifact ships the recordings.",
         "2. **Offline analyses.** The study's modules (`study/decide/`) replay the recordings into result files "
         "(`study/results/`): engines, rules, label draws, escalation, intervals.",
         "3. **The paper's generators.** `analysis/make_numbers.py` and `analysis/make_figures.py` turn the result files "
         "into the macros of `numbers.tex`, the generated tables and the figures; `analysis/verify.py` compares them "
         "with the paper's own files in `paper/`.", "",
         "Layer 3 reproduces the paper exactly from the shipped result files (`make check`). Which layer-2 commands "
         "were rerun and checked is listed in README.md.", "",
         "## Tables and figures", "",
         "| Paper | Section | Generated file | Generator step | Result files read |", "|---|---|---|---|---|"]
    for t, (lab, where, cap) in TABLES.items():
        s = table_step.get(t, "?")
        L.append(f"| `{lab}`: {cap} | {where} | `tables/gen/{t}.tex` | `{s}` | " +
                 ", ".join(f"`{f}`" for f in steps.get(s, {}).get("reads", [])) + " |")
    for fn, (f, lab, where, cap, ins) in FIGURES.items():
        L.append(f"| `{lab}`: {cap} | {where} | `figures/gen/{f}.pdf` | `make_figures.{fn}` | " +
                 ", ".join(f"`{x}`" for x in ins) + " |")
    for lab, where, cap in INLINE:
        L.append(f"| `{lab}`: {cap} | {where} | (in the paper's source) | — | — |")
    L += ["", "## Numbers in the text", "",
          "Each step of `analysis/make_numbers.py` defines a group of macros (their names, values, sources and "
          "definitions are in `paper/numbers.json`). The table lists, per step, the macros it defines and the files "
          "it reads.", "",
          "| Step | What it computes | Macros | Tables | Result files read |", "|---|---|---|---|---|"]
    for s, v in steps.items():
        ms = v["macros"]
        mtxt = f"{len(ms)}: " + ", ".join(f"`{m}`" for m in ms[:6]) + (", …" if len(ms) > 6 else "")
        L.append(f"| `{s}` | {v['doc'] or '—'} | {mtxt} | {', '.join(v['tables']) or '—'} | " +
                 ", ".join(f"`{f}`" for f in v["reads"]) + " |")
    L += ["", "## Result files and the code that wrote them", "",
          "Paths are under `study/results/` (the two `notes/steps/` files come from the authors' notes and are in "
          "`notes/`). \"offline\" means the command replays recordings only; \"model calls\" means it records new "
          "decisions and cannot rerun without the models.", "",
          "| Result file | Written by | Command | How it runs |", "|---|---|---|---|"]
    for f in files:
        if f.startswith("notes/"):
            L.append(f"| `{f}` | the authors' blind reading of a sample (E7) or census of benchmark queries | — | "
                     "manual |")
            continue
        mod, cmd, how = producer(f)
        cmds = " or ".join(f"`{c.strip()}`" for c in cmd.split(" | "))
        L.append(f"| `{f}` | `{mod}` | {cmds} | {how} |")
    (ROOT / "INVENTORY.md").write_text("\n".join(L) + "\n")
    print(f"INVENTORY.md: {len(TABLES)} tables, {len(FIGURES)} figures, {sum(len(v['macros']) for v in steps.values())} "
          f"macros, {len(files)} files; producers unknown: {[f for f in files if producer(f)[0] == '?']}")


if __name__ == "__main__":
    main()
