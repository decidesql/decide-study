# Decision models in semantic query engines: the study's reproduction package

This package reproduces the experimental study "Do Semantic Query Engines Need LLMs? An Experimental Study of Decision
Models". The paper, with Appendices A–J, is [docs/paper-extended.pdf](docs/paper-extended.pdf). This package holds:

- the recorded decisions of every model the study ran;
- the study's analysis code, which turns those recordings into result files;
- the generators that turn the result files into the paper's numbers, tables and figures.

From the shipped files, `make check` regenerates every number, table and plotted series of the paper and compares
them with the paper's own.

The engine the study uses as its testbed, DecideSQL, is released separately as
[decide-sql](https://github.com/decidesql/decide-sql). Its bundle holds a subset
of the same recordings for its interface. This package is the study: DecideBench, the experiments, and the recordings
behind every result.

## Quick start

Python 3.12:

```bash
pip install -r requirements.txt
curl -L -o release/decide-study-data-v1.tar.gz \
  https://github.com/decidesql/decide-study/releases/download/v1.0/decide-study-data-v1.tar.gz
shasum -a 256 -c release/decide-study-data-v1.tar.gz.sha256   # the archive this package was checked with
tar -xzf release/decide-study-data-v1.tar.gz                  # unpacks into study/results and study/data (DATA.md)
make data-check                                               # the files match release/MANIFEST.sha256
make check                                                    # regenerate the paper's files in out/, compare with paper/
```

`make check` takes about ten seconds. It prints `identical to the paper: 515 macros, 23 tables, 5 figures`. It
compares the data each figure plots, not the PDFs; drawing Figure 1 itself needs `pdflatex` with the `libertine` and
`newtx` packages, as the paper does, and without them `make check` says it skipped that drawing.

To rerun the analyses themselves from the recordings:

```bash
make replay          # about 3 minutes: the tier-S evaluation of Vehicles, whose texts ship in the archive
make domains         # build the Movies and Products databases from the original downloads (DATA.md)
make replay-all      # about 8 more minutes: band, dependence, decisions, and the Movies and Products evaluation
```

Each replay works on a copy of `study/` in `work/`. It compares the result files it rewrote with the shipped ones,
then regenerates the paper's files from the rerun results and compares them with the paper.
`python analysis/replay.py --all-domains --long` adds the duplicate-narrative analysis, which takes about ten minutes.

Every target refuses network connections other than to this machine (`maint/offline/`), so none can call a model.

## Layout

| Path | Contents |
|---|---|
| `docs/paper-extended.pdf` | The paper with Appendices A–J |
| `paper/` | The paper's generated files: `numbers.tex` and `numbers.json` (every number in the text, with its source and definition), `tables/gen/*.tex`, and the figures with their plotted data |
| `analysis/` | The paper's generators (`make_numbers.py`, `make_figures.py`), `verify.py` and `replay.py` |
| `study/decide/` | The study's code: domain builders, benchmark generation, recording drivers and every offline analysis |
| `study/scripts/` | Shell drivers of the recording runs, and four small analysis scripts |
| `study/results/`, `study/data/` | The data archive: recordings, result files, the Vehicles database |
| `notes/steps/` | Two inputs from the authors' notes: an earlier blind reading of a stratified sample (E7) and a census of benchmark queries |
| `INVENTORY.md` | Every table, figure and number of the paper, the files it is computed from, and the code and command that wrote them |
| `RUNS.md` | How the decisions were recorded: models, revisions, prompts, parsing, packing, seeds, calibration, prices |
| `DATA.md` | The archive's contents, the sources and terms of the texts, and how to rebuild the databases |
| `maint/` | Tools that rebuilt this package from the study's working directory and that write INVENTORY.md |

## What was checked

All checks ran offline on 17 November 2026; `make check` ran again on 1 December 2026, when Figure 1 was added.

| Check | Result |
|---|---|
| Paper's numbers, tables and figure data from the shipped result files (`make check`) | identical: 515 macros, 23 tables, the data of 5 figures |
| `decide.bench_eval --tier s --domains vehicles`, from the recordings | 592,180 rows; all but 6 identical, then `make check` identical |
| `decide.bench_eval --tier s --domains movies products`, on the rebuilt databases | 423,715 and 224,100 rows; every value identical |
| `decide.band`, `decide.dependence` | identical |
| `decide.decisions` | packing comparison identical; decision-model rows identical; LLM rows differ in `ece_cal` only (below) |
| `decide.lineage_check` (duplicate narratives, about 10 minutes) | same rows and values; the files differ only in text formatting |
| `decide.bench_{nhtsa,movies,products}` from the original downloads | databases identical to the study's; Movies and Products texts match the published hashes |
| After all of these reruns, the paper's files regenerated from the rerun results | identical |

**Known differences.** Neither reaches the paper.

1. In instance V8.01, a top-5 query, two answers tie. The rerun breaks the tie the other way in 6 of 592,180 evaluation rows.
2. `decisions.py` draws the calibration labels of all deciders from one random stream. In this package the LLMs carry their public names, so their folders are visited in a different order. The LLM rows therefore get different draws, and their post-calibration ECE (`ece_cal`) differs by up to 0.027.

For the same reason, `analysis/make_numbers.py` names explicitly the LLM whose decision coverage the band step uses. The paper's code took the first LLM in the order of the study's original model-route names.

**Not rerun here:**

- the other offline analyses listed in INVENTORY.md. Their result files are shipped, and `make check` uses them;
- everything marked "model calls" there: recording decisions, the text-reference panel, SemBench runs, and the throughput timing on the study's GPU server.

## Not included

| Material | Why | Size |
|---|---|---|
| Movies and Products texts | Not ours to redistribute; rebuilt from the original downloads (DATA.md) | — |
| Raw API caches of the hosted LLMs and the panel (`results/rev1/frontier/cache`) | They contain the texts | 1.7 GB |
| Panel readers' replies (`results/rev1/frontier/annot`) | Movies and Products replies quote the texts; the final labels are included | 23 MB |
| Post-cutoff recordings and database (Appendix J) | Not yet added; the result files are included | 189 MB + 229 MB |
| DecideBench 1.1 component-atom recordings and database (Appendix I) | Not yet added; the result files are included | 202 MB + 94 MB |
| SemBench runs beyond the shipped answers (`results/rev1/sembench_headline`) | Not yet added; SemBench's datasets come from SemBench | 40 MB |
| LLM reruns for run-to-run variation (`results/rev1/stats/variance`) | Not yet added; the summaries are included | 11 MB |
| Pilot suites behind the calibration table (`results/raw/<pilot suite>`, `data/pilot`) | Third-party NLP datasets with their own terms; not yet reviewed | 10 MB + 1.2 MB |
| gpt-oss-120b judge cache (`results/judge`) | Early escalation passes only | 1.9 MB |
| Throughput timing script | Ran against the study's GPU server; its measurements are included | — |

## License

The code is under the Apache License 2.0 (`LICENSE`). DATA.md gives the terms of the data sources.

## IBM Public Repository Disclosure

All content in this repository including code has been provided by IBM under the associated open source software
license and IBM is under no obligation to provide enhancements, updates, or support. IBM developers produced this code
as an open source project (not as an IBM product), and IBM makes no assertions as to the level of quality nor security,
and will not be maintaining this code going forward.

## Citation

If you use this package, DecideBench or the recorded decisions in your work, please cite the study:

```bibtex
@misc{hassanzadeh2026decidebench,
  author = {Oktie Hassanzadeh and Long Vu and Dharmashankar Subramanian},
  title  = {Do Semantic Query Engines Need {LLMs}? {An} Experimental Study of Decision Models},
  note   = {Under Submission},
  year   = {2026}
}
```
