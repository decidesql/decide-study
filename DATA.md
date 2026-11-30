# Data

The repository holds code, documentation and the paper's generated files. The data comes as one archive: the recorded
decisions and every result file the paper's numbers are computed from. It unpacks into `study/results/` and
`study/data/`. `release/MANIFEST.sha256` lists the SHA-256 of every file in it; `make data-check` checks them.

## What the archive holds

| Part | Path | Size | Contents |
|---|---|---|---|
| Result files | `study/results/` (the files listed in INVENTORY.md) | about 300 MB | The offline analyses' outputs that the paper's generators read. The three largest are the per-instance evaluations `bench/eval_*_s.csv`, 190 MB together. |
| Decision-model recordings | `study/results/raw/` | 45 MB | Every decision of the three decision models on tiers S and M, packed and isolated |
| Open-LLM recordings | `study/results/llm/` | 71 MB | Four LLMs in their prompt variants on tier S |
| Hosted-LLM recordings | `study/results/rev1/frontier/llm/` | 65 MB | GPT-4.1 and Gemini 2.5 Flash on tier S |
| Small-model recordings | `study/results/rev1/baselines/tapes/` | 61 MB | Zero-shot and trained small models, per label draw |
| Text reference | `study/results/rev1/frontier/text_reference_*.parquet` | 2.5 MB | The panel's labels per item and atom |
| Benchmark | `study/results/bench/instances_*.jsonl`, `census_*.csv`, `checks_*.json` | | DecideBench query instances with their lineage SQL |
| Vehicles database | `study/data/bench/nhtsa.duckdb` | 93 MB | The NHTSA complaints of 2020–2024 with tiers S, M and L and the complaint-form labels |
| Label draws | `study/data/rev1/baselines/draws_s*.parquet` | 0.9 MB | The 200-label draws (and the larger ones for the label curve) |
| Tier counts | `study/results/domains/tier_counts.csv` | | Items and roots per domain and tier, for the paper's DecideBench statistics |
| Run records | `study/results/rev1/frontier/{deciders,annotators,prices}.json`, `prompts/`, `rev1/escalation/prices_checked.csv` | | Settings, prompts and prices (RUNS.md) |

The archive packs about 560 MB of files into 177 MB (`decide-study-data-v1.tar.gz`, SHA-256 in `release/decide-study-data-v1.tar.gz.sha256`).
It is attached to the package's [v1.0 release](https://github.com/decidesql/decide-study/releases/tag/v1.0), and README.md shows how to download
and unpack it. It is rebuilt with
`tar -czf release/decide-study-data-v1.tar.gz study/results study/data`.

## Texts and their sources

| Domain | Source | Terms | In the archive |
|---|---|---|---|
| Vehicles | NHTSA consumer complaints received 2020–2024, `COMPLAINTS_RECEIVED_2020-2024.zip` from `https://static.nhtsa.gov/odi/ffdd/cmpl/` (SHA-256 `c11743646e7d6dd2466ce11667dcee9450ef9763bc7a0c9175d1c891b1fa33bb`) | US government work, public domain | the database with the texts |
| Movies | Rotten Tomatoes movies and critic reviews: Kaggle dataset `andrezaza/clapper-massive-rotten-tomatoes-movies-and-reviews`, version 4, as used by SemBench's Movie scenario (`movie.zip`; members `rotten_tomatoes_movies.csv` SHA-256 `7a2e0e33…512bf`, `rotten_tomatoes_movie_reviews.csv` SHA-256 `fce65e53…322f`) | Kaggle labels it CC0, but the reviews were scraped from Rotten Tomatoes and belong to their critics | no texts |
| Products | Amazon Reviews 2023 (McAuley Lab), `raw/review_categories/Electronics.jsonl`, first 250,000 lines, `electronics_head250k.jsonl` (SHA-256 `68528fed721ea793929211c9948fdbfa9692966da86b6666aa1d90026dd81f22`) | no license stated; the McAuley Lab asks that it be cited (Hou et al., 2024) | no texts |

For Movies and Products, the archive holds what the analyses need without the texts:

- item identifiers and labels derived from the source metadata (the critic's fresh or rotten verdict; star-rating classes);
- every model's answers and probabilities;
- the text reference's labels.

The texts are left out. So are the LLMs' free-text replies (`reply` is empty) and the reference readers' reasons, since both can quote a text. The full URLs of the downloads are in `decide-sql`'s `datasets.py`, which fetches and checks the same files.

**Rebuilding the databases.** Put the downloads under `downloads/` as below. `make domains` builds Movies and Products; the Vehicles database ships, and `cd study && python -m decide.bench_nhtsa` rebuilds it from its download.

```
downloads/nhtsa-2020-2024/COMPLAINTS_RECEIVED_2020-2024.zip
downloads/sembench-movie/movie.zip
downloads/electronics_head250k.jsonl      # head -n 250000 of Electronics.jsonl
```

The builders are `study/decide/bench_{nhtsa,movies,products}.py`; they write `study/data/bench/*.duckdb`. With the downloads above, on 17 November 2026:

- The three rebuilt databases equal the study's own, table by table and row by row, texts and labels included.
- The tier-S texts of Movies (9,800 items) and Products (9,460 items) hash to the text hashes that decide-sql publishes for the same items.

## Which engines have recordings

The paper's engine tables and decide-sql's leaderboard show 22 deciders. Every one has its decisions in the archive:

| Family | Deciders | Recordings |
|---|---|---|
| Decision models | pplx-decider, pplx-flash, elephant-1 | `results/raw/` |
| Open LLMs, verbal and few-shot | gpt-oss-120b, Llama 4 Maverick, Mistral Large 3 | `results/llm/<model>/{zero,few}/` |
| Open LLMs, token probabilities | Mistral Large 3, Llama 3.1 405B | `results/llm/<model>/logprob/` |
| Hosted LLMs, verbal and token | GPT-4.1, Gemini 2.5 Flash | `results/rev1/frontier/llm/` |
| Small models, zero-shot | GLiClass, NLI (BART), NLI (DeBERTa) | `results/rev1/baselines/tapes/` (`gliclass`, `nli`, `nli-deberta`) |
| Small models, trained on the labels | LR on e5, MiniLM and Qwen3 embeddings; SetFit (e5) | `results/rev1/baselines/tapes/`, one shard per label draw |

The cascades (a decision model with an LLM inside a band) are not separate recordings. `bench_eval.py` and `crossref.py`
compose them from the two recordings.

The following are precomputed results without their underlying recordings in this archive:

- the post-cutoff slice of Appendix J;
- the component atoms of DecideBench 1.1 (Appendix I);
- SemBench's larger scenarios (Appendix G);
- the LLM reruns behind the run-to-run variation;
- the earlier pilot suites behind the calibration table.

README.md lists them with their sizes.
