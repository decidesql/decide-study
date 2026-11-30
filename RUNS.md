# How the decisions were recorded

What each recording is, which model made it and with which settings, as far as the runs themselves record it. The
paper's Appendix A ("Questions and Prompts") states the same in prose. Items the runs did not record are listed under
"Gaps" instead of being filled in.

## Decision models

| Model | Revision | Serving | Recordings |
|---|---|---|---|
| pplx-decider-v1.2 | Hugging Face revision `cce0f3f80033e9d89d80831d5281fd72124aacce` | three replicas on three A100 (80 GB) GPUs, `/v1/systemone/batch` | `study/results/raw/<suite>/pplx-decider-v1.2/` |
| pplx-decider-flash-v1.2 | Hugging Face revision `9ff7cf9838e59df461c276b699d56b244d2af58` | one A100 | `study/results/raw/<suite>/pplx-decider-flash-v1.2/` |
| elephant-1 | `baselabs/elephant-1`; vLLM does not report the loaded revision, the deployment notes record `b3f8a93` | one A100 under vLLM | `study/results/raw/<suite>/elephant-1/` |

- **Client and packing:** `study/decide/client.py` and `study/decide/run.py`.
  - `packed` asks all of an item's questions in one request, split into requests of at most 40 questions.
  - pplx-decider-flash was rerun with at most 8 questions per request, because its answers degrade beyond about 10 (`study/scripts/flash_repack.sh`).
  - `isolated` asks one question per request. It is recorded for the packing comparison of the paper's Q1.
- **Tape layout:** one Parquet shard per batch of requests, with columns `suite, model, mode, item_id, qid, kind, gold, p, probs, error, input_tokens, server_ms, questions_in_request, ts`.
- **Questions:** in `study/decide/tasks.py`, one per atom. The paper's Appendix A quotes them.
- **Suites:**

  | Suite | Tier and domain |
  |---|---|
  | `nhtsa_s_atoms` | Vehicles, tier S |
  | `nhtsa_m_atoms` | Vehicles, tier M |
  | `movies_s_reviews` | Movies, tier S |
  | `products_s_reviews` | Products, tier S |
  | `nhtsa_s_component` | the component atoms of DecideBench 1.1 |

## Open-weight LLMs

| Model (public name) | Variants | Recordings |
|---|---|---|
| gpt-oss-120b | verbal (`zero`), few-shot (`few`) | `study/results/llm/gpt-oss-120b/{zero,few}/<suite>.jsonl` |
| Llama 4 Maverick 17B-128E, FP8 | verbal, few-shot | `study/results/llm/llama-4-maverick-17b-128e-fp8/…` |
| Mistral Large 3 675B (2512), FP4 | verbal, few-shot, token (`logprob`) | `study/results/llm/mistral-large-3-675b-2512-fp4/…` |
| Llama 3.1 405B Instruct, FP8 | token | `study/results/llm/llama-3.1-405b-instruct-fp8/logprob/…` |

- **Serving:** the models were reached through an OpenAI-compatible gateway (`study/decide/llm.py`). The recordings use the public model names above in place of the gateway's route names.
- **Prompts:** `SYSTEM` and the few-shot construction in `study/decide/llm.py`.
  - The few-shot variant uses four positive and four negative examples per atom, drawn once with seed `FEW_SEED = 20261108`.
- **Generation:** temperature 0, up to 4,000 output tokens for the verbal and few-shot variants; 3 tokens with the 10 most likely tokens for the token variant.
- **Parsing (verbal):** the reply ends in `FINAL: YES|NO` and `CONFIDENCE: c`.
  - p = c/100 for yes and 1 − c/100 for no.
  - A reply without a parsable answer is retried up to six times. The last record per decision counts.
- **Parsing (token):** P(yes) is the probability mass of the tokens reading YES over that of YES or NO, at the first position where either appears.
- **Record fields:** `item_id, qid, answer, conf, reply, prompt_tokens, completion_tokens, ms, wait_ms`. For Movies and Products, `reply` is empty in this artifact (see DATA.md).

## Hosted LLMs

The settings of each variant are recorded in `study/results/rev1/frontier/deciders.json`, and the recordings are in `study/results/rev1/frontier/llm/<model>/<variant>/`.

| Model | Provider model | Settings |
|---|---|---|
| GPT-4.1 | `azure/gpt-4.1-2025-04-14` | temperature 0; verbal up to 1,000 tokens, token variant 3 tokens with log-probabilities |
| Gemini 2.5 Flash | `vertex_ai/gemini-2.5-flash` | temperature 0, thinking disabled; same variants |

- **When:** both models were recorded on 9 November 2026.
- **Refusals:** a provider's content-filter refusal has no answer (`study/decide/frontier.py`, `refusals.csv`).
- **Verbal replies:** they also carry token probabilities, from which P(yes) is read at the answer token after `FINAL:` (`pfinal_vs_logprob_*.csv`).

## The text reference

The reference is built by a panel of LLM readers and an adjudicator from three vendors (`study/decide/annotate.py`):

- **Configuration:** `study/results/rev1/frontier/annotators.json`.
- **Prompts:** `study/results/rev1/frontier/prompts/annotator_<domain>.txt`.
- **Final labels:** `study/results/rev1/frontier/text_reference_<domain>.parquet`, one row per item and atom.
  - Each row holds every reader's label, the adjudicator's label where needed, the final label and its source, an ambiguity flag, the metadata gold, and leave-one-vendor-out labels.
  - The readers' reasons quote the text. They are kept for Vehicles and dropped for Movies and Products.

## Small models

Small models are trained or run on the same 200 labels per atom (`study/decide/baselines.py`, `baselines_ft.py`, `baselines_eval.py`):

- **Recordings:** `study/results/rev1/baselines/tapes/<suite>/<model>/`. Trained models have one shard per label draw (`rep`), with `p` and the cross-fitted Platt `p_cal`.
- **Label draws:** `study/data/rev1/baselines/draws_s.parquet` (200 labels per atom) and `draws_s_more.parquet` (400, 800 and 1,600).
- **Model sources:** Hugging Face, retrieved with the revisions current on 9 November 2026. The run notes did not pin them; see the gaps below.

## Labels, calibration and rules

- **Label budget:** 200 labels per atom and engine, drawn as 40 from each of five equal-size quantile strata of the engine's own probability, with inverse-inclusion weights (`study/decide/metrics.py`, `_sample`).
  - `bench_eval.engines` draws them from one random stream seeded `17`, five draws per engine.
  - The 25-draw tables use `study/decide/stats.py` with `SEED = 20261109`.
- **Calibration:** a Platt map fit on the labeled decisions with their weights (`metrics.fit_map(..., "platt")`). Under the tuned and late rules, labeled decisions take their labeled values.
- **Rules:**
  - *as-is*: each decision at 0.5.
  - *tuned*: one threshold that minimizes the expected error of the answers.
  - *late* (`prob`): decide at the answer marginal.

  All three are in `bench_eval.py` and `escalate.py` (`lit_stats`, `best_threshold`, `answer_prob`).
- **Domain samples:** tiers S and M are drawn with seed `20261107` (Vehicles, Movies) and `20261108` (Products) in the `bench_*.py` builders.

## Prices

- **Open LLMs:** list prices checked on 9 November 2026, with sources, in `study/results/rev1/escalation/prices_checked.csv`. The prices used are `PRICES` in `study/decide/cost_rev.py`.
- **GPU time:** an A100 (80 GB) GPU-hour costs low $1.79, central $3.19 and high $3.43 (`GPU_HOUR`).
- **Decision-model APIs:** list prices in `DM_LIST_PRICE`.
- **Hosted models:** per-token prices as recorded by the gateway in `study/results/rev1/frontier/prices.json`, limited to the models used.
- **Decision models' GPU time:** measured with the server kept busy (`study/results/rev1/throughput/saturated.json`). The script that timed it ran against the study's GPU server and is not included.

## Gaps

- **elephant-1:** its exact revision was not reported by the serving software; only the deployment note (`b3f8a93`) records it.
- **Open LLMs:** the gateway did not report a provider-side revision. The model names and quantizations are as served on the recording dates in the shards (`ts`) and records.
- **Small models:** the Hugging Face revisions of the models (bart-large-mnli, deberta-v3-large-zeroshot-v2.0, gliclass-modern-base-v3.0, e5-base-v2, all-MiniLM, Qwen3-Embedding-0.6B) were not pinned.
- **Judge:** the gpt-oss-120b judge's cache (`results/judge/`) from the first escalation passes is not included. The paper's escalation results replay the recorded LLM answers (`crossref.py`) or resolve decisions with the gold (`escalate.py --oracle gold`).
