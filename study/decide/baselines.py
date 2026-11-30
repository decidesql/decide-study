"""Same-label small-model baselines on DecideBench S (the review's W5): does the win come from decision models, or
from any small calibrated model that gets the same 200 in-distribution labels per atom?

    python -m decide.baselines draws [--check]       # replay bench_eval's label draws -> data/rev1/baselines/draws_s.parquet
    python -m decide.baselines draws-more            # 400 / 800 / 1600-label draws for the label curve
    python -m decide.baselines embed  --model e5     # sentence embeddings of every tier-S text (cached): minilm, e5, qwen3
    python -m decide.baselines zeroshot --model nli  # zero-shot P(yes) per decision: nli, nli-deberta, gliclass
    python -m decide.baselines train --method lr-e5 [--labels 800]   # trained deciders, one per atom and label draw
    python -m decide.baselines_eval                  # every baseline as an engine on DecideBench S (decide/baselines_eval.py)

Labels. bench_eval.engines() draws, per repetition, 200 labels per atom from five quantile strata of each engine's
own probability (metrics._sample, stratified, inverse-inclusion weights), with one generator (seed 17) consumed in
a fixed order: the decision models (elephant-1, pplx-decider, pplx-flash), then every LLM engine, atom by atom.
`draws` replays exactly that sequence and keeps every draw; the baselines use pplx-decider's draws (the same 200
items and weights per atom and repetition that the best decision model is calibrated on). `draws --check`
recomputes pplx-decider's tuned and prob answers from the replayed draws and compares them with
results/bench/eval_<domain>_s.csv row by row. `draws-more` draws 400, 800 and 1,600 labels the same way (strata of
pplx-decider's p) from its own generator, for the label curve of the trained baselines.

Deciders (each writes per-decision probabilities in the tape schema of results/raw: item_id, qid, p, error, plus
suite, model, mode; trained deciders also carry `rep` and `p_cal`):
    zero-shot   nli (facebook/bart-large-mnli, the entailment approach of Yin et al. 2019), nli-deberta
                (MoritzLaurer/deberta-v3-large-zeroshot-v2.0), gliclass (knowledgator/gliclass-modern-base-v3.0, run
                on the CPU); P(yes) from the question turned into a statement (HYPOTHESIS); no labels. Calibrated by
                Platt on the 200 labels in decide/baselines_eval.py, like the decision models.
    trained     lr-<embedder>: logistic regression over sentence embeddings (minilm, e5, qwen3), C chosen by 5-fold
                CV on the labels; setfit-<body>: the SetFit recipe (decide/baselines_ft.py); ft-modernbert:
                ModernBERT-base fine-tuned as a classifier (decide/baselines_ft.py). Calibration: Platt fit on
                cross-fitted scores of the labeled items (5 folds for lr-*, 3 for the fine-tuned models; each fold's
                model never saw the items it scores), applied to the full model's scores.
Outputs under results/rev1/baselines/: tapes/<suite>/<decider>/shard-*.parquet, cache/ (embeddings, zero-shot
scores), logs/. Draws under data/rev1/baselines/.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M

# MPS caches buffers per tensor shape; without a cap a long run with varying lengths grew past 80 GB and swapped.
# Cap the allocator (it raises instead of swapping), pad lengths to multiples of 32, and empty the cache often.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.3")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.2")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "baselines"
DATA = ROOT / "data" / "rev1" / "baselines"
TAPES = OUT / "tapes"
CACHE = OUT / "cache"
DRAWS = DATA / "draws_s.parquet"
DRAWS_MORE = DATA / "draws_s_more.parquet"     # larger label budgets for the label curve of trained baselines
SEED_MORE = 2026
SUITE = {"vehicles": "nhtsa_s_atoms", "movies": "movies_s_reviews", "products": "products_s_reviews"}
ATOMS = {"vehicles": ["fire", "crash", "injury", "towed"], "movies": ["positive"], "products": ["positive", "negative"]}
DRAW_DM = "pplx-decider-v1.2"
REPS = 5
SEED = 17            # bench_eval.engines
LABELS = 200

# statements for the zero-shot models, from the decision models' questions in decide/tasks.py
HYPOTHESIS = {
    ("vehicles", "fire"): "According to this vehicle complaint, the vehicle was involved in a fire.",
    ("vehicles", "crash"): "According to this vehicle complaint, the vehicle was involved in a crash.",
    ("vehicles", "injury"): "According to this vehicle complaint, anyone was injured.",
    ("vehicles", "towed"): "According to this vehicle complaint, the vehicle had to be towed.",
    ("movies", "positive"): "The critic's review of the movie is positive (fresh).",
    ("products", "positive"): "Judging from this product review, the reviewer rated the product 4 or 5 stars.",
    ("products", "negative"): "Judging from this product review, the reviewer rated the product 1 or 2 stars.",
}


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def tick(step: int, every: int = 10) -> None:
    """Empty the MPS cache every few batches."""
    if step % every == 0:
        free(collect=False)


def free(collect: bool = True) -> None:
    if collect:
        gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


# ======================================================================================== items, questions, gold


def items(domain: str) -> tuple[np.ndarray, list[str], dict[str, np.ndarray], dict[str, str]]:
    """Item ids (int, in bench_eval.Data order), texts, gold per atom, and the decision models' questions."""
    from .tasks import SUITES
    S = SUITES[SUITE[domain]](10 ** 7)
    df = S.items.assign(_id=S.items.item_id.astype(np.int64)).sort_values("_id")
    ids = df._id.values
    texts = df.state.fillna("").astype(str).tolist()
    gold = {a: np.array([S.gold[(str(i), a)] for i in ids], int) for a in ATOMS[domain]}
    qs = {a: S.questions[a]["instructions"] for a in ATOMS[domain]}
    return ids, texts, gold, qs


# ======================================================================================== label draws


def replay_draws(data) -> list[dict]:
    """bench_eval.engines' label draws, in its order: per rep, each decision model then each LLM engine, per atom."""
    rng = np.random.default_rng(SEED)
    rows = []
    for rep in range(REPS):
        for m, P in data.dm.items():
            for a in data.atoms:
                idx, w = M._sample(P[a], LABELS, rng, stratified=True)
                rows.append({"rep": rep, "source": m, "atom": a, "idx": idx, "w": w})
        for (m, v), L in data.llm.items():
            for a in data.atoms:
                idx, w = M._sample(L[a][0], LABELS, rng, stratified=True)
                rows.append({"rep": rep, "source": f"{m}|{v}", "atom": a, "idx": idx, "w": w})
    return rows


def cmd_draws(args) -> None:
    from . import bench_eval as BE
    out = []
    for domain in args.domains:
        data = BE.Data(domain, "s")
        log(domain, len(data.ids), "items; decision models", list(data.dm), "; LLM engines", len(data.llm))
        ids, _, gold, _ = items(domain)
        assert (ids == data.ids).all(), "item order differs from bench_eval.Data"
        for a in data.atoms:
            assert (gold[a] == data.gold[a]).all()
        for r in replay_draws(data):
            out.append(pd.DataFrame({"domain": domain, "rep": r["rep"], "source": r["source"], "atom": r["atom"],
                                     "pos": r["idx"].astype(np.int64), "item_id": data.ids[r["idx"]],
                                     "w": r["w"], "y": data.gold[r["atom"]][r["idx"]]}))
        if args.check:
            check_draws(domain, data, pd.concat(out))
    D = pd.concat(out, ignore_index=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if DRAWS.exists() and set(args.domains) != set(SUITE):
        old = pd.read_parquet(DRAWS)
        D = pd.concat([old[~old.domain.isin(args.domains)], D], ignore_index=True)
    D.to_parquet(DRAWS, index=False)
    s = D[D.source == DRAW_DM].groupby(["domain", "atom", "rep"]).agg(n=("pos", "size"), pos=("y", "sum"))
    log(f"wrote {DRAWS} ({len(D)} rows); {DRAW_DM} draws (labels, positives):\n{s.unstack('rep').to_string()}")


def draw(D: pd.DataFrame, domain: str, atom: str, rep: int, source: str = DRAW_DM) -> tuple[np.ndarray, np.ndarray]:
    x = D[(D.domain == domain) & (D.atom == atom) & (D.rep == rep) & (D.source == source)]
    n = int(source.split("@")[1]) if "@" in source else LABELS
    assert len(x) == n, (domain, atom, rep, source, len(x))
    return x.pos.values.astype(np.int64), x.w.values.astype(float)


def all_draws() -> pd.DataFrame:
    D = pd.read_parquet(DRAWS)
    return pd.concat([D, pd.read_parquet(DRAWS_MORE)], ignore_index=True) if DRAWS_MORE.exists() else D


def cmd_draws_more(args) -> None:
    """Stratified draws of n labels per atom (five quantile strata of pplx-decider's p, as metrics._sample), five
    repetitions, from their own generator; only for the label curve of the trained baselines."""
    from . import bench_eval as BE
    out = []
    for domain in args.domains:
        data = BE.Data(domain, "s")
        for n in args.labels:
            rng = np.random.default_rng(SEED_MORE + n)
            for rep in range(REPS):
                for a in data.atoms:
                    idx, w = M._sample(data.dm[DRAW_DM][a], n, rng, stratified=True)
                    out.append(pd.DataFrame({"domain": domain, "rep": rep, "source": f"{DRAW_DM}@{n}", "atom": a,
                                             "pos": idx.astype(np.int64), "item_id": data.ids[idx], "w": w,
                                             "y": data.gold[a][idx]}))
    D = pd.concat(out, ignore_index=True)
    if DRAWS_MORE.exists():
        old = pd.read_parquet(DRAWS_MORE)
        D = pd.concat([old[~old.source.isin(D.source.unique()) | ~old.domain.isin(args.domains)], D], ignore_index=True)
    D.to_parquet(DRAWS_MORE, index=False)
    log(f"wrote {DRAWS_MORE}: {D.groupby(['domain', 'source']).size().to_string()}")


def compile_instances(domain: str, data):
    import duckdb
    from . import bench_eval as BE
    insts = BE.generate(domain, "s")
    con = duckdb.connect(str(BE.DOMAIN_DB[domain]), read_only=True)
    comp = [BE.Compiled(x, con.execute(x.lineage_sql()).df(), data) for x in insts]
    con.close()
    return comp


def check_draws(domain: str, data, D: pd.DataFrame) -> None:
    """pplx-decider's tuned and prob answers from the replayed draws against results/bench/eval_<domain>_s.csv."""
    E = pd.read_csv(ROOT / "results" / "bench" / f"eval_{domain}_s.csv",
                    usecols=["qid", "engine", "rule", "rep", "ref", "loss", "quality"])
    E = E[(E.engine == DRAW_DM) & (E.ref == "gold")].set_index(["qid", "rule", "rep"])
    comp = compile_instances(domain, data)
    P = data.dm[DRAW_DM]
    worst, n = 0.0, 0
    for rep in range(REPS):
        S = {}
        for a in data.atoms:
            idx, w = draw(D[D.domain == domain], domain, a, rep)
            q = M.fit_map(P[a], data.gold[a], idx, w, "platt")
            q[idx] = data.gold[a][idx]
            S[a] = q
        for c in comp:
            ref = c.ref({a: data.gold[a].astype(float) for a in data.atoms})
            for rule in ("tuned", "prob"):
                loss, _ = c.score(c.answer(S, rule), ref)
                worst = max(worst, abs(loss - E.loc[(c.inst.qid, rule, rep), "loss"]))
                n += 1
    log(f"  check {domain}: {n} (instance, rule, rep) losses of {DRAW_DM}; max |diff| against eval CSV = {worst:.3g}")
    if worst > 1e-9:
        raise SystemExit("replayed draws do not reproduce bench_eval")


# ======================================================================================== tapes


def write_tape(domain: str, name: str, ids: np.ndarray, P: dict[str, np.ndarray], rep: int | None = None,
               Pcal: dict[str, np.ndarray] | None = None) -> None:
    """One decider's probabilities in the tape schema of results/raw (item_id as text, qid, p, error)."""
    parts = []
    for a, p in P.items():
        d = pd.DataFrame({"suite": SUITE[domain], "model": name, "mode": "packed", "item_id": ids.astype(str),
                          "qid": a, "kind": "noul", "p": p.astype(float), "error": None})
        if rep is not None:
            d["rep"] = rep
        if Pcal is not None:
            d["p_cal"] = Pcal[a].astype(float)
        parts.append(d)
    T = pd.concat(parts, ignore_index=True)
    T["error"] = T.error.astype(object)
    path = TAPES / SUITE[domain] / name
    path.mkdir(parents=True, exist_ok=True)
    f = path / ("shard-000.parquet" if rep is None else f"shard-r{rep}.parquet")
    T.to_parquet(f, index=False)


def load_tape(domain: str, name: str) -> pd.DataFrame | None:
    files = sorted((TAPES / SUITE[domain] / name).glob("shard-*.parquet"))
    if not files:
        return None
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# ======================================================================================== embeddings

EMBEDDERS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", None, 256),
    "e5": ("intfloat/e5-base-v2", "query: ", 512),
    "qwen3": ("Qwen/Qwen3-Embedding-0.6B", "instruct", 512),
}


def embed_texts(model_key: str, texts: list[str], prompt: str | None, batch: int) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    name, prefix, maxlen = EMBEDDERS[model_key]
    kw = {}
    if model_key == "qwen3":            # half precision: in fp32 a batch of long texts exceeded the MPS cap
        import torch
        kw = {"model_kwargs": {"torch_dtype": torch.float16}}
    m = SentenceTransformer(name, device=device(), trust_remote_code=False, **kw)
    m.max_seq_length = maxlen
    if prefix == "instruct":
        texts = [f"Instruct: {prompt}\nQuery: {t}" for t in texts]
    elif prefix:
        texts = [prefix + t for t in texts]
    order = np.argsort([len(t) for t in texts])[::-1]           # long texts first: fail early, pad less
    import torch
    out_dim = m.get_sentence_embedding_dimension()
    E = np.empty((len(texts), out_dim), np.float32)
    with torch.inference_mode():
        for k in range(0, len(order), batch):
            sel = order[k:k + batch]
            f = m.tokenizer([texts[i] for i in sel], truncation=True, max_length=maxlen, padding=True,
                            pad_to_multiple_of=64, return_tensors="pt")     # few distinct shapes for MPS
            e = m({kk: v.to(m.device) for kk, v in f.items()})["sentence_embedding"]
            E[sel] = torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy()
            tick(k // batch, every=5)
    del m
    free()
    return E


def emb_path(model_key: str, domain: str, atom: str | None) -> Path:
    return CACHE / "emb" / f"{model_key}_{domain}{'_' + atom if atom else ''}.npy"


def get_embeddings(model_key: str, domain: str, atom: str) -> np.ndarray:
    """qwen3 embeds each text under the atom's question as its instruction; the others embed the text once."""
    f = emb_path(model_key, domain, atom if EMBEDDERS[model_key][1] == "instruct" else None)
    return np.load(f)


def cmd_embed(args) -> None:
    (CACHE / "emb").mkdir(parents=True, exist_ok=True)
    for domain in args.domains:
        ids, texts, _, qs = items(domain)
        per_atom = EMBEDDERS[args.model][1] == "instruct"
        for a in (ATOMS[domain] if per_atom else [None]):
            f = emb_path(args.model, domain, a)
            if f.exists():
                log("cached", f.name)
                continue
            t0 = time.time()
            prompt = None
            if a:
                prompt = "Decide the following yes/no question about the text. " + qs[a]
            E = embed_texts(args.model, texts, prompt, args.batch)
            np.save(f, E)
            log(f"{f.name}: {E.shape} in {time.time() - t0:.0f}s")


# ======================================================================================== zero-shot deciders

ZEROSHOT = {"nli": "facebook/bart-large-mnli", "nli-deberta": "MoritzLaurer/deberta-v3-large-zeroshot-v2.0",
            "gliclass": "knowledgator/gliclass-modern-base-v3.0"}


def nli_scores(model_name: str, texts: list[str], hypothesis: str, batch: int, maxlen: int = 512) -> np.ndarray:
    """P(entailment) of `hypothesis` given each text, normalized against contradiction (the binary zero-shot rule of
    Yin et al. and of transformers' zero-shot pipeline with multi_label=True); for two-way NLI heads, the softmax
    of entailment against not-entailment."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(device()).eval()
    lab = {v.lower(): k for k, v in mdl.config.id2label.items()}
    ent = lab["entailment"]
    neg = lab.get("contradiction", lab.get("not_entailment"))
    order = np.argsort([len(t) for t in texts])[::-1]
    out = np.empty(len(texts))
    with torch.inference_mode():
        for k in range(0, len(texts), batch):
            sel = order[k:k + batch]
            enc = tok([texts[i] for i in sel], [hypothesis] * len(sel), truncation="only_first", max_length=maxlen,
                      padding=True, pad_to_multiple_of=32, return_tensors="pt").to(mdl.device)
            logits = mdl(**enc).logits.float()
            two = torch.stack([logits[:, neg], logits[:, ent]], 1)
            out[sel] = torch.softmax(two, 1)[:, 1].cpu().numpy()
            del enc, logits, two
            tick(k // batch)
    del mdl
    free()
    return out


def gliclass_scores(texts: list[str], label: str, batch: int) -> np.ndarray:
    """GLiClass (uni-encoder) score of one label per text: its sigmoid probability."""
    sys.path.insert(0, str(DATA / "pylib"))
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline
    from transformers import AutoTokenizer
    name = ZEROSHOT["gliclass"]
    model = GLiClassModel.from_pretrained(name)
    tok = AutoTokenizer.from_pretrained(name, add_prefix_space=True)
    import torch
    torch.set_num_threads(8)
    # On MPS the pipeline's non-tensor allocations grew past the 15 GB cap within one atom even with padded
    # batches, so GLiClass runs on the CPU (eight threads).
    pipe = ZeroShotClassificationPipeline(model, tok, classification_type="multi-label", max_length=512,
                                          device=torch.device("cpu"), progress_bar=False)
    label = label.rstrip(".")          # a dot would read as a hierarchy separator
    out = np.empty(len(texts))
    order = np.argsort([len(t) for t in texts])[::-1]
    for k in range(0, len(texts), batch):
        sel = order[k:k + batch]
        res = pipe([texts[i] for i in sel], [label], threshold=0.0, batch_size=len(sel))
        for i, r in zip(sel, res):
            s = {x["label"]: x["score"] for x in r}
            out[i] = s.get(label, 0.0)
        if k % (100 * batch) == 0:
            log(f"  gliclass {k} of {len(texts)}")
    del pipe, model
    free()
    return out


def zs_path(model_key: str, domain: str) -> Path:
    return CACHE / "zeroshot" / f"{model_key}_{domain}.parquet"


def cmd_zeroshot(args) -> None:
    (CACHE / "zeroshot").mkdir(parents=True, exist_ok=True)
    for domain in args.domains:
        f = zs_path(args.model, domain)
        have = pd.read_parquet(f) if f.exists() else pd.DataFrame()
        ids, texts, gold, _ = items(domain)
        for a in ATOMS[domain]:
            if a in have.columns:
                log("cached", f.name, a)
                continue
            t0 = time.time()
            if args.model == "gliclass":
                p = gliclass_scores(texts, HYPOTHESIS[(domain, a)], args.batch)
            else:
                p = nli_scores(ZEROSHOT[args.model], texts, HYPOTHESIS[(domain, a)], args.batch)
            have = have.assign(**{"item_id": ids, a: p}) if len(have) else pd.DataFrame({"item_id": ids, a: p})
            have.to_parquet(f, index=False)
            from sklearn.metrics import roc_auc_score
            log(f"{args.model} {domain} {a}: AUROC {roc_auc_score(gold[a], p):.3f}, mean p {p.mean():.3f} "
                f"in {time.time() - t0:.0f}s")
        write_tape(domain, args.model, ids, {a: have[a].values for a in ATOMS[domain]})


# ======================================================================================== trained deciders

FOLDS = 5


def platt_crossfit(s_oof: np.ndarray, y: np.ndarray, w: np.ndarray, s_all: np.ndarray) -> np.ndarray:
    """Platt map fit on cross-fitted scores of the labeled items, applied to the full model's scores."""
    if y.min() == y.max():
        return np.full(len(s_all), float(np.average(y, weights=w)))
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1.0, max_iter=1000).fit(M.logit(s_oof).reshape(-1, 1), y, sample_weight=w)
    return m.predict_proba(M.logit(s_all).reshape(-1, 1))[:, 1]


def folds(y: np.ndarray, seed: int, n_folds: int = FOLDS) -> list[np.ndarray]:
    """Stratified folds over the labeled items (fewer when a class has fewer than n_folds items)."""
    from sklearn.model_selection import StratifiedKFold
    k = int(min(n_folds, max(2, np.bincount(y, minlength=2).min())))
    if np.bincount(y, minlength=2).min() < 2:
        rng = np.random.default_rng(seed)
        return np.array_split(rng.permutation(len(y)), n_folds)
    return [te for _, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)]


class LR:
    """Logistic regression over fixed embeddings; C by 5-fold CV (log loss) on the labeled items."""
    CS = [0.01, 0.1, 1.0, 10.0, 100.0]

    def __init__(self, X: np.ndarray):
        self.X = X

    def fit_predict(self, tr: np.ndarray, y: np.ndarray, w: np.ndarray, pred: np.ndarray | None, seed: int):
        from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
        if y.min() == y.max():
            n = len(self.X) if pred is None else len(pred)
            return np.full(n, float(y.mean()))
        w = w / w.mean()
        if np.bincount(y, minlength=2).min() >= 3:
            from sklearn.model_selection import StratifiedKFold
            cv = StratifiedKFold(min(5, np.bincount(y).min()), shuffle=True, random_state=seed)
            m = LogisticRegressionCV(Cs=self.CS, cv=cv, scoring="neg_log_loss", max_iter=2000)
            m.fit(self.X[tr], y, sample_weight=w)
        else:
            m = LogisticRegression(C=1.0, max_iter=2000).fit(self.X[tr], y, sample_weight=w)
        Xp = self.X if pred is None else self.X[pred]
        return m.predict_proba(Xp)[:, 1]


def run_trained(domain: str, method: str, D: pd.DataFrame, reps: list[int], learner_for, labels: int = LABELS) -> None:
    ids, texts, gold, qs = items(domain)
    source = DRAW_DM if labels == LABELS else f"{DRAW_DM}@{labels}"
    name = method if labels == LABELS else f"{method}@{labels}"
    for rep in reps:
        f = TAPES / SUITE[domain] / name / f"shard-r{rep}.parquet"
        if f.exists():
            log("cached", method, domain, rep)
            continue
        P, Q = {}, {}
        for a in ATOMS[domain]:
            t0 = time.time()
            idx, w = draw(D, domain, a, rep, source)
            y = gold[a][idx]
            L = learner_for(domain, a, texts, qs[a])
            p = L.fit_predict(idx, y, w, None, seed=rep)
            oof = np.empty(len(idx))
            for te in folds(y, seed=100 + rep, n_folds=getattr(L, "FOLDS", FOLDS)):
                tr = np.setdiff1d(np.arange(len(idx)), te)
                oof[te] = L.fit_predict(idx[tr], y[tr], w[tr], idx[te], seed=rep)
            q = platt_crossfit(oof, y, w, p)
            P[a], Q[a] = p, q
            from sklearn.metrics import roc_auc_score
            un = np.ones(len(p), bool)
            un[idx] = False
            log(f"{name} {domain} {a} r{rep}: {int(y.sum())} positives of {len(y)}; held-out AUROC "
                f"{roc_auc_score(gold[a][un], p[un]):.3f}; {time.time() - t0:.0f}s")
            del L
            free()
        write_tape(domain, name, ids, P, rep=rep, Pcal=Q)


def cmd_train(args) -> None:
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)        # many small sklearn fits: threaded BLAS only oversubscribes the cores
    D = all_draws()
    method = args.method
    if method.startswith("lr-"):
        key = method[3:]
        learner = lambda domain, a, texts, q: LR(get_embeddings(key, domain, a))  # noqa: E731
    elif method.startswith("setfit"):
        from .baselines_ft import SetFit
        body = method.split("-", 1)[1] if "-" in method else "minilm"
        learner = lambda domain, a, texts, q: SetFit(texts, args, body)  # noqa: E731
    elif method.startswith("ft-"):
        from .baselines_ft import FineTune
        learner = lambda domain, a, texts, q: FineTune(texts, args)  # noqa: E731
    else:
        raise SystemExit(f"unknown method {method}")
    for domain in args.domains:
        run_trained(domain, method, D, args.reps, learner, args.labels)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("draws")
    a.add_argument("--check", action="store_true")
    a = sub.add_parser("draws-more")
    a.add_argument("--labels", type=int, nargs="+", default=[400, 800, 1600])
    a = sub.add_parser("embed")
    a.add_argument("--model", required=True, choices=list(EMBEDDERS))
    a.add_argument("--batch", type=int, default=32)
    a = sub.add_parser("zeroshot")
    a.add_argument("--model", required=True, choices=list(ZEROSHOT))
    a.add_argument("--batch", type=int, default=16)
    a = sub.add_parser("train")
    a.add_argument("--method", required=True)
    a.add_argument("--reps", type=int, nargs="+", default=list(range(REPS)))
    a.add_argument("--epochs", type=int, default=0)
    a.add_argument("--labels", type=int, default=LABELS)
    a.add_argument("--batch", type=int, default=16)
    for p in sub.choices.values():
        p.add_argument("--domains", nargs="+", default=list(SUITE))
    args = ap.parse_args()
    {"draws": cmd_draws, "draws-more": cmd_draws_more, "embed": cmd_embed, "zeroshot": cmd_zeroshot, "train": cmd_train}[args.cmd](args)


if __name__ == "__main__":
    main()
