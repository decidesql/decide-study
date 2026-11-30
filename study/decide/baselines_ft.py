"""Fine-tuned baselines for decide/baselines.py: a classifier fine-tuned from a small encoder, and the SetFit recipe.

Both expose fit_predict(train_positions, y, w, predict_positions, seed) -> P(yes) over the domain's texts, so that
baselines.run_trained can fit them on a label draw and on its cross-fitting folds (three folds here, against five
for logistic regression: each fold is a full fine-tuning).

    FineTune   answerdotai/ModernBERT-base with a two-way classification head; AdamW (lr 3e-5, weight decay 0.01,
               10% linear warm-up), 8 epochs, batch 16, texts up to 512 tokens; cross-entropy weighted by the
               labels' inverse-inclusion weights and balanced over the two classes (few positives on rare atoms).
    SetFit     Tunstall et al. 2022 without the setfit package: contrastive fine-tuning of a sentence embedder
               (setfit-minilm: all-MiniLM-L6-v2, 10 pair iterations; setfit-e5: e5-base-v2, 3 iterations) on pairs
               of labeled texts (cosine similarity 1 for the same label, 0 otherwise; per iteration one same-label
               and one other-label partner per text; one epoch, batch 16, lr 2e-5, texts up to 256 tokens), then a
               logistic-regression head on the tuned embeddings.
"""

from __future__ import annotations

import math

import numpy as np

from .baselines import device, free, tick


def _batches(n: int, size: int, rng: np.random.Generator):
    order = rng.permutation(n)
    for k in range(0, n, size):
        yield order[k:k + size]


class FineTune:
    FOLDS = 3                       # cross-fitting folds for the Platt map (each fold is a full fine-tuning)
    NAME = "answerdotai/ModernBERT-base"
    LR, EPOCHS, BATCH, MAXLEN, WD, WARM = 3e-5, 8, 16, 512, 0.01, 0.1

    def __init__(self, texts: list[str], args=None):
        from transformers import AutoTokenizer
        self.texts = texts
        self.tok = AutoTokenizer.from_pretrained(self.NAME)
        if args is not None and getattr(args, "epochs", 0):
            self.EPOCHS = args.epochs

    def _enc(self, sel):
        return self.tok([self.texts[i] for i in sel], truncation=True, max_length=self.MAXLEN, padding=True,
                        pad_to_multiple_of=64, return_tensors="pt")

    def fit_predict(self, tr, y, w, pred, seed: int):
        import torch
        from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
        torch.manual_seed(seed)
        dev = device()
        if y.min() == y.max():
            n = len(self.texts) if pred is None else len(pred)
            return np.full(n, float(y.mean()))
        model = AutoModelForSequenceClassification.from_pretrained(self.NAME, num_labels=2).to(dev)
        cw = len(y) / (2.0 * np.bincount(y, minlength=2))
        sw = torch.tensor(w / w.mean() * cw[y], dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.long)
        steps = self.EPOCHS * math.ceil(len(tr) / self.BATCH)
        opt = torch.optim.AdamW(model.parameters(), lr=self.LR, weight_decay=self.WD)
        sch = get_linear_schedule_with_warmup(opt, int(self.WARM * steps), steps)
        rng = np.random.default_rng(seed)
        model.train()
        step = 0
        for _ in range(self.EPOCHS):
            for b in _batches(len(tr), self.BATCH, rng):
                step += 1
                tick(step)
                tot = sw[b].sum().to(dev)
                for mb in (b[:self.BATCH // 2], b[self.BATCH // 2:]):     # two micro-batches (memory)
                    if not len(mb):
                        continue
                    enc = self._enc(tr[mb]).to(dev)
                    logits = model(**enc).logits.float()
                    loss = (torch.nn.functional.cross_entropy(logits, yt[mb].to(dev), reduction="none")
                            * sw[mb].to(dev)).sum() / tot
                    loss.backward()
                    del enc, logits, loss
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()
                opt.zero_grad(set_to_none=True)
        model.eval()
        sel = np.arange(len(self.texts)) if pred is None else np.asarray(pred)
        order = sel[np.argsort([len(self.texts[i]) for i in sel])[::-1]]
        out = {}
        with torch.inference_mode():
            for k in range(0, len(order), 64):
                chunk = order[k:k + 64]
                logits = model(**self._enc(chunk).to(dev)).logits.float()
                for i, p in zip(chunk, torch.softmax(logits, 1)[:, 1].cpu().numpy()):
                    out[i] = p
                tick(k // 64)
        del model, opt, sch
        free()
        return np.array([out[i] for i in sel], float)


class SetFit:
    BODIES = {"minilm": ("sentence-transformers/all-MiniLM-L6-v2", "", 10),
              "e5": ("intfloat/e5-base-v2", "query: ", 3)}      # (checkpoint, text prefix, pair iterations)
    FOLDS = 3                       # cross-fitting folds for the Platt map (each fold is a full fine-tuning)
    BATCH, LR, MAXLEN = 16, 2e-5, 256

    def __init__(self, texts: list[str], args=None, body: str = "minilm"):
        self.NAME, prefix, self.ITER = self.BODIES[body]
        self.texts = [prefix + t for t in texts]

    def _pairs(self, y, rng):
        """SetFit's pair sampling: per iteration and text, one partner with the same label and one with the other."""
        idx = {c: np.flatnonzero(y == c) for c in (0, 1)}
        a, b, s = [], [], []
        for _ in range(self.ITER):
            for i, c in enumerate(y):
                same = idx[c][idx[c] != i]
                if len(same):
                    a.append(i), b.append(int(rng.choice(same))), s.append(1.0)
                a.append(i), b.append(int(rng.choice(idx[1 - c]))), s.append(0.0)
        return np.array(a), np.array(b), np.array(s, np.float32)

    def fit_predict(self, tr, y, w, pred, seed: int):
        import torch
        from sentence_transformers import SentenceTransformer
        from sklearn.linear_model import LogisticRegression
        torch.manual_seed(seed)
        if y.min() == y.max():
            n = len(self.texts) if pred is None else len(pred)
            return np.full(n, float(y.mean()))
        dev = device()
        m = SentenceTransformer(self.NAME, device=dev)
        m.max_seq_length = self.MAXLEN
        rng = np.random.default_rng(seed)
        a, b, s = self._pairs(y, rng)
        texts = [self.texts[i] for i in tr]
        opt = torch.optim.AdamW(m.parameters(), lr=self.LR)
        m.train()

        def feats(batch_texts):
            f = m.tokenizer(batch_texts, truncation=True, max_length=self.MAXLEN, padding=True,
                            pad_to_multiple_of=64, return_tensors="pt")      # few distinct shapes for MPS
            return {k: v.to(dev) for k, v in f.items()}

        def emb(sel):
            return m(feats([texts[i] for i in sel]))["sentence_embedding"]

        def encode(tx):
            order = np.argsort([len(t) for t in tx])[::-1]
            out = np.empty((len(tx), m.get_sentence_embedding_dimension()), np.float32)
            with torch.inference_mode():
                for k in range(0, len(order), 64):
                    sel_ = order[k:k + 64]
                    e = m(feats([tx[i] for i in sel_]))["sentence_embedding"]
                    out[sel_] = torch.nn.functional.normalize(e, dim=1).float().cpu().numpy()
                    tick(k // 64)
            return out

        half = self.BATCH // 2            # two micro-batches of 8 pairs per step of 16 pairs (memory)
        for step, bt in enumerate(_batches(len(a), self.BATCH, rng)):
            tick(step)
            for mb in (bt[:half], bt[half:]):
                if not len(mb):
                    continue
                ea, eb = emb(a[mb]), emb(b[mb])
                cos = torch.nn.functional.cosine_similarity(ea, eb)
                loss = torch.nn.functional.mse_loss(cos, torch.tensor(s[mb], device=dev), reduction="sum") / len(bt)
                loss.backward()
                del ea, eb, cos, loss
            opt.step()
            opt.zero_grad(set_to_none=True)
        m.eval()
        sel = np.arange(len(self.texts)) if pred is None else np.asarray(pred)
        Etr = encode(texts)
        Ep = encode([self.texts[i] for i in sel])
        head = LogisticRegression(C=1.0, max_iter=2000).fit(Etr, y, sample_weight=w / w.mean())
        del m, opt
        free()
        return head.predict_proba(Ep)[:, 1]
