"""How answer marginals are computed for DecideBench lineages, and how much the product formula is off (revision 1).

    python -m decide.lineage_check        -> results/rev1/escalation/lineage_check.csv, lineage_dups.csv, lineage_t3.csv

Answer marginals are computed everywhere (decide/escalate.lit_stats and answer_prob, which decide/bench_eval.py, the
SQL of every instance and DecideSQL's p_any / p_none aggregates all reproduce) as a product over the answer's
literals of 1 - prod(1 - q) (positive literal) or prod(1 - q) (negated literal), where the product runs over the
literal's lineage rows. That is the exact marginal under independent events if and only if the lineage is read-once:
no event appears twice in an answer's lineage. This module checks, per instance and answer:

1. Events as (item, atom): does an (item, atom) appear in two literals of one answer, or twice in one literal?
2. Events as (text, atom), as DecideSQL's decision store keys them (a hash of the input text): duplicate narratives
   (two complaints with the same text) are then one decision, which the product formula counts once per complaint.
   For every answer whose lineage repeats a (text, atom) we compute the exact marginal with each repeated decision
   as one variable (Shannon expansion over the repeated variables, the rest by the product formula), and compare
   the marginal, the late rule's answers and its error against the gold with the product formula's.
3. T3 read as "a fire complaint and a *separate* crash complaint" (as the paper's Table 2 words it): the gold answers
   of that reading against the template's (one complaint may witness both), and the exact marginal of the
   separate reading, P(exists i != j: a_i and b_j), against the product P(exists a) P(exists b).
Probabilities: each decision model's raw probability and its Platt calibration on 200 stratified labels per atom
(one draw, as in decide/bench_eval.py; labeled events are set to their gold).
"""

from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import metrics as M
from .bench_eval import Compiled, Data
from .bench_queries import DOMAIN_DB, generate
from .crossref import stable_seed
from .escalate import answer_prob, lit_stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "escalation"
TEXT_SQL = {"vehicles": "SELECT cid AS item_id, narrative AS t FROM complaint JOIN tier_{t} USING (vid) ORDER BY cid",
            "movies": "SELECT rid AS item_id, text AS t FROM review JOIN tier_{t} USING (mid) ORDER BY rid",
            "products": "SELECT rid AS item_id, text AS t FROM review JOIN tier_{t} USING (pid) ORDER BY rid"}


def text_ids(domain: str, tier: str, data: Data) -> np.ndarray:
    """Per item position: an integer id of its text (equal ids for identical texts). Texts are hashed, never kept."""
    con = duckdb.connect(str(DOMAIN_DB[domain]), read_only=True)
    df = con.execute(TEXT_SQL[domain].format(t=tier)).df()
    con.close()
    h = df.t.fillna("").map(lambda s: hashlib.sha1(s.strip().encode()).hexdigest())
    codes = pd.Series(pd.factorize(h)[0], index=df.item_id.astype(np.int64))
    return codes.reindex(data.ids).values


def main() -> None:
    rows, drows, trows = [], [], []
    for dom, tier in [("vehicles", "s"), ("movies", "s"), ("products", "s"), ("vehicles", "m")]:
        data = Data(dom, tier)
        tid = text_ids(dom, tier, data)
        n_dup_items = int(pd.Series(tid).duplicated(keep=False).sum())
        insts = [x for x in generate(dom, tier) if x.kind == "set"]
        con = duckdb.connect(str(DOMAIN_DB[dom]), read_only=True)
        comp = [Compiled(x, con.execute(x.lineage_sql()).df(), data) for x in insts]
        con.close()
        # one calibration draw per decision model
        cal = {}
        for m, P in data.dm.items():
            rng = np.random.default_rng(stable_seed("lineage", dom, tier, m))
            S = {}
            for a in data.atoms:
                idx, w = M._sample(P[a], 200, rng, stratified=True)
                q = M.fit_map(P[a], data.gold[a], idx, w, "platt")
                q[idx] = data.gold[a][idx]
                S[a] = q
            cal[m] = S
        gold = {a: data.gold[a].astype(float) for a in data.atoms}
        for c in comp:
            ev = pd.DataFrame({"g": c.group, "lit": c.lit, "item": c.item, "atom": c.atom, "neg": c.neg,
                               "text": tid[c.item]})
            # 1. (item, atom) repeated within an answer
            rep_item = ev.duplicated(["g", "item", "atom"], keep=False)
            # 2. (text, atom) repeated within an answer
            rep_text = ev.duplicated(["g", "text", "atom"], keep=False)
            bad_g = np.unique(ev.g[rep_text].values)
            r = {"domain": dom, "tier": tier, "qid": c.inst.qid, "template": c.inst.template, "answers": c.G,
                 "events": len(ev), "dup_text_items_in_tier": n_dup_items,
                 "answers_item_repeat": int(ev.g[rep_item].nunique()),
                 "answers_text_repeat": len(bad_g), "events_text_repeat": int(rep_text.sum())}
            rows.append(r)
            if len(bad_g) == 0:
                continue
            y_ref = c.ref(gold)
            for m in data.dm:
                for kind, S in [("raw", data.dm[m]), ("cal", cal[m])]:
                    v = c.values(S)
                    Q = c.query(v)
                    P = answer_prob(Q, lit_stats(Q, v)[3])
                    Pe = P.copy()
                    sub = ev[ev.g.isin(bad_g)].assign(v=v[ev.g.isin(bad_g).values])
                    for g, d in sub.groupby("g"):
                        # one variable per (text, atom, negated?) with the mean probability of its rows on the atom
                        d = d.assign(var=list(zip(d.text, d.atom)))
                        qv = {}
                        for var, dd in d.groupby("var"):
                            pa = np.where(dd.neg, 1 - dd.v, dd.v).mean()      # P(atom) of that text
                            qv[var] = pa
                        lits = []
                        for li, dl in d.groupby("lit"):
                            neg = bool(dl.neg.iloc[0])
                            vs = [(t, a, neg) for t, a in dl["var"]]
                            lits.append((bool(c.pos[li]), vs))
                        Pe[g] = exact_marginal_signed(lits, qv)
                    late, late_e = P > 0.5, Pe > 0.5
                    drows.append({"domain": dom, "tier": tier, "qid": c.inst.qid, "template": c.inst.template,
                                  "dm": m, "probs": kind, "answers": c.G, "answers_text_repeat": len(bad_g),
                                  "max_abs_diff": float(np.nanmax(np.abs(Pe - P))),
                                  "mean_abs_diff_affected": float(np.nanmean(np.abs(Pe - P)[bad_g])),
                                  "late_flips": int((late != late_e).sum()),
                                  "late_err_product": int((late != y_ref).sum()),
                                  "late_err_exact": int((late_e != y_ref).sum())})
            print(f"{dom} {tier} {c.inst.qid}: {len(bad_g)} answers repeat a text", flush=True)
        # 3. T3 as separate complaints (vehicles and products only: their T3 literals range over the same rows)
        for c in comp:
            if c.inst.template != "T3" or dom == "movies":
                continue
            y_ref = c.ref(gold)
            yv = c.values(gold)
            sep = np.zeros(c.G, bool)
            for g in range(c.G):
                m_ = c.group == g
                A = set(c.item[m_ & (c.lit == 0)][yv[m_ & (c.lit == 0)] == 1])
                B = set(c.item[m_ & (c.lit == 1)][yv[m_ & (c.lit == 1)] == 1])
                sep[g] = any(i != j for i in A for j in B)
            for m in data.dm:
                S = cal[m]
                v = c.values(S)
                Q = c.query(v)
                P = answer_prob(Q, lit_stats(Q, v)[3])
                Psep = np.empty(c.G)
                for g in range(c.G):
                    m_ = c.group == g
                    # per item of the answer: a_i, b_i (0 when the item is not in that literal)
                    items = np.unique(c.item[m_])
                    ai = pd.Series(v[m_ & (c.lit == 0)], index=c.item[m_ & (c.lit == 0)]).groupby(level=0).first() \
                        .reindex(items).fillna(0).values
                    bi = pd.Series(v[m_ & (c.lit == 1)], index=c.item[m_ & (c.lit == 1)]).groupby(level=0).first() \
                        .reindex(items).fillna(0).values
                    na, nb = np.prod(1 - ai), np.prod(1 - bi)
                    f = (1 - ai) * (1 - bi)
                    both = np.prod(f)
                    pre = np.concatenate([[1.0], np.cumprod(f)[:-1]])
                    suf = np.concatenate([np.cumprod(f[::-1])[::-1][1:], [1.0]])
                    single = float((ai * bi * pre * suf).sum())     # exactly one item has a or b, and it has both
                    Psep[g] = 1 - (na + nb - both + single)
                trows.append({"domain": dom, "tier": tier, "qid": c.inst.qid, "dm": m, "answers": c.G,
                              "gold_template": int(y_ref.sum()), "gold_separate": int(sep.sum()),
                              "gold_differs": int((y_ref != sep).sum()),
                              "max_abs_diff_marginal": float(np.max(np.abs(P - Psep))),
                              "late_flips": int(((P > 0.5) != (Psep > 0.5)).sum()),
                              "late_err_template_vs_template_gold": int(((P > 0.5) != y_ref).sum()),
                              "late_err_separate_vs_separate_gold": int(((Psep > 0.5) != sep).sum())})
    OUT.mkdir(parents=True, exist_ok=True)
    A, Dd, T = pd.DataFrame(rows), pd.DataFrame(drows), pd.DataFrame(trows)
    A.to_csv(OUT / "lineage_check.csv", index=False)
    Dd.to_csv(OUT / "lineage_dups.csv", index=False)
    T.to_csv(OUT / "lineage_t3.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(A.groupby(["domain", "tier", "template"])[["answers", "answers_item_repeat", "answers_text_repeat"]].sum())
    if len(Dd):
        print(Dd.groupby(["domain", "tier", "template", "probs"])[["answers_text_repeat", "max_abs_diff", "late_flips",
                                                                   "late_err_product", "late_err_exact"]]
              .agg({"answers_text_repeat": "sum", "max_abs_diff": "max", "late_flips": "sum",
                    "late_err_product": "sum", "late_err_exact": "sum"}).to_string())
    if len(T):
        print(T.groupby(["domain", "tier"])[["answers", "gold_template", "gold_separate", "gold_differs",
                                             "max_abs_diff_marginal", "late_flips"]].agg("max" if False else "sum")
              .to_string())


def exact_marginal_signed(lits: list, qv: dict) -> float:
    """lits: per literal (positive?, [(text, atom, negated)]); qv: (text, atom) -> P(atom holds for that text).
    Exact P(lineage), each (text, atom) one variable; an event (text, atom, negated) holds iff the variable is
    false. Variables that occur more than once are enumerated (at most 12), the rest use the product formula."""
    from collections import Counter
    cnt = Counter((t, a) for _, vs in lits for (t, a, _) in vs)
    rep = [k for k, n in cnt.items() if n > 1]
    if len(rep) > 12:
        return float("nan")
    tot = 0.0
    for bits in itertools.product([0, 1], repeat=len(rep)):
        fix = dict(zip(rep, bits))
        w = float(np.prod([qv[k] if b else 1 - qv[k] for k, b in fix.items()])) if rep else 1.0
        if w == 0:
            continue
        pr = 1.0
        for positive, vs in lits:
            hit, free = False, {}
            for (t, a, neg) in vs:
                if (t, a) in fix:
                    if fix[(t, a)] != int(neg):     # event holds: variable true and not negated, or false and negated
                        hit = True
                else:
                    free[(t, a, neg)] = 1 - qv[(t, a)] if neg else qv[(t, a)]
            por = 1.0 if hit else (1 - float(np.prod([1 - x for x in free.values()])) if free else 0.0)
            pr *= por if positive else 1 - por
        tot += w * pr
    return float(tot)


if __name__ == "__main__":
    main()
