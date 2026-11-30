"""DecideBench v1: query instances generated from templates, with composable gold.

    python -m decide.bench_queries --tier s            # generate, check, and write results/bench/instances_s.*
    python -m decide.bench_queries --tier m --domains vehicles

Every instance is SQL over the domain's tables plus a decisions table `dec(item_id, atom, v)`:
    v = gold (0/1)            the gold answer
    v = an engine's decision  that engine's answer (0/1)
    v = a probability         the answer probability under independent decisions (sets), the expected count
                              (counts, rankings), or the Poisson-binomial tail (HAVING)
The same SQL does all three because its aggregates reduce to the deterministic ones on 0/1 values:
    1 - product(1 - v)   = bool_or(v)     an OR over the answer's witnesses
    product(1 - v)       = NOT bool_or(v) negation of that OR
    sum(v)               = count(*) FILTER (WHERE v)
    pb_tail(list(v), k)  = (count >= k)
Each instance also carries the query as a user would write it, with `decide(text, atom)` predicates (`sql_decide`),
and its lineage (`lineage_sql`): one row per (answer, literal, decided item). Answers are conjunctions of (possibly
negated) ORs of decisions (set templates), or a count, HAVING or ranking over one OR group.

Templates (BENCHMARK-DESIGN.md §4):
    T0  one decision per answer             T5  events shared between answers (multi-valued keys)
    T1  AND of decisions on the same text   T6  count per group
    T2  OR over k witnesses                 T7  HAVING count >= k
    T3  AND of ORs on different tuples      T8  top-k by count
    T4  negation (NOT EXISTS)               T10 pairs through a self-join
T9 (a decided grouping key) needs choice decisions, which only the decision models recorded (nhtsa_s_component); it
is not generated in v1.

Checks run on every instance (S tier):
    1. the probabilistic SQL equals the lineage evaluation (decide/bench_eval.py) on a decision-model tape and on gold;
    2. the user-facing SQL with hard decide() predicates, evaluated on gold, equals the gold answer of the lineage.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "bench"
OUT = ROOT / "results" / "bench"
SEED = 20261108


@dataclass
class Lit:
    rel: str               # SELECT ... AS ans, ... AS item_id: the answer and the item whose decision is an event
    atom: str              # the decided atom (a column of dec)
    neg: bool = False      # the event is NOT atom (e.g. a negative review is not positive)
    positive: bool = True  # the literal's sign in the answer: EXISTS (True) or NOT EXISTS (False)


@dataclass
class Instance:
    qid: str
    template: str
    domain: str
    tier: str
    kind: str              # set | count | having | topk
    description: str
    params: dict
    lits: list
    sql_decide: str        # the query as a user writes it, with decide(text, atom) predicates
    k: int | None = None   # HAVING threshold or top-k size
    atoms: list = field(default_factory=list)

    def __post_init__(self):
        self.atoms = sorted({L.atom for L in self.lits})

    # ------------------------------------------------------------------ generated SQL
    def lineage_sql(self) -> str:
        parts = [f"SELECT DISTINCT CAST(ans AS VARCHAR) AS ans, {i} AS lit, item_id FROM ({L.rel})"
                 for i, L in enumerate(self.lits)]
        return "\nUNION ALL\n".join(parts)

    def sql(self) -> str:
        """Over dec: (ans, value) for every candidate answer. Sets and HAVING: the answer probability (an answer is
        returned iff it exceeds 0.5); counts and top-k: the expected count (top-k returns the k largest)."""
        ctes = []
        for i, L in enumerate(self.lits):
            x = "1 - d.v" if L.neg else "d.v"
            agg = {"set": f"1 - product(1 - ({x}))", "count": f"sum({x})", "topk": f"sum({x})",
                   "having": f"pb_tail(list({x}), {self.k})"}[self.kind]
            ctes.append(f"l{i} AS (SELECT CAST(r.ans AS VARCHAR) AS ans, {agg} AS p FROM (SELECT DISTINCT * FROM ({L.rel})) r "
                        f"JOIN dec d ON d.item_id = r.item_id AND d.atom = '{L.atom}' GROUP BY 1)")
        cand = " UNION ".join(f"SELECT DISTINCT CAST(ans AS VARCHAR) AS ans FROM ({L.rel})" for L in self.lits)
        ctes.append(f"cand AS ({cand})")
        if self.kind == "set":
            terms = [f"coalesce(l{i}.p, 0)" if L.positive else f"(1 - coalesce(l{i}.p, 0))"
                     for i, L in enumerate(self.lits)]
            val = " * ".join(terms)
        else:
            val = "coalesce(l0.p, 0)"
        joins = " ".join(f"LEFT JOIN l{i} USING (ans)" for i in range(len(self.lits)))
        return f"WITH {', '.join(ctes)}\nSELECT ans, {val} AS value FROM cand {joins}"

    def record(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "lits"}
        d["lits"] = [asdict(L) for L in self.lits]
        d["sql"] = self.sql()
        d["lineage_sql"] = self.lineage_sql()
        return d


def q(s: str) -> str:
    return "'" + str(s).replace("'", "''") + "'"


# ======================================================================================== domains


@dataclass
class Domain:
    name: str
    db: Path
    tier: str
    atoms: list            # atoms with gold (and, at S, LLM answers)
    key: str               # item key column
    text: str              # text column
    suite: str             # decide/tasks.py suite with the recorded tapes


VEHICLES_ATOMS = ["fire", "crash", "injury", "towed"]


def connect(dom: Domain) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"ATTACH '{dom.db}' AS src (READ_ONLY)")
    con.execute("USE src")
    return con


def _strata(df: pd.DataFrame, col: str, n_strata: int, rng, per: int = 1, min_val: float = 0) -> list:
    """Values of df.index stratified by df[col] (descending) into n_strata groups, `per` sampled from each."""
    d = df[df[col] > min_val]
    d = d.iloc[np.lexsort((d.index.astype(str).values, -d[col].values))]   # by count, ties by key: deterministic
    out = []
    for s in np.array_split(np.arange(len(d)), n_strata):
        if len(s):
            out += list(d.index[rng.choice(s, size=min(per, len(s)), replace=False)])
    return out


# ------------------------------------------------------------------------------------------- vehicles


def vehicles(tier: str, rng) -> list[Instance]:
    dom = Domain("vehicles", BENCH / "nhtsa.duckdb", tier, VEHICLES_ATOMS, "cid", "narrative", f"nhtsa_{tier}_atoms")
    con = connect(dom)
    T = f"tier_{tier}"
    base = f"complaint c JOIN {T} USING (vid) JOIN vehicle v USING (vid)"
    mk = con.execute(f"SELECT make, count(*) AS n FROM {base} GROUP BY make").df().set_index("make")
    makes3 = lambda: _strata(mk, "n", 3, rng, 1, min_val=20)          # noqa: E731  large, medium, small make
    out: list[Instance] = []
    A = VEHICLES_ATOMS
    pairs = [(a, b) for i, a in enumerate(A) for b in A[i + 1:]]

    def I(t, kind, desc, params, lits, sql_decide, k=None):
        out.append(Instance(f"V{t[1:]}.{sum(x.template == t for x in out) + 1:02d}", t, "vehicles", tier, kind,
                            desc, params, lits, sql_decide, k))

    def dec(alias, a):
        return f"decide({alias}.narrative, {q(a)})"

    # T0: complaints of make X that report a
    for a in A:
        for X in makes3():
            rel = f"SELECT c.cid AS ans, c.cid AS item_id FROM {base} WHERE v.make = {q(X)}"
            I("T0", "set", f"complaints about {X} vehicles that report {a}", {"atom": a, "make": X}, [Lit(rel, a)],
              f"SELECT c.cid AS ans FROM {base} WHERE v.make = {q(X)} AND {dec('c', a)}")
    # T1: complaints that report a and b (all, or one make)
    for a, b in pairs:
        for X in [None, makes3()[rng.integers(2)]]:
            w = f" WHERE v.make = {q(X)}" if X else ""
            rel = f"SELECT c.cid AS ans, c.cid AS item_id FROM {base}{w}"
            I("T1", "set", f"complaints{' about ' + X + ' vehicles' if X else ''} that report {a} and {b}",
              {"atoms": [a, b], "make": X}, [Lit(rel, a), Lit(rel, b)],
              f"SELECT c.cid AS ans FROM {base} WHERE {'v.make = ' + q(X) + ' AND ' if X else ''}{dec('c', a)} AND {dec('c', b)}")
    # T2: vehicles with at least one complaint that reports a (all vehicles, a large make, a medium make)
    for a in A:
        for X in [None] + makes3()[:2]:
            w = f" WHERE v.make = {q(X)}" if X else ""
            rel = f"SELECT vid AS ans, c.cid AS item_id FROM {base}{w}"
            I("T2", "set", f"{X + ' ' if X else ''}vehicles with a complaint that reports {a}", {"atom": a, "make": X},
              [Lit(rel, a)],
              f"SELECT DISTINCT vid AS ans FROM {base} WHERE {'v.make = ' + q(X) + ' AND ' if X else ''}{dec('c', a)}")
    # T3: vehicles with a complaint that reports a and a complaint that reports b (all, or model years >= Y)
    for a, b in pairs:
        for Y in [None, int(rng.choice([2012, 2015, 2018]))]:
            w = f" WHERE v.year >= {Y}" if Y else ""
            rel = f"SELECT vid AS ans, c.cid AS item_id FROM {base}{w}"
            I("T3", "set", f"vehicles{' of model year ' + str(Y) + ' or later' if Y else ''} with a complaint that "
                           f"reports {a} and one that reports {b}", {"atoms": [a, b], "min_year": Y},
              [Lit(rel, a), Lit(rel, b)],
              f"SELECT DISTINCT vid AS ans FROM {base} WHERE {'v.year >= ' + str(Y) + ' AND ' if Y else ''}{dec('c', a)}"
              f" AND EXISTS (SELECT 1 FROM complaint c2 WHERE c2.vid = c.vid AND {dec('c2', b)})")
    # T4: vehicles with a complaint that reports a and none that reports b
    for a in A:
        for b in A:
            if a == b:
                continue
            rel = f"SELECT vid AS ans, c.cid AS item_id FROM {base}"
            I("T4", "set", f"vehicles with a complaint that reports {a} and none that reports {b}",
              {"atom": a, "not_atom": b}, [Lit(rel, a), Lit(rel, b, positive=False)],
              f"SELECT DISTINCT vid AS ans FROM {base} WHERE {dec('c', a)} AND NOT EXISTS "
              f"(SELECT 1 FROM complaint c2 WHERE c2.vid = c.vid AND {dec('c2', b)})")
    # T5: components with at least one complaint of make X that reports a (a complaint lists several components)
    for a in A:
        for X in makes3():
            rel = (f"SELECT cc.component AS ans, c.cid AS item_id FROM {base} JOIN complaint_component cc "
                   f"ON cc.cid = c.cid WHERE v.make = {q(X)}")
            I("T5", "set", f"components with a complaint about {X} vehicles that reports {a}",
              {"atom": a, "make": X}, [Lit(rel, a)],
              f"SELECT DISTINCT cc.component AS ans FROM {base} JOIN complaint_component cc ON cc.cid = c.cid "
              f"WHERE v.make = {q(X)} AND {dec('c', a)}")
    # T6: number of complaints that report a, per make (all model years, before 2015, 2015 or later)
    for a in A:
        for lo, hi in [(None, None), (None, 2015), (2015, None)]:
            conds = ([f"v.year >= {lo}"] if lo else []) + ([f"v.year < {hi}"] if hi else [])
            w = (" WHERE " + " AND ".join(conds)) if conds else ""
            rel = f"SELECT v.make AS ans, c.cid AS item_id FROM {base}{w}"
            I("T6", "count", f"number of complaints that report {a}, per make"
                             f"{' (model years ' + str(lo or '') + '–' + str(hi - 1 if hi else '') + ')' if conds else ''}",
              {"atom": a, "min_year": lo, "max_year_excl": hi}, [Lit(rel, a)],
              f"SELECT v.make AS ans, count(*) FILTER (WHERE {dec('c', a)}) AS value FROM {base}{w} GROUP BY v.make")
    # T7: vehicles (k = 2, 3) and makes (k = median of the makes' positive gold counts) with >= k complaints with a
    for a in A:
        gm = con.execute(f"SELECT make, sum(g_{a}::INT) AS n FROM {base} GROUP BY make").df()
        km = max(2, int(np.median(gm.n[gm.n > 0]))) if (gm.n > 0).any() else 2
        for unit, k in [("vehicle", 2), ("vehicle", 3), ("make", km)]:
            col = "vid" if unit == "vehicle" else "v.make"
            rel = f"SELECT {col} AS ans, c.cid AS item_id FROM {base}"
            I("T7", "having", f"{unit}s with at least {k} complaints that report {a}", {"atom": a, "unit": unit, "k": k},
              [Lit(rel, a)],
              f"SELECT {col} AS ans FROM {base} GROUP BY {col} HAVING count(*) FILTER (WHERE {dec('c', a)}) >= {k}", k)
    # T8: top-k vehicles by number of complaints that report a (k = 5, 10 over all vehicles; top 3 of a large make)
    for a in A:
        for X, k in [(None, 5), (None, 10), (makes3()[0], 3)]:
            w = f" WHERE v.make = {q(X)}" if X else ""
            rel = f"SELECT vid AS ans, c.cid AS item_id FROM {base}{w}"
            I("T8", "topk", f"top {k} {X + ' ' if X else ''}vehicles by complaints that report {a}",
              {"atom": a, "make": X, "k": k}, [Lit(rel, a)],
              f"SELECT vid AS ans, count(*) FILTER (WHERE {dec('c', a)}) AS value FROM {base}{w} GROUP BY vid "
              f"ORDER BY value DESC LIMIT {k}", k)
    # T10: pairs of different complaints about the same vehicle, the first reporting a and the second b (vehicles with
    # at most 25 complaints, so that the pairs stay few); unordered when a = b
    small = f"(SELECT vid FROM complaint JOIN {T} USING (vid) GROUP BY vid HAVING count(*) <= 25)"
    for a, b in [("crash", "crash"), ("towed", "towed"), ("injury", "injury"), ("crash", "injury"), ("crash", "towed"),
                 ("fire", "towed"), ("injury", "towed"), ("fire", "crash")]:
        cmp = "<" if a == b else "<>"
        j = (f"complaint c1 JOIN {small} s ON s.vid = c1.vid JOIN complaint c2 ON c2.vid = c1.vid "
             f"AND c1.cid {cmp} c2.cid")
        key = "CAST(c1.cid AS VARCHAR) || '|' || CAST(c2.cid AS VARCHAR)"
        I("T10", "set", f"pairs of complaints about the same vehicle, one reporting {a} and the other {b}",
          {"atoms": [a, b]},
          [Lit(f"SELECT {key} AS ans, c1.cid AS item_id FROM {j}", a),
           Lit(f"SELECT {key} AS ans, c2.cid AS item_id FROM {j}", b)],
          f"SELECT {key} AS ans FROM {j} WHERE {dec('c1', a)} AND {dec('c2', b)}")
    con.close()
    return out


# --------------------------------------------------------------------------------------------- movies


def movies(tier: str, rng) -> list[Instance]:
    dom = Domain("movies", BENCH / "movies.duckdb", tier, ["positive"], "rid", "text", f"movies_{tier}_reviews")
    con = connect(dom)
    T = f"tier_{tier}"
    base = f"review r JOIN {T} USING (mid) JOIN movie m USING (mid)"
    gbase = f"{base} JOIN movie_genre g ON g.mid = r.mid"
    gn = con.execute(f"SELECT genre, count(*) AS n FROM {gbase} GROUP BY genre").df().set_index("genre")
    genres = _strata(gn, "n", 5, rng, 1, min_val=200)                   # five genres across sizes
    cr = con.execute(f"SELECT critic, count(*) AS n FROM {base} GROUP BY critic").df().set_index("critic")
    critics = _strata(cr, "n", 4, rng, 2, min_val=9)                     # eight critics with >= 10 reviews
    out: list[Instance] = []

    def I(t, kind, desc, params, lits, sql_decide, k=None):
        out.append(Instance(f"M{t[1:]}.{sum(x.template == t for x in out) + 1:02d}", t, "movies", tier, kind,
                            desc, params, lits, sql_decide, k))

    def dec(alias, polarity):
        d = f"decide({alias}.text, 'positive')"
        return d if polarity == "positive" else f"NOT {d}"

    def L(rel, polarity, positive=True):
        return Lit(rel, "positive", neg=(polarity == "negative"), positive=positive)

    who = {"top": "r.top_critic", "other": "NOT r.top_critic", "any": "TRUE"}
    # T0: reviews of movies of genre G that are negative / positive
    for G in genres:
        for pol in ["negative", "positive"]:
            rel = f"SELECT r.rid AS ans, r.rid AS item_id FROM {gbase} WHERE g.genre = {q(G)}"
            I("T0", "set", f"{pol} reviews of {G} movies", {"genre": G, "polarity": pol}, [L(rel, pol)],
              f"SELECT r.rid AS ans FROM {gbase} WHERE g.genre = {q(G)} AND {dec('r', pol)}")
    # T2: movies (all, or of genre G) with at least one negative / positive review by a top critic / another critic
    for pol in ["negative", "positive"]:
        for w in ["top", "other"]:
            for G in [None, genres[rng.integers(len(genres))]]:
                src = gbase if G else base
                cond = who[w] + (f" AND g.genre = {q(G)}" if G else "")
                rel = f"SELECT r.mid AS ans, r.rid AS item_id FROM {src} WHERE {cond}"
                I("T2", "set", f"{G + ' ' if G else ''}movies with a {pol} review by {'a top' if w == 'top' else 'another'}"
                               f" critic", {"polarity": pol, "critics": w, "genre": G}, [L(rel, pol)],
                  f"SELECT DISTINCT r.mid AS ans FROM {src} WHERE {cond} AND {dec('r', pol)}")
    # T3: movies with a review of one polarity by a top critic and one of a given polarity by another critic
    for p1, p2 in [("negative", "positive"), ("positive", "negative"), ("negative", "negative"), ("positive", "positive")]:
        for G in [None, genres[rng.integers(len(genres))]]:
            src = gbase if G else base
            gw = f" AND g.genre = {q(G)}" if G else ""
            r1 = f"SELECT r.mid AS ans, r.rid AS item_id FROM {src} WHERE r.top_critic{gw}"
            r2 = f"SELECT r.mid AS ans, r.rid AS item_id FROM {src} WHERE NOT r.top_critic{gw}"
            I("T3", "set", f"{G + ' ' if G else ''}movies with a {p1} top-critic review and a {p2} review by another "
                           f"critic", {"top": p1, "other": p2, "genre": G}, [L(r1, p1), L(r2, p2)],
              f"SELECT DISTINCT r.mid AS ans FROM {src} WHERE r.top_critic{gw} AND {dec('r', p1)} AND EXISTS "
              f"(SELECT 1 FROM review r2 WHERE r2.mid = r.mid AND NOT r2.top_critic AND {dec('r2', p2)})")
    # T4: movies with a top-critic review of one polarity and no review of a polarity by other critics; critics who
    # reviewed at least m movies of genre G and panned none
    for p1, p2 in [("negative", "negative"), ("positive", "positive"), ("negative", "positive"), ("positive", "negative")]:
        r1 = f"SELECT r.mid AS ans, r.rid AS item_id FROM {base} WHERE r.top_critic"
        r2 = f"SELECT r.mid AS ans, r.rid AS item_id FROM {base} WHERE NOT r.top_critic"
        I("T4", "set", f"movies with a {p1} top-critic review and no {p2} review by another critic",
          {"top": p1, "not_other": p2}, [L(r1, p1), L(r2, p2, positive=False)],
          f"SELECT DISTINCT r.mid AS ans FROM {base} WHERE r.top_critic AND {dec('r', p1)} AND NOT EXISTS "
          f"(SELECT 1 FROM review r2 WHERE r2.mid = r.mid AND NOT r2.top_critic AND {dec('r2', p2)})")
    for G in genres:
        for m_, pol in [(3, "negative"), (3, "positive")]:
            sub = (f"SELECT r.critic FROM {gbase} WHERE g.genre = {q(G)} GROUP BY r.critic "
                   f"HAVING count(*) >= {m_}")
            rel = f"SELECT r.critic AS ans, r.rid AS item_id FROM {gbase} WHERE g.genre = {q(G)} AND r.critic IN ({sub})"
            verb = "panned" if pol == "negative" else "praised"
            I("T4", "set", f"critics who reviewed at least {m_} {G} movies and {verb} none",
              {"genre": G, "m": m_, "polarity": pol}, [L(rel, pol, positive=False)],
              f"SELECT DISTINCT r.critic AS ans FROM {gbase} WHERE g.genre = {q(G)} AND r.critic IN ({sub}) "
              f"AND NOT EXISTS (SELECT 1 FROM review r2 JOIN movie_genre g2 ON g2.mid = r2.mid WHERE r2.critic = "
              f"r.critic AND g2.genre = {q(G)} AND r2.mid IN (SELECT mid FROM {T}) AND {dec('r2', pol)})")
    # T5: genres with at least one negative (positive) review by critic C (a movie has several genres)
    for C in critics:
        pol = "negative" if rng.random() < 0.5 else "positive"
        rel = f"SELECT g.genre AS ans, r.rid AS item_id FROM {gbase} WHERE r.critic = {q(C)}"
        I("T5", "set", f"genres with a {pol} review by {C}", {"critic": C, "polarity": pol}, [L(rel, pol)],
          f"SELECT DISTINCT g.genre AS ans FROM {gbase} WHERE r.critic = {q(C)} AND {dec('r', pol)}")
    # T6: number of positive / negative reviews per genre (all critics, top critics), per critic, per movie
    for pol in ["positive", "negative"]:
        for w in ["any", "top"]:
            rel = f"SELECT g.genre AS ans, r.rid AS item_id FROM {gbase} WHERE {who[w]}"
            I("T6", "count", f"number of {pol} reviews{' by top critics' if w == 'top' else ''}, per genre",
              {"polarity": pol, "critics": w}, [L(rel, pol)],
              f"SELECT g.genre AS ans, count(*) FILTER (WHERE {dec('r', pol)}) AS value FROM {gbase} WHERE {who[w]} "
              f"GROUP BY g.genre")
        sub = f"SELECT critic FROM {base} GROUP BY critic HAVING count(*) >= 10"
        rel = f"SELECT r.critic AS ans, r.rid AS item_id FROM {base} WHERE r.critic IN ({sub})"
        I("T6", "count", f"number of {pol} reviews per critic (critics with at least 10 reviews)",
          {"polarity": pol, "unit": "critic"}, [L(rel, pol)],
          f"SELECT r.critic AS ans, count(*) FILTER (WHERE {dec('r', pol)}) AS value FROM {base} "
          f"WHERE r.critic IN ({sub}) GROUP BY r.critic")
        rel = f"SELECT r.mid AS ans, r.rid AS item_id FROM {base}"
        I("T6", "count", f"number of {pol} reviews per movie", {"polarity": pol, "unit": "movie"}, [L(rel, pol)],
          f"SELECT r.mid AS ans, count(*) FILTER (WHERE {dec('r', pol)}) AS value FROM {base} GROUP BY r.mid")
    # T7: movies with at least k negative (positive) reviews; critics with at least k negative reviews
    for pol, unit, k in [("negative", "movie", 3), ("negative", "movie", 10), ("negative", "movie", 25),
                         ("positive", "movie", 10), ("positive", "movie", 40), ("negative", "critic", 5),
                         ("negative", "critic", 10), ("positive", "critic", 10), ("negative", "genre", 100),
                         ("positive", "genre", 200)]:
        col, src = {"movie": ("r.mid", base), "critic": ("r.critic", base), "genre": ("g.genre", gbase)}[unit]
        rel = f"SELECT {col} AS ans, r.rid AS item_id FROM {src}"
        I("T7", "having", f"{unit}s with at least {k} {pol} reviews", {"polarity": pol, "unit": unit, "k": k},
          [L(rel, pol)],
          f"SELECT {col} AS ans FROM {src} GROUP BY {col} HAVING count(*) FILTER (WHERE {dec('r', pol)}) >= {k}", k)
    # T8: top-k movies of genre G by positive reviews; top-k critics by negative reviews
    for G in genres:
        rel = f"SELECT r.mid AS ans, r.rid AS item_id FROM {gbase} WHERE g.genre = {q(G)}"
        I("T8", "topk", f"top 5 {G} movies by positive reviews", {"genre": G, "polarity": "positive", "k": 5},
          [L(rel, "positive")],
          f"SELECT r.mid AS ans, count(*) FILTER (WHERE {dec('r', 'positive')}) AS value FROM {gbase} "
          f"WHERE g.genre = {q(G)} GROUP BY r.mid ORDER BY value DESC LIMIT 5", 5)
    for pol, k in [("negative", 5), ("negative", 10), ("positive", 10)]:
        rel = f"SELECT r.critic AS ans, r.rid AS item_id FROM {base}"
        I("T8", "topk", f"top {k} critics by {pol} reviews", {"polarity": pol, "unit": "critic", "k": k},
          [L(rel, pol)],
          f"SELECT r.critic AS ans, count(*) FILTER (WHERE {dec('r', pol)}) AS value FROM {base} GROUP BY r.critic "
          f"ORDER BY value DESC LIMIT {k}", k)
    for pol, k in [("negative", 10), ("positive", 10)]:
        rel = f"SELECT r.mid AS ans, r.rid AS item_id FROM {base}"
        I("T8", "topk", f"top {k} movies by {pol} reviews", {"polarity": pol, "unit": "movie", "k": k},
          [L(rel, pol)],
          f"SELECT r.mid AS ans, count(*) FILTER (WHERE {dec('r', pol)}) AS value FROM {base} GROUP BY r.mid "
          f"ORDER BY value DESC LIMIT {k}", k)
    # T10: pairs of reviews of the same movie (movies with at most 25 reviews): one praising and one panning (SemBench
    # Movie Q7's shape, ordered), or both panning / both praising (unordered); all movies or genre G
    small = f"(SELECT mid FROM review JOIN {T} USING (mid) GROUP BY mid HAVING count(*) <= 25)"
    for p1, p2 in [("positive", "negative"), ("negative", "negative"), ("positive", "positive")]:
        for G in [None, genres[rng.integers(len(genres))], genres[rng.integers(len(genres))]]:
            cmp = "<" if p1 == p2 else "<>"
            gj = f" JOIN movie_genre g ON g.mid = r1.mid AND g.genre = {q(G)}" if G else ""
            j = (f"review r1 JOIN {small} s ON s.mid = r1.mid{gj} JOIN review r2 ON r2.mid = r1.mid "
                 f"AND r1.rid {cmp} r2.rid")
            key = "CAST(r1.rid AS VARCHAR) || '|' || CAST(r2.rid AS VARCHAR)"
            I("T10", "set", f"pairs of reviews of the same {G + ' ' if G else ''}movie, one {p1} and the other {p2}",
              {"polarity": [p1, p2], "genre": G},
              [L(f"SELECT {key} AS ans, r1.rid AS item_id FROM {j}", p1),
               L(f"SELECT {key} AS ans, r2.rid AS item_id FROM {j}", p2)],
              f"SELECT {key} AS ans FROM {j} WHERE {dec('r1', p1)} AND {dec('r2', p2)}")
    con.close()
    # drop duplicate instances (the same genre drawn twice)
    seen, uniq = set(), []
    for x in out:
        sig = (x.template, json.dumps(x.params, sort_keys=True))
        if sig not in seen:
            seen.add(sig)
            uniq.append(x)
    for t in sorted({x.template for x in uniq}):
        for i, x in enumerate([y for y in uniq if y.template == t]):
            x.qid = f"M{t[1:]}.{i + 1:02d}"
    return uniq


# ------------------------------------------------------------------------------------------- products


def products(tier: str, rng) -> list[Instance]:
    """Amazon Electronics reviews (data/bench/products.duckdb, decide/bench_products.py): the atoms positive (4-5
    stars) and negative (1-2 stars), each its own decision. Generated only when the domain exists."""
    db = BENCH / "products.duckdb"
    con = duckdb.connect()
    con.execute(f"ATTACH '{db}' AS src (READ_ONLY)")
    con.execute("USE src")
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    need = {"review", "product", f"tier_{tier}"}
    if not need <= tables:
        con.close()
        raise FileNotFoundError(f"products.duckdb lacks {need - tables}")
    cols = {r[0] for r in con.execute("DESCRIBE review").fetchall()}
    T = f"tier_{tier}"
    tkey = con.execute(f"DESCRIBE {T}").fetchall()[0][0]               # the tier's root key (asin)
    base = f"review r JOIN {T} USING ({tkey})"
    out: list[Instance] = []
    A = ["positive", "negative"]
    user = "user_id" if "user_id" in cols else ("uid" if "uid" in cols else None)
    verified = "verified" if "verified" in cols else None

    def I(t, kind, desc, params, lits, sql_decide, k=None):
        out.append(Instance(f"P{t[1:]}.{sum(x.template == t for x in out) + 1:02d}", t, "products", tier, kind,
                            desc, params, lits, sql_decide, k))

    def dec(alias, a):
        return f"decide({alias}.text, {q(a)})"

    pc = con.execute(f"SELECT r.{tkey} AS k, count(*) AS n FROM {base} GROUP BY 1").df().set_index("k")
    prods = _strata(pc, "n", 4, rng, 2, min_val=4)
    # T0: reviews of product X that are positive / negative
    for a in A:
        for X in prods[:4]:
            rel = f"SELECT r.rid AS ans, r.rid AS item_id FROM {base} WHERE r.{tkey} = {q(X)}"
            I("T0", "set", f"{a} reviews of product {X}", {"atom": a, "product": X}, [Lit(rel, a)],
              f"SELECT r.rid AS ans FROM {base} WHERE r.{tkey} = {q(X)} AND {dec('r', a)}")
    # No T1: positive (4-5 stars) and negative (1-2 stars) exclude each other by construction.
    # Fan-out strata of products (by number of reviews), so that set and count templates cover small and large lineages
    order = pc.iloc[np.lexsort((pc.index.astype(str).values, -pc["n"].values))].index.tolist()
    strata = [("many reviews", order[: len(order) // 3]), ("some reviews", order[len(order) // 3: 2 * len(order) // 3]),
              ("few reviews", order[2 * len(order) // 3:])]
    scopes = [("", "TRUE")] + [(f" among products with {nm}", f"r.{tkey} IN ({', '.join(q(x) for x in ids)})")
                               for nm, ids in strata]
    # T2: products with at least one negative (positive) review (per stratum; all, verified buyers)
    for a in A:
        for sd, sw in scopes:
            for w in ["TRUE"] + ([f"r.{verified}"] if verified and sd == "" else []):
                ww = f"{sw} AND {w}"
                rel = f"SELECT r.{tkey} AS ans, r.rid AS item_id FROM {base} WHERE {ww}"
                I("T2", "set", f"products with a {a} review{' by a verified buyer' if w != 'TRUE' else ''}{sd}",
                  {"atom": a, "where": ww}, [Lit(rel, a)],
                  f"SELECT DISTINCT r.{tkey} AS ans FROM {base} WHERE {ww} AND {dec('r', a)}")
    # T3: products with a positive and a negative review; T4: a positive (negative) review and no negative (positive)
    for sd, sw in scopes:
        rel = f"SELECT r.{tkey} AS ans, r.rid AS item_id FROM {base} WHERE {sw}"
        I("T3", "set", f"products with a positive review and a negative review{sd}", {"atoms": A, "where": sw},
          [Lit(rel, "positive"), Lit(rel, "negative")],
          f"SELECT DISTINCT r.{tkey} AS ans FROM {base} WHERE {sw} AND {dec('r', 'positive')} AND EXISTS (SELECT 1 "
          f"FROM review r2 WHERE r2.{tkey} = r.{tkey} AND {dec('r2', 'negative')})")
        for a, b in [("positive", "negative"), ("negative", "positive")]:
            I("T4", "set", f"products with a {a} review and no {b} review{sd}", {"atom": a, "not_atom": b, "where": sw},
              [Lit(rel, a), Lit(rel, b, positive=False)],
              f"SELECT DISTINCT r.{tkey} AS ans FROM {base} WHERE {sw} AND {dec('r', a)} AND NOT EXISTS (SELECT 1 "
              f"FROM review r2 WHERE r2.{tkey} = r.{tkey} AND {dec('r2', b)})")
    rel = f"SELECT r.{tkey} AS ans, r.rid AS item_id FROM {base}"
    # T6 / T7 / T8 over products
    for a in A:
        for sd, sw in scopes:
            relw = f"SELECT r.{tkey} AS ans, r.rid AS item_id FROM {base} WHERE {sw}"
            I("T6", "count", f"number of {a} reviews per product{sd}", {"atom": a, "where": sw}, [Lit(relw, a)],
              f"SELECT r.{tkey} AS ans, count(*) FILTER (WHERE {dec('r', a)}) AS value FROM {base} WHERE {sw} GROUP BY 1")
        for k in [2, 3, 5]:
            I("T7", "having", f"products with at least {k} {a} reviews", {"atom": a, "k": k}, [Lit(rel, a)],
              f"SELECT r.{tkey} AS ans FROM {base} GROUP BY 1 HAVING count(*) FILTER (WHERE {dec('r', a)}) >= {k}", k)
        for k in [5, 10, 20]:
            I("T8", "topk", f"top {k} products by {a} reviews", {"atom": a, "k": k}, [Lit(rel, a)],
              f"SELECT r.{tkey} AS ans, count(*) FILTER (WHERE {dec('r', a)}) AS value FROM {base} GROUP BY 1 "
              f"ORDER BY value DESC LIMIT {k}", k)
    # T5 / T10 through users, when the review table has a user column: users who reviewed several products
    if user:
        uc = f"(SELECT r.{user} FROM {base} GROUP BY 1 HAVING count(DISTINCT r.{tkey}) >= 2)"
        for a in A:
            relu = f"SELECT r.{user} AS ans, r.rid AS item_id FROM {base} WHERE r.{user} IN {uc}"
            I("T2", "set", f"users (with reviews of two or more products) who wrote a {a} review",
              {"atom": a, "unit": "user"}, [Lit(relu, a)],
              f"SELECT DISTINCT r.{user} AS ans FROM {base} WHERE r.{user} IN {uc} AND {dec('r', a)}")
        j = (f"review r1 JOIN {T} t1 ON t1.{tkey} = r1.{tkey} JOIN review r2 ON r2.{user} = r1.{user} "
             f"AND r1.rid <> r2.rid JOIN {T} t2 ON t2.{tkey} = r2.{tkey}")
        key = "CAST(r1.rid AS VARCHAR) || '|' || CAST(r2.rid AS VARCHAR)"
        for jw, jd in [("TRUE", ""), (f"r1.{verified} AND r2.{verified}" if verified else None, ", both verified")]:
            if jw is None:
                continue
            I("T10", "set", f"pairs of reviews by the same user, one positive and the other negative{jd}",
              {"atoms": A, "where": jw},
              [Lit(f"SELECT {key} AS ans, r1.rid AS item_id FROM {j} WHERE {jw}", "positive"),
               Lit(f"SELECT {key} AS ans, r2.rid AS item_id FROM {j} WHERE {jw}", "negative")],
              f"SELECT {key} AS ans FROM {j} WHERE {jw} AND {dec('r1', 'positive')} AND {dec('r2', 'negative')}")
    con.close()
    return out


GENERATORS = {"vehicles": vehicles, "movies": movies, "products": products}
DOMAIN_DB = {"vehicles": BENCH / "nhtsa.duckdb", "movies": BENCH / "movies.duckdb",
             "products": BENCH / "products.duckdb"}


def generate(domain: str, tier: str) -> list[Instance]:
    return GENERATORS[domain](tier, np.random.default_rng(SEED + {"vehicles": 1, "movies": 2, "products": 3}[domain]))


# ======================================================================================== SQL evaluation


def pb_tail(p: list, k: int) -> float:
    """P(sum of independent Bernoulli(p) >= k), truncated at k."""
    if k <= 0:
        return 1.0
    d = np.zeros(k + 1)   # d[j] = P(sum = j) for j < k; d[k] = P(sum >= k)
    d[0] = 1.0
    for x in p:
        if x is None:
            continue
        tail = d[k] + d[k - 1] * x
        d[1:k] = d[1:k] * (1 - x) + d[:k - 1] * x
        d[0] *= 1 - x
        d[k] = tail
    return float(d[k])


def sql_connection(domain: str, dec: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    """The domain's tables (read only) plus `dec` and the helpers pb_tail and decide_id."""
    from duckdb.sqltypes import BIGINT, DOUBLE
    con = duckdb.connect()
    con.execute(f"ATTACH '{DOMAIN_DB[domain]}' AS src (READ_ONLY)")
    con.execute("USE src")
    con.execute("ATTACH ':memory:' AS w")
    con.register("dec_df", dec)
    con.execute("CREATE TABLE w.dec AS SELECT * FROM dec_df")
    con.execute("CREATE OR REPLACE TEMP VIEW dec AS SELECT * FROM w.dec")
    con.create_function("pb_tail", pb_tail, [duckdb.list_type(DOUBLE), BIGINT], DOUBLE, null_handling="special")
    # hard decisions for the user-facing SQL: decide(text, atom) is rewritten to decide_id(key, atom)
    con.execute("CREATE OR REPLACE TEMP MACRO decide_id(i, a) AS "
                "(SELECT dd.v >= 0.5 FROM w.dec dd WHERE dd.item_id = i AND dd.atom = a)")
    return con


def to_keyed(sql_decide: str) -> str:
    s = re.sub(r"decide\((\w+)\.narrative,", r"decide_id(\1.cid,", sql_decide)
    return re.sub(r"decide\((\w+)\.text,", r"decide_id(\1.rid,", s)


def lineage(con, inst: Instance) -> pd.DataFrame:
    return con.execute(inst.lineage_sql()).df()


# ======================================================================================== census


def census(inst: Instance, lin: pd.DataFrame) -> dict:
    ev = lin.assign(atom=lin.lit.map({i: L.atom for i, L in enumerate(inst.lits)}))
    per = ev.drop_duplicates(["ans", "item_id", "atom"]).groupby("ans").size()
    users = ev.drop_duplicates(["ans", "item_id", "atom"]).groupby(["item_id", "atom"]).size()
    return {"qid": inst.qid, "template": inst.template, "domain": inst.domain, "tier": inst.tier, "kind": inst.kind,
            "answers": len(per), "decisions": len(users), "events_per_answer_mean": per.mean(),
            "events_per_answer_median": per.median(), "events_per_answer_max": per.max(),
            "share_answers_multi": (per > 1).mean(), "share_decisions_shared": (users > 1).mean(),
            "non_monotone": any(not L.positive for L in inst.lits), "literals": len(inst.lits),
            "atoms": "+".join(inst.atoms)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="s")
    ap.add_argument("--domains", nargs="+", default=["vehicles", "movies", "products"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    recs, cen = [], []
    for d in args.domains:
        try:
            insts = generate(d, args.tier)
        except Exception as e:          # products may not be built yet
            print(f"skipping {d}: {e}")
            continue
        con = duckdb.connect()
        con.execute(f"ATTACH '{DOMAIN_DB[d]}' AS src (READ_ONLY)")
        con.execute("USE src")
        for x in insts:
            lin = lineage(con, x)
            recs.append(x.record())
            cen.append(census(x, lin))
        con.close()
        print(f"{d} {args.tier}: {len(insts)} instances")
    with open(OUT / f"instances_{args.tier}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, default=str) + "\n")
    C = pd.DataFrame(cen)
    C.to_csv(OUT / f"census_{args.tier}.csv", index=False)
    pd.set_option("display.width", 220)
    print(C.groupby(["domain", "template"]).agg(n=("qid", "size"), answers=("answers", "mean"),
                                                ev_mean=("events_per_answer_mean", "mean"),
                                                ev_max=("events_per_answer_max", "max"),
                                                multi=("share_answers_multi", "mean"),
                                                shared=("share_decisions_shared", "mean"),
                                                nonmono=("non_monotone", "mean")).round(2).to_string())


if __name__ == "__main__":
    main()
