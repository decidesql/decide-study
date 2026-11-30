"""Consistency checks of DecideSQL against the offline computations of decide/escalate.py, plus a live run.

    python -m decide.db_check
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .db import DecideSQL, import_tape
from .escalate import answer_prob, lit_stats, movies_queries, nhtsa_queries
from .tasks import NHTSA_ATOMS, SUITES

NHTSA = "data/bench/nhtsa.duckdb"
MOVIES = "data/bench/movies.duckdb"
MODEL = "pplx-decider-v1.2"


def q_of(a: str) -> str:
    return f"Answer yes if, according to this vehicle complaint, {NHTSA_ATOMS[a]}, and no otherwise."


def main() -> None:
    rec = {}
    t0 = time.time()
    n1 = import_tape("nhtsa_s_atoms", MODEL)
    n2 = import_tape("movies_s_reviews", MODEL)
    print(f"imported {n1} + {n2} recorded decisions in {time.time() - t0:.1f}s")

    # 1. existence, conjunction and negation over the recorded tape, raw probabilities
    _, qs = nhtsa_queries("s")
    offline = {Q.name: (Q, answer_prob(Q, lit_stats(Q, Q.p)[3])) for m, Q in qs if m == MODEL}
    db = DecideSQL(NHTSA, decider=f"tape:{MODEL}@packed")
    vids = SUITES["nhtsa_s_atoms"](10 ** 7).items.vid.values
    codes, uniq = pd.factorize(vids)
    sqls = {
        "exists fire": ("SELECT vid, p_any(decide_raw(narrative, $1)) AS p FROM complaint JOIN tier_s USING (vid) "
                        "GROUP BY vid", [q_of("fire")]),
        "fire and crash": ("SELECT vid, p_any(decide_raw(narrative, $1)) * p_any(decide_raw(narrative, $2)) AS p "
                           "FROM complaint JOIN tier_s USING (vid) GROUP BY vid", [q_of("fire"), q_of("crash")]),
        "crash, no fire": ("SELECT vid, p_any(decide_raw(narrative, $1)) * p_none(decide_raw(narrative, $2)) AS p "
                           "FROM complaint JOIN tier_s USING (vid) GROUP BY vid", [q_of("crash"), q_of("fire")]),
    }
    for name, (sql, params) in sqls.items():
        t1 = time.time()
        got = db.sql(sql, params).df().set_index("vid").p
        Q, P = offline[name]
        ref = pd.Series(P, index=uniq)
        diff = np.abs(got.reindex(ref.index).values - ref.values).max()
        print(f"  {name:16s} {len(got)} answers in {time.time() - t1:.2f}s, max |SQL - offline| = {diff:.2e}")
        rec[f"vehicles {name}"] = {"answers": int(len(got)), "max_abs_diff": float(diff)}

    # 2. calibration inside the engine equals metrics.fit_map on the same labels
    items = SUITES["nhtsa_s_atoms"](10 ** 7).items
    Q = offline["exists fire"][0]
    rng = np.random.default_rng(3)
    idx, w = M._sample(Q.p, 200, rng, stratified=True)
    texts = items.state.values
    ref_q = M.fit_map(Q.p, Q.y, idx, w, "platt")
    db.calibrate(q_of("fire"), texts[idx].tolist(), Q.y[idx], w)
    got = db.sql("SELECT cid, decide(narrative, $1) AS q FROM complaint JOIN tier_s USING (vid) ORDER BY cid",
                 [q_of("fire")]).df().q.values
    print(f"  calibrated fire: max |engine - fit_map| = {np.abs(got - ref_q).max():.2e}")
    rec["calibration max_abs_diff"] = float(np.abs(got - ref_q).max())
    db.close()

    # 3. movies: existence of a negative top-critic review
    _, mq = movies_queries("s")
    Qm = [Q for m, Q in mq if m == MODEL and Q.name == "exists negative top review"][0]
    rev = SUITES["movies_s_reviews"](10 ** 7).items
    top = rev.top_critic.astype(bool).values
    codes, uniq = pd.factorize(rev.mid.values)
    dbm = DecideSQL(MOVIES, decider=f"tape:{MODEL}@packed")
    qpos = SUITES["movies_s_reviews"](10).questions["positive"]["instructions"]
    got = dbm.sql("SELECT mid, p_any(1 - decide_raw(text, $1)) AS p FROM review JOIN tier_s USING (mid) "
                  "WHERE top_critic GROUP BY mid", [qpos]).df().set_index("mid").p
    ref = pd.Series(answer_prob(Qm, lit_stats(Qm, Qm.p)[3]), index=uniq)
    print(f"  movies exists negative top review: max |SQL - offline| = "
          f"{np.abs(got.values - ref.reindex(got.index).values).max():.2e} over {len(got)} movies with a top review")
    rec["movies exists negative top review"] = {"answers": int(len(got)),
                                                "max_abs_diff": float(np.abs(got.values - ref.reindex(got.index).values).max())}
    dbm.close()

    # 4. live decisions: a new question, asked once, then answered from the store
    q_new = "Answer yes if, according to this vehicle complaint, the airbags failed to deploy, and no otherwise."
    sql = ("SELECT v.make, count(*) AS complaints, sum(decide(narrative, $1)) AS expected, "
           "count(*) FILTER (WHERE decide(narrative, $1) >= 0.5) AS decided "
           "FROM complaint c JOIN vehicle v USING (vid) WHERE v.vid IN (SELECT vid FROM tier_s ORDER BY vid LIMIT 15) "
           "GROUP BY v.make ORDER BY expected DESC LIMIT 5")
    import tempfile
    from . import db as dbmod
    saved, dbmod.STORE = dbmod.STORE, Path(tempfile.mkdtemp(prefix="decide-store-"))   # an empty store
    try:
        for run in (1, 2):
            live = DecideSQL(NHTSA, decider=MODEL)
            t1 = time.time()
            r = live.sql(sql, [q_new]).df()
            secs = time.time() - t1
            print(f"  live run {run}: {live.calls} decision-model calls, {secs:.1f}s")
            rec[f"live run {run}"] = {"calls": int(live.calls), "seconds": round(secs, 2)}
            live.close()
    finally:
        dbmod.STORE = saved
    print(r.to_string(index=False))
    out = Path(__file__).resolve().parents[1] / "results" / "db_check"
    out.mkdir(parents=True, exist_ok=True)
    (out / "db_check.json").write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
