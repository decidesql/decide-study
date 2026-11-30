"""Build the Vehicles domain of the benchmark from NHTSA's complaints received 2020-2024.

    python -m decide.bench_nhtsa            # writes data/bench/nhtsa.duckdb

Source: COMPLAINTS_RECEIVED_2020-2024.zip from https://static.nhtsa.gov/odi/ffdd/cmpl/ (US government work,
public domain), cached by duckdb-sage under ~/.cache/sage-workloads (same archive and checksum). The file has
one row per (complaint, component); field layout in CMPL.txt.

Tables (every tier shares them; `tier_*` tables list the vehicles of each tier):
    vehicle(vid, make, model, year, complaints)
    complaint(cid, vid, fail_date, received, state, miles, narrative,
              g_fire, g_crash, g_injury, g_death, g_police, g_medical, g_towed, injured, deaths, speed)
    complaint_component(cid, component)      -- multi-valued, the duckdb-sage component classes
    tier_s(vid), tier_m(vid), tier_l(vid)

Columns prefixed g_ are the gold for decision atoms (filled in by the complainant or coded by NHTSA); a
system under test sees only the narrative.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ARCHIVE = Path(__file__).resolve().parents[2] / "downloads" / "nhtsa-2020-2024/COMPLAINTS_RECEIVED_2020-2024.zip"
ARCHIVE_SHA256 = "c11743646e7d6dd2466ce11667dcee9450ef9763bc7a0c9175d1c891b1fa33bb"
MEMBER = "COMPLAINTS_RECEIVED_2020-2024.txt"
OUT = Path(__file__).resolve().parents[1] / "data" / "bench" / "nhtsa.duckdb"
SEED = 20261107
TIERS = {"s": 300, "m": 3000}   # vehicles; tier l is every vehicle

# NHTSA top-level component (COMPDESC before ':') -> class; the taxonomy of duckdb-sage's NHTSA workload.
CLASSES = {
    "ENGINE": "ENGINE", "ENGINE AND ENGINE COOLING": "ENGINE", "POWER TRAIN": "POWER TRAIN",
    "ELECTRICAL SYSTEM": "ELECTRICAL SYSTEM", "STEERING": "STEERING", "AIR BAGS": "AIR BAGS",
    "SERVICE BRAKES": "SERVICE BRAKES", "SERVICE BRAKES, HYDRAULIC": "SERVICE BRAKES",
    "SERVICE BRAKES, AIR": "SERVICE BRAKES", "STRUCTURE": "STRUCTURE", "FUEL/PROPULSION SYSTEM": "FUEL SYSTEM",
    "FUEL SYSTEM, GASOLINE": "FUEL SYSTEM", "FUEL SYSTEM, DIESEL": "FUEL SYSTEM", "FUEL SYSTEM, OTHER": "FUEL SYSTEM",
    "HYBRID PROPULSION SYSTEM": "FUEL SYSTEM", "VISIBILITY/WIPER": "VISIBILITY", "VISIBILITY": "VISIBILITY",
    "EXTERIOR LIGHTING": "EXTERIOR LIGHTING", "SUSPENSION": "SUSPENSION",
    "FORWARD COLLISION AVOIDANCE": "FORWARD COLLISION AVOIDANCE", "SEATS": "SEATS", "SEAT BELTS": "SEAT BELTS",
    "WHEELS": "WHEELS", "TIRES": "TIRES", "VEHICLE SPEED CONTROL": "VEHICLE SPEED CONTROL",
    "BACK OVER PREVENTION": "BACK OVER PREVENTION", "LATCHES/LOCKS/LINKAGES": "LATCHES/LOCKS/LINKAGES",
    "LANE DEPARTURE": "LANE DEPARTURE",
}


def _int(x: str) -> int | None:
    x = x.strip()
    return int(x) if x.isdigit() else None


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = ARCHIVE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE_SHA256:
        raise SystemExit(f"checksum mismatch: {ARCHIVE}")
    rows: dict[str, dict] = {}
    comps: dict[str, set] = defaultdict(set)
    for line in io.TextIOWrapper(zipfile.ZipFile(io.BytesIO(raw)).open(MEMBER), encoding="latin-1"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 51:
            continue
        odino = f[1]
        top = f[11].split(":", 1)[0].strip()
        if top in CLASSES:
            comps[odino].add(CLASSES[top])
        if odino in rows:
            continue
        rows[odino] = {
            "cid": int(odino), "make": f[3].strip(), "model": f[4].strip(), "year": _int(f[5]),
            "fail_date": f[7].strip() or None, "received": f[16].strip() or None, "state": f[13].strip() or None,
            "miles": _int(f[17]), "narrative": f[19].strip(),
            "g_crash": f[6] == "Y", "g_fire": f[8] == "Y", "injured": _int(f[9]) or 0, "deaths": _int(f[10]) or 0,
            "g_police": f[21] == "Y", "g_medical": f[47] == "Y", "g_towed": f[48] == "Y", "speed": _int(f[31]),
        }
    c = pd.DataFrame(rows.values())
    c["g_injury"] = c.injured > 0
    c["g_death"] = c.deaths > 0
    c = c[(c.year.notna()) & (c.year != 9999) & (c.narrative.str.len() >= 50) & (c.make != "")]
    cc = pd.DataFrame([(int(k), v) for k, vs in comps.items() for v in sorted(vs)], columns=["cid", "component"])
    cc = cc[cc.cid.isin(c.cid)]
    return c, cc


def build() -> None:
    c, cc = load()
    veh = (c.groupby(["make", "model", "year"]).size().rename("complaints").reset_index()
           .sort_values(["make", "model", "year"]).reset_index(drop=True))
    veh["vid"] = np.arange(len(veh))
    c = c.merge(veh[["make", "model", "year", "vid"]], on=["make", "model", "year"]).drop(columns=["make", "model", "year"])
    rng = np.random.default_rng(SEED)
    # Tiers sample vehicles stratified by fan-out (quintiles of complaints per vehicle), nested S within M.
    strata = pd.qcut(veh.complaints.rank(method="first"), 5, labels=False)
    ranks = pd.Series(np.empty(len(veh)), index=veh.index)
    for s in range(5):  # interleave strata so every prefix is stratified
        idx = rng.permutation(veh.index[strata == s])
        ranks[idx] = np.arange(len(idx)) * 5 + s
    veh["tier_rank"] = ranks.values
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    con = duckdb.connect(str(OUT))
    con.register("veh_df", veh)
    con.register("c_df", c)
    con.register("cc_df", cc)
    con.execute("CREATE TABLE vehicle AS SELECT vid, make, model, year, complaints, tier_rank FROM veh_df")
    con.execute("""CREATE TABLE complaint AS SELECT cid, vid, fail_date, received, state, miles, narrative,
                   g_fire, g_crash, g_injury, g_death, g_police, g_medical, g_towed, injured, deaths, speed FROM c_df""")
    con.execute("CREATE TABLE complaint_component AS SELECT cid, component FROM cc_df")
    for t, k in TIERS.items():
        con.execute(f"CREATE TABLE tier_{t} AS SELECT vid FROM vehicle ORDER BY tier_rank LIMIT {k}")
    con.execute("CREATE TABLE tier_l AS SELECT vid FROM vehicle")
    for t in ["s", "m", "l"]:
        n_v, n_c, fire, crash = con.execute(f"""SELECT count(DISTINCT v.vid), count(*), avg(g_fire::int), avg(g_crash::int)
            FROM tier_{t} v JOIN complaint USING (vid)""").fetchone()
        print(f"tier {t}: {n_v} vehicles, {n_c} complaints, fire {fire:.3f}, crash {crash:.3f}")
    print(con.execute("""SELECT avg(g_police::int) police, avg(g_medical::int) medical, avg(g_towed::int) towed,
                         avg(g_injury::int) injury, avg(g_death::int) death, count(*) n FROM complaint""").df().round(4))
    con.close()
    print("wrote", OUT)


if __name__ == "__main__":
    build()
