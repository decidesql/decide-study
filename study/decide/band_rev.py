"""Narrow bands: on the decisions a calibrated decision model is unsure of, is an LLM more often right (revision 1)?

    python -m decide.band_rev        -> results/rev1/escalation/band_zones.csv, band_zones_boot.csv
    python -m decide.band_rev --text -> band_zones_text.csv, band_zones_text_boot.csv (three zones, every LLM including
                                        GPT-4.1 and Gemini 2.5 Flash, against the gold and the text reference)

decide/band.py bins decisions by the decision model's calibrated probability q and compares, per bin, the accuracy of
the decision model's own decision (q >= 0.5) with the LLM's answer. This module asks the cascade question directly for
zones [lo, hi) centred on 0.5 of several widths: if every unlabeled decision in the zone is sent to the LLM, how many
decisions change from wrong to right, and from right to wrong, against the gold? Three uses of the LLM's answer:

    final   the LLM's answer replaces the decision model's decision
    cal     the decision becomes P(gold | p, answer) >= 0.5 (escalate.judge_maps, fit on the 200 labeled decisions)
    calp    the decision becomes P(gold | p, LLM probability) >= 0.5 (crossref.calp_map, same labels)

Every LLM variant that answered at least 98% of a domain's decisions is included (verbal, eight-shot, token
probabilities). Labels: 200 per atom and decision model, from five quantile strata of the decision model's p, five
draws (as in decide/band.py); only unlabeled decisions are scored. Each row of band_zones.csv is (domain, atom,
decision model, LLM, draw, zone) with counts; band_zones_boot.csv pools atoms, decision models and draws per (domain,
LLM, zone) and gives the change in accuracy from escalation with a 95% interval from a bootstrap over items
(1,000 resamples of the domain's items, keeping every atom, model and draw of a resampled item).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .bench_eval import Data
from .crossref import add_frontier, calp_map, file_reference, stable_seed
from .escalate import judge_maps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev1" / "escalation"
ZONES = [(0.45, 0.55), (0.4, 0.6), (0.3, 0.7), (0.2, 0.8), (0.1, 0.9), (0.0, 1.0001),
         # Figure 3's outer bins, for reference
         (0.1, 0.3), (0.7, 0.9)]
SHORT = {"gpt-oss-120b": "gptoss", "llama-4-maverick-17b-128e-fp8": "maverick",
         "mistral-large-3-675b-2512-fp4": "mistral", "llama-3.1-405b-instruct-fp8": "llama405b"}
REPS = 5
BOOT = 1000


def zone_name(lo, hi):
    return f"[{lo:g},{min(hi, 1):g})"


def main() -> None:
    rows, acc = [], {}     # acc: (domain, llm, zone, mode) -> (net change per item, decisions per item)
    for dom in ["vehicles", "movies", "products"]:
        data = Data(dom, "s")
        n = len(data.ids)
        for dm, P in data.dm.items():
            for rep in range(REPS):
                rng = np.random.default_rng(stable_seed("band_rev", dom, dm, rep))
                for a in data.atoms:
                    p, y = P[a], data.gold[a]
                    idx, w = M._sample(p, 200, rng, stratified=True)
                    q = M.fit_map(p, y, idx, w, "platt")
                    test = np.ones(n, bool)
                    test[idx] = False
                    dm_ok = (q >= 0.5).astype(int) == y
                    for (m, v), L in data.llm.items():
                        pl, ans = L[a]
                        jm = judge_maps(p, y, ans, idx, w)
                        qp = calp_map(p, pl, y, ans, idx, w)
                        dec = {"final": ans, "cal": (np.where(ans == 1, jm["q1"], jm["q0"]) >= 0.5).astype(int),
                               "calp": (qp >= 0.5).astype(int)}
                        has = ans >= 0
                        for lo, hi in ZONES:
                            z = test & has & (q >= lo) & (q < hi)
                            nz = int(z.sum())
                            r = {"domain": dom, "atom": a, "dm": dm, "llm": SHORT[m], "variant": v, "rep": rep,
                                 "zone": zone_name(lo, hi), "n": nz, "share": nz / max(1, (test & has).sum()),
                                 "positives": int(y[z].sum()), "dm_right": int(dm_ok[z].sum())}
                            for mode, d in dec.items():
                                ok = d == y
                                r[f"{mode}_right"] = int(ok[z].sum())
                                r[f"{mode}_fixes"] = int((ok & ~dm_ok)[z].sum())      # wrong -> right
                                r[f"{mode}_breaks"] = int((~ok & dm_ok)[z].sum())     # right -> wrong
                            rows.append(r)
                            # per-item net change, for the bootstrap
                            if (lo, hi) in [(0.45, 0.55), (0.4, 0.6), (0.3, 0.7), (0.2, 0.8), (0.1, 0.9)]:
                                for mode, d in dec.items():
                                    net = (d == y).astype(int) - dm_ok.astype(int)
                                    key = (dom, f"{SHORT[m]}|{v}", zone_name(lo, hi), mode)
                                    if key not in acc:
                                        acc[key] = (np.zeros(n), np.zeros(n))
                                    acc[key][0][z] += net[z]
                                    acc[key][1][z] += 1
        print(f"{dom}: done", flush=True)
    D = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "band_zones.csv", index=False)
    # bootstrap over items per (domain, LLM, zone, mode)
    out = []
    rng = np.random.default_rng(7)
    for (dom, llm, zone, mode), (sm, ct) in acc.items():
        keep = ct > 0
        sm, ct = sm[keep], ct[keep]
        n_items = len(sm)
        if n_items == 0:
            continue
        W = rng.multinomial(n_items, np.full(n_items, 1 / n_items), size=BOOT)
        b = (W @ sm) / np.maximum(W @ ct, 1)
        out.append({"domain": dom, "llm": llm, "zone": zone, "mode": mode, "decisions": int(ct.sum()),
                    "items": n_items, "acc_change": sm.sum() / ct.sum(),
                    "lo95": float(np.percentile(b, 2.5)), "hi95": float(np.percentile(b, 97.5))})
    B = pd.DataFrame(out)
    B.to_csv(OUT / "band_zones_boot.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    g = D.groupby(["domain", "llm", "variant", "zone"])[["n", "dm_right", "final_right", "cal_right",
                                                        "calp_right"]].sum()
    for c in ["dm", "final", "cal", "calp"]:
        g[f"acc_{c}"] = g[f"{c}_right"] / g.n
    print(g[["n", "acc_dm", "acc_final", "acc_cal", "acc_calp"]].round(3).to_string())
    print(B.round(4).to_string())


TEXT_ZONES = [(0.45, 0.55), (0.3, 0.7), (0.1, 0.9)]
FRONTIER_SHORT = {"gemini-2.5-flash": "gemini", "gpt-4.1": "gpt41"}


def text_zones(truth: str = "gold") -> None:
    """`--text`: the zones of TEXT_ZONES scored against three references -> band_zones_text.csv,
    band_zones_text_boot.csv. The same labels, calibration and LLM uses as main() (the same seeds, so the gold rows
    repeat main()'s numbers), with GPT-4.1 and Gemini 2.5 Flash added (crossref.add_frontier); each escalated decision
    is scored against the metadata gold, the strict text reference (text) and the lenient one (textlen,
    ambiguous = yes). The decision model's own decision is (q >= 0.5) with q calibrated on gold labels, as in main().
    With truth="text" (`--text --truth text`), the 200 labels per atom (the same items) carry the strict text
    reference's value instead (the gold where it has none), so q, the zones, `cal` and `calp` are fit to the text
    reference -> band_zones_text_truthtext.csv, band_zones_text_truthtext_boot.csv."""
    rows, acc = [], {}
    for dom in ["vehicles", "movies", "products"]:
        data = Data(dom, "s")
        add_frontier(data)
        fref = file_reference(dom)
        n = len(data.ids)
        refs = {}
        for a in data.atoms:
            k = pd.MultiIndex.from_arrays([data.ids.astype(str), np.full(n, a)])
            refs[a] = {"gold": data.gold[a].astype(float),
                       **{r: fref[r].reindex(k).values.astype(float) for r in ("text", "textlen") if r in fref}}
        for dm, P in data.dm.items():
            for rep in range(REPS):
                rng = np.random.default_rng(stable_seed("band_rev", dom, dm, rep))
                for a in data.atoms:
                    p, y = P[a], data.gold[a]
                    if truth == "text":
                        t = refs[a]["text"]
                        y = np.where(np.isnan(t), y, t).astype(int)
                    idx, w = M._sample(p, 200, rng, stratified=True)
                    q = M.fit_map(p, y, idx, w, "platt")
                    test = np.ones(n, bool)
                    test[idx] = False
                    dmd = (q >= 0.5).astype(int)
                    for (m, v), L in data.llm.items():
                        llm = SHORT.get(m, FRONTIER_SHORT.get(m, m))
                        pl, ans = L[a]
                        jm = judge_maps(p, y, ans, idx, w)
                        qp = calp_map(p, pl, y, ans, idx, w)
                        dec = {"final": ans, "cal": (np.where(ans == 1, jm["q1"], jm["q0"]) >= 0.5).astype(int),
                               "calp": (qp >= 0.5).astype(int)}
                        has = ans >= 0
                        for lo, hi in TEXT_ZONES:
                            zn = test & has & (q >= lo) & (q < hi)
                            for ref, t in refs[a].items():
                                z = zn & ~np.isnan(t)
                                dm_ok = dmd == t
                                r = {"domain": dom, "atom": a, "dm": dm, "llm": llm, "variant": v, "rep": rep,
                                     "zone": zone_name(lo, hi), "ref": ref, "n": int(z.sum()),
                                     "positives": int(t[z].sum()), "dm_right": int(dm_ok[z].sum())}
                                for mode, d in dec.items():
                                    ok = d == t
                                    r[f"{mode}_right"] = int(ok[z].sum())
                                    r[f"{mode}_fixes"] = int((ok & ~dm_ok)[z].sum())
                                    r[f"{mode}_breaks"] = int((~ok & dm_ok)[z].sum())
                                    key = (dom, f"{llm}|{v}", zone_name(lo, hi), mode, ref)
                                    if key not in acc:
                                        acc[key] = (np.zeros(n), np.zeros(n))
                                    acc[key][0][z] += (ok.astype(int) - dm_ok.astype(int))[z]
                                    acc[key][1][z] += 1
                                rows.append(r)
        print(f"{dom}: done", flush=True)
    D = pd.DataFrame(rows)
    tag = "_truthtext" if truth == "text" else ""
    D.to_csv(OUT / f"band_zones_text{tag}.csv", index=False)
    out = []
    rng = np.random.default_rng(7)
    for (dom, llm, zone, mode, ref), (sm, ct) in acc.items():
        keep = ct > 0
        sm, ct = sm[keep], ct[keep]
        if not len(sm):
            continue
        W = rng.multinomial(len(sm), np.full(len(sm), 1 / len(sm)), size=BOOT)
        b = (W @ sm) / np.maximum(W @ ct, 1)
        out.append({"domain": dom, "llm": llm, "zone": zone, "mode": mode, "ref": ref, "decisions": int(ct.sum()),
                    "items": len(sm), "acc_change": sm.sum() / ct.sum(),
                    "lo95": float(np.percentile(b, 2.5)), "hi95": float(np.percentile(b, 97.5))})
    B = pd.DataFrame(out)
    B.to_csv(OUT / f"band_zones_text{tag}_boot.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    x = B[(B.zone == "[0.3,0.7)") & (B["mode"] == "final")]
    x = x.assign(ci=x.apply(lambda r: f"{100 * r.acc_change:+.1f} [{100 * r.lo95:+.1f},{100 * r.hi95:+.1f}]", axis=1))
    print(x.pivot_table(index=["domain", "llm"], columns="ref", values="ci", aggfunc="first").to_string())


if __name__ == "__main__":
    import sys
    if "--text" in sys.argv[1:]:
        a = sys.argv[1:]
        text_zones("text" if "--truth" in a and a[a.index("--truth") + 1:][:1] == ["text"] else "gold")
    else:
        main()
