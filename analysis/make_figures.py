#!/usr/bin/env python3
"""Draw the paper's data figures into figures/gen/ from the decide study results.

  python3 make_figures.py            draw every figure, and record the plotted data in figures/gen/data.json
  python3 make_figures.py --check    exit 1 if the plotted data differs from data.json

The results directory is --results, else $DECIDE_RESULTS, else ../study/results.
Colors: the first slots of a validated categorical palette, plus distinct markers and line styles, so every
figure reads in grayscale.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.join(HERE, "..", "out")            # outputs; analysis/verify.py compares them with paper/
DEFAULT_RESULTS = os.path.normpath(os.path.join(HERE, "..", "study", "results"))
OUT = os.path.join(PAPER, "figures", "gen")

BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e"
YELLOW = "#c98500"
COL = 3.33  # one column, inches

plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.4, "lines.linewidth": 1.4,
    "lines.markersize": 3.5, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    plt.close(fig)


# ---- Q2: every engine's answer error against both references -----------------------------------------------------
# One point per engine of Table engines (25 label draws, labels and scoring from the same reference, rule chosen
# leave-one-instance-out; rev1/textref/table6.csv): x = error against the metadata gold, y = error against the text
# reference. Dashed lines mark the best decision model on each axis, so points left of (below) them beat every
# decision model against the gold (the text).
REF_FAMILIES = [("decision model", ["pplx-decider-v1.2", "pplx-decider-flash-v1.2", "elephant-1"], BLUE, "o"),
                ("open-weight LLM", ["gpt-oss", "gpt-oss-few", "maverick", "maverick-few", "mistral", "mistral-few",
                                     "mistral-lp", "llama405b-lp"], ORANGE, "s"),
                ("hosted LLM", ["gpt-4.1", "gpt-4.1-lp", "gpt-4.1-pfinal", "gemini-2.5-flash",
                                "gemini-2.5-flash-lp"], AQUA, "^")]
REF_LABELS = {"pplx-decider-v1.2": ("pplx-decider", (-2, 34)), "llama405b-lp": ("Llama 3.1 405B", (4, -8))}


def fig_references(R, draw):
    T = pd.read_csv(os.path.join(R, "rev1", "textref", "table6.csv"))
    doms = [("movies", "Movies"), ("vehicles", "Vehicles"), ("products", "Products")]
    data = {}
    for dom, _ in doms:
        for ref in ["gold", "text"]:
            x = T[(T.domain == dom) & (T.config == ref) & (T.labels == ref) & (T.score == ref)]
            assert (x.draws == 25).all()
            for e, v in zip(x.engine, x.err):
                data[f"{dom}|{ref}|{e}"] = round(float(v), 4)
    if not draw:
        return data
    fig, axes = plt.subplots(1, 3, figsize=(COL, 1.5))
    for ax, (dom, name), letter in zip(axes, doms, "abc"):
        best = {}
        for fam, engines, c, m in REF_FAMILIES:
            pts = [(data[f"{dom}|gold|{e}"], data[f"{dom}|text|{e}"], e) for e in engines
                   if f"{dom}|gold|{e}" in data and f"{dom}|text|{e}" in data]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            ax.scatter(xs, ys, s=11, color=c, marker=m, lw=0.4, edgecolor="white", zorder=3, label=fam)
            if fam == "decision model":
                best = {"x": min(xs), "y": min(ys)}
            for gx, ty, e in pts:
                if dom == "movies" and e in REF_LABELS:      # two labels, on leader lines into empty space
                    ax.annotate(REF_LABELS[e][0], (gx, ty), xytext=REF_LABELS[e][1], textcoords="offset points",
                                fontsize=5.4, color=INK, ha="left", va="center",
                                arrowprops=dict(arrowstyle="-", lw=0.4, color=MUTED, shrinkA=0, shrinkB=2))
        ax.axvline(best["x"], color=BLUE, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.axhline(best["y"], color=BLUE, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_title(f"({letter}) {name}", pad=2)
        ax.margins(x=0.12, y=0.34 if dom == "movies" else 0.16)      # room for the Movies labels
        ax.tick_params(labelsize=5.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
        bare = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace("0.", ".", 1))   # as the tables print
        ax.xaxis.set_major_formatter(bare)
        ax.yaxis.set_major_formatter(bare)
    axes[0].set_ylabel("error against the text")
    fig.supxlabel("error against the metadata gold", fontsize=6.5, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.03, 1, 0.87))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.2)
    save(fig, "references")
    return data


# ---- Q3: escalation to each LLM against the gold ----------------------------------------------------------------
# Every LLM variant the escalation replays, taken as final (thin gray lines), with GPT-4.1 and Llama 3.1 405B named;
# the same decisions resolved with the gold (blue, with its 95% band). Query-aware selection, late rule, gold labels.
FIG2_NAMED = {"gpt41": ("GPT-4.1", ORANGE, "s", "-"), "gpt41-tok": ("GPT-4.1, token prob.", ORANGE, "s", "--"),
              "llama405b-tok": ("Llama 3.1 405B, token prob.", AQUA, "^", "-")}


def fig_escalation(R, draw):
    F = pd.read_csv(os.path.join(R, "rev1", "escalation", "fig2_bands.csv"))
    F = F[(F.ref == "gold") & F["mode"].isin(["final", "people"])]
    data = {}
    for (dom, llm), g in F.groupby(["domain", "llm"]):
        g = g.sort_values("budget")
        data[f"{dom}|{llm}"] = [[int(b), round(float(m), 3), round(float(lo), 3), round(float(hi), 3)]
                                for b, m, lo, hi in zip(g.budget, g["mean"], g.lo95, g.hi95)]
    if not draw:
        return data
    doms = [("movies", "Movies"), ("vehicles", "Vehicles"), ("products", "Products")]
    fig, axes = plt.subplots(1, 3, figsize=(COL, 1.45))
    for ax, (dom, name), letter in zip(axes, doms, "abc"):
        for key in sorted(k for k in data if k.startswith(dom + "|")):
            llm = key.split("|")[1]
            if llm == "people" or llm in FIG2_NAMED:
                continue
            v = np.array(data[key])
            ax.plot(v[:, 0], v[:, 1], color=GRAY, lw=0.7, alpha=0.85, label="other LLM variants")
        for llm, (lab, c, m, ls) in FIG2_NAMED.items():
            if f"{dom}|{llm}" in data:
                v = np.array(data[f"{dom}|{llm}"])
                ax.plot(v[:, 0], v[:, 1], color=c, marker=m, ms=2.4, ls=ls, lw=1.0, label=lab)
        v = np.array(data[f"{dom}|people"])
        ax.fill_between(v[:, 0], v[:, 2], v[:, 3], color=BLUE, alpha=0.18, lw=0)
        ax.plot(v[:, 0], v[:, 1], color=BLUE, marker="o", ms=2.4, lw=1.4, label="gold resolutions")
        ax.set_title(f"({letter}) {name}", pad=2)
        ax.set_xticks([0, 200, 400])
        ax.set_xlabel("resolutions")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("errors per query")
    handles = {}
    for ax in axes:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l_, h_)
    order = ["gold resolutions", "GPT-4.1", "GPT-4.1, token prob.", "Llama 3.1 405B, token prob.", "other LLM variants"]
    fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0, 1, 0.78))
    fig.legend([handles[k] for k in order], order, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=0.9)
    save(fig, "escalation")
    return data


# ---- Q3: accuracy by the decision model's calibrated probability --------------------------------------------------
def fig_band(R, draw):
    D = pd.read_csv(os.path.join(R, "band", "band_s.csv"))
    D["c_dm"], D["c_llm"] = D.acc_dm * D.n, D.acc_llm * D.n
    order = ["[0,.1)", "[.1,.3)", "[.3,.7)", "[.7,.9)", "[.9,1]"]
    series = [("gpt-oss-120b|zero", "gpt-oss-120b", ORANGE, "s", "--"),
              ("llama-4-maverick-17b-128e-fp8|zero", "Llama 4 Maverick", AQUA, "^", ":"),
              ("mistral-large-3-675b-2512-fp4|zero", "Mistral Large 3", GRAY, "D", "-."),
              ("llama-3.1-405b-instruct-fp8|logprob", "Llama 3.1 405B (token prob.)", YELLOW, "v", (0, (1, 1)))]
    dm = D.groupby(["domain", "bin"])[["n", "c_dm"]].sum()
    ll = D.groupby(["domain", "llm", "bin"])[["n", "c_llm"]].sum()
    share = D.groupby(["domain", "bin"]).n.sum() / D.groupby("domain").n.sum()
    doms = [d for d in ["movies", "vehicles", "products"] if d in set(D.domain)]
    data = {}
    for dom in doms:
        data[f"{dom}|dm"] = [round(float(dm.loc[(dom, b)].c_dm / dm.loc[(dom, b)].n), 4) for b in order]
        data[f"{dom}|share"] = [round(float(share.loc[(dom, b)]), 4) for b in order]
        for key, *_ in series:
            if (dom, key) in ll.index.droplevel(2):
                x = ll.loc[(dom, key)]
                data[f"{dom}|{key}"] = [round(float(x.loc[b].c_llm / x.loc[b].n), 4) for b in order]
    if not draw:
        return data
    fig, axes = plt.subplots(1, len(doms), figsize=(COL, 1.62), sharey=True)
    x = np.arange(len(order))
    names = {"movies": "Movies", "vehicles": "Vehicles", "products": "Products"}
    for ax, dom in zip(axes, doms):
        ax.plot(x, data[f"{dom}|dm"], color=BLUE, marker="o", ls="-", lw=1.3, label="decision models (calibrated)")
        for key, lab, c, m, ls in series:
            if f"{dom}|{key}" in data:
                ax.plot(x, data[f"{dom}|{key}"], color=c, marker=m, ls=ls, lw=1.0, label=lab, ms=3)
        ax.axvspan(0.5, 3.5, color="#f1f0ec", zorder=0)
        ax.set_xticks(np.arange(1, len(order)) - 0.5, [".1", ".3", ".7", ".9"], fontsize=5.5)
        ax.set_xlim(-0.5, len(order) - 0.5)
        for xi, sh in zip(x, data[f"{dom}|share"]):
            ax.text(xi, 0.355, f"{100 * sh:.0f}%", ha="center", va="bottom", fontsize=5, color=MUTED)
        ax.set_title(names[dom], pad=2)
        ax.set_ylim(0.34, 1.02)
    axes[0].set_ylabel("accuracy")
    handles = {}
    for ax in axes:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l_, h_)
    fig.supxlabel("the decision model's calibrated probability (share of decisions per bin)", fontsize=6.5, y=0.045)
    fig.tight_layout(pad=0.3, w_pad=0.4, rect=(0, 0.05, 1, 0.80))
    fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.0)
    save(fig, "band")
    return data


# ---- Q4: which decisions to resolve -------------------------------------------------------------------------------
FIG4_PANELS = [("Movies S (13-query set)", "Movies S"), ("Vehicles M", "Vehicles M"),
               ("Vehicles M (all T2-T4 instances)", "Vehicles M, T2\u2013T4")]


def fig_selection(R, draw):
    F = pd.read_csv(os.path.join(R, "rev1", "escalation", "fig4_bands.csv"))
    rules = [("band", "band (closest to 0.5)", GRAY, "o", "-"),
             ("kim", "per-tuple prices", ORANGE, "s", "--"),
             ("early", "query-aware", BLUE, "^", "-")]
    data = {}
    for panel, _ in FIG4_PANELS:
        for sel, *_ in rules:
            g = F[(F.panel == panel) & (F["select"] == sel)].sort_values("budget")
            data[f"{panel}|{sel}"] = [[int(b), round(float(m), 3), round(float(lo), 3), round(float(hi), 3)]
                                      for b, m, lo, hi in zip(g.budget, g["mean"], g.lo95, g.hi95)]
    if not draw:
        return data
    fig, axes = plt.subplots(1, 3, figsize=(COL, 1.4))
    for ax, (panel, title), letter in zip(axes, FIG4_PANELS, "abc"):
        for sel, lab, c, m, ls in rules:
            v = np.array(data[f"{panel}|{sel}"])
            ax.fill_between(v[:, 0], v[:, 2], v[:, 3], color=c, alpha=0.13, lw=0)
            ax.plot(v[:, 0], v[:, 1], color=c, marker=m, ms=2.4, ls=ls, lw=1.1, label=lab)
        ax.set_title(f"({letter}) {title}", pad=2)
        ax.set_xlabel("gold resolutions")
        ax.set_ylim(bottom=0)
        top = max(v[-1][0] for v in (data[f"{panel}|{s_}"] for s_, *_ in rules))
        ax.set_xticks([0, top // 2, top])
    axes[0].set_ylabel("errors per query")
    fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0, 1, 0.86))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=1.0)
    save(fig, "selection")
    return data


FIGS = [fig_references, fig_escalation, fig_band, fig_selection]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("DECIDE_RESULTS", DEFAULT_RESULTS))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = {f.__name__: f(args.results, not args.check) for f in FIGS}
    path = os.path.join(OUT, "data.json")
    text = json.dumps(data, indent=1, sort_keys=True) + "\n"
    if args.check:
        same = os.path.exists(path) and open(path).read() == text
        if not same:
            print("out of date: figures/gen")
        return 0 if same else 1
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    print(f"{len(FIGS)} figures in {os.path.relpath(OUT, HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
