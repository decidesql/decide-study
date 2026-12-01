#!/usr/bin/env python3
"""Draw the paper's data figures into figures/gen/ from the decide study results.

  python3 make_figures.py            draw every figure, and record the plotted data in figures/gen/data.json
  python3 make_figures.py --check    exit 1 if the plotted data differs from data.json

The results directory is --results, else $DECIDE_RESULTS, else ../study/results.
Colors: the first slots of a validated categorical palette, plus distinct markers and line styles, so every
figure reads in grayscale. Drawing Figure 1 needs pdflatex with the libertine and newtx packages, as the paper
does; --check needs neither.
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
import matplotlib.transforms  # noqa: E402,F401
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


# ---- Introduction: SemBench, elephant-1 against gpt-oss-120b without labels ---------------------------------------
# Figure 1 (page 1): the Movie, E-commerce and Cars queries on which elephant-1 matches (within 0.02 at two decimals)
# or beats gpt-oss-120b, as in make_numbers.py's sembench_headline (Table semsum in Appendix G). One row per query and
# a mean row; three panels share the rows: quality (SemBench's metric), cost and wall time per query (log). Each
# panel's bold header states its result, computed here from the plotted means.
SEMHD_TOL = 0.02
SEMHD_PANELS = [("quality", "same quality", "quality (1 is best)"), ("$", "cheaper", "cost per query (\\textdollar)"),
                ("wall s", "faster", "time per query (s)")]  # column, bold header, axis description
# The figure's text is set by pdflatex in the paper's own fonts (acmart: T1, Linux Libertine as Type 1, newtxmath),
# through matplotlib's PGF backend. The figure fills the inside of paper.tex's \figbox exactly (one column less the
# box's padding and rule), so it is not scaled: the longest row label starts at its left edge,
# the last panel's tick labels end at its right edge, the legend touches its top and the tick labels its bottom.
PAPER_TEX = {"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
             "pgf.preamble": "\\usepackage[T1]{fontenc}\\usepackage[tt=false,type1=true]{libertine}"
                             "\\usepackage[libertine]{newtxmath}"}
COLUMN_PT = 241.14749                 # \columnwidth of acmart sigconf, TeX points
FRAME_W_PT, FRAME_H_PT = 4.5, 3.5     # \figbox in paper.tex, each side: padding plus its 0.5 pt rule
SEMHD_BOXED_PT = 174.24               # Figure 1's height in its box, as tall as it was unboxed
RULE = "#c9c7c1"                      # axis lines, ticks and the rule above the mean row
GRID, GUIDE = "#e6e5e1", "#f2f1ee"   # vertical grid lines; the lighter row guides


def fig_sembench(R, draw):
    D = os.path.join(R, "rev1", "sembench_headline")
    W = pd.read_csv(os.path.join(D, "wide.csv"))
    H = pd.read_csv(os.path.join(D, "headline.csv")).set_index("query")
    W = W[W["query"].isin(H.index)].set_index("query").loc[H.index]       # the 21 queries, SemBench's order
    E, G = "elephant-1", "gpt-oss-120b"
    W = W[W[f"{G} quality"].notna()]
    dq = W[f"{E} quality"].round(2) - W[f"{G} quality"].round(2)
    sel = [q for q in W.index if dq.loc[q] >= -SEMHD_TOL - 1e-9 and not q.startswith("MMQA")]
    with open(os.path.join(PAPER, "numbers.json")) as fh:     # written by make_numbers.py
        assert len(sel) == json.load(fh)["SemHdSelN"]["value"], "Figure 1's queries differ from make_numbers.py's"
    data = {f"{q}|{k}": [round(float(W.loc[q, f"{E} {k}"]), 6), round(float(W.loc[q, f"{G} {k}"]), 6)]
            for q in sel for k, *_ in SEMHD_PANELS}
    for k, *_ in SEMHD_PANELS:
        data[f"mean|{k}"] = [round(float(W.loc[sel, f"{m} {k}"].mean()), 6) for m in (E, G)]
    assert data["mean|quality"][0] >= data["mean|quality"][1], "elephant-1's mean quality is below the LLM's"
    if not draw:
        return data
    from matplotlib.backends.backend_pgf import LatexError
    try:
        with plt.rc_context(PAPER_TEX):
            draw_sembench(sel, data)
    except (LatexError, RuntimeError, OSError) as e:   # no pdflatex, libertine or newtx: the data is still recorded
        plt.close("all")
        print("sembench.pdf (Figure 1) not drawn; it needs pdflatex with the libertine and newtx packages:",
              str(e).strip().splitlines()[0])
    return data


def draw_sembench(sel, data):
    from matplotlib.backends.backend_pgf import FigureCanvasPgf
    from matplotlib.lines import Line2D
    E, G = "elephant-1", "gpt-oss-120b"
    ys, y, prev = [], 0.0, None
    for q in sel:
        if prev is not None and q.split()[0] != prev:
            y += 0.5                                    # a gap between scenarios
        prev = q.split()[0]
        ys.append(y)
        y += 1
    my = y + 0.75                                       # the mean row, below a rule
    rule_y = my - 0.875
    w_in, h_in = (COLUMN_PT - 2 * FRAME_W_PT) / 72.27, (SEMHD_BOXED_PT - 2 * FRAME_H_PT) / 72
    fig = plt.figure(figsize=(w_in, h_in))
    FigureCanvasPgf(fig)                                # measure text as pdflatex sets it
    pt = 1 / 72                                         # one PostScript point, in inches
    gap, ratios = 8 * pt, [1.0, 1.18, 1.0]
    axes = [fig.add_axes([0, 0, 0.1, 0.1]) for _ in ratios]
    heads = []
    for ax, (k, head, sub) in zip(axes, SEMHD_PANELS):
        e = [data[f"{q}|{k}"][0] for q in sel]
        g = [data[f"{q}|{k}"][1] for q in sel]
        me, mg = data[f"mean|{k}"]
        for yy in ys + [my]:
            ax.axhline(yy, color=GUIDE, lw=0.5, zorder=0)
        for yy, a, b in list(zip(ys, e, g)) + [(my, me, mg)]:
            ax.plot([a, b], [yy, yy], color="#d3d1cb", lw=1.7, solid_capstyle="butt", zorder=1)
        # the LLM's square sits behind the decision model's dot, so equal values show as a dot in a square
        ax.scatter(g, ys, s=30, marker="s", color=ORANGE, edgecolor="white", lw=0.5, zorder=2)
        ax.scatter(e, ys, s=18, marker="o", color=BLUE, edgecolor="white", lw=0.5, zorder=3)
        ax.scatter([mg], [my], s=44, marker="s", color=ORANGE, edgecolor="white", lw=0.6, zorder=2)
        ax.scatter([me], [my], s=27, marker="o", color=BLUE, edgecolor="white", lw=0.6, zorder=3)
        if k == "quality":
            lim, ticks, labels = (0.36, 1.04), [0.4, 0.6, 0.8, 1.0], [".4", ".6", ".8", "1"]
        else:
            r = mg / me
            head = (f"{r:.0f}" if abs(r - round(r)) < 0.05 else f"{r:.1f}") + "\\texttimes{} " + head
            ax.set_xscale("log")
            lim, ticks, labels = {"$": ((4e-4, 6), [1e-3, 1e-2, 1e-1, 1], [".001", ".01", ".1", "1"]),
                                  "wall s": ((1.6, 1.6e4), [10, 100, 1e3, 1e4], ["10", "100", "1k", "10k"])}[k]
        ax.set_xlim(*lim)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(labels))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(my + 0.7, -0.7)
        ax.set_yticks(ys + [my])
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.5)
        for side in ["left", "right", "top"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
        ax.tick_params(axis="x", labelsize=7.5, pad=7.2, length=2, color=RULE, labelcolor=MUTED)
        for t in ax.get_xticklabels():
            t.set_verticalalignment("baseline")    # "1k" and "10" share a baseline, not a top
        ax.tick_params(axis="y", length=0, labelleft=False)
        heads.append((ax.annotate(head, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 12.5),
                                  textcoords="offset points", ha="center", va="baseline", fontsize=9,
                                  fontweight="bold", color=INK),
                      ax.annotate(sub, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 3.5),
                                  textcoords="offset points", ha="center", va="baseline", fontsize=7.5, color=MUTED)))
    # row labels, right-aligned 6 pt before the first panel (x in figure units, y in the panels' rows)
    at_row = matplotlib.transforms.blended_transform_factory(fig.transFigure, axes[0].transData)
    rows = [fig.text(0, yy, name, transform=at_row, ha="right", va="center_baseline", fontsize=8, color=INK)
            for yy, name in zip(ys + [my], sel + ["\\textbf{Mean}"])]
    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc=BLUE, mec="white", mew=0.5),
               Line2D([], [], ls="", marker="s", ms=5, mfc=ORANGE, mec="white", mew=0.5)]
    leg = fig.legend(handles, [f"{E} (9B decision model)", f"{G} (LLM)"], loc="upper center", ncol=2,
                     frameon=False, fontsize=8, handletextpad=0.2, columnspacing=1.2, borderpad=0,
                     borderaxespad=0, handlelength=1.0)
    # place the panels, then measure what pdflatex set and close every edge of the figure on its content
    renderer = fig.canvas.get_renderer()
    ext = lambda a: a.get_window_extent(renderer).transformed(fig.dpi_scale_trans.inverted())
    left = max(ext(t).width for t in rows) + 6 * pt     # the longest row label starts at x = 0
    for t in rows:
        t.set_x((left - 6 * pt) / w_in)
    right, bottom, top = w_in, 14 * pt, h_in - 34 * pt
    for _ in range(4):
        width = right - left - gap * (len(axes) - 1)
        x = left
        for ax, r in zip(axes, ratios):
            w = width * r / sum(ratios)
            ax.set_position([x / w_in, bottom / h_in, w / w_in, (top - bottom) / h_in])
            x += w + gap
        half = ext(leg).width / 2                       # centred over the panels, but never past the right edge
        leg.set_bbox_to_anchor((min((left + right) / 2, w_in - half) / w_in, 1.0), transform=fig.transFigure)
        ticks_r = max(ext(t).x1 for t in axes[-1].get_xticklabels())
        ticks_b = min(ext(t).y0 for ax in axes for t in ax.get_xticklabels())
        heads_t = max(ext(h).y1 for h, _ in heads)
        legend_b = ext(leg).y0
        right -= ticks_r - w_in                         # the last tick label ends at the right edge
        bottom -= ticks_b                               # the tick labels sit on the bottom edge
        top += legend_b - 4 * pt - heads_t              # 4 pt between the legend and the headers
    yf = axes[0].transData.transform((0, rule_y))[1] / fig.dpi / h_in
    fig.add_artist(Line2D([0, 1], [yf, yf], transform=fig.transFigure, color=RULE, lw=0.5))
    box = fig.get_tightbbox(renderer)
    assert -0.01 < box.x0 and box.x1 < w_in + 0.01 and -0.01 < box.y0 and box.y1 < h_in + 0.01, \
        f"Figure 1's content {box} leaves its {w_in:.3f} x {h_in:.3f} in frame"
    os.makedirs(OUT, exist_ok=True)
    with plt.rc_context({"savefig.bbox": "standard"}):  # exactly w_in by h_in, never cropped to the content
        fig.savefig(os.path.join(OUT, "sembench.pdf"), backend="pgf", pad_inches=0)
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


FIGS = [fig_sembench, fig_references, fig_escalation, fig_band, fig_selection]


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
