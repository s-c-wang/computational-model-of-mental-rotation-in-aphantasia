"""
13_fig_ridgeline.py -- same against mirror readouts, figure by figure (Appendix A, Figure A1; under a minute): one
ridge per G&K figure with the density of a route's readout on same trials and on mirror trials -- the two
distributions a signal-detection observer has to separate -- for the spatial route (left) and the visual route (right)
on one shared x-axis, and the distribution pooled over all figures below. From the vertical-axis bank at s_jit 25.

Two plot-processing choices have switches below: the curve (DENSITY: a Gaussian KDE mirrored at 0, since a readout is
never negative, or a histogram) and the ridges' heights (HEIGHT_SCALE: one density scale for every ridge, so heights
compare across rows and routes, or each ridge stretched to its own peak). The paper's figure uses "kde" and "shared".
Rows are ordered by each figure's spatial d', one order for both panels. Writes
figures/stimulus_dissim_ridgeline_vertical_s25.pdf.

    python analyses/13_fig_ridgeline.py [--level 25]
"""
import argparse

import numpy as np
from scipy.stats import gaussian_kde

from mrmodel import banks, plotting
from mrmodel.paths import FIGURES

# ---- labels, as in the preprint (whose row-order note still names the spatial route "state") -----------------------
PANEL_TITLE = {"spatial": r"Physical/Spatial route  $f_{S}$", "visual": r"Graphical/Visual route  $f_{I}$"}
PANEL_GAP = "   "                            # appended to each panel title
X_LABEL = r"Dissimilarity  $x$"
Y_LABEL_LEFT = "Stimulus ID\n(sorted by state d', lowest at top)"
Y_LABEL_RIGHT = r"Probability density  $p(x \mid \mathrm{same})$,  $p(x \mid \mathrm{mirror})$"
POOLED_ROW = "All {n}\npooled"
CURVE_LABEL = {"same": "same", "mirror": "mirror"}
SCALE_BAR_LABEL = "density {:g}"
FONT = {"panel_title": 18, "axis_label": 15, "x_ticks": 10, "stimulus_id": 9, "pooled_row": 12, "legend": 12,
        "curve_label": 15, "scale_bar": 9}
# ---- the two choices --------------------------------------------------------------------------------------------
DENSITY = "kde"          # "kde" (Scott bandwidth, mirrored at 0) or "histogram" (bins of BIN_WIDTH, the same for all)
HEIGHT_SCALE = "shared"  # "shared": one density scale for all ridges; "per_ridge": each ridge to its own peak
DENSITY_PER_ROW = 10     # shared: a density of this size is drawn one row tall
SCALE_BAR = 20           # shared: a bar this many density units tall, bottom right of the visual panel
RIDGE_HEIGHT, POOLED_HEIGHT = 1.0, 5      # per_ridge: the tallest curve of a figure's / the pooled ridge, in rows
BIN_WIDTH = 0.01         # histogram
N_GRID = 1200            # kde: points each curve is evaluated at
MIN_REL = 0.005          # kde: a curve is drawn where it exceeds 0.5% of its own peak
# ---- layout and colors -----------------------------------------------------------------------------------------
FIG_SIZE = (11.0, 6.6)
SEPARATOR_Y, POOLED_LABEL_ROOM, TITLE_PAD = -0.5, 2.2, 28
HEADER_IN, FOOTER_IN = 0.50, 0.2         # inches kept free at the top and bottom
COLOR = {"same": "#3B3B3B", "mirror": "#D9A21B"}       # charcoal and mustard: no hue the other figures use
FILL_ALPHA, LINE_WIDTH, LINE_COLOR = 0.40, 0.2, "#303030"
SURFACE, INK, INK_2, MUTED, GRID, BASE = "#ffffff", "#0b0b0b", "#000000", "#53514E", "#e1e0d9", "#c3c2b7"
ROUTES = ("spatial", "visual")
CLASSES = ("same", "mirror")


def estimate(values, x_max):
    """One sample's density on [0, x_max] -> (x, p); for a histogram, x holds the bin edges."""
    if DENSITY == "histogram":
        edges = np.arange(0.0, x_max + BIN_WIDTH, BIN_WIDTH)
        return edges, np.histogram(values, bins=edges, density=True)[0]
    xs = np.linspace(0.0, x_max, N_GRID)
    kde = gaussian_kde(values)
    return xs, kde(xs) + kde(-xs)


def drawn_span(p):
    idx = np.flatnonzero(p > MIN_REL * p.max())
    span = np.zeros(p.shape, bool)
    span[idx[0]:idx[-1] + 1] = True
    return span


def draw_curve(ax, x, p, y0, scale, color, zorder):
    if DENSITY == "histogram":
        idx = np.flatnonzero(p > 0)
        a, b = idx[0], idx[-1] + 1
        top, edges = y0 + p[a:b] * scale, x[a:b + 1]
        ax.stairs(top, edges, baseline=y0, fill=True, color=color, alpha=FILL_ALPHA, lw=0, zorder=zorder + 1)
        ax.stairs(top, edges, baseline=y0, color=LINE_COLOR, lw=LINE_WIDTH, zorder=zorder + 2)
    else:
        top, on = y0 + p * scale, drawn_span(p)
        ax.fill_between(x, y0, top, where=on, color=color, alpha=FILL_ALPHA, lw=0, zorder=zorder + 1)
        ax.plot(x, np.where(on, top, np.nan), color=LINE_COLOR, lw=LINE_WIDTH, zorder=zorder + 2)


def ridge_scale(ridge, pooled=False):
    if HEIGHT_SCALE == "shared":
        return 1.0 / DENSITY_PER_ROW
    return (POOLED_HEIGHT if pooled else RIDGE_HEIGHT) / max(p.max() for _, p in ridge.values())


def draw_ridge(ax, ridge, y0, scale, zorder, curve_labels=False):
    ax.axhline(y0, color=GRID, lw=0.4, zorder=zorder)
    for c in CLASSES:
        draw_curve(ax, *ridge[c], y0, scale, COLOR[c], zorder)
    if curve_labels:            # each curve named where it most exceeds the other
        (x, p_same), (_, p_mirror) = ridge["same"], ridge["mirror"]
        mid = x if len(x) == len(p_same) else (x[:-1] + x[1:]) / 2
        for c, p, other in (("same", p_same, p_mirror), ("mirror", p_mirror, p_same)):
            j = int(np.argmax(p - other))
            ax.annotate(CURVE_LABEL[c], (mid[j], y0 + max(p[j], other[j]) * scale), xytext=(2, 3),
                        textcoords="offset points", ha="left", va="bottom", fontsize=FONT["curve_label"],
                        color=INK_2, zorder=999)


def draw_scale_bar(ax, x, y0):
    y1 = y0 + SCALE_BAR / DENSITY_PER_ROW
    cap = 0.006
    ax.plot([x, x], [y0, y1], color=INK_2, lw=0.9)
    for y in (y0, y1):
        ax.plot([x - cap, x + cap], [y, y], color=INK_2, lw=0.9)
    ax.text(x - 2 * cap, (y0 + y1) / 2, SCALE_BAR_LABEL.format(SCALE_BAR), ha="right", va="center",
            fontsize=FONT["scale_bar"], color=INK_2)


def draw_panel(ax, route, ids, ridges, y_pool):
    n = len(ids)
    for i, fid in enumerate(ids):
        draw_ridge(ax, ridges[fid], n - 1 - i, ridge_scale(ridges[fid]), zorder=3 * i)
    draw_ridge(ax, ridges["pooled"], y_pool, ridge_scale(ridges["pooled"], pooled=True), zorder=3 * n,
               curve_labels=True)
    ax.axhline(SEPARATOR_Y, color=BASE, lw=0.8)
    ax.set_title(PANEL_TITLE[route] + PANEL_GAP, color=INK, fontsize=FONT["panel_title"], pad=TITLE_PAD)
    ax.set_xlabel(X_LABEL, color=INK_2, fontsize=FONT["axis_label"])
    ax.set_yticks([n - 1 - i for i in range(n)] + [y_pool])
    ax.set_yticklabels([str(int(f.split("_")[1])) for f in ids] + [POOLED_ROW.format(n=n)])
    ax.yaxis.set_tick_params(labelleft=True, length=0, colors=INK_2)
    for i, lab in enumerate(ax.get_yticklabels()):
        lab.set_va("bottom")
        if i < n:
            lab.set_fontsize(FONT["stimulus_id"])
        else:
            lab.set_fontsize(FONT["pooled_row"]); lab.set_fontweight("bold"); lab.set_color(INK)
    ax.set_facecolor(SURFACE)
    ax.tick_params(axis="x", colors=INK_2, labelsize=FONT["x_ticks"])     # no grid lines, as in Figures 2 and B1
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASE)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--level", type=int, default=25)
    args = ap.parse_args()
    plotting.setup()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    bank = banks.load("vertical")
    ids = bank["meta"]["figures"]
    level = bank["levels"][str(args.level)]
    values = {(f, r, c): np.asarray(level[f]["readouts"][f"{c}_{r}"], float) for f in ids for r in ROUTES
              for c in CLASSES}
    rows = sorted(ids, key=lambda f: level[f]["spatial"]["d_prime"])      # top row first, lowest spatial d'
    x_max = float(np.ceil((max(v.max() for v in values.values()) + 0.01) * 50) / 50)
    ridges = {r: {f: {c: estimate(values[(f, r, c)], x_max) for c in CLASSES} for f in ids} for r in ROUTES}
    for r in ROUTES:
        ridges[r]["pooled"] = {c: estimate(np.concatenate([values[(f, r, c)] for f in ids]), x_max) for c in CLASSES}
    peak = lambda ridge: max(p.max() for _, p in ridge.values())
    rise = lambda ridge, pooled=False: peak(ridge) * ridge_scale(ridge, pooled)
    y_pool = SEPARATOR_Y - POOLED_LABEL_ROOM - max(rise(ridges[r]["pooled"], True) for r in ROUTES)
    y_top = max(len(ids) - 1 - i + rise(ridges[r][f]) for r in ROUTES for i, f in enumerate(rows))

    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE, sharex=True, sharey=True, facecolor=SURFACE)
    for ax, route in zip(axes, ROUTES):
        draw_panel(ax, route, rows, ridges[route], y_pool)
    axes[0].set_xlim(0, x_max)
    axes[0].set_ylim(y_pool - 0.3, y_top + 0.15)
    if HEIGHT_SCALE == "shared" and SCALE_BAR:
        draw_scale_bar(axes[1], 0.97 * x_max, y_pool)
    axes[0].set_ylabel(Y_LABEL_LEFT, color=INK_2, fontsize=FONT["axis_label"])
    axes[1].yaxis.set_label_position("right")
    axes[1].set_ylabel(Y_LABEL_RIGHT, color=INK_2, fontsize=FONT["axis_label"], rotation=270, va="bottom")
    axes[1].legend(handles=[Patch(facecolor=COLOR[c], alpha=0.6, label=c) for c in CLASSES], loc="lower right",
                   bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2, frameon=False, fontsize=FONT["legend"],
                   labelcolor=INK_2, ncol=2)
    fig_h = FIG_SIZE[1]
    fig.tight_layout(rect=(0, FOOTER_IN / fig_h, 1, 1 - HEADER_IN / fig_h), w_pad=2.5)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"stimulus_dissim_ridgeline_vertical_s{args.level}.pdf"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}: {len(ids)} figures, x 0..{x_max}, {DENSITY}, {HEIGHT_SCALE} heights")


if __name__ == "__main__":
    main()
