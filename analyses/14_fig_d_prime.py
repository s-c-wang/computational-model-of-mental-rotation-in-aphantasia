"""
14_fig_d_prime.py -- the calibration figure (Appendix B, Figure B1; seconds): how much better the spatial route
separates same from mirror trials than the visual route, per figure and imprecision level (vertical axis).

    left   d_S against d_I for every figure at every level, lighter for larger s_jit
    right  rainclouds of each route's d' over the 42 figures at every level (cloud = smoothed distribution, box =
           quartiles, dots = the figures), the route medians joined across levels

No grid lines, the left and bottom axes only, as in Figure 2. Prints the median of d_S / d_I over figures at each
level. Writes figures/d_prime_ratio.pdf.

    python analyses/14_fig_d_prime.py
"""
import numpy as np

from mrmodel import plotting
from mrmodel.files import read_csv_frozen
from mrmodel.paths import FIGURES, RESULTS

SURFACE, INK, MUTED, AXIS = "#ffffff", "#0b0b0b", "#898781", "#262626"   # AXIS: the axes and ticks, as in Figure 2
# The routes as the preprint's figure labels them (state = spatial, image = visual), with their colors and legend
# entries. The plotting library draws the clouds in the alphabetical order of these labels, so they also decide which
# route's cloud is on top where they overlap, as in the preprint's figure.
PLOT_LABEL = {"spatial": "state", "visual": "image"}
ROUTES = (("state", "#1762be", "state route  $d_S$"), ("image", "#c85e07", "image route  $d_I$"))
CLOUD_BW = "silverman"                                   # the clouds' smoothing; they only summarize the dots
LEFT_COLORS = ("#3300b5", "#6c47ca", "#9980da", "#baa8e6")   # one opaque color per level, lighter = larger s_jit
LEFT_RING = 0.5
FONT = {"axis_label": 15, "ticks": 12, "legend": 12}


def route_rainclouds(ax, d, order):
    """Rainclouds (ptitprince) of d' by level and route, mirrored to the right of the dots and boxes; each route's
    median over figures joined across levels at the flat side of its clouds."""
    import matplotlib.collections as mc
    import matplotlib.colors as mcolors
    import ptitprince as pt
    pt.RainCloud(x="s_jit", y="d_prime", hue="route", hue_order=[r for r, _, _ in ROUTES], order=order, data=d,
                 palette={r: c for r, c, _ in ROUTES}, bw=CLOUD_BW, width_viol=0.6, ax=ax, orient="v",
                 alpha=0.65, dodge=True, point_size=3.5)
    rgb = {r: mcolors.to_rgb(c) for r, c, _ in ROUTES}
    flatx = {r: [] for r in rgb}
    x_right = ax.get_xlim()[1]
    for coll in ax.collections:
        if isinstance(coll, mc.PolyCollection):
            for path in coll.get_paths():
                v = path.vertices
                x_flat = v[:, 0].max() + 0.15
                v[:, 0] = 2 * x_flat - v[:, 0]
                x_right = max(x_right, float(v[:, 0].max()))
            fc = coll.get_facecolor()
            if len(fc):
                route = min(rgb, key=lambda k: sum((a - b) ** 2 for a, b in zip(fc[0][:3], rgb[k])))
                flatx[route].append(min(p.vertices[:, 0].min() for p in coll.get_paths()))
    med = d.groupby(["route", "s_jit"]).d_prime.median()
    for r, c, _ in ROUTES:
        xs = sorted(flatx[r])
        if len(xs) != len(order):
            continue
        ys = [med[(r, s)] for s in order]
        ax.plot(xs, ys, "-", color=c, lw=2, zorder=25)
        ax.scatter(xs, ys, s=45, color=c, edgecolor="white", linewidth=1.2, zorder=26)
    ax.set_xlim(ax.get_xlim()[0], x_right + 0.08)
    if ax.get_legend() is not None:
        ax.get_legend().remove()


def _style(ax):
    """No grid lines; the left and bottom axes only, with their ticks."""
    ax.set_facecolor(SURFACE)
    ax.grid(False)
    ax.tick_params(colors=AXIS, labelsize=FONT["ticks"])
    for side, sp in ax.spines.items():
        sp.set_visible(side in ("left", "bottom"))
        sp.set_color(AXIS)


def main():
    plotting.setup()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    d = read_csv_frozen(RESULTS / "banks" / "calibration_vertical.csv")
    d["route"] = d.route.map(PLOT_LABEL)
    wide = d.pivot_table(index=["figure", "s_jit"], columns="route", values="d_prime").reset_index()
    levels = sorted(wide.s_jit.unique())
    ratio = (wide.state / wide.image).groupby(wide.s_jit).median()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.3]})
    _style(a1)
    lim = float(np.ceil(max(wide.state.max(), wide.image.max()) + 0.3))
    a1.plot([0, lim], [0, lim], color=MUTED, lw=1.2, ls="--")
    # one dot per figure and level, the darkest (smallest s_jit) first, so lighter dots sit on top
    dots = {s: a1.scatter(wide[wide.s_jit == s].image, wide[wide.s_jit == s].state, s=34, color=col,
                          edgecolors=SURFACE, linewidths=LEFT_RING, label=f"$s_{{jit}}$ = {s}°")
            for s, col in zip(levels, LEFT_COLORS)}
    a1.legend(handles=[dots[s] for s in levels], loc="lower right", frameon=False, fontsize=FONT["legend"],
              labelcolor=INK)
    a1.set_xlim(0, lim); a1.set_ylim(0, lim)
    a1.set_xlabel("graphical/visual route  $d_I$", color=INK, fontsize=FONT["axis_label"])
    a1.set_ylabel("physical/spatial route  $d_S$", color=INK, fontsize=FONT["axis_label"])

    np.random.seed(0)                                    # the dots' horizontal jitter
    route_rainclouds(a2, d[["figure", "s_jit", "route", "d_prime"]], levels)
    _style(a2)
    a2.set_ylim(0, None)
    a2.set_xlabel("rotation imprecision  $s_{jit}$ (deg)", color=INK, fontsize=FONT["axis_label"])
    a2.set_ylabel("discriminability (one dot per figure)", color=INK, fontsize=FONT["axis_label"])
    handles = [Patch(facecolor=c, alpha=0.65, edgecolor="none", label=lab) for _, c, lab in ROUTES]
    n = int((wide.s_jit == levels[0]).sum())
    handles.append(Line2D([0], [0], color=MUTED, lw=2, marker="o", mec="white", label=f"median of the {n}"))
    a2.legend(handles=handles, loc="upper right", frameon=False, fontsize=FONT["legend"], labelcolor=INK)

    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "d_prime_ratio.pdf"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}\n  median of d_S / d_I over figures, by s_jit: "
          + ", ".join(f"{k}: {v:.2f}" for k, v in ratio.items()))


if __name__ == "__main__":
    main()
