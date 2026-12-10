"""
11_fig_kay_vs_model.py -- the paper's comparison figure (Results, Figure 2; under a minute): Kay et al.'s (2024)
participants and one typical simulated experiment of the same size, drawn identically.

    kay_vs_model.pdf   a row per data set under its heading (Kay et al.'s, then the model's), each with three panels:
                       mean correct RT and accuracy by angle (a raincloud per group and angle: half violin, box,
                       participants; the group means joined across angles), and accuracy against mean correct RT over
                       100-150 deg (per group a regression line with its 95% band). The rows share each column's value
                       axes. Above the first row, what each column shows in Kay et al.'s data.

No grid lines; the group means, the regression lines and the legend's text share the groups' colors. The simulated
experiment is the typical one of the 1000 (experiments.typical_rep, kay_speed_spread), taken from the saved
comparison stage and passed through the fitted rotation stage. The dots' horizontal jitter and the bootstrapped band
are seeded, so reruns are identical.

    python analyses/11_fig_kay_vs_model.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mrmodel import experiments, kay_data, plotting  # noqa: E402
from mrmodel.files import read_csv_frozen  # noqa: E402
from mrmodel.paths import FIGURES, RESULTS  # noqa: E402
from mrmodel.population import GROUPS  # noqa: E402

LEVEL = 25
KAY_COLOR = {"Aphantasia": "#00BFC4", "Controls": "#F8766D"}     # Kay et al.'s own colors
LABEL = {"aphantasia": "Aphantasia", "control": "Controls"}
SEED = 0
SIZE = {"heading": 20, "statement": 17, "label": 16, "tick": 15, "legend": 18}     # text sizes (pt)
PANEL = (3.25, 2.6)                                               # each panel's width and height (inches)
ROWS = ("1. Empirical results (Kay et al., 2024)", "2. Simulated results (Our model of mental rotation)")
LEGEND = {"Aphantasia": "Aphantasia", "Controls": "Control"}
# above each column of the first row, what Kay et al.'s data show there: lines of (text, group whose color it takes)
STATEMENTS = (
    ((("RT increases with angle", None),),
     ((r"RT$_{\mathrm{aphantasia}}$", "Aphantasia"), (" > ", None), (r"RT$_{\mathrm{control}}$", "Controls"))),
    ((("Accuracy decreases with angle", None),),
     ((r"Accuracy$_{\mathrm{aphantasia}}$", "Aphantasia"), (" > ", None),
      (r"Accuracy$_{\mathrm{control}}$", "Controls"))),
    ((("Classic speed-accuracy tradeoff", None),),
     (("for ", None), ("Control", "Controls"), (", but not ", None), ("Aphantasia", "Aphantasia"))),
)


def typical_experiment():
    """The typical simulated experiment, long format: one row per participant and angle."""
    tag = f"vertical_s{LEVEL}"
    record = json.loads((RESULTS / "experiments" / f"{tag}_rotation_stage.json").read_text(encoding="utf-8"))
    rep = read_csv_frozen(RESULTS / "experiments" / f"{tag}_replicates.csv")
    ks = rep[rep.setting == "kay_speed_spread"].reset_index(drop=True)
    i = experiments.typical_rep(ks)
    raw = experiments.load_raw(RESULTS / "experiments" / f"{tag}_raw.npz")[i]
    obs = experiments.observe_experiment(raw, record["rotation_stage"], i)
    rows = []
    for g in GROUPS:
        rt, acc = obs[g]
        for j in range(rt.shape[0]):
            for k, a in enumerate(kay_data.ANGLES):
                rows.append({"subject": f"{g}_{j}", "Group_label": LABEL[g], "rotation_angle": a, "RT": rt[j, k],
                             "accuracy": acc[j, k]})
    return pd.DataFrame(rows), i, ks.loc[ks.rep == i].iloc[0]


def kay_long():
    df = kay_data.load()
    rows = []
    for idx, r in df.iterrows():
        for a in kay_data.ANGLES:
            rows.append({"subject": f"kay_{idx}", "Group_label": LABEL[r.group], "rotation_angle": a,
                         "RT": r[f"rt_{a}"], "accuracy": r[f"acc_{a}"]})
    return pd.DataFrame(rows)


def raincloud(ax, df, y, bw):
    """Rainclouds (ptitprince) with the clouds mirrored to the right, aphantasia on top, and the group means at the
    base of each cloud joined across angles."""
    import matplotlib.collections as mc
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    import ptitprince as pt
    plt.sca(ax)                     # ptitprince draws its legend on pyplot's current axes; it is removed below
    np.random.seed(SEED)            # the dots' horizontal jitter comes from numpy's global generator
    pt.RainCloud(x="rotation_angle", y=y, hue="Group_label", hue_order=["Aphantasia", "Controls"],
                 data=df, palette=KAY_COLOR, bw=bw, width_viol=0.6, ax=ax, orient="v", alpha=0.65,
                 dodge=True)
    aph, ctl = (mcolors.to_rgba(KAY_COLOR[k])[:3] for k in ("Aphantasia", "Controls"))
    flatx = {"Aphantasia": [], "Controls": []}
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
                c = fc[0][:3]
                grp = ("Aphantasia" if sum((a - b) ** 2 for a, b in zip(c, aph))
                       < sum((a - b) ** 2 for a, b in zip(c, ctl)) else "Controls")
                if grp == "Aphantasia":
                    coll.set_zorder(coll.get_zorder() + 1)
                flatx[grp].append(min(p.vertices[:, 0].min() for p in coll.get_paths()))
    angles = sorted(df.rotation_angle.unique())
    means = df.groupby(["Group_label", "rotation_angle"])[y].mean()
    for grp in ("Aphantasia", "Controls"):
        xs = sorted(flatx[grp])
        if len(xs) != len(angles):
            continue
        ys = [means[(grp, a)] for a in angles]
        ax.plot(xs, ys, "-", color=KAY_COLOR[grp], lw=2, zorder=25)
        ax.scatter(xs, ys, s=45, color=KAY_COLOR[grp], edgecolor="white", linewidth=1.2, zorder=26)
    ax.set_xlim(ax.get_xlim()[0], x_right + 0.08)     # the mirrored clouds reach past seaborn's limit
    if ax.get_legend() is not None:
        ax.get_legend().remove()


def finish(ax, xlabel, ylabel):
    """A panel's axes: no grid lines, the left and bottom axes only, its own axis labels and tick labels."""
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=SIZE["label"])
    ax.set_ylabel(ylabel, fontsize=SIZE["label"])
    ax.tick_params(labelsize=SIZE["tick"], labelleft=True, labelbottom=True)


def regression(ax, df):
    """Accuracy against mean correct RT over 100-150 deg, a dot per participant, and per group a regression line with
    its 95% band (bootstrapped, seeded); returns the RTs drawn."""
    import seaborn as sns
    w = df[df.rotation_angle.isin(kay_data.WINDOW)].groupby(["subject", "Group_label"], as_index=False)[
        ["RT", "accuracy"]].mean()
    for grp in ("Aphantasia", "Controls"):
        sns.regplot(data=w[w.Group_label == grp], x="RT", y="accuracy", ci=95, seed=SEED, color=KAY_COLOR[grp],
                    scatter_kws={"alpha": 0.65, "s": 32}, line_kws={"lw": 2}, ax=ax)
    return w.RT.to_numpy()


def statement(ax, lines, top):
    """Text centered above a panel, its first line's top at `top` (axes fraction) so the columns' lines align, each
    line built of pieces in the ink or in a group's color."""
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker
    ink = plt.rcParams["text.color"]
    rows = [HPacker(children=[TextArea(text, textprops={"color": KAY_COLOR[g] if g else ink,
                                                        "fontsize": SIZE["statement"]}) for text, g in line],
                    align="baseline", pad=0, sep=0) for line in lines]
    ax.add_artist(AnchoredOffsetbox(loc="upper center", child=VPacker(children=rows, align="center", pad=0, sep=6),
                                    pad=0, borderpad=0, frameon=False, bbox_to_anchor=(0.5, top),
                                    bbox_transform=ax.transAxes))


def figure(kay, sim, path):
    """Figure 2: a row per data set under its heading, a column per view (RT by angle, accuracy by angle, accuracy
    against RT), and above the first row what each column shows in Kay et al.'s data; the rows share each column's
    value axes, so the two data sets read on the same scales."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    sns.set(style="ticks")
    sans = font_manager.findfont(font_manager.FontProperties(family=["sans-serif"]))
    face = font_manager.FontProperties(fname=sans).get_name()     # the text's typeface: Arial where installed
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": face, "mathtext.it": f"{face}:italic",
                         "mathtext.bf": f"{face}:bold"})            # the statements' subscripts in the same typeface
    (w, h), left, gap_x, right = PANEL, 1.05, 1.05, 0.2
    heading, statements, below = 0.6, 0.95, 1.0                    # inches
    above = (heading + statements, heading)                        # the space above each row's panels
    width, height = left + 3 * w + 2 * gap_x + right, sum(above) + 2 * (h + below)
    fig = plt.figure(figsize=(width, height))
    axes = np.empty((2, 3), dtype=object)
    rts, middles, top = [], [], height
    for r, (df, title) in enumerate(zip((kay, sim), ROWS)):
        y0 = top - above[r] - h                                    # the bottom of the row's panels
        for c in range(3):
            axes[r, c] = fig.add_axes(((left + c * (w + gap_x)) / width, y0 / height, w / width, h / height),
                                      sharex=axes[0, c] if r and c == 2 else None, sharey=axes[0, c] if r else None)
        middles.append((top - 0.5 * heading) / height)
        fig.text(0.1 / width, middles[-1], title, fontsize=SIZE["heading"], fontweight="bold", va="center")
        raincloud(axes[r, 0], df, "RT", "silverman")
        raincloud(axes[r, 1], df, "accuracy", 0.27)
        rts.append(regression(axes[r, 2], df))
        finish(axes[r, 0], "Angle of rotation (deg)", "RT (ms)")
        finish(axes[r, 1], "Angle of rotation (deg)", "Accuracy")
        finish(axes[r, 2], "RT (ms)", "Accuracy")
        top = y0 - below
    for ax, lines in zip(axes[0], STATEMENTS):
        statement(ax, lines, top=1 + (statements - 0.12) / h)    # just below the heading
    lo, hi = axes[0, 0].get_ylim()         # RT ticks every 1000 ms; on accuracy against RT only within the data
    axes[0, 0].set_yticks(np.arange(np.ceil(lo / 1000), np.floor(hi / 1000) + 1) * 1000)
    rts = np.concatenate(rts)
    axes[0, 2].set_xticks(np.arange(np.ceil(rts.min() / 1000), np.floor(rts.max() / 1000) + 1) * 1000)
    handles = [Line2D([0], [0], color=KAY_COLOR[g], marker="o", ms=9, lw=2, markeredgecolor="white", label=LEGEND[g])
               for g in ("Aphantasia", "Controls")]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=((width - right) / width, middles[1]), ncol=2,
               frameon=False, fontsize=SIZE["legend"], labelcolor="linecolor")   # beside the second row's heading
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    plotting.reproducible()                  # seaborn's own typeface (Arial where installed)
    sim, i, row = typical_experiment()
    kay = kay_long()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure(kay, sim, FIGURES / "kay_vs_model.pdf")
    print(f"typical experiment #{i}: aphantasia Spearman {row.spearman_aph:+.2f}, controls Pearson "
          f"{row.pearson_ctl:+.2f} -> wrote kay_vs_model.pdf in {FIGURES}")


if __name__ == "__main__":
    main()
