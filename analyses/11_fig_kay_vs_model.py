"""
11_fig_kay_vs_model.py -- the two panels of the paper's comparison figure (Results, Figure 2; seconds): Kay et al.'s
(2024) participants and one typical simulated experiment of the same size, drawn identically.

    kay_vs_model_rainclouds.pdf   RT (top) and accuracy (bottom) by angle: a raincloud per group and angle (half violin,
                                  box, participants), the group means joined across angles
    kay_vs_model_corr.pdf         mean correct RT against accuracy, 100-150 deg, a regression line and 95% band per group

The simulated experiment is the typical one of the 1000 (experiments.typical_rep, kay_speed_spread), taken from the
saved comparison stage and passed through the fitted rotation stage. The figure in the paper places the two panels
side by side. The dots' horizontal jitter and the bootstrapped band are seeded, so reruns are identical.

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
KAY_COLOR = {"Aphantasia": "#00BFC4", "Controls": "#F8766D"}     # Kay et al.'s own colours
MEAN_COLOR = {"Aphantasia": "#007A7D", "Controls": "#B23A30"}
LABEL = {"aphantasia": "Aphantasia", "control": "Controls"}
SEED = 0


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
    import ptitprince as pt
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
        ax.plot(xs, ys, "-", color=MEAN_COLOR[grp], lw=2, zorder=25)
        ax.scatter(xs, ys, s=45, color=MEAN_COLOR[grp], edgecolor="white", linewidth=1.2, zorder=26)
    ax.set_xlim(ax.get_xlim()[0], x_right + 0.08)     # the mirrored clouds reach past seaborn's limit
    if ax.get_legend() is not None:
        ax.get_legend().remove()


def fig_rainclouds(kay, sim, path):
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D
    sns.set(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey="row")
    for col, (df, title) in enumerate(((kay, "Kay et al. (2024)"), (sim, "Our model: one simulated experiment"))):
        raincloud(axes[0, col], df, "RT", "silverman")
        raincloud(axes[1, col], df, "accuracy", 0.27)
        axes[0, col].set_title(title, fontsize=13)
        for row, ylab in ((0, "Mean correct RT (ms)"), (1, "Accuracy")):
            ax = axes[row, col]
            ax.set_xlabel("Angle of rotation (deg)" if row == 1 else "", fontsize=11)
            ax.set_ylabel(ylab if col == 0 else "", fontsize=11)
            ax.tick_params(labelsize=10)
    handles = [Line2D([0], [0], color=MEAN_COLOR[g], marker="o", lw=2, markeredgecolor="white",
                      label=f"{g} (mean)") for g in ("Aphantasia", "Controls")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_rt_acc(kay, sim, path):
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharex=True, sharey=True)
    for ax, (df, title) in zip(axes, ((kay, "Kay et al. (2024)"), (sim, "Our model: one simulated experiment"))):
        w = df[df.rotation_angle.isin(kay_data.WINDOW)].groupby(["subject", "Group_label"], as_index=False)[
            ["RT", "accuracy"]].mean()
        for grp in ("Aphantasia", "Controls"):
            d = w[w.Group_label == grp]
            r = np.corrcoef(d.RT, d.accuracy)[0, 1]
            sns.regplot(data=d, x="RT", y="accuracy", ci=95, seed=SEED, color=KAY_COLOR[grp],
                        scatter_kws={"alpha": 0.65, "s": 32}, line_kws={"lw": 2},
                        label=f"{grp} (r = {r:+.2f})", ax=ax)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Mean correct RT, 100-150° (ms)", fontsize=11)
        ax.set_ylabel("Accuracy, 100-150°", fontsize=11)
        ax.tick_params(labelsize=10)
        ax.legend(title="Group", loc="lower right", frameon=True, fontsize=10, title_fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    plotting.reproducible()                  # seaborn's own typeface (Arial where installed)
    sim, i, row = typical_experiment()
    kay = kay_long()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_rainclouds(kay, sim, FIGURES / "kay_vs_model_rainclouds.pdf")
    fig_rt_acc(kay, sim, FIGURES / "kay_vs_model_corr.pdf")
    print(f"typical experiment #{i}: aphantasia Spearman {row.spearman_aph:+.2f}, controls Pearson "
          f"{row.pearson_ctl:+.2f} -> wrote kay_vs_model_rainclouds.pdf, kay_vs_model_corr.pdf in {FIGURES}")


if __name__ == "__main__":
    main()
