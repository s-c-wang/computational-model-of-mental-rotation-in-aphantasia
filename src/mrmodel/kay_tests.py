"""
kay_tests.py -- Kay et al.'s (2024, section 3.1) tests of the group differences, for their data and for any simulated
experiment (as Wilson & Collins, 2019, recommend: analyze simulated data exactly as the real data were).

RT and accuracy, each: a mixed ANOVA on each participant's mean per angle, group (between) x angle (0/50/100/150,
within): the group effect, the angle effect (Type III, the unweighted means of the two unequal groups) and their
interaction (F, p, partial eta^2; no sphericity correction, as Kay et al. report F(3, 588)). Then the group difference
at each angle as JASP's post hoc tests compute it (Kay et al. used JASP): Cohen's d and t with one SD pooled over the 8
group x angle cells, Satterthwaite's degrees of freedom for that SD, Bonferroni-corrected over the 28 pairwise
comparisons of those cells. On Kay et al.'s data this gives their d (.22/.29/.62/.77 RT, .32/.58/.72/.71 accuracy) and
their p exactly, and their F within 0.2% except the RT angle effect's (501.9; they report 506.7).

An experiment reproduces one of Kay et al.'s outcomes at alpha = .05 if it is significant in the same direction where
theirs was, and not significant where theirs was not. The size test (Palminteri et al., 2017) asks whether Kay et al.'s
value is an unusual draw from the model's experiments: twice the share of simulated values at least as extreme on the
nearer side, (k + 1) / (n + 1), so with 1000 experiments the smallest p is .002.
"""
import numpy as np
from scipy import stats as sps

from .kay_data import ANGLES

ALPHA = 0.05
N_PAIRS = 28                      # pairwise comparisons among the 8 group x angle cells (Bonferroni)


def mixed_anova(a, c):
    """2 (group, between) x K (angle, within) ANOVA on participants x K arrays (rows with a missing value dropped)
    -> {effect: (F, df1, df2, p, partial eta^2)}."""
    a, c = a[~np.isnan(a).any(axis=1)], c[~np.isnan(c).any(axis=1)]
    y = [a, c]
    n = np.array([len(a), len(c)])
    N, K = n.sum(), a.shape[1]
    grand = np.concatenate(y).mean()
    gmean = np.array([x.mean() for x in y])
    amean = np.concatenate(y).mean(axis=0)
    cell = np.array([x.mean(axis=0) for x in y])
    ss_group = K * np.sum(n * (gmean - grand) ** 2)
    ss_subj = K * sum(np.sum((x.mean(axis=1) - x.mean()) ** 2) for x in y)
    u = cell.mean(axis=0)                                            # Type III: unweighted group profiles
    ss_angle = len(y) * (len(y) / np.sum(1.0 / n)) * np.sum((u - u.mean()) ** 2)
    ss_inter = np.sum(n[:, None] * (cell - gmean[:, None] - amean[None, :] + grand) ** 2)
    ss_err = sum(np.sum((x - x.mean(axis=1, keepdims=True) - x.mean(axis=0) + x.mean()) ** 2) for x in y)
    df_s, df_a, df_e = N - 2, K - 1, (N - 2) * (K - 1)
    out = {}
    for name, ss, df1, sse, df2 in (("group", ss_group, 1, ss_subj, df_s), ("angle", ss_angle, df_a, ss_err, df_e),
                                    ("interaction", ss_inter, df_a, ss_err, df_e)):
        F = (ss / df1) / (sse / df2)
        out[name] = (F, df1, df2, float(sps.f.sf(F, df1, df2)), ss / (ss + sse))
    return out


def by_angle(a, c):
    """The group difference (aphantasia - controls) at each angle: (difference, Cohen's d, Bonferroni p)."""
    a, c = a[~np.isnan(a).any(axis=1)], c[~np.isnan(c).any(axis=1)]
    n = np.array([len(a), len(c)])
    K = a.shape[1]
    var = np.array([[x[:, k].var(ddof=1) for k in range(K)] for x in (a, c)])
    sp = np.sqrt(np.sum((n[:, None] - 1) * var) / (K * (n.sum() - 2)))
    # sp^2 = (MS_subjects + (K - 1) MS_error) / K; Satterthwaite's degrees of freedom for it
    df_s, df_e = n.sum() - 2, (n.sum() - 2) * (K - 1)
    ms_s = K * sum(np.sum((x.mean(axis=1) - x.mean()) ** 2) for x in (a, c)) / df_s
    ms_e = sum(np.sum((x - x.mean(axis=1, keepdims=True) - x.mean(axis=0) + x.mean()) ** 2) for x in (a, c)) / df_e
    df = (ms_s + (K - 1) * ms_e) ** 2 / (ms_s ** 2 / df_s + ((K - 1) * ms_e) ** 2 / df_e)
    rows = []
    for k in range(K):
        diff = a[:, k].mean() - c[:, k].mean()
        t = diff / (sp * np.sqrt(1.0 / n[0] + 1.0 / n[1]))
        p = 2 * sps.t.sf(abs(t), df)
        rows.append((diff, diff / sp, min(1.0, N_PAIRS * p)))
    return rows


def all_tests(rt_a, rt_c, acc_a, acc_c):
    """Every statistic of one experiment, flat."""
    row = {}
    for dv, a, c in (("rt", rt_a, rt_c), ("acc", acc_a, acc_c)):
        for eff, (F, d1, d2, p, eta) in mixed_anova(a, c).items():
            row.update({f"{dv}_{eff}_F": F, f"{dv}_{eff}_p": p, f"{dv}_{eff}_eta": eta})
        for ang, (diff, d, p) in zip(ANGLES, by_angle(a, c)):
            row.update({f"{dv}_diff_{ang}": diff, f"{dv}_d_{ang}": d, f"{dv}_p_{ang}": p})
        row[f"{dv}_diff_all"] = float(np.nanmean(a, axis=0).mean() - np.nanmean(c, axis=0).mean())
        row[f"{dv}_slope_diff"] = row[f"{dv}_diff_150"] - row[f"{dv}_diff_0"]
    return row


def outcomes(kay_row):
    """Kay et al.'s outcome for each test, from the tests on their data: [(test, 'sig' / 'sig+' / 'sig-' / 'ns')]."""
    out = []
    for dv in ("rt", "acc"):
        for eff in ("group", "angle", "interaction"):
            out.append((f"{dv}_{eff}", "sig" if kay_row[f"{dv}_{eff}_p"] < ALPHA else "ns"))
        for ang in ANGLES:
            p, d = kay_row[f"{dv}_p_{ang}"], kay_row[f"{dv}_d_{ang}"]
            out.append((f"{dv}_at_{ang}", ("sig+" if d > 0 else "sig-") if p < ALPHA else "ns"))
    return out


def reproduces(row, test, outcome, kay_row):
    """Does the experiment `row` give Kay et al.'s outcome for `test`? A significant effect must also match their
    direction: the group difference's sign; for the angle effect, nothing more (both groups slow with angle); for the
    interaction, whether the group difference is larger at 150 than at 0 deg."""
    dv, rest = test.split("_", 1)
    if rest.startswith("at_"):
        ang = rest[3:]
        p, d = row[f"{dv}_p_{ang}"], row[f"{dv}_d_{ang}"]
        if outcome == "ns":
            return p >= ALPHA
        return p < ALPHA and np.sign(d) == (1 if outcome == "sig+" else -1)
    p = row[f"{test}_p"]
    if outcome == "ns":
        return p >= ALPHA
    if rest == "group":
        same = np.sign(row[f"{dv}_diff_all"]) == np.sign(kay_row[f"{dv}_diff_all"])
    elif rest == "interaction":
        same = np.sign(row[f"{dv}_slope_diff"]) == np.sign(kay_row[f"{dv}_slope_diff"])
    else:
        same = True
    return p < ALPHA and same


def size_p(sim, obs):
    """The size test's two-sided Monte Carlo p of `obs` among the simulated values `sim` (missing ones dropped)."""
    sim = np.asarray(sim, float)
    sim = sim[~np.isnan(sim)]
    k = min(int((sim <= obs).sum()), int((sim >= obs).sum()))
    return min(1.0, 2.0 * (k + 1) / (sim.size + 1))
