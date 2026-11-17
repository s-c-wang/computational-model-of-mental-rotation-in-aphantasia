"""
convert_freeze.py -- convert the results behind the November 2026 preprint into the release's names and formats.

The frozen results (tag preprint-2026-11 of the authors' working repository) were copied byte for byte into results/
under their old names. This script moves every data table to its release name: tables are converted as text, renaming
and dropping columns only, so each value keeps its exact digits; JSON banks and the saved simulations are re-encoded
and checked value by value. Nothing is recomputed here. The reports, the selection records and the rotation-stage
records are then written by the release analyses themselves, and tools/verify_rerun.py checks them against the frozen
ones. Run once by the authors; kept as the record of the conversion (the maps below list every rename).

    python tools/convert_freeze.py            every artifact
    python tools/convert_freeze.py banks      some of them (see ARTIFACTS)
"""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

from mrmodel import banks, experiments, population
from mrmodel.files import write_text
from mrmodel.paths import RESULTS

FROZEN = RESULTS                                         # the frozen copies, under their old names
ROUTES = {"state": "spatial", "image": "visual"}
CALIBRATION = {"d0": "d_prime", "dmu": "delta_mu", "sigma_f": "sigma", "c": "c", "d0_auc": "d_prime_auc"}
IMPRECISION = {"vertical": ("z_axis_yaw", "z"), "random": ("iso_yaw", "isotropic")}
FIXED = {"a": "a", "s": "s", "dt": "dt", "max_t": "max_t", "t0": "t0", "t0_sd": "t0_sd", "g_state_lo": "ability_min"}

# ---- column maps (frozen -> release, in the release's order) and the frozen columns dropped --------------------------
PARAMS = [("g_state_mean", "ability_mean"), ("g_state_sd", "ability_sd"), ("alpha_mean", "reliance_mean"),
          ("alpha_sd", "reliance_sd"), ("kappa_mean", "unreliability_mean"), ("kappa_sd", "unreliability_sd")]
MARGINS = [("rt_order", "rt_gap"), ("acc_order", "acc_gap"), ("corr_flip_aph", "minus_r_aph"),
           ("corr_flip_ctl", "r_ctl"), ("rt_slope_gap", "rt_slope_gap"), ("acc_slope_gap", "acc_slope_gap"),
           ("mag_rt_gap", "band_rt_gap"), ("mag_b_aph", "band_b_aph"), ("mag_b_ctl", "band_b_ctl"),
           ("mag_acc_gap", "band_acc_gap"), ("b_aph", "b_aph"), ("b_ctl", "b_ctl"), ("sd_rt_aph", "sd_rt_aph"),
           ("sd_rt_ctl", "sd_rt_ctl")]
MEANS = [(f"{v}_{g}_{a}",) * 2 for g in ("aph", "ctl") for a in (0, 50, 100, 150) for v in ("rt", "acc")]
STAGE1 = PARAMS + [("candidate_id", "setting")] + MARGINS + [("important_pass", "all_signs"),
                                                            ("magnitude_hits_b", "band_hits")] + MEANS
# frozen-only: the vestigial omega_I (0 in the paper's runs), the raw-r magnitude tier, the RT-gap cap
STAGE1_DROP = {"a_ang_image": "0.0", "rt_gap_ok": None, "mag_corr_aph": None, "mag_corr_ctl": None,
               "secondary_violations": None, "magnitude_hits": None}
STAGE2 = [("candidate_id", "setting"), ("p_rt_order", "p_rt_gap"), ("p_acc_order", "p_acc_gap"),
          ("p_corr_flip_aph", "p_minus_r_aph"), ("p_corr_flip_ctl", "p_r_ctl"), ("p_joint_important", "p_all_signs"),
          ("rep_mean_b_aph", "rep_b_aph"), ("rep_mean_b_ctl", "rep_b_ctl"), ("rep_mean_sd_rt_aph", "rep_sd_rt_aph"),
          ("rep_mean_sd_rt_ctl", "rep_sd_rt_ctl")]
STAGE3 = [("asym_rt_order", "asym_rt_gap"), ("asym_acc_order", "asym_acc_gap"),
          ("asym_corr_flip_aph", "asym_minus_r_aph"), ("asym_corr_flip_ctl", "asym_r_ctl"),
          ("asymptotic_pass", "asym_all_signs"), ("asym_b_aph", "asym_b_aph"), ("asym_b_ctl", "asym_b_ctl"),
          ("asym_sd_rt_aph", "asym_sd_rt_aph"), ("asym_sd_rt_ctl", "asym_sd_rt_ctl")]
DERIVED = [("pattern", "pattern"), ("b_ctl_over_gap", "b_ctl_over_gap"), ("b_aph_over_gap", "b_aph_over_gap"),
           ("gap0_ratio", "gap0_ratio")]
VARIANTS = {"full model": "all", "no reliance spread": "without reliance variation",
            "no unreliability spread": "without unreliability variation",
            "no imagery spreads": "without either visual-route variation", "no ability spread": "without ability variation"}
SETTINGS = {"comparison_only": "no_speed_spread", "kay_spread": "kay_speed_spread"}
DETECTIONS = {"sign_flip": "opposite_signs", "kay_sig_aph": "detected_aph", "kay_sig_ctl": "detected_ctl",
              "kay_sig_both": "detected_both"}


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def convert_table(src, dst, columns, drop=None, keep=None, values=None, order=None):
    """Copy a CSV as text: `columns` [(frozen, release)] in the release's order; every other frozen column must be in
    `drop` (with the value it must hold everywhere, or None); `keep` filters rows; `values` {release column: {frozen
    text: release text}}; `order` sorts the rows."""
    header, rows = _read(src)
    drop = drop or {}
    unknown = set(header) - {a for a, _ in columns} - set(drop)
    assert not unknown, f"{src.name}: unmapped columns {sorted(unknown)}"
    missing = {a for a, _ in columns} - set(header)
    assert not missing, f"{src.name}: missing columns {sorted(missing)}"
    out = []
    for r in rows:
        for col, must in drop.items():
            assert must is None or r[col] == must, (src.name, col, r[col])
        if keep and not keep(r):
            continue
        out.append({new: (values or {}).get(new, {}).get(r[old], r[old]) for old, new in columns})
    if order:
        out.sort(key=order)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=[new for _, new in columns], lineterminator="\n")
    w.writeheader()
    w.writerows(out)
    write_text(dst, buf.getvalue())
    print(f"{dst.relative_to(RESULTS.parent)}: {len(out)} rows x {len(columns)} columns (from {src.name})")
    return out


# ------------------------------------------------------------------------------------------------ readout banks
def _dashboard(path):
    """The {meta, geometry} JSON inside a frozen dashboard page."""
    html = Path(path).read_text(encoding="utf-8")
    i = html.index("const DATA = ") + len("const DATA = ")
    return json.loads(html[i:html.index("const FX", i)].strip().rstrip(";").strip())


def convert_bank(model):
    folder, axis = IMPRECISION[model]
    old = _dashboard(FROZEN / folder / f"dashboard_{folder}.html")
    meta = old["meta"]
    assert meta["align"] == "yaw" and meta["jitter_axis"] == axis, meta
    defaults = population.Setting(0, 0, 0, 0, 1, 0)
    for k, new in FIXED.items():                         # the model's constants, now in population.Setting
        assert meta["fixed"][k] == getattr(defaults, new), (k, meta["fixed"][k], getattr(defaults, new))
    assert (meta["n_objects_per_subject"], meta["trials_per_object"]) == (defaults.figures_per_participant,
                                                                          defaults.trials_per_figure)
    bank = {"meta": {"imprecision": model, "levels": meta["sigmas"], "figures": meta["objects"],
                     "excluded": meta["excluded"], "n_each": meta["n_each"], "image_size": meta["render_size"],
                     "seed": meta["seed"], "decimals": banks.DECIMALS},
            "levels": {}}
    for level, figures in old["geometry"].items():
        bank["levels"][level] = {}
        for fid, e in figures.items():
            new = {ROUTES[r]: {CALIBRATION[k]: e[r][k] for k in CALIBRATION} for r in ROUTES}
            new["readouts"] = {f"{kind}_{ROUTES[r]}": e["bank"][f"{kind}_{r}"] for kind in ("same", "mirror")
                               for r in ROUTES}
            bank["levels"][level][fid] = new
    path = banks.path_for(model)
    banks.save(bank, path)
    back = banks.load(model)                             # every value, read back, equals the frozen one
    n = 0
    for level, figures in old["geometry"].items():
        for fid, e in figures.items():
            got = back["levels"][level][fid]
            for r in ROUTES:
                for k in CALIBRATION:
                    assert got[ROUTES[r]][CALIBRATION[k]] == e[r][k]
                    n += 1
                for kind in ("same", "mirror"):
                    assert got["readouts"][f"{kind}_{ROUTES[r]}"] == e["bank"][f"{kind}_{r}"]
                    n += len(e["bank"][f"{kind}_{r}"])
    print(f"{path.relative_to(RESULTS.parent)}: {len(old['geometry'])} levels x {len(meta['objects'])} figures, "
          f"{n} values identical")
    rows = convert_table(FROZEN / folder / f"calib_{folder}.csv", banks.BANK_DIR / f"calibration_{model}.csv",
                         [("object", "figure"), ("sigma", "s_jit"), ("route", "route"), ("d0", "d_prime"),
                          ("dmu", "delta_mu"), ("sigma_f", "sigma"), ("c", "c"), ("d0_auc", "d_prime_auc")],
                         values={"route": ROUTES})
    for r in rows:
        entry = back["levels"][r["s_jit"]][r["figure"]][r["route"]]
        assert all(float(r[k]) == entry[k] for k in CALIBRATION.values()), r


# ------------------------------------------------------------------------------------------------ search, selection
def convert_search():
    src, dst = FROZEN / "z_axis_yaw" / "search_wI0_capb_ms", RESULTS / "search" / "vertical"
    for level in (25, 30):
        convert_table(src / f"stage1_sigma{level}.csv", dst / f"stage1_s{level}.csv", STAGE1, STAGE1_DROP)
        convert_table(src / f"stage2_sigma{level}.csv", dst / f"stage2_s{level}.csv", STAGE2)
        convert_table(src / f"final_accepted_sigma{level}.csv", dst / f"pool_s{level}.csv",
                      STAGE1 + STAGE2[1:] + STAGE3, STAGE1_DROP)


# ------------------------------------------------------------------------------------------------ partition and after
def convert_partition():
    for folder, model, levels in (("z_axis_yaw", "vertical", (25, 30)), ("iso_yaw", "random", (19, 24))):
        for level in levels:
            header, rows = _read(FROZEN / folder / "psp" / f"psp_sigma{level}_wI0.csv")
            assert all(r["kay_pattern"] == r["important_pass"] for r in rows)      # the same flag, twice
            convert_table(FROZEN / folder / "psp" / f"psp_sigma{level}_wI0.csv",
                          RESULTS / "partition" / f"{model}_s{level}.csv", STAGE1 + DERIVED,
                          {**STAGE1_DROP, "kay_pattern": None})


def convert_ablation():
    order = {name: i for i, name in enumerate(VARIANTS.values())}
    convert_table(FROZEN / "z_axis_yaw" / "psp" / "knockout_space_sigma25_wI0.csv",
                  RESULTS / "ablation" / "vertical_s25.csv",
                  [("idx", "setting"), ("variant", "variant"), ("r_aph", "r_aph"), ("r_ctl", "r_ctl"),
                   ("b_aph", "b_aph"), ("b_ctl", "b_ctl")] + PARAMS,
                  {"held": None, "a_ang_image": "0.0"}, keep=lambda r: r["held"] == "True",
                  values={"variant": VARIANTS}, order=lambda r: (int(r["setting"]), order[r["variant"]]))


def convert_drift_form():
    for suffix in ("", "_noanchor"):
        src = FROZEN / "z_axis_yaw" / "psp" / f"drift_form_sigma25_wI0{suffix}.csv"
        header, _ = _read(src)
        convert_table(src, RESULTS / "drift_form" / f"vertical_s25{suffix}.csv",
                      [("idx", "setting")] + [(c, c) for c in header if c != "idx"])


def convert_experiments():
    bank_path = banks.path_for("vertical")
    for level in (25, 30):
        old = json.loads((FROZEN / "paper" / f"zaxis_yaw_wI0_s{level}_detect_indep_constants.json")
                         .read_text(encoding="utf-8"))
        assert old["params"]["a_ang_image"] == 0.0 and old["reps"] == 1000 and old["seed0"] == experiments.SEED0
        setting = population.Setting.from_params({new: old["params"][o] for o, new in PARAMS})
        z = np.load(FROZEN / "paper" / "cache" / f"zaxis_yaw_wI0_s{level}_detect_raw1000.npz", allow_pickle=False)
        frozen_key = json.loads(str(z["key"]))
        assert frozen_key["sigma"] == level and frozen_key["reps"] == 1000 and frozen_key["seed0"] == experiments.SEED0
        assert {new: frozen_key["params"][o] for o, new in PARAMS} == setting.params()
        raw = [{g: (z[f"rt_{g}"][i], z[f"acc_{g}"][i]) for g in population.GROUPS} for i in range(1000)]
        dst = RESULTS / "experiments" / f"vertical_s{level}_raw.npz"
        experiments.save_raw(dst, raw, experiments.raw_key(bank_path, level, setting, 1000))
        back = np.load(dst, allow_pickle=False)
        assert all(np.array_equal(back[k], z[k], equal_nan=True) for k in z.files if k != "key")
        print(f"{dst.relative_to(RESULTS.parent)}: 1000 experiments, arrays identical; key by the bank's content hash")
        stats_cols = None
        src = FROZEN / "paper" / f"zaxis_yaw_wI0_s{level}_detect_indep_replicates.csv"
        stats_cols, _ = _read(src)
        convert_table(src, RESULTS / "experiments" / f"vertical_s{level}_replicates.csv",
                      [(c, DETECTIONS.get(c, c)) for c in stats_cols], values={"setting": SETTINGS})
        src = FROZEN / "paper" / f"zaxis_yaw_wI0_s{level}_detect_indep_summary.csv"
        header, _ = _read(src)
        convert_table(src, RESULTS / "experiments" / f"vertical_s{level}_summary.csv", [(c, c) for c in header],
                      values={"setting": SETTINGS, "statistic": {f"P({k})": f"P({v})" for k, v in DETECTIONS.items()}})


def convert_kay_tests():
    for name, new in (("kay_tests", "tests"), ("size_tests", "size_tests")):
        src = FROZEN / "paper" / f"zaxis_yaw_wI0_s25_detect_indep_{name}.csv"
        header, _ = _read(src)
        convert_table(src, RESULTS / "kay_tests" / f"vertical_s25_{new}.csv", [(c, c) for c in header])


ARTIFACTS = {"banks": lambda: [convert_bank(m) for m in IMPRECISION], "search": convert_search,
             "partition": convert_partition, "ablation": convert_ablation, "drift_form": convert_drift_form,
             "experiments": convert_experiments, "kay_tests": convert_kay_tests}


def main():
    for name in sys.argv[1:] or list(ARTIFACTS):
        ARTIFACTS[name]()


if __name__ == "__main__":
    main()
