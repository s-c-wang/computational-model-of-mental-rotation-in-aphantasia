"""
verify_rerun.py -- rerun the quick analyses (everything that does not simulate from scratch) on a copy of results/ and
check them:

  1. every table the rerun writes is byte-identical to the shipped one;
  2. records the release writes in a new form (the chosen settings, the rotation stage) hold the frozen values;
  3. every number in the release's reports equals the frozen report's, in order (wording and names changed).

Checks 2-3 need the frozen copies under their old names (results/z_axis_yaw, iso_yaw, paper); without them only check 1
runs.

    python tools/verify_rerun.py [--keep]          --keep leaves the rerun's folder for inspection
"""
import argparse
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FROZEN_DIRS = ("z_axis_yaw", "iso_yaw", "paper")
QUICK = [["03_selection.py"], ["04_partition.py", "--report-only"], ["05_experiments.py", "--reuse"],
         ["06_kay_tests.py"], ["07_detection.py"], ["08_rotation_stage_checks.py"], ["09_ablation.py", "--report-only"],
         ["10_drift_form.py", "--report-only"], ["10_drift_form.py", "--report-only", "--no-anchor"]]
NUMBER = re.compile(r"(?<![A-Za-z_\d.])[-+]?\d+(?:\.\d+)?")


def numbers(text):
    return [float(x) for x in NUMBER.findall(text)]


def lines_with(text, *needles):
    return "\n".join(line for line in text.splitlines() if all(n in line for n in needles))


def run_quick(out):
    env = {**os.environ, "MRMODEL_RESULTS": str(out), "PYTHONIOENCODING": "utf-8"}
    for args in QUICK:
        r = subprocess.run([sys.executable, str(ROOT / "analyses" / args[0]), *args[1:]], env=env,
                           capture_output=True, text=True, encoding="utf-8")
        status = "ok" if r.returncode == 0 else f"FAILED\n{r.stderr[-2000:]}"
        print(f"  ran {' '.join(args)}: {status}", flush=True)
        if r.returncode:
            sys.exit(1)


def compare_tables(out):
    """Check 1: files present in both trees are byte-identical."""
    bad = 0
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out)
        if p.is_dir() or rel.parts[0] in FROZEN_DIRS or not (RESULTS / rel).exists():
            continue
        same = filecmp.cmp(p, RESULTS / rel, shallow=False)
        bad += not same
        if not same or p.suffix == ".csv":
            print(f"  {'identical' if same else 'DIFFERENT'}  {rel}")
    return bad


def compare_numbers(label, new, old):
    a, b = numbers(new), numbers(old)
    ok = a == b
    print(f"  {'same numbers' if ok else 'NUMBERS DIFFER'}  {label} ({len(a)} numbers)")
    if not ok:
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(f"     first difference at number {i}: release {x} vs frozen {y}")
                break
        else:
            print(f"     lengths differ: release {len(a)} vs frozen {len(b)}")
    return not ok


def compare_frozen(out):
    """Checks 2 and 3."""
    F = RESULTS
    rd = lambda p: Path(p).read_text(encoding="utf-8")
    bad = 0
    # 2. the chosen settings and the rotation stage
    for level in (25, 30):
        new = json.loads(rd(out / "selection" / f"vertical_s{level}.json"))
        old = json.loads(rd(F / "z_axis_yaw" / "search_wI0_capb_ms" / f"operating_point_sigma{level}.json"))["picks"]["detect"]
        params = {"ability_mean": "g_state_mean", "ability_sd": "g_state_sd", "reliance_mean": "alpha_mean",
                  "reliance_sd": "alpha_sd", "unreliability_mean": "kappa_mean", "unreliability_sd": "kappa_sd"}
        asym = {"asym_rt_gap": "asym_rt_order", "asym_acc_gap": "asym_acc_order",
                "asym_minus_r_aph": "asym_corr_flip_aph", "asym_r_ctl": "asym_corr_flip_ctl"}
        ok = (new["setting"] == old["candidate_id"] and new["score"] == old["score"]
              and all(new["params"][k] == old["params"][v] for k, v in params.items())
              and all(new["asym"][k] == old["asymptotic"][asym.get(k, k)] for k in new["asym"])
              and new["check"] == old["verify_real_n"] and new["check_seeds"] == old["verify_seeds"])
        print(f"  {'same values' if ok else 'VALUES DIFFER'}  selection/vertical_s{level}.json (setting {new['setting']})")
        bad += not ok
        new = json.loads(rd(out / "experiments" / f"vertical_s{level}_rotation_stage.json"))
        old = json.loads(rd(F / "paper" / f"zaxis_yaw_wI0_s{level}_detect_indep_constants.json"))
        names = {"rho": "rho", "rho0": "rho0", "k0": "k", "k1": "k_angle", "acc_rmse": "acc_rmse", "s_psi": "sd_psi",
                 "s_phi": "sd_rate", "sigma_psi": "sd_base_eff", "sigma_phi": "sd_rate_eff"}
        c = new["rotation_stage"]
        ok = (all(c[k] == old["rotation_stage"][v] for k, v in names.items())
              and new["window_rt_sd_fitted"] == old["window_rt_sd_fitted"]
              and all(new["comparison_stage_group_means"][g] == old["model_raw_group_means"][g]
                      for g in ("aphantasia", "control")))
        print(f"  {'same values' if ok else 'VALUES DIFFER'}  experiments/vertical_s{level}_rotation_stage.json")
        bad += not ok
    # the selection table: the frozen scored pool, value for value (the release keeps the paper's rule's columns)
    import pandas as pd
    for level in (25, 30):
        new = pd.read_csv(out / "selection" / f"vertical_s{level}.csv")
        old = pd.read_csv(F / "z_axis_yaw" / "search_wI0_capb_ms" / f"selected_sigma{level}.csv")
        cols = {"setting": "candidate_id", "score": "score", "s_detection": "s_robust", "s_magnitude": "s_magnitude",
                "p_aph": "p_aph", "p_ctl": "p_ctl", "p_both": "p_both", "s_rt_gap": "s_b_gap", "s_b_aph": "s_b_aph",
                "s_b_ctl": "s_b_ctl", "s_acc_gap": "s_b_acc", "asym_rt_gap": "asym_rt_order",
                "asym_acc_gap": "asym_acc_order", "asym_minus_r_aph": "asym_corr_flip_aph",
                "asym_r_ctl": "asym_corr_flip_ctl", "asym_b_aph": "asym_b_aph", "asym_b_ctl": "asym_b_ctl",
                "asym_sd_rt_aph": "asym_sd_rt_aph", "asym_sd_rt_ctl": "asym_sd_rt_ctl", "p_all_signs": "p_joint_important",
                **params}
        ok = all((new[k].to_numpy() == old[v].to_numpy()).all() for k, v in cols.items())
        print(f"  {'same values' if ok else 'VALUES DIFFER'}  selection/vertical_s{level}.csv ({len(cols)} columns)")
        bad += not ok
    # 3. the reports
    pairs = [(f"partition/{m}_s{s}_report.txt", f"{d}/psp/psp_sigma{s}_wI0_report.txt")
             for m, d, levels in (("vertical", "z_axis_yaw", (25, 30)), ("random", "iso_yaw", (19, 24))) for s in levels]
    pairs += [(f"partition/vertical_s{s}_checks.txt", f"z_axis_yaw/psp/psp_sigma{s}_wI0_checks.txt") for s in (25, 30)]
    pairs += [("partition/random_s19_checks.txt", "iso_yaw/psp/psp_sigma19_wI0_checks.txt"),
              ("kay_tests/vertical_s25_report.txt", "paper/zaxis_yaw_wI0_s25_detect_indep_kay_tests.txt"),
              ("drift_form/vertical_s25.txt", "z_axis_yaw/psp/drift_form_sigma25_wI0.txt"),
              ("drift_form/vertical_s25_noanchor.txt", "z_axis_yaw/psp/drift_form_sigma25_wI0_noanchor.txt")]
    for new, old in pairs:
        text = rd(out / new)
        if new.endswith("_checks.txt"):            # the release adds item 4 (the settings without each correlation)
            text = text.split("\n4. ")[0]
        bad += compare_numbers(new, text, rd(F / old))
    after = lambda text: text.split("all four signs", 1)[1]           # the results, not the labels
    for (a, b), old in (((25, 19), "psp_sigma25_wI0_checks_vs_iso_yaw_s19_wI0.txt"),
                        ((30, 24), "psp_sigma30_wI0_checks_vs_iso_yaw_s24_wI0.txt")):
        bad += compare_numbers(f"partition/vertical_s{a}_vs_random_s{b}.txt",
                               after(rd(out / f"partition/vertical_s{a}_vs_random_s{b}.txt")),
                               after(lines_with(rd(F / "z_axis_yaw" / "psp" / old), "4. Against")))
    det = rd(out / "detection" / "vertical_s25.txt")
    old = rd(F / "paper" / "cosignificance_zaxis_yaw_wI0_s25_detect_indep.txt")
    bad += compare_numbers("detection/vertical_s25.txt", lines_with(det, "alpha "), lines_with(old, "alpha ", "main model"))
    chk = rd(out / "rotation_stage_checks" / "vertical_s25.txt")
    acc = rd(F / "paper" / "zaxis_yaw_wI0_s25_detect_indep_accuracy_models.txt").split("== angle_correction_const")[1]
    new1 = "\n".join(re.sub(r", mean [\d.]+", "", l) for l in lines_with(chk, "median |change|").splitlines())
    bad += compare_numbers("rotation_stage_checks: the error factor", new1, lines_with(acc, "vs the comparison stage"))
    spd = rd(F / "paper" / "zaxis_yaw_wI0_s25_detect_indep_speed_scaling.txt")
    bad += compare_numbers("rotation_stage_checks: Kay's r(RT0, slope)", lines_with(chk, "n = "),
                           lines_with(spd, "Kay ", "n = "))
    bad += compare_numbers("rotation_stage_checks: trial-to-trial", lines_with(chk, "x: +"),
                           re.sub(r"correct trials in window [\d.]+;  ", "", lines_with(spd, "x: +")))
    abl = rd(out / "ablation" / "vertical_s25.txt")
    old = rd(F / "z_axis_yaw" / "psp" / "knockout_space_sigma25_wI0.txt")
    old_held = "\n".join(l for l in old.splitlines() if "not held" not in l and ("full model" in l or "held" in l))
    rows = "\n".join(l for l in abl.splitlines() if l.startswith("   "))
    bad += compare_numbers("ablation/vertical_s25.txt", rows, old_held)
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    out = Path(tempfile.mkdtemp(prefix="mrmodel_rerun_"))
    print(f"copying results/ (release layout) to {out}", flush=True)
    for p in RESULTS.iterdir():
        if p.is_dir() and p.name not in FROZEN_DIRS:
            shutil.copytree(p, out / p.name)
    run_quick(out)
    print("1. tables written by the rerun against the shipped ones:")
    bad = compare_tables(out)
    if all((RESULTS / d).exists() for d in FROZEN_DIRS):
        print("2-3. records and reports against the frozen ones:")
        bad += compare_frozen(out)
    print(f"\n{'ALL CHECKS PASS' if not bad else f'{bad} CHECKS FAIL'}")
    if args.keep:
        print(f"rerun kept in {out}")
    else:
        shutil.rmtree(out)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
