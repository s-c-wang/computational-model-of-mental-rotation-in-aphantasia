"""
run.py -- reproduce the paper's results.

    python run.py quick              every table, report and figure, from the shipped intermediate results (minutes)
    python run.py full [--workers 8] everything from the shipped readout banks: the search, the partitions, the 1000
                                     experiments, the ablation, the drift form, and all that follows (about 10 h on
                                     8 cores; see REPRODUCE.md for each step's time)
    python run.py full --rebuild-banks   also rebuild the readout banks first (2 h more; see REPRODUCE.md on platforms)
    python run.py check              the quick run on a copy of results/, compared byte for byte with the shipped files

Steps that need Kay et al.'s data are skipped, with a note, when it is not in data/external/kay2024/ (see DATA.md).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KAY = ROOT / "data" / "external" / "kay2024" / "Shepard-Metzler Task Data.xlsx"

# (script, arguments, needs Kay et al.'s data, takes --workers)
QUICK = [("03_selection.py", [], True, False),
         ("04_partition.py", ["--report-only"], False, False),
         ("05_experiments.py", ["--reuse"], True, False),
         ("06_kay_tests.py", [], True, False),
         ("07_detection.py", [], True, False),
         ("08_rotation_stage_checks.py", [], True, False),
         ("09_ablation.py", ["--report-only"], False, False),
         ("10_drift_form.py", ["--report-only"], False, False),
         ("10_drift_form.py", ["--report-only", "--no-anchor"], False, False)]
FULL = [("02_search.py", [], False, True),
        ("03_selection.py", [], True, False),
        ("04_partition.py", [], False, True),
        ("05_experiments.py", [], True, True),
        ("06_kay_tests.py", [], True, False),
        ("07_detection.py", [], True, False),
        ("08_rotation_stage_checks.py", [], True, False),
        ("09_ablation.py", [], False, True),
        ("10_drift_form.py", [], False, True),
        ("10_drift_form.py", ["--no-anchor"], False, True)]
# the figures, then every number the preprint states checked against the results
FINAL = [("11_fig_kay_vs_model.py", [], True, False),
         ("12_fig_example_stimuli.py", [], False, False),
         ("13_fig_ridgeline.py", [], False, False),
         ("14_fig_d_prime.py", [], False, False),
         ("15_paper_numbers.py", [], False, False)]


def run(steps, workers):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    for script, args, needs_kay, parallel in steps:
        label = " ".join([script, *args])
        if needs_kay and not KAY.exists():
            print(f"--- skipped {label}: needs Kay et al.'s data (DATA.md)", flush=True)
            continue
        if parallel and workers:
            args = [*args, "--workers", str(workers)]
        print(f"--- {label}", flush=True)
        if subprocess.run([sys.executable, str(ROOT / "analyses" / script), *args], env=env).returncode:
            sys.exit(f"{script} failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("mode", choices=("quick", "full", "check"))
    ap.add_argument("--workers", type=int, default=None, help="processes for the simulations (default: all cores)")
    ap.add_argument("--rebuild-banks", action="store_true", help="full: rebuild the readout banks first")
    args = ap.parse_args()
    if args.mode == "check":
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        sys.exit(subprocess.run([sys.executable, str(ROOT / "tools" / "verify_rerun.py")], env=env).returncode)
    steps = QUICK if args.mode == "quick" else FULL
    if args.mode == "full" and args.rebuild_banks:
        steps = [("01_banks.py", ["--replace"], False, True)] + steps
    run(steps + FINAL, args.workers)


if __name__ == "__main__":
    main()
