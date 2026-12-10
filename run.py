"""
run.py -- reproduce the paper's results.

    python run.py quick              every table, report and figure, from the shipped intermediate results (minutes)
    python run.py full [--workers 8] everything from the shipped readout banks: the search, the partitions, the 1000
                                     experiments, the ablation, the drift form, and all that follows (about a day on
                                     8 cores)
    python run.py full --out DIR     the same, written to DIR/results and DIR/figures (the shipped readout banks are
                                     copied in) instead of over the shipped results; then compare the two with
                                     python tools/verify_rerun.py --compare DIR/results
    python run.py full --rebuild-banks   also rebuild the readout banks first (2 h more; on another computer the
                                         rendering can differ slightly, which is why the banks are shipped)
    python run.py check [--rtol R]   the quick run on a copy of results/, compared byte for byte with the shipped files
                                     (on another computer, --rtol 1e-9 accepts last-digit differences)

Steps that need Kay et al.'s data are skipped, with a note, when it is not in data/external/kay2024/ (see DATA.md).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KAY = ROOT / "data" / "external" / "kay2024" / "Shepard-Metzler Task Data.xlsx"

# (script, arguments, needs Kay et al.'s data, takes --workers)
QUICK = [("02_search.py", ["--report-only"], False, False),
         ("03_selection.py", [], True, False),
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
# the figures, then the check of every number the paper states against the results
FINAL = [("11_fig_kay_vs_model.py", [], True, False),
         ("12_fig_example_stimuli.py", [], False, False),
         ("13_fig_ridgeline.py", [], False, False),
         ("14_fig_d_prime.py", [], False, False),
         ("15_paper_numbers.py", [], False, False)]


def run(steps, workers, extra_env=None):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg", **(extra_env or {})}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    for script, args, needs_kay, parallel in steps:
        label = " ".join([script, *args])
        if needs_kay and not KAY.exists():
            print(f"--- skipped {label}: needs Kay et al.'s data (DATA.md)", flush=True)
            continue
        if parallel and workers:
            args = [*args, "--workers", str(workers)]
        print(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}  {label}", flush=True)
        if subprocess.run([sys.executable, str(ROOT / "analyses" / script), *args], env=env).returncode:
            sys.exit(f"{script} failed")
    print(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}  done", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("mode", choices=("quick", "full", "check"))
    ap.add_argument("--workers", type=int, default=None, help="processes for the simulations (default: all cores)")
    ap.add_argument("--rebuild-banks", action="store_true", help="full: rebuild the readout banks first")
    ap.add_argument("--out", type=Path, help="full: write DIR/results and DIR/figures instead of results/ and figures/")
    ap.add_argument("--rtol", type=float, default=None, help="check: accept numbers that differ by up to "
                                                              "rtol * (1 + |value|)")
    args = ap.parse_args()
    if args.mode == "check":
        path = os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))
        env = {**os.environ, "PYTHONPATH": path}
        rtol = ["--rtol", str(args.rtol)] if args.rtol is not None else []
        sys.exit(subprocess.run([sys.executable, str(ROOT / "tools" / "verify_rerun.py"), *rtol], env=env).returncode)
    if args.out and args.mode != "full":
        sys.exit("--out goes with the full run")
    steps = QUICK if args.mode == "quick" else FULL
    if args.mode == "full" and args.rebuild_banks:
        steps = [("01_banks.py", ["--replace"], False, True)] + steps
    extra_env = None
    if args.out:
        out = args.out.resolve()
        extra_env = {"MRMODEL_RESULTS": str(out / "results"), "MRMODEL_FIGURES": str(out / "figures")}
        if not args.rebuild_banks:
            shutil.copytree(ROOT / "results" / "banks", out / "results" / "banks", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("rebuilt"))
        print(f"writing the results to {out / 'results'} and the figures to {out / 'figures'}", flush=True)
    run(steps + FINAL, args.workers, extra_env)


if __name__ == "__main__":
    main()
