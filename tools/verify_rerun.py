"""
verify_rerun.py -- check that a rerun reproduces the shipped results.

    python tools/verify_rerun.py [--keep]        rerun the quick steps (everything that does not simulate from scratch)
                                                 on a copy of results/, and compare every file they write with the
                                                 shipped one (run.py check)
    python tools/verify_rerun.py --compare DIR   compare a whole results folder made elsewhere with the shipped results,
                                                 e.g. DIR/results after python run.py full --out DIR: every shipped
                                                 file must be there, and equal

Files are compared byte for byte. On a machine other than the one that produced the results, correlations and p-values
can differ in their last bits; --rtol 1e-9 then compares CSV, JSON and NPZ files value for value and
accepts such differences (|a - b| <= rtol * (1 + |b|)). Text reports must still be identical. Steps that need Kay et
al.'s data are skipped, with a note, when the data are not in place (DATA.md).

The first version's checks against the frozen code behind the November 2026 preprint are in git tag v1-nov2026.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
from run import KAY, QUICK  # noqa: E402  (the quick steps, as run.py runs them)

# local folders that are not part of the release (.gitignore): copies of the first version's frozen results, a rebuild
# of the readout banks
LOCAL_ONLY = ("z_axis_yaw", "iso_yaw", "paper", "rebuilt")
COPIED = 86400.0            # the modification time given to the copied results, so that what a rerun writes stands out


def shipped_files():
    """Every file of the shipped results, relative to results/."""
    return sorted(p.relative_to(RESULTS) for p in RESULTS.rglob("*")
                  if p.is_file() and not set(p.relative_to(RESULTS).parts) & set(LOCAL_ONLY))


def run_quick(out):
    env = {**os.environ, "MRMODEL_RESULTS": str(out), "PYTHONIOENCODING": "utf-8"}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    for script, args, needs_kay, _ in QUICK:
        label = " ".join([script, *args])
        if needs_kay and not KAY.exists():
            print(f"  skipped {label}: needs Kay et al.'s data (DATA.md)", flush=True)
            continue
        r = subprocess.run([sys.executable, str(ROOT / "analyses" / script), *args], env=env,
                           capture_output=True, text=True, encoding="utf-8")
        status = "ok" if r.returncode == 0 else f"FAILED\n{r.stderr[-2000:]}"
        print(f"  ran {label}: {status}", flush=True)
        if r.returncode:
            sys.exit(1)


def compare(out, require_all, rtol=0.0, written_only=False):
    """Each shipped file against its copy in `out`: byte-identical, or with rtol > 0 equal to rtol. With written_only,
    only the files the rerun wrote (the rest are its inputs, copied unchanged); with require_all, a missing copy fails
    too."""
    from mrmodel.compare import files_close
    bad = missing = inputs = 0
    for rel in shipped_files():
        new = out / rel
        if not new.exists():
            missing += 1
            if require_all:
                print(f"  MISSING    {rel}")
            continue
        if written_only and new.stat().st_mtime <= COPIED:
            inputs += 1
            continue
        same, diff = files_close(new, RESULTS / rel, rtol)
        bad += not same
        label = "identical" if diff == 0 else f"equal to rtol (largest difference {diff:.1e})"
        print(f"  {label if same else 'DIFFERENT'}  {rel}")
    if inputs:
        print(f"  ({inputs} files are the rerun's inputs, copied unchanged, and are not compared)")
    extra = sorted(p.relative_to(out) for p in out.rglob("*")
                   if p.is_file() and not (RESULTS / p.relative_to(out)).exists())
    for rel in extra:
        print(f"  (not shipped) {rel}")
    return bad + (missing if require_all else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--keep", action="store_true", help="keep the quick rerun's folder for inspection")
    ap.add_argument("--compare", type=Path, help="a results folder to compare with the shipped one")
    ap.add_argument("--rtol", type=float, default=0.0,
                    help="accept numbers that differ by up to rtol * (1 + |value|), for another machine (default: 0, "
                         "byte-identical files)")
    args = ap.parse_args()
    if args.compare:
        print(f"every shipped file against {args.compare}:")
        bad = compare(args.compare, require_all=True, rtol=args.rtol)
    else:
        out = Path(tempfile.mkdtemp(prefix="mrmodel_rerun_"))
        print(f"copying results/ to {out}", flush=True)
        for p in RESULTS.iterdir():
            if p.is_dir() and p.name not in LOCAL_ONLY:
                shutil.copytree(p, out / p.name, ignore=shutil.ignore_patterns(*LOCAL_ONLY))
        for p in out.rglob("*"):
            if p.is_file():
                os.utime(p, (COPIED, COPIED))
        run_quick(out)
        print("every file the rerun wrote against the shipped one:")
        bad = compare(out, require_all=False, rtol=args.rtol, written_only=True)
        if args.keep:
            print(f"rerun kept in {out}")
        else:
            shutil.rmtree(out)
    ok = "ALL FILES IDENTICAL" if args.rtol == 0 else f"ALL FILES EQUAL TO RTOL {args.rtol:g}"
    print(f"\n{ok if not bad else f'{bad} FILES DIFFER OR ARE MISSING'}")
    if bad and args.rtol == 0:
        print("(On a computer other than the one that produced the results, correlations and p-values can differ in "
              "their last digits; --rtol 1e-9 accepts such differences.)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
