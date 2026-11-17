"""
Write the golden files: run the regression probes (probes.py) on the frozen code that produced the November 2026
preprint (git tag preprint-2026-11 in the original repository).

    python tests/regression/probes_freeze.py <path to the frozen repository's scripts/ folder> [probe ...]

The script refuses to run unless scripts/ is identical to the tag. It never replaces a golden file: an existing file
is compared with the new result and reported as identical or DIFFERENT (delete it first to write it again).
"""
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"
TAG = "preprint-2026-11"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    scripts = Path(sys.argv[1]).resolve()
    if subprocess.run(["git", "-C", str(scripts.parent), "diff", "--quiet", TAG, "--", "scripts"]).returncode != 0:
        sys.exit(f"{scripts} differs from tag {TAG}; golden probes must come from the frozen code")
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(scripts))
    os.chdir(scripts)
    import probes
    names = sys.argv[2:] or list(probes.PROBES)
    unknown = [n for n in names if n not in probes.PROBES]
    if unknown:
        sys.exit(f"unknown probes {unknown}; choose from {list(probes.PROBES)}")
    m = SimpleNamespace(**{n: importlib.import_module(n) for n in probes.MODULES})
    GOLDEN.mkdir(parents=True, exist_ok=True)
    different = []
    for name in names:
        text = json.dumps(probes.plain(probes.PROBES[name](m)), indent=1, allow_nan=True)
        path = GOLDEN / f"{name}.json"
        if not path.exists():
            path.write_text(text, encoding="utf-8")
            print(f"golden/{name}.json written", flush=True)
        elif path.read_text(encoding="utf-8") == text:
            print(f"golden/{name}.json identical", flush=True)
        else:
            different.append(name)
            print(f"golden/{name}.json DIFFERENT (kept the existing file)", flush=True)
    if different:
        sys.exit(f"{len(different)} probes differ from their golden files: {different}")


if __name__ == "__main__":
    main()
