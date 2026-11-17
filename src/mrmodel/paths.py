"""Where the repository keeps its data, results and figures. MRMODEL_RESULTS and MRMODEL_FIGURES point the analyses at
other folders (used to check that a rerun reproduces the shipped results)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # src/mrmodel/paths.py -> the repository
DATA = ROOT / "data"
RESULTS = Path(os.environ.get("MRMODEL_RESULTS", ROOT / "results"))
FIGURES = Path(os.environ.get("MRMODEL_FIGURES", ROOT / "figures"))
