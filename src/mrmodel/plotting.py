"""plotting.py -- shared figure set-up: vector PDFs with embedded TrueType fonts (editable text), byte-identical from
run to run (their timestamps fixed at the results' freeze, 2026-11-17), in the paper's typeface, Arial, or a free
substitute where Arial is not installed (the figure then differs in typeface only)."""
import os

import matplotlib

PAPER_FONT = "Arial"
SUBSTITUTES = ("Liberation Sans", "Helvetica", "DejaVu Sans")
FREEZE_EPOCH = "1794873600"          # 2026-11-17 00:00 UTC: the PDFs' creation date and embedded fonts' timestamps


def reproducible():
    """PDFs with embedded TrueType fonts and fixed timestamps (matplotlib and fontTools read SOURCE_DATE_EPOCH)."""
    os.environ.setdefault("SOURCE_DATE_EPOCH", FREEZE_EPOCH)
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42


def setup(font=PAPER_FONT, mathtext=True):
    """reproducible() and the paper's typeface for all text, $math$ included; returns the typeface used."""
    reproducible()
    from matplotlib import font_manager
    for name in (font, *SUBSTITUTES):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            break
        except ValueError:
            continue
    if name != font:
        print(f"(font {font!r} is not installed; using {name!r}: the figure differs from the paper's in typeface)")
    matplotlib.rcParams["font.family"] = name
    if mathtext:
        matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": name, "mathtext.it": f"{name}:italic",
                                    "mathtext.bf": f"{name}:bold"})
    return name
