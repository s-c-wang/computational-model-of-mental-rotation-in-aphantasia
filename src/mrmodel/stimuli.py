"""
stimuli.py -- the Ganis & Kievit (2015) cube figures: the library, which figures are used, and a posed figure.

The library (data/stimuli/gk_stimuli.json) is our reconstruction of G&K's figures. Each record gives the cubes per
arm and each arm's heading (a signed axis); consecutive arms share their joint cube. The 'different' partner is the
figure reflected across one axis (`mirror_axis`, x by default), or an explicitly listed figure (`reversed`).

A figure is used only if its partner is G&K's own foil and meets Shepard & Metzler's (1971) criteria for mirror
pairs: a true enantiomorph, and no figure congruent to its own mirror image. Six of the 48 fail (their `excluded`
tags give the reason, the library's notes the evidence; tests/test_stimuli.py checks the achirality claims),
leaving 42.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .paths import DATA
from .render import render

LIBRARY = DATA / "stimuli" / "gk_stimuli.json"

# Presets the library names: camera (elevation, azimuth) in degrees, and lighting (render.render's arguments).
VIEWS = {"gk1": (17, -107), "gk2": (20, -70), "gk3": (20, -120), "gk11": (17, -116)}
LIGHTS = {
    "gk1": {"light": (-0.3, -0.6, 0.47), "ambient": 0.2, "diffuse": 1.0, "cast_shadow": True, "shadow_strength": 0.5},
    "gk2": {"light": (0.27, -0.6, 0.42), "ambient": 0.2, "diffuse": 1.0, "cast_shadow": True, "shadow_strength": 0.5},
    "gk3": {"light": (-0.5, -0.6, 0.47), "ambient": 0.2, "diffuse": 1.0, "cast_shadow": True, "shadow_strength": 0.5},
}
_AXES = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}
_REFLECTIONS = {"x": [-1, 1, 1], "y": [1, -1, 1], "z": [1, 1, -1]}


@dataclass
class Figure:
    """A cube figure: its cubes' centres in its own frame, an orientation, and how to render it."""
    centers: np.ndarray
    pose: np.ndarray = None             # 3x3 rotation; None = the identity
    render_opts: dict = None            # camera, light and framing for render.render

    def __post_init__(self):
        self.centers = np.asarray(self.centers, float)
        self.pose = np.eye(3) if self.pose is None else np.asarray(self.pose, float)
        self.render_opts = {} if self.render_opts is None else dict(self.render_opts)

    @property
    def points(self):
        """The posed cube centres: what f_spatial compares."""
        return self.centers @ self.pose.T

    def posed(self, pose):
        """The same figure at another orientation."""
        return Figure(self.centers, pose, self.render_opts)

    def mirrored(self, axis):
        """The figure reflected across `axis` (its enantiomorph); cube i stays cube i."""
        return Figure(self.centers * np.array(_REFLECTIONS[axis], float), self.pose, self.render_opts)

    def image(self, size):
        """The rendered figure, (size x size): what f_visual compares."""
        return render(self.centers, self.pose, size=size, **self.render_opts)


def _heading(d):
    """A signed axis ('x', '-y', '+z') as an integer step."""
    s = d.strip().lower()
    return np.array(_AXES[s.lstrip("+-")]) * (-1 if s[:1] == "-" else 1)


def ganis_kievit(arms, directions):
    """A figure built as a chain of straight arms: arms[i] cubes heading directions[i], consecutive arms sharing their
    joint cube (so the figure has sum(arms) - len(arms) + 1 cubes)."""
    if len(directions) != len(arms):
        raise ValueError(f"need one direction per arm: {len(directions)} directions, {len(arms)} arms")
    cur = np.array([0, 0, 0]); cells = [cur.copy()]; occupied = {(0, 0, 0)}
    for i, (n, d) in enumerate(zip(arms, map(_heading, directions))):
        for _ in range(n - 1):
            cur = cur + d
            if tuple(cur) in occupied:
                raise ValueError(f"arm {i} overlaps an existing cube at {tuple(cur)}")
            occupied.add(tuple(cur)); cells.append(cur.copy())
    return Figure(np.array(cells, float))


def _sphere_radius(centers):
    """The radius of the smallest sphere about the centroid that holds every cube corner (rotation-invariant), used to
    frame the figure."""
    centers = np.asarray(centers, float)
    ctr = centers.mean(0)
    off = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)])
    verts = (centers[:, None, :] + off[None, :, :]).reshape(-1, 3)
    return float(np.linalg.norm(verts - ctr, axis=1).max())


def _render_opts(names):
    """Preset names {'view': ..., 'light': ...} -> render.render's arguments."""
    v = VIEWS[names["view"]]
    return {"elev": v[0], "azim": v[1], "roll": 0, **LIGHTS[names["light"]]}


def _records(path):
    return [r for r in json.loads(Path(path).read_text(encoding="utf-8"))["pairs"] if r]


def excluded_ids(path=LIBRARY):
    """The figures that are not used: those with an `excluded` tag in the library."""
    return {r["id"] for r in _records(path) if r.get("excluded")}


def usable_ids(path=LIBRARY):
    """The 42 figures the model uses, sorted."""
    bad = excluded_ids(path)
    return sorted(r["id"] for r in _records(path) if r["id"].startswith("gk_") and r["id"] not in bad)


def load_library(path=LIBRARY):
    """Every G&K figure in the library -> {id: (original, mirror)}, each with its render presets and scale. Presets:
    the library's default block, overridden by a record's own `render` block."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    base = dict(data.get("render", {}))
    lib = {}
    for rec in data["pairs"]:
        if not rec or not rec["id"].startswith("gk_"):
            continue
        orig = ganis_kievit(rec["arms"], rec["original"])
        orig.render_opts = {**_render_opts({**base, **rec.get("render", {})}),
                            "world_radius": _sphere_radius(orig.centers)}
        if "reversed" in rec:                          # an explicit partner (its mirror is not a plain reflection)
            mirr = ganis_kievit(rec["arms"], rec["reversed"])
            mirr.render_opts = dict(orig.render_opts)
        else:
            mirr = orig.mirrored(rec.get("mirror_axis", "x"))
        lib[rec["id"]] = (orig, mirr)
    return lib
