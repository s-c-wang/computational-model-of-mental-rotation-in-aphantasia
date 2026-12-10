"""
The figure set. 42 of Ganis & Kievit's 48 figures are used (stimuli.py gives the reasons for the other six). The
reasons that are about the figures' shapes are checked here: exactly gk_19, gk_20, gk_29 and gk_47 can be rotated to
match their own mirror image, and every used figure's partner is its mirror image and not the figure itself. The
search is over the 24 rotations of the cube, which is complete: a rotation that maps one cube figure onto another maps
cube centers to cube centers. (The reasons for gk_17 and gk_25 are about G&K's pictures, which these tests do not
check.)
"""
import itertools

import numpy as np
import pytest

from mrmodel import stimuli


def _rotations():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3), int)
            for i, (j, s) in enumerate(zip(perm, signs)):
                R[i, j] = s
            if round(np.linalg.det(R)) == 1:
                out.append(R)
    return out


ROTATIONS = _rotations()
REFLECT = np.array([-1, 1, 1])
LIB = stimuli.load_library()


def _canonical(cells):
    c = np.rint(np.asarray(cells, float)).astype(int)
    return tuple(sorted(map(tuple, c - c.min(axis=0))))


def congruent(a, b):
    """Some rotation and shift (no reflection) maps the cubes at `a` onto the cubes at `b` (as sets)."""
    target = _canonical(b)
    return any(_canonical(np.asarray(a, float) @ R.T) == target for R in ROTATIONS)


def test_figure_set():
    assert len(ROTATIONS) == 24
    assert len(LIB) == 48
    assert stimuli.excluded_ids() == {"gk_17", "gk_19", "gk_20", "gk_25", "gk_29", "gk_47"}
    assert len(stimuli.usable_ids()) == 42


def test_exactly_four_figures_can_be_rotated_to_match_their_mirror_image():
    matching = {f for f, (orig, _) in LIB.items() if congruent(orig.centers * REFLECT, orig.centers)}
    assert matching == {"gk_19", "gk_20", "gk_29", "gk_47"}


@pytest.mark.parametrize("fid", stimuli.usable_ids())
def test_partner_is_the_mirror_image(fid):
    orig, partner = LIB[fid]
    assert congruent(orig.centers * REFLECT, partner.centers)
    assert not congruent(orig.centers, partner.centers)
