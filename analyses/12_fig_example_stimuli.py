"""
12_fig_example_stimuli.py -- the paper's example stimuli (Stimuli): figure gk_02 and its mirror image, as shown to
participants, 500 x 500 px (seconds).

These are display images, not the model's readouts (which use 160 px, banks.py): the same figure, camera and light,
with each image's brightness scaled so its brightest pixel is 0.95, and the cube edges drawn as anti-aliased lines
1.1 px wide. Writes figures/gk_02_canon.png and figures/gk_02_mirror_pos_0.png.

    python analyses/12_fig_example_stimuli.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import numpy as np  # noqa: E402

from mrmodel import stimuli  # noqa: E402
from mrmodel.paths import FIGURES  # noqa: E402
from mrmodel.readouts import rotation_z  # noqa: E402
from mrmodel.render import render  # noqa: E402

SIZE, PEAK, EDGE_WIDTH = 500, 0.95, 1.1


def display_image(figure):
    """The figure as a display image: anti-aliased edges, brightness scaled so the brightest pixel is PEAK."""
    img = render(figure.centers, figure.pose, size=SIZE, edge_width=EDGE_WIDTH, **figure.render_opts)
    m = img.max()
    if m > 1e-6:
        img = img / m
    return img * PEAK


def main():
    original, mirror = stimuli.load_library()["gk_02"]
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, fig in (("gk_02_canon", original), ("gk_02_mirror_pos_0", mirror.posed(rotation_z(0) @ mirror.pose))):
        mpimg.imsave(FIGURES / f"{name}.png", np.asarray(display_image(fig), float), cmap="gray", vmin=0.0, vmax=1.0)
        print(f"wrote {FIGURES / name}.png")


if __name__ == "__main__":
    main()
