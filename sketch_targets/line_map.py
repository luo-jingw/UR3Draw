"""Line map of a target: an XDoG line mask and its one-pixel skeleton, for tracing contour lines.

`LineMap(settings).compute(target)` works on the lightness I = 1 - darkness of the target:

    D = G(sigma_px) * I - tau G(k sigma_px) * I    (difference of Gaussians, `scipy.ndimage.gaussian_filter`, border
                                                    mode "nearest")
    mask = D < epsilon                             (the hard-threshold limit of the XDoG soft threshold
                                                    1 + tanh(phi (D - epsilon)), phi -> infinity)

A step edge of lightness contrast c gives a negative band of D on its dark side, about 0.11 c deep for k = 1.6 and
tau = 1, independent of sigma_px; `epsilon` (<= 0) therefore sets the weakest edge contrast that becomes a line,
about |epsilon| / 0.11. Flat regions give D = (1 - tau) I >= 0 and never become lines; tau < 1 adds (1 - tau) I to D,
which raises the contrast a line needs in light regions. Mask components (8-connected) of fewer than
`min_component_px` pixels are removed; the rest is thinned with `skimage.morphology.skeletonize`.

Lines lie on the dark side of each edge, about one `sigma_px` from it, on the image's pixel grid: row 0 at the top,
column 0 at the left, as `TargetImage`.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from sketch_targets.target_image import TargetImage

EIGHT_CONNECTED: np.ndarray = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class LineMapSettings:
    sigma_px: float = 1.0        # inner Gaussian, px
    k: float = 1.6               # outer sigma / inner sigma
    tau: float = 1.0             # weight of the outer Gaussian
    epsilon: float = -0.01       # threshold on D; a pixel is a line pixel where D < epsilon
    min_component_px: int = 20   # mask components smaller than this are removed


@dataclass(frozen=True)
class LineMapResult:
    mask: np.ndarray       # (H, W) bool, line pixels after small-component removal
    skeleton: np.ndarray   # (H, W) bool, one-pixel skeleton of the mask


class LineMap:
    def __init__(self, settings: LineMapSettings) -> None:
        if settings.epsilon > 0.0:
            raise ValueError("epsilon must be <= 0, otherwise flat dark regions become line pixels")
        self.settings = settings

    def response(self, target: TargetImage) -> np.ndarray:
        """(H, W) float64 difference of Gaussians D of the target's lightness."""
        s = self.settings
        lightness = 1.0 - target.darkness.astype(np.float64)
        inner = ndimage.gaussian_filter(lightness, s.sigma_px, mode="nearest")
        outer = ndimage.gaussian_filter(lightness, s.k * s.sigma_px, mode="nearest")
        return inner - s.tau * outer

    def compute(self, target: TargetImage) -> LineMapResult:
        s = self.settings
        mask = self.response(target) < s.epsilon
        labels, count = ndimage.label(mask, structure=EIGHT_CONNECTED)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        keep = sizes >= s.min_component_px
        keep[0] = False
        mask = keep[labels]
        return LineMapResult(mask=mask, skeleton=skeletonize(mask))
