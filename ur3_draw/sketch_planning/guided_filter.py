"""Edge-preserving smoothing: the guided filter (He, Sun and Tang 2013).

`GuidedFilter.smooth(image, guide, radius_px, eps)` -> (H, W) float64: with box means M over windows of side
2 round(radius_px) + 1 (`scipy.ndimage.uniform_filter`, border "nearest"),
    a = (M(guide image) - M(guide) M(image)) / (M(guide^2) - M(guide)^2 + eps),   b = M(image) - a M(guide),
    out = M(a) guide + M(b).
Where the guide varies less than sqrt(eps) inside a window the output is the window mean of the image; across a guide
edge stronger than that, image values of the two sides are not mixed. With the image as its own guide it is an
edge-preserving blur. A radius below 0.5 px returns the image.
"""

import numpy as np
from scipy.ndimage import uniform_filter


class GuidedFilter:
    @staticmethod
    def smooth(image: np.ndarray, guide: np.ndarray, radius_px: float, eps: float) -> np.ndarray:
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        p = np.asarray(image, dtype=np.float64)
        g = np.asarray(guide, dtype=np.float64)
        if p.shape != g.shape:
            raise ValueError(f"image {p.shape} and guide {g.shape} differ")
        size = 2 * int(round(radius_px)) + 1
        if size <= 1:
            return p.copy()
        mean_g = uniform_filter(g, size, mode="nearest")
        mean_p = uniform_filter(p, size, mode="nearest")
        cov = uniform_filter(g * p, size, mode="nearest") - mean_g * mean_p
        var = uniform_filter(g * g, size, mode="nearest") - mean_g * mean_g
        a = cov / (var + eps)
        b = mean_p - a * mean_g
        return uniform_filter(a, size, mode="nearest") * g + uniform_filter(b, size, mode="nearest")
