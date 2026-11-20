"""Alignment of a source ink mask onto a destination ink mask: a global moment map, then a smooth deformation.

Both masks are `size` x `size` rasters of the em box (`RingRasterizer` pixel convention). The result is a
`DeformationField` f from the source em box to the destination em box.

1. Global map: the source's ink centroid and per-axis standard deviation are matched to the destination's,
   f(p) = c_destination + (s_destination / s_source) * (p - c_source).
2. Deformation: the field's coefficients minimise, level by level (coarse to fine),
       E = sum_p (B(Dst)(f(p)) - B(Src)(p))^2 / |Src| + smoothness * sum |coeff_node - coeff_neighbour|^2
           + magnitude * sum coeff^2,
   over the source pixel centres p, with Src, Dst the masks, B a Gaussian blur of `blur_px` pixels, |Src| the source
   ink pixel count and the regularisers summed over both displacement components. Because the sum runs over the
   source grid, every source ink pixel that lands off the destination ink adds to E. Each level starts from the
   previous level's field projected onto its node grid (least squares on the pixel grid) and runs L-BFGS with the
   analytic gradient.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize

from glyph_sources.deformation_field import DeformationField


@dataclass(frozen=True)
class AlignmentLevel:
    blur_px: float      # Gaussian sigma applied to both masks, registration pixels
    grid: int           # node grid side G, >= 2
    iterations: int     # L-BFGS iteration limit


@dataclass(frozen=True)
class AlignerConfig:
    size: int                           # registration raster side, pixels
    levels: tuple[AlignmentLevel, ...]
    smoothness: float                   # weight of squared differences between neighbouring node coefficients
    magnitude: float                    # weight of squared node coefficients


class FreeFormAligner:
    def __init__(self, config: AlignerConfig) -> None:
        if len(config.levels) == 0:
            raise ValueError("at least one alignment level is required")
        self.config = config
        self._centres = (np.arange(config.size, dtype=float) + 0.5) / config.size

    def fit(self, source_mask: np.ndarray, destination_mask: np.ndarray) -> DeformationField:
        c_source, s_source = self._moments(source_mask)
        c_destination, s_destination = self._moments(destination_mask)
        grid = self.config.levels[0].grid
        field = DeformationField(source_centre=c_source, destination_centre=c_destination,
                                 scale=s_destination / s_source, coeff=np.zeros((2, grid, grid)))
        ink = float(source_mask.sum())
        for level in self.config.levels:
            field = self._refit_grid(field, level.grid)
            field = self._optimise(field, source_mask, destination_mask, ink, level)
        return field

    def _moments(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = np.nonzero(mask)
        if len(rows) == 0:
            raise ValueError("cannot align an empty mask")
        x, y = self._centres[cols], self._centres[rows]
        return np.array([x.mean(), y.mean()]), np.array([x.std(), y.std()])

    def _refit_grid(self, field: DeformationField, grid: int) -> DeformationField:
        if field.grid == grid:
            return field
        old = DeformationField.basis(self._centres, field.grid)
        new_pinv = np.linalg.pinv(DeformationField.basis(self._centres, grid))
        coeff = np.stack([new_pinv @ (old @ field.coeff[k] @ old.T) @ new_pinv.T for k in range(2)])
        return DeformationField(field.source_centre, field.destination_centre, field.scale, coeff)

    def _optimise(self, field: DeformationField, source_mask: np.ndarray, destination_mask: np.ndarray, ink: float,
                  level: AlignmentLevel) -> DeformationField:
        size = self.config.size
        source_blur = gaussian_filter(source_mask.astype(float), level.blur_px)
        destination_blur = gaussian_filter(destination_mask.astype(float), level.blur_px)
        grad_rows, grad_cols = np.gradient(destination_blur)
        phi = DeformationField.basis(self._centres, level.grid)
        base_x = field.destination_centre[0] + field.scale[0] * (self._centres[None, :] - field.source_centre[0])
        base_y = field.destination_centre[1] + field.scale[1] * (self._centres[:, None] - field.source_centre[1])
        grid = level.grid
        smoothness, magnitude = self.config.smoothness, self.config.magnitude

        def energy(x: np.ndarray) -> tuple[float, np.ndarray]:
            coeff = x.reshape(2, grid, grid)
            fx = base_x + phi @ coeff[0] @ phi.T
            fy = base_y + phi @ coeff[1] @ phi.T
            coords = np.stack([fy * size - 0.5, fx * size - 0.5])
            warped = map_coordinates(destination_blur, coords, order=1, mode="constant", cval=0.0, prefilter=False)
            residual = warped - source_blur
            # d warped / d f in em units: pixel gradient times pixels per em.
            gx = map_coordinates(grad_cols, coords, order=1, mode="constant", cval=0.0, prefilter=False) * size
            gy = map_coordinates(grad_rows, coords, order=1, mode="constant", cval=0.0, prefilter=False) * size
            data = float(np.sum(residual ** 2)) / ink
            weight = 2.0 * residual / ink
            grad = np.stack([phi.T @ (weight * gx) @ phi, phi.T @ (weight * gy) @ phi])
            d_rows = np.diff(coeff, axis=1)
            d_cols = np.diff(coeff, axis=2)
            reg = smoothness * float(np.sum(d_rows ** 2) + np.sum(d_cols ** 2)) + magnitude * float(np.sum(coeff ** 2))
            g_smooth = np.zeros_like(coeff)
            g_smooth[:, 1:, :] += 2.0 * d_rows
            g_smooth[:, :-1, :] -= 2.0 * d_rows
            g_smooth[:, :, 1:] += 2.0 * d_cols
            g_smooth[:, :, :-1] -= 2.0 * d_cols
            grad = grad + smoothness * g_smooth + 2.0 * magnitude * coeff
            return data + reg, grad.ravel()

        result = minimize(energy, field.coeff.ravel(), jac=True, method="L-BFGS-B",
                          options={"maxiter": level.iterations})
        return DeformationField(field.source_centre, field.destination_centre, field.scale,
                                result.x.reshape(2, grid, grid))
