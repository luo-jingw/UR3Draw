"""Smooth map from one glyph's em box (source) to another's (destination).

f(p) = c_destination + scale * (p - c_source) + D(p), with p a source em point. D is a sum of separable Gaussian
radial basis functions on a G x G grid of nodes spanning the em box:
D_k(p) = sum_{a,b} coeff[k, a, b] * phi_a(p_y) * phi_b(p_x), phi_a(v) = exp(-(v - n_a)^2 / (2 sigma^2)), with nodes
n = linspace(0, 1, G) and sigma = 1 / (G - 1); k = 0 is the x displacement, k = 1 the y displacement.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DeformationField:
    source_centre: np.ndarray        # (2,) em
    destination_centre: np.ndarray   # (2,) em
    scale: np.ndarray                # (2,) destination em per source em, per axis
    coeff: np.ndarray                # (2, G, G) em; zeros for the global map alone

    @property
    def grid(self) -> int:
        return int(self.coeff.shape[1])

    @staticmethod
    def basis(values: np.ndarray, grid: int) -> np.ndarray:
        """(len(values), grid) Gaussian basis of the node grid at the coordinates `values` (em)."""
        nodes = np.linspace(0.0, 1.0, grid)
        sigma = 1.0 / (grid - 1)
        return np.exp(-0.5 * ((values[:, None] - nodes[None, :]) / sigma) ** 2)

    @staticmethod
    def basis_derivative(values: np.ndarray, grid: int) -> np.ndarray:
        """(len(values), grid) derivative of `basis` with respect to the coordinate."""
        nodes = np.linspace(0.0, 1.0, grid)
        sigma = 1.0 / (grid - 1)
        return -(values[:, None] - nodes[None, :]) / sigma ** 2 * DeformationField.basis(values, grid)

    def global_only(self) -> "DeformationField":
        return DeformationField(self.source_centre, self.destination_centre, self.scale, np.zeros_like(self.coeff))

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Source em points (N, 2) -> destination em points (N, 2)."""
        phi_x = self.basis(points[:, 0], self.grid)
        phi_y = self.basis(points[:, 1], self.grid)
        dx = np.einsum("na,ab,nb->n", phi_y, self.coeff[0], phi_x)
        dy = np.einsum("na,ab,nb->n", phi_y, self.coeff[1], phi_x)
        return self.destination_centre + self.scale * (points - self.source_centre) + np.stack([dx, dy], axis=1)

    def jacobian_det(self, points: np.ndarray) -> np.ndarray:
        """(N,) det(d f / d p) at source em points (N, 2)."""
        phi_x = self.basis(points[:, 0], self.grid)
        phi_y = self.basis(points[:, 1], self.grid)
        dphi_x = self.basis_derivative(points[:, 0], self.grid)
        dphi_y = self.basis_derivative(points[:, 1], self.grid)
        j_xx = self.scale[0] + np.einsum("na,ab,nb->n", phi_y, self.coeff[0], dphi_x)
        j_xy = np.einsum("na,ab,nb->n", dphi_y, self.coeff[0], phi_x)
        j_yx = np.einsum("na,ab,nb->n", phi_y, self.coeff[1], dphi_x)
        j_yy = self.scale[1] + np.einsum("na,ab,nb->n", dphi_y, self.coeff[1], phi_x)
        return j_xx * j_yy - j_xy * j_yx
