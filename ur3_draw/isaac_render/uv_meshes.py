"""Meshes with texture coordinates ("st") for the textured geoms of the Isaac Sim mirror, in the geom's own frame at its
true size (no scale op). Import after the Kit app has started: this module imports `pxr`.

`UvMeshes(stage)`:
- `box(path, half, tile_m)`: the six faces of a box of half sizes `half`, each mapped by its two in-plane axes in
  metres over `tile_m`;
- `quad(path, half, tile_m)`: a square of half size `half` in the xy plane, mapped likewise;
- `cylinder(path, radius, z0, z1, segments)`: the side of a cylinder about z from z0 to z1 (open ends) and its top
  cap at z1; s runs once around, t from 0 at z0 to 1 at z1 (the cap takes t 1).
"""

import numpy as np
from pxr import Gf, Sdf, UsdGeom, Vt


class UvMeshes:
    def __init__(self, stage: object) -> None:
        self.stage = stage

    def _mesh(self, path: str, points: np.ndarray, faces: list[list[int]], st: np.ndarray) -> UsdGeom.Mesh:
        mesh = UsdGeom.Mesh.Define(self.stage, path)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([i for f in faces for i in f]))
        mesh.CreateSubdivisionSchemeAttr("none")
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                         UsdGeom.Tokens.vertex)
        primvar.Set(Vt.Vec2fArray([Gf.Vec2f(float(a), float(b)) for a, b in st]))
        return mesh

    def box(self, path: str, half: np.ndarray, tile_m: float) -> UsdGeom.Mesh:
        points, st, faces = [], [], []
        hx, hy, hz = (float(v) for v in half)
        for axis in range(3):
            for sign in (-1.0, 1.0):
                u_axis, v_axis = [a for a in range(3) if a != axis]
                base = len(points)
                for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p = np.zeros(3)
                    p[axis] = sign * (hx, hy, hz)[axis]
                    p[u_axis] = du * (hx, hy, hz)[u_axis]
                    p[v_axis] = dv * (hx, hy, hz)[v_axis]
                    points.append(p)
                    st.append((p[u_axis] / tile_m, p[v_axis] / tile_m))
                quad = [base, base + 1, base + 2, base + 3]
                faces.append(quad if sign > 0 else quad[::-1])
        return self._mesh(path, np.array(points), faces, np.array(st))

    def quad(self, path: str, half: float, tile_m: float) -> UsdGeom.Mesh:
        points = np.array([(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)])
        return self._mesh(path, points, [[0, 1, 2, 3]], points[:, :2] / tile_m)

    def cylinder(self, path: str, radius: float, z0: float, z1: float, segments: int) -> UsdGeom.Mesh:
        angles = np.linspace(0.0, 2.0 * np.pi, segments + 1)
        points, st, faces = [], [], []
        for z, t in ((z0, 0.0), (z1, 1.0)):
            for k, a in enumerate(angles):
                points.append((radius * np.cos(a), radius * np.sin(a), z))
                st.append((k / segments, t))
        n = segments + 1
        for k in range(segments):
            faces.append([k, k + 1, n + k + 1, n + k])
        centre = len(points)
        points.append((0.0, 0.0, z1))
        st.append((0.5, 1.0))
        for k in range(segments):
            faces.append([n + k, n + k + 1, centre])
        return self._mesh(path, np.array(points), faces, np.array(st))
