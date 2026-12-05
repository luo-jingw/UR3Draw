"""Darkness of the drawing read from one `cam_high` image: paper corners detected in the image, the paper rectified
onto the drawing box grid by the homography of those corners, rendered grey mapped to darkness.

Image coordinates: (x, y) px, origin at the top-left corner of the image, x to the right, y down; pixel (row r,
column c) covers [c, c + 1) x [r, r + 1), so its centre is (c + 0.5, r + 0.5). Grey is the luminance of
`skimage.color.rgb2gray` (0.2125 R + 0.7154 G + 0.0721 B, uint8 scaled to [0, 1]).

Paper raster coordinates: continuous (row, column) of the paper raster (`GraphiteCanvas`, the grid of
`arrays/paper_tone`): rows along world +x, columns along world +y, pixel (i, j) centred at (i + 0.5, j + 0.5); the
paper's corners are (0, 0), (0, C), (R, C), (R, 0) for a raster of R rows and C columns.

`PaperView(camera, size, calibration, paper_shape, flat=None)`:
- `corners(image)` -> (4, 2) float64 (x, y) px of the paper's corners in the order of the raster corners above:
  1. grey; Otsu threshold (`threshold_otsu`) of the whole image; bright components (4-connected) that touch the image
     border are dropped; the paper is the largest remaining one whose holes-filled area is at least `MIN_SOLIDITY` of
     its convex hull's (the paper's image is a convex quadrilateral; a lit floor or wall seen between other objects is
     not), its holes (the drawing) filled;
  2. coarse corners: the outline of that component (`find_contours` at 0.5 of the filled mask), started at its point
     farthest from the centroid (a corner of a convex quadrilateral) and simplified by Douglas-Peucker
     (`approximate_polygon`) with the tolerance doubled from `COARSE_TOLERANCE` px until at most four vertices remain;
     exactly four are required;
  3. edge level: the mean of the paper's median grey (the filled mask eroded by `INNER_PX`) and the table's (a ring
     from `RING_PX[0]` to `RING_PX[1]` px outside it); the grey inside the eroded mask is set to the paper's median so
     that the drawing has no level crossing;
  4. sub-pixel edge points: `find_contours` of that grey at the edge level, in a crop `CROP_PX` px around the paper;
     a side's points are those within `EDGE_PX` px of its coarse line whose projection on the coarse side lies at
     least `CORNER_MARGIN` of the side's length (and at least `CORNER_MARGIN_PX` px) from both ends;
  5. a total least-squares line per side (at least `MIN_EDGE_POINTS` points); corners are the intersections of
     consecutive lines.
  The four corners are ordered clockwise in the image starting at the one with the smallest x + y. In `cam_high` the
  paper's raster rows run down the image and its columns to the right (image up is about world -x, image right about
  world +y), so that order is the order of the raster corners. Only `cam_high` has this orientation (`ValueError`
  for another camera).
- `rectify(image, box)` -> (rows, cols) float64 grey on the grid of the drawing box `box` (`SketchBox`: the window
  `box.rows` x `box.cols` of the paper raster): the homography from raster coordinates to image coordinates through
  the four corner pairs (`ProjectiveTransform.from_estimate`) maps each window pixel centre into the image, where the
  grey is read bilinearly (`map_coordinates`, order 1, nearest beyond the image border).
- `flat_ratio(image, box)` -> (rows, cols) float64: the grey of `image` over the grey of the flat field, both read on
  the box grid through the homography of `image`'s corners (the flat is an image of the same camera pose, so the two
  are read at the same image positions). Only with a flat field.
- `darkness(image, box)` -> `calibration.darkness_of(g)` with g = `rectify(image, box)` without a flat field, and
  g = `flat_ratio(image, box)` * `calibration.paper_grey` with one: the flat-field correction divides out the uneven
  light and shading of the image and keeps the grey on the scale of the calibration's blank paper.
- `homography(corners)`: that homography for given image corners.

Flat field: an (H, W, 3) uint8 image of blank paper taken by the same camera, sensor and pose as the drawing images
(`scripts/check_paper_view.py` uses the level-0 frame of its calibration). Its calibration is a map fitted on
flat-corrected grey (`flat_ratio` * the blank paper's grey).

`PhotometricMap(camera, size, grey, darkness)`: a monotone piecewise-linear map from grey to darkness with knots at
increasing grey and non-increasing darkness (`np.interp`, constant beyond the end knots), one per camera mode,
stored in a calibration file (`configs/paper_view.json` for the ideal render; `load`, `save`). `fit(camera, size,
grey, darkness)` builds it from paired samples (one per calibration level) and requires grey to fall strictly as
darkness rises. `paper_grey`: the largest grey knot, the calibration's blank paper.

`PaperView` holds no state between images besides its flat field: every call detects the corners of the image it is
given.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, map_coordinates
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from skimage.measure import approximate_polygon, find_contours, label, regionprops
from skimage.segmentation import clear_border
from skimage.transform import ProjectiveTransform

from ur3_draw.sketch_planning.sketch_episode import SketchBox

CAMERA: str = "cam_high"  # the camera whose image orientation `corners` assumes
CORNERS: int = 4
COARSE_TOLERANCE: float = 1.0  # px, first Douglas-Peucker tolerance
MAX_TOLERANCE: float = 256.0  # px, the search stops above it
INNER_PX: int = 3  # px, erosion of the filled paper mask: the interior whose grey is the paper's
RING_PX: tuple[int, int] = (3, 8)  # px, ring outside the paper mask whose median grey is the table's
CROP_PX: int = 10  # px, margin of the crop around the paper in which edge points are found
EDGE_PX: float = 3.0  # px, largest distance of an edge point from its coarse side
CORNER_MARGIN: float = 0.05  # share of a side's length excluded at each end
CORNER_MARGIN_PX: float = 3.0  # px, at least this much excluded at each end
MIN_EDGE_POINTS: int = 10
MIN_SOLIDITY: float = 0.9  # holes-filled area over convex hull area of the paper component


@dataclass(frozen=True)
class PhotometricMap:
    camera: str
    size: tuple[int, int]  # px: height, width of the camera mode
    grey: tuple[float, ...]  # knots, strictly increasing, in [0, 1]
    darkness: tuple[float, ...]  # darkness at each knot, non-increasing

    def __post_init__(self) -> None:
        g = np.asarray(self.grey, dtype=float)
        d = np.asarray(self.darkness, dtype=float)
        if g.ndim != 1 or len(g) < 2 or g.shape != d.shape:
            raise ValueError(f"grey {g.shape} and darkness {d.shape}: expected two equal lengths of at least 2")
        if np.any(np.diff(g) <= 0.0) or np.any(np.diff(d) > 0.0):
            raise ValueError("grey knots must increase strictly and darkness must not increase")

    @property
    def paper_grey(self) -> float:
        """The largest grey knot: the blank paper of the calibration."""
        return float(self.grey[-1])

    def darkness_of(self, grey: np.ndarray) -> np.ndarray:
        """float64 darkness of grey values, any shape: linear between the knots and, beyond the end knots, along the
        end segments, so that pixel noise about the paper's grey keeps a zero mean (not clipped; readers clip after
        blurring)."""
        g = np.asarray(grey, dtype=float)
        k, d = np.asarray(self.grey), np.asarray(self.darkness)
        out = np.interp(g, k, d)
        low, high = g < k[0], g > k[-1]
        out[low] = d[0] + (g[low] - k[0]) * (d[1] - d[0]) / (k[1] - k[0])
        out[high] = d[-1] + (g[high] - k[-1]) * (d[-1] - d[-2]) / (k[-1] - k[-2])
        return out

    @staticmethod
    def fit(camera: str, size: tuple[int, int], grey: np.ndarray, darkness: np.ndarray) -> "PhotometricMap":
        """Map through the paired samples (grey_k, darkness_k); grey must fall strictly as darkness rises."""
        g = np.asarray(grey, dtype=float).reshape(-1)
        d = np.asarray(darkness, dtype=float).reshape(-1)
        order = np.argsort(g)
        return PhotometricMap(camera=camera, size=size, grey=tuple(float(v) for v in g[order]),
                              darkness=tuple(float(v) for v in d[order]))

    @staticmethod
    def load(path: Path, camera: str, size: tuple[int, int]) -> "PhotometricMap":
        for entry in json.loads(path.read_text())["maps"]:
            if entry["camera"] == camera and (int(entry["height"]), int(entry["width"])) == tuple(size):
                return PhotometricMap(camera=camera, size=(int(entry["height"]), int(entry["width"])),
                                      grey=tuple(float(v) for v in entry["grey"]),
                                      darkness=tuple(float(v) for v in entry["darkness"]))
        raise ValueError(f"{path} has no map of {camera} at {size[1]} x {size[0]}")

    def save(self, path: Path) -> None:
        """Writes this map into `path`, replacing the map of the same camera mode; other maps are kept."""
        maps = json.loads(path.read_text())["maps"] if path.exists() else []
        maps = [m for m in maps if not (m["camera"] == self.camera
                                         and (int(m["height"]), int(m["width"])) == tuple(self.size))]
        maps.append(dict(camera=self.camera, height=self.size[0], width=self.size[1], grey=list(self.grey),
                         darkness=list(self.darkness)))
        maps.sort(key=lambda m: (m["camera"], m["height"], m["width"]))
        path.write_text(json.dumps(dict(maps=maps), indent=2) + "\n")


class PaperView:
    def __init__(self, camera: str, size: tuple[int, int], calibration: PhotometricMap,
                 paper_shape: tuple[int, int], flat: np.ndarray | None = None) -> None:
        """`size`: (height, width) px of the images; `paper_shape`: (rows, cols) of the paper raster; `flat`: the
        (height, width, 3) uint8 flat field or None."""
        if camera != CAMERA:
            raise ValueError(f"camera {camera!r}: the paper orientation is known for {CAMERA!r} only")
        if calibration.camera != camera or tuple(calibration.size) != tuple(size):
            raise ValueError(f"calibration of {calibration.camera} {calibration.size}, view of {camera} {size}")
        self.camera = camera
        self.size = (int(size[0]), int(size[1]))
        self.calibration = calibration
        rows, cols = paper_shape
        self.paper_corners = np.array([[0.0, 0.0], [0.0, cols], [rows, cols], [rows, 0.0]], dtype=float)
        self.flat: np.ndarray | None = None if flat is None else self._grey(flat)  # (H, W) grey of the flat field

    def corners(self, image: np.ndarray) -> np.ndarray:
        """(4, 2) float64 (x, y) px of the paper corners, in the order of `paper_corners` (module docstring)."""
        grey = self._grey(image)
        paper = self._paper_mask(grey)
        coarse = self._coarse_corners(paper)
        points = self._edge_points(grey, paper)
        lines = [self._side_line(points, coarse[k], coarse[(k + 1) % CORNERS]) for k in range(CORNERS)]
        return np.array([self._intersect(lines[k - 1], lines[k]) for k in range(CORNERS)])

    def homography(self, corners: np.ndarray) -> ProjectiveTransform:
        """Paper raster (row, column) -> image (x, y) through the four corner pairs."""
        transform = ProjectiveTransform.from_estimate(self.paper_corners, np.asarray(corners, dtype=float))
        if not transform:
            raise ValueError(f"no homography through the corners {corners.tolist()}")
        return transform

    def rectify(self, image: np.ndarray, box: SketchBox) -> np.ndarray:
        """(rows, cols) float64 grey at the pixel centres of the box window of the paper raster."""
        grey = self._grey(image)
        return PaperView._sample(grey, self.homography(self.corners(image)), box)

    def flat_ratio(self, image: np.ndarray, box: SketchBox) -> np.ndarray:
        """(rows, cols) float64 grey of `image` over the flat field's grey on the box grid (module docstring)."""
        if self.flat is None:
            raise ValueError("the view has no flat field")
        grey = self._grey(image)
        transform = self.homography(self.corners(image))
        flat = PaperView._sample(self.flat, transform, box)
        if float(flat.min()) <= 0.0:
            raise ValueError("the flat field is black inside the box")
        return PaperView._sample(grey, transform, box) / flat

    def darkness(self, image: np.ndarray, box: SketchBox) -> np.ndarray:
        """(rows, cols) float64 darkness on the box grid."""
        if self.flat is None:
            return self.calibration.darkness_of(self.rectify(image, box))
        return self.calibration.darkness_of(self.flat_ratio(image, box) * self.calibration.paper_grey)

    @staticmethod
    def _sample(grey: np.ndarray, transform: ProjectiveTransform, box: SketchBox) -> np.ndarray:
        """(rows, cols) grey read bilinearly at the images of the box window's pixel centres."""
        rows = np.arange(box.rows.start, box.rows.stop, dtype=float) + 0.5
        cols = np.arange(box.cols.start, box.cols.stop, dtype=float) + 0.5
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        xy = transform(np.column_stack([rr.reshape(-1), cc.reshape(-1)]))
        values = map_coordinates(grey, [xy[:, 1] - 0.5, xy[:, 0] - 0.5], order=1, mode="nearest")
        return values.reshape(rr.shape)

    def _grey(self, image: np.ndarray) -> np.ndarray:
        if image.shape != (*self.size, 3) or image.dtype != np.uint8:
            raise ValueError(f"image {image.shape} {image.dtype}, expected {(*self.size, 3)} uint8")
        return rgb2gray(image)

    @staticmethod
    def _paper_mask(grey: np.ndarray) -> np.ndarray:
        labels = clear_border(label(grey > threshold_otsu(grey), connectivity=1))
        regions = [r for r in regionprops(labels) if r.area_filled >= MIN_SOLIDITY * r.area_convex]
        if not regions:
            raise ValueError("no convex bright component away from the image border")
        paper = max(regions, key=lambda r: r.area)
        return binary_fill_holes(labels == paper.label)

    @staticmethod
    def _coarse_corners(paper: np.ndarray) -> np.ndarray:
        """(4, 2) (x, y) px, clockwise from the smallest x + y."""
        outline = max(find_contours(paper.astype(float), 0.5), key=len)[:-1]  # closed: last point = first
        xy = outline[:, ::-1] + 0.5
        start = int(np.argmax(np.linalg.norm(xy - xy.mean(axis=0), axis=1)))
        ring = np.roll(xy, -start, axis=0)
        ring = np.vstack([ring, ring[:1]])
        tolerance = COARSE_TOLERANCE
        polygon = approximate_polygon(ring, tolerance)
        while len(polygon) > CORNERS + 1 and tolerance <= MAX_TOLERANCE:
            tolerance *= 2.0
            polygon = approximate_polygon(ring, tolerance)
        if len(polygon) != CORNERS + 1:
            raise ValueError(f"the paper outline simplifies to {len(polygon) - 1} vertices, expected {CORNERS}")
        vertices = polygon[:-1]
        centre = vertices.mean(axis=0)
        vertices = vertices[np.argsort(np.arctan2(vertices[:, 1] - centre[1], vertices[:, 0] - centre[0]))]
        return np.roll(vertices, -int(np.argmin(vertices.sum(axis=1))), axis=0)

    @staticmethod
    def _edge_points(grey: np.ndarray, paper: np.ndarray) -> np.ndarray:
        """(N, 2) (x, y) px where the grey crosses the level between paper and table, near the paper's outline."""
        inner = binary_erosion(paper, iterations=INNER_PX)
        ring = binary_dilation(paper, iterations=RING_PX[1]) & ~binary_dilation(paper, iterations=RING_PX[0])
        paper_grey = float(np.median(grey[inner]))
        level = 0.5 * (paper_grey + float(np.median(grey[ring])))
        clean = grey.copy()
        clean[inner] = paper_grey
        rows, cols = np.nonzero(paper)
        r0, c0 = max(int(rows.min()) - CROP_PX, 0), max(int(cols.min()) - CROP_PX, 0)
        r1, c1 = min(int(rows.max()) + CROP_PX + 1, grey.shape[0]), min(int(cols.max()) + CROP_PX + 1, grey.shape[1])
        contours = find_contours(clean[r0:r1, c0:c1], level)
        if not contours:
            raise ValueError("no level crossing around the paper")
        points = np.vstack(contours)
        return np.column_stack([points[:, 1] + c0 + 0.5, points[:, 0] + r0 + 0.5])

    @staticmethod
    def _side_line(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Total least-squares line (point, unit direction) through the edge points of the coarse side a -> b."""
        side = b - a
        length = float(np.linalg.norm(side))
        along = (points - a) @ side / length
        across = np.abs((points - a) @ np.array([-side[1], side[0]]) / length)
        margin = max(CORNER_MARGIN * length, CORNER_MARGIN_PX)
        chosen = points[(across <= EDGE_PX) & (along >= margin) & (along <= length - margin)]
        if len(chosen) < MIN_EDGE_POINTS:
            raise ValueError(f"{len(chosen)} edge points on a side, expected at least {MIN_EDGE_POINTS}")
        centre = chosen.mean(axis=0)
        _, _, vt = np.linalg.svd(chosen - centre, full_matrices=False)
        return centre, vt[0]

    @staticmethod
    def _intersect(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        (p, u), (q, v) = first, second
        t = np.linalg.solve(np.column_stack([u, -v]), q - p)
        return p + t[0] * u
