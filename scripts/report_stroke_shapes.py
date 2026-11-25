"""Stroke-shape ratios (`draw_metrics/stroke_shape.py`) of brush-written sample images, glyph outlines and replayed
brush ink.

Sections:
- `bcss --images DIR [--corner-exclude LIST] [--out J] [--gallery DIR]`: the BCSS sample images (400 x 400 binary
  character images; untrusted downloads without a licence: read as PNG only, never copied; `--gallery` writes
  inspection crops and belongs outside the repository and `runs/`). The em box is the image (400 px per em).
  - Ink mask: grey < 128, 8-connected components below `MIN_COMPONENT_PX` removed; for ends and hooks, holes below
    `MAX_HOLE_PX` filled.
  - Medians (`SkeletonBranches`): the skeleton (`skimage.morphology.skeletonize`) pruned twice of spurs shorter than
    twice the distance transform at their junction, and from every skeleton end point the branch traced to the first
    junction (at most `MAX_BRANCH_PX` px). Per branch w0 = 2 x the median distance transform along it; branches with
    w0 < 3 px or length below 0.8 w0 are dropped.
  - Each branch is measured with `stroke_shape(mask, branch, w0, None, 400)` oriented so its skeleton end point is the
    tail; the tail's `EndShape` is the end. End categories by direction (`BcssEndClassifier`), from the outward
    direction theta (math angle, 0 right, 90 up), the branch directions theta_s (first 0.8 w0) and theta_f (1.8-3.5
    w0, when the branch is at least 3.5 w0 long), straight = |theta - theta_f| <= 20: tips within 10 px of the image
    border excluded; hook when 60 <= theta_s <= 180, -150 <= theta_f <= -20 and |theta_s - theta_f| >= 80; 横 head
    |theta| >= 155, straight; 横 tail -15..30, straight; 竖 head 65..115, straight; 竖 tail -115..-65, straight; 撇
    tail -155..-115 with taper >= 1.5; down-right -60..-15.
  - Hooks: the hook branch (skeleton end last) segmented by `LimbSegmenter` under a stroke type with the names 竖钩
    and 斜钩 (the better fit is chosen), then `stroke_shape` with that segmentation.
  - 横折 outer corners: every enclosed background region (hole) of at least `MIN_HOLE_PX` px and 8 px wide and high
    whose limb above (columns of the middle half of its width) and limb to its right (rows of the middle half of its
    height) both end in the background connected to the image border. The limbs' centre lines are fitted on those
    columns and rows; the median runs on the 横 centre line from the hole's left edge to the intersection of the two
    centre lines and down the 竖 centre line to the hole's bottom edge, segmented under 横折, and measured with
    w = the mean of the two limb thicknesses. Holes listed in `--corner-exclude` (`image` or `image:hole`, hole = the
    label of `scipy.ndimage.label` of the background) are reported apart.
  - Medians and interquartile ranges per category, printed next to the reference values of
    `docs/brush_reference_evidence.md` (`REFERENCE`).
  - `--scores J`: the stroke-shape score (`draw_metrics/stroke_shape_score.py`) of the samples themselves. Samples:
    the ends of the six end categories, the measured hooks and the kept corners. Plain: every part scored against
    `BCSS_REFERENCE`; leave-one-out: the parts of each image against the reference refitted without that image
    (`ShapeReference.fitted`). Per image the mean part score; per category and feature the mean scores; and the
    largest difference between `BCSS_REFERENCE` and the reference fitted on all samples. J holds numbers and image
    file names only.
- `glyphs --chars F --cache-dir C [--fonts ...] [--sizes ...] [--dirs D1 ...] [--workers N] --out-dir D`: glyph
  outlines (the targets) and ideal-tracking brush ink.
  - Targets: every character of F in every listed source at every em box side in `--sizes` (m), placed as
    `GlyphPlanner.placement` (centred on the canvas centre) and rasterised on the paper raster of `configs/brush.json`
    (`BrushEpisodeMeasures.glyph_masks`); the mask of a stroke is its own outline raster.
  - Ink: the episodes of `write_glyphs.py --replay-only` obs dirs (`summary.json`, `episodes.jsonl`). Each plan is
    rebuilt from the recorded brush (its `dragged` object rebuilt as a `DraggedFootprintConfig`; absent or null:
    kinematic), motion, technique, contact path and planner (as `report_planning.py ends`) with `GlyphPlanner.plan`
    and replayed with `PlanInkReplay` on a `BrushInk` of that brush; the rebuilt whole-glyph overlap is printed
    against the stored `replay_overlap`. The mask of a stroke is `own_stroke_ink(ink, glyph union, own outline)`.
    The mask label of an obs dir is its technique ("none", "ends", "ends(non-default)"), followed by "/dragged" for
    the dragged model and by "+path" (`ContactPathSettings.default()`) or "+path(arc_threshold_deg=X)" for a
    contact path.
  - Per stroke (`GlyphStrokeShapes`, `draw_metrics/glyph_stroke_shapes.py`): the median placed on the raster, w = 2 x
    `StrokeEndAnalyzer(StrokeEndSettings.default())` body half-width (of the outline) x px per em, and the
    `LimbSegmenter` segmentation under the stroke's cnchar type (`StrokeTypeTable`; None for an untyped character).
    Target and ink of a stroke share median, w and segmentation. Masks are cropped to the em box with 0.15 em around
    it.
  - Categories: ends by end and limb kind ("head 横", "tail 竖", ...), 折 corners by limb kinds ("横→竖(折)"), hooks by
    limb kinds ("竖→钩(左上)"). Strokes whose segmentation has a limb out of its direction range are counted apart
    and left out of the category tables.
  - Writes `D/glyphs.json` (counts, skip reasons, medians and interquartile ranges per source, mask, box and
    category, and the four sources pooled) and `D/records.csv.gz` (one row per measured or skipped part; corners and
    hooks carry their limb boundary index, so an ink part joins its target's part of the same stroke).
  - `--scores J`: the stroke-shape score against `BCSS_REFERENCE` of every target glyph (its own measured parts; the
    ink of the obs dirs is not scored): per source and box the distribution of the glyph scores, and per category and
    feature the mean scores and the median measured value, the four sources pooled as "main four". Without it nothing
    is scored and the other outputs are those of before the option.
- `overlays --chars S --fonts ... --size M --dirs D1 ... --cache-dir C --out-dir D`: inspection sheets of the measured
  ends, corners and hooks of the given characters, for the target and for the ink of every obs dir of that font and
  box: mask in grey, median blue, tip red, widest chord green, taper end orange; corners: outer edge lines magenta,
  mitre point red, outermost ink orange; hooks: inscribed bend disc magenta.
- `synthetic`: the metrics on synthetic masks with known geometry, printed next to the expected values.

Usage (repository root):
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python scripts/report_stroke_shapes.py bcss --images <BCSS>/instances \
      --out runs/brush/model_eval/phase2/bcss.json
  OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python scripts/report_stroke_shapes.py glyphs \
      --chars runs/brush/technique_eval/phase5/chars300_seed0.txt --cache-dir data/generated/ur3/phase5_glyph_cache \
      --dirs runs/brush/technique_eval/phase5/ideal/*_* --workers 8 --out-dir runs/brush/model_eval/phase2
"""

import argparse
import csv
import gzip
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.morphology import skeletonize

from draw_metrics.bcss_shape_reference import BCSS_REFERENCE
from draw_metrics.brush_episode_measures import BrushEpisodeMeasures
from draw_metrics.glyph_overlap import glyph_overlap
from draw_metrics.glyph_stroke_shapes import GlyphStrokeShapes
from draw_metrics.stroke_shape import CornerShape, EndShape, HookShape, StrokeShape, stroke_shape
from draw_metrics.stroke_shape_score import (GlyphShapeScore, MissingParts, PartSample, PartScore, ShapeReference,
                                             StrokeShapeScorer)
from glyph_sources.glyph import Glyph
from glyph_sources.limb_segmentation import LimbSegmenter
from glyph_sources.source_set import GlyphSourceSet
from glyph_sources.stroke_types import StrokeNameParser, StrokeType, StrokeTypeTable
from ur3_draw.brush.paper_raster import INK
from ur3_draw.brush_planning.contact_path import ContactPathSettings
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.glyph_planner import GlyphPlanner
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.stroke_ends import StrokeEndSettings
from ur3_draw.brush_planning.stroke_technique import TechniqueSettings
from ur3_draw.brush_planning.target_builder import MotionSettings
from ur3_draw.config.brush_config import DRAGGED_KEY, BrushConfig
from ur3_draw.config.dragged_footprint_config import DraggedFootprintConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS, BrushInk
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
CNCHAR: Path = GLYPH_ROOT / "cnchar"
MAIN_FONTS: tuple[str, ...] = ("makemeahanzi", "ma_shan_zheng", "lxgw_wenkai", "noto_serif_sc")
MAIN_POOL: str = "main four"
TARGET: str = "target"
TASK_CHARS: int = 25  # characters per worker task
END_VALUES: tuple[str, ...] = ("widest", "taper", "tip_extension", "median_trim", "overhang_above",
                               "overhang_below", "overhang_left", "overhang_right", "width")
CORNER_VALUES: tuple[str, ...] = ("shoulder_before", "shoulder_after", "mitre_inset", "turn_deg", "width_before",
                                  "width_after")
HOOK_VALUES: tuple[str, ...] = ("angle_deg", "bend_ratio", "tip_taper", "bend_width", "limb_width")
SYNTH_SIDE: int = 400  # px
SYNTH_PX_PER_EM: float = 400.0
LABEL_FONT: Path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
COMPARED_ENDS: tuple[tuple[str, str, str], ...] = (  # (BCSS category, glyph category, overhang axes)
    ("横 head", "head 横", "above/below"), ("横 tail", "tail 横", "above/below"),
    ("竖 head", "head 竖", "left/right"), ("竖 tail", "tail 竖", "left/right"),
    ("撇 tail", "tail 撇", "above/below"), ("down-right", "tail 点", "above/below"))

BCSS_PX_PER_EM: float = 400.0  # the character image is the em box
MIN_COMPONENT_PX: int = 40
MAX_HOLE_PX: int = 15
MAX_BRANCH_PX: int = 600
PRUNE_PASSES: int = 2
MIN_W0_PX: float = 3.0
BORDER_PX: float = 10.0
MIN_HOLE_PX: int = 150
MIN_HOLE_SIDE_PX: int = 8
STRAIGHT_DEG: float = 20.0
NEIGHBOURS: tuple[tuple[int, int], ...] = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
END_CATEGORIES: tuple[str, ...] = ("横 head", "横 tail", "竖 head", "竖 tail", "撇 tail", "down-right")
HOOK_TYPE: StrokeType = StrokeType(code="g|y", names=("竖钩", "斜钩"), fold_count=1,
                                   limbs=(StrokeNameParser.limbs("竖钩"), StrokeNameParser.limbs("斜钩")))
CORNER_TYPE: StrokeType = StrokeType(code="c", names=("横折",), fold_count=1, limbs=(StrokeNameParser.limbs("横折"),))


@dataclass(frozen=True)
class ReferenceValue:
    median: float
    low: float  # 25th percentile
    high: float  # 75th percentile


@dataclass(frozen=True)
class ReferenceRow:
    category: str
    n: int
    values: dict[str, ReferenceValue]  # quantity name -> value


REFERENCE: tuple[ReferenceRow, ...] = (
    # docs/brush_reference_evidence.md -> Brush stroke shapes; taper as skeleton-anchored (see `bcss`); overhangs
    # from the same measurements (above / below for 横 and down-right ends, left / right for 竖 ends)
    ReferenceRow("横 head", 151, dict(widest=ReferenceValue(1.04, 0.92, 1.16), taper=ReferenceValue(0.75, 0.54, 1.32),
                                     overhang_a=ReferenceValue(-0.05, -0.25, 0.42),
                                     overhang_b=ReferenceValue(0.41, 0.17, 0.97))),
    ReferenceRow("横 tail", 105, dict(widest=ReferenceValue(1.27, 1.10, 1.46), taper=ReferenceValue(0.50, 0.39, 0.66),
                                     overhang_a=ReferenceValue(0.34, 0.01, 0.77),
                                     overhang_b=ReferenceValue(0.22, -0.01, 0.65))),
    ReferenceRow("竖 head", 44, dict(widest=ReferenceValue(1.02, 0.94, 1.17), taper=ReferenceValue(0.71, 0.53, 1.16),
                                    overhang_a=ReferenceValue(0.74, 0.30, 1.32),
                                    overhang_b=ReferenceValue(0.26, -0.20, 0.67))),
    ReferenceRow("竖 tail", 46, dict(widest=ReferenceValue(1.17, 1.06, 1.34), taper=ReferenceValue(0.52, 0.40, 0.65),
                                    overhang_a=ReferenceValue(0.20, 0.05, 0.92),
                                    overhang_b=ReferenceValue(0.01, -0.11, 0.21))),
    ReferenceRow("撇 tail", 50, dict(widest=ReferenceValue(0.70, 0.62, 0.76), taper=ReferenceValue(1.89, 1.63, 2.27))),
    ReferenceRow("down-right", 53, dict(widest=ReferenceValue(1.50, 1.18, 1.87), taper=ReferenceValue(0.50, 0.38, 0.64),
                                       overhang_a=ReferenceValue(-0.38, -0.69, -0.17),
                                       overhang_b=ReferenceValue(1.37, 0.98, 1.87))),
    ReferenceRow("横折 corner", 25, dict(shoulder_before=ReferenceValue(0.06, 0.04, 0.27),
                                        shoulder_after=ReferenceValue(0.03, 0.02, 0.07),
                                        mitre_inset=ReferenceValue(0.58, 0.36, 0.86))),
    ReferenceRow("hook", 15, dict(angle_deg=ReferenceValue(66.53, 60.14, 75.73),
                                  bend_ratio=ReferenceValue(2.09, 1.48, 2.22),
                                  tip_taper=ReferenceValue(0.89, 0.73, 1.14))),
)


@dataclass(frozen=True)
class Branch:
    rc: np.ndarray  # (N, 2) continuous (row, column) pixel centres, from the skeleton end point to the junction
    w0: float  # px, 2 x median distance transform along the branch
    length: float  # px


@dataclass(frozen=True)
class BcssEnd:
    image: str
    end_id: int
    category: str  # one of END_CATEGORIES, "hook", "other", "border" or "skipped: <reason>"
    theta_deg: float  # outward direction, math angle (0 right, 90 up); NaN when skipped
    theta_s_deg: float
    theta_f_deg: float
    w0: float
    end: EndShape | None
    hook: HookShape | None
    hook_name: str  # stroke-type name chosen for a hook ("" otherwise)
    hook_skipped: str  # why a hook-classified branch has no HookShape ("" otherwise)
    branch: Branch


@dataclass(frozen=True)
class BcssCorner:
    image: str
    hole: int
    excluded: bool
    corner: CornerShape | None
    skipped: str  # reason when `corner` is None
    median_rc: np.ndarray  # (3, 2)


class ImageMasks:
    @staticmethod
    def ink(path: Path) -> np.ndarray:
        """bool (H, W): grey < 128 without 8-connected components smaller than MIN_COMPONENT_PX."""
        with Image.open(path) as image:
            grey = np.asarray(image.convert("L"))
        mask = grey < 128
        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        if count:
            sizes = ndimage.sum(mask, labels, np.arange(1, count + 1))
            mask = np.isin(labels, 1 + np.flatnonzero(sizes >= MIN_COMPONENT_PX))
        return mask

    @staticmethod
    def filled(mask: np.ndarray) -> np.ndarray:
        """`mask` with holes smaller than MAX_HOLE_PX filled."""
        holes = ndimage.binary_fill_holes(mask) & ~mask
        labels, count = ndimage.label(holes)
        out = mask.copy()
        if count:
            sizes = ndimage.sum(holes, labels, np.arange(1, count + 1))
            out |= np.isin(labels, 1 + np.flatnonzero(sizes < MAX_HOLE_PX))
        return out

    @staticmethod
    def as_ink(mask: np.ndarray) -> np.ndarray:
        return np.where(mask, INK, 0).astype(np.uint8)


class SkeletonBranches:
    """End branches of a pruned skeleton (module docstring, `bcss`)."""

    @staticmethod
    def degree(skeleton: np.ndarray) -> np.ndarray:
        kernel = np.ones((3, 3), dtype=int)
        kernel[1, 1] = 0
        return ndimage.convolve(skeleton.astype(int), kernel, mode="constant") * skeleton

    @staticmethod
    def neighbours(skeleton: np.ndarray, y: int, x: int) -> list[tuple[int, int]]:
        h, w = skeleton.shape
        return [(y + dy, x + dx) for dy, dx in NEIGHBOURS
                if 0 <= y + dy < h and 0 <= x + dx < w and skeleton[y + dy, x + dx]]

    @staticmethod
    def trace(skeleton: np.ndarray, degree: np.ndarray, start: tuple[int, int]) -> list[tuple[int, int]]:
        """Pixels from `start` along the skeleton up to the first junction or end (at most MAX_BRANCH_PX)."""
        path = [start]
        previous = None
        current = start
        while True:
            options = [p for p in SkeletonBranches.neighbours(skeleton, *current)
                       if p != previous and p not in path[-3:]]
            if len(options) != 1 or (degree[current] > 2 and current != start):
                break
            previous, current = current, options[0]
            path.append(current)
            if degree[current] != 2 or len(path) > MAX_BRANCH_PX:
                break
        return path

    @staticmethod
    def prune(skeleton: np.ndarray, distance: np.ndarray) -> np.ndarray:
        out = skeleton.copy()
        for _ in range(PRUNE_PASSES):
            for end in zip(*np.nonzero(SkeletonBranches.degree(out) == 1)):
                if not out[end]:
                    continue
                degree = SkeletonBranches.degree(out)
                path = SkeletonBranches.trace(out, degree, end)
                last = path[-1]
                if degree[last] >= 3 and len(path) < 2.0 * distance[last]:
                    for p in path[:-1]:
                        out[p] = False
        return skeletonize(out)

    @staticmethod
    def branches(mask: np.ndarray) -> list[Branch]:
        distance = ndimage.distance_transform_edt(mask)
        skeleton = SkeletonBranches.prune(skeletonize(mask), distance)
        degree = SkeletonBranches.degree(skeleton)
        out = []
        for end in zip(*np.nonzero(degree == 1)):
            path = SkeletonBranches.trace(skeleton, degree, end)
            rc = np.array(path, dtype=float) + 0.5
            length = float(np.sum(np.linalg.norm(np.diff(rc, axis=0), axis=1)))
            w0 = 2.0 * float(np.median([distance[p] for p in path]))
            if w0 < MIN_W0_PX or length < 0.8 * w0:
                continue
            out.append(Branch(rc=rc, w0=w0, length=length))
        return out


class BcssEndClassifier:
    """End categories by direction (module docstring, `bcss`)."""

    @staticmethod
    def angle_difference(a: float, b: float) -> float:
        return abs((a - b + 180.0) % 360.0 - 180.0)

    @staticmethod
    def outward(rc: np.ndarray, near: float, far: float) -> float:
        """Math angle of the branch chord from arc length `far` to `near` (from the end point); NaN when shorter
        than 0.5 px."""
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rc, axis=0), axis=1))]

        def at(s: float) -> np.ndarray:
            return np.array([np.interp(s, arc, rc[:, 0]), np.interp(s, arc, rc[:, 1])])

        v = at(near) - at(far)
        if np.linalg.norm(v) <= 0.5:
            return float("nan")
        return float(np.degrees(np.arctan2(-v[0], v[1])))

    @staticmethod
    def classify(theta: float, theta_s: float, theta_f: float, taper: float, tip_rc: np.ndarray,
                 shape: tuple[int, int]) -> str:
        d = BcssEndClassifier.angle_difference
        if min(tip_rc[0], tip_rc[1], shape[0] - tip_rc[0], shape[1] - tip_rc[1]) < BORDER_PX:
            return "border"
        straight = bool(np.isfinite(theta_f) and d(theta, theta_f) <= STRAIGHT_DEG)
        if (np.isfinite(theta_s) and np.isfinite(theta_f) and 60.0 <= theta_s <= 180.0 and -150.0 <= theta_f <= -20.0
                and d(theta_s, theta_f) >= 80.0):
            return "hook"
        if abs(theta) >= 155.0 and straight:
            return "横 head"
        if -15.0 <= theta <= 30.0 and straight:
            return "横 tail"
        if 65.0 <= theta <= 115.0 and straight:
            return "竖 head"
        if -115.0 <= theta <= -65.0 and straight:
            return "竖 tail"
        if -155.0 < theta < -115.0 and np.isfinite(taper) and taper >= 1.5:
            return "撇 tail"
        if -60.0 <= theta < -15.0:
            return "down-right"
        return "other"


class BcssMeasurer:
    def __init__(self) -> None:
        self.segmenter = LimbSegmenter()

    def ends(self, name: str, mask: np.ndarray) -> list[BcssEnd]:
        filled = ImageMasks.filled(mask)
        ink = ImageMasks.as_ink(filled)
        out = []
        for k, branch in enumerate(SkeletonBranches.branches(filled)):
            median = branch.rc[::-1]  # the skeleton end point is the tail
            theta_s = BcssEndClassifier.outward(branch.rc, 0.0, min(0.8 * branch.w0, branch.length))
            theta_f = (BcssEndClassifier.outward(branch.rc, 1.8 * branch.w0, 3.5 * branch.w0)
                       if branch.length >= 3.5 * branch.w0 else float("nan"))
            shape = stroke_shape(ink, median, branch.w0, None, BCSS_PX_PER_EM)
            tail = [e for e in shape.ends if e.end == "tail"]
            if not tail:
                reason = next(s.reason for s in shape.skipped if s.part == "tail")
                out.append(BcssEnd(image=name, end_id=k, category=f"skipped: {reason}", theta_deg=float("nan"),
                                   theta_s_deg=theta_s, theta_f_deg=theta_f, w0=branch.w0, end=None, hook=None,
                                   hook_name="", hook_skipped="", branch=branch))
                continue
            end = tail[0]
            theta = -end.direction_deg
            category = BcssEndClassifier.classify(theta, theta_s, theta_f, end.taper, end.tip_rc, mask.shape)
            hook, hook_name, hook_skipped = None, "", ""
            if category == "hook":
                hook, hook_name, hook_skipped = self.hook(ink, median, branch.w0)
            out.append(BcssEnd(image=name, end_id=k, category=category, theta_deg=theta, theta_s_deg=theta_s,
                               theta_f_deg=theta_f, w0=branch.w0, end=end, hook=hook, hook_name=hook_name,
                               hook_skipped=hook_skipped, branch=branch))
        return out

    def hook(self, ink: np.ndarray, median_rc: np.ndarray, w0: float) -> tuple[HookShape | None, str, str]:
        segmentation = self.segmenter.segment(median_rc[:, ::-1] / BCSS_PX_PER_EM, HOOK_TYPE)
        shape: StrokeShape = stroke_shape(ink, median_rc, w0, segmentation, BCSS_PX_PER_EM)
        if shape.hooks:
            return shape.hooks[0], segmentation.name, ""
        reason = next((s.reason for s in shape.skipped if s.part.startswith("hook")), "no hook boundary")
        return None, segmentation.name, reason

    def corners(self, name: str, mask: np.ndarray, excluded: set[str]) -> list[BcssCorner]:
        h, w = mask.shape
        background, count = ndimage.label(~mask)
        border = set(np.unique(np.r_[background[0], background[-1], background[:, 0], background[:, -1]])) - {0}
        ink = ImageMasks.as_ink(mask)
        out = []
        for k in range(1, count + 1):
            if k in border:
                continue
            ys, xs = np.nonzero(background == k)
            if ys.size < MIN_HOLE_PX:
                continue
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            hw, hh = x1 - x0, y1 - y0
            if hw < MIN_HOLE_SIDE_PX or hh < MIN_HOLE_SIDE_PX:
                continue
            columns = np.arange(x0 + int(0.25 * hw), x0 + int(0.75 * hw) + 1)
            rows = np.arange(y0 + int(0.25 * hh), y0 + int(0.75 * hh) + 1)
            above = [self.run(mask, background, border, int(ys[xs == c].min()) - 1, c, -1, vertical=True)
                     for c in columns]
            right = [self.run(mask, background, border, r, int(xs[ys == r].max()) + 1, 1, vertical=False)
                     for r in rows]
            if any(a is None for a in above) or any(r is None for r in right):
                continue
            # 横 centre per column: rows top .. hole top - 1; 竖 centre per row: columns hole right + 1 .. right
            heng = np.polyfit(columns + 0.5, [0.5 * (top + ys[xs == c].min()) for c, top in zip(columns, above)], 1)
            shu = np.polyfit(rows + 0.5, [0.5 * (xs[ys == r].max() + 1 + far + 1) for r, far in zip(rows, right)], 1)
            thick_h = float(np.median([ys[xs == c].min() - top for c, top in zip(columns, above)]))
            thick_v = float(np.median([far - xs[ys == r].max() for r, far in zip(rows, right)]))
            # corner: row = a1 col + b1 and col = a2 row + b2
            a1, b1 = heng
            a2, b2 = shu
            row_c = (a1 * b2 + b1) / (1.0 - a1 * a2)
            col_c = a2 * row_c + b2
            median = np.array([[a1 * x0 + b1, float(x0)], [row_c, col_c], [float(y1 + 1), a2 * (y1 + 1) + b2]])
            key_excluded = name in excluded or f"{name}:{k}" in excluded
            segmentation = self.segmenter.segment(median[:, ::-1] / BCSS_PX_PER_EM, CORNER_TYPE)
            shape = stroke_shape(ink, median, 0.5 * (thick_h + thick_v), segmentation, BCSS_PX_PER_EM)
            if shape.corners:
                out.append(BcssCorner(image=name, hole=k, excluded=key_excluded, corner=shape.corners[0], skipped="",
                                      median_rc=median))
            else:
                reason = next((s.reason for s in shape.skipped if s.part.startswith("corner")), "no corner boundary")
                out.append(BcssCorner(image=name, hole=k, excluded=key_excluded, corner=None, skipped=reason,
                                      median_rc=median))
        return out

    @staticmethod
    def run(mask: np.ndarray, background: np.ndarray, border: set[int], row: int, col: int, step: int,
            vertical: bool) -> int | None:
        """From (row, col) through ink in the given direction: the last ink row (vertical) or column, when the first
        background pixel after it belongs to the border-connected background; else None."""
        h, w = mask.shape
        r, c = row, col
        while 0 <= r < h and 0 <= c < w and mask[r, c]:
            if vertical:
                r += step
            else:
                c += step
        if not (0 <= r < h and 0 <= c < w) or background[r, c] not in border:
            return None
        return r - step if vertical else c - step


class Quartiles:
    @staticmethod
    def of(values: list[float]) -> dict[str, float | int | None]:
        v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
        if len(v) == 0:
            return dict(n=0, median=None, low=None, high=None)
        return dict(n=int(len(v)), median=float(np.median(v)), low=float(np.percentile(v, 25)),
                    high=float(np.percentile(v, 75)))

    @staticmethod
    def text(q: dict[str, float | int | None]) -> str:
        if not q["n"]:
            return "—"
        return f"{q['median']:.2f} [{q['low']:.2f}, {q['high']:.2f}]"


class BcssReport:
    @staticmethod
    def end_values(e: BcssEnd) -> dict[str, float]:
        s = e.end
        horizontal = e.category in ("横 head", "横 tail", "down-right")
        return dict(widest=s.widest, taper=s.taper, tip_extension=s.tip_extension,
                    skeleton_taper=max(s.taper, s.tip_extension) if np.isfinite(s.taper) else float("nan"),
                    overhang_a=s.overhang_above if horizontal else s.overhang_left,
                    overhang_b=s.overhang_below if horizontal else s.overhang_right,
                    width_px=s.width, w0_px=e.w0)

    @staticmethod
    def summary(ends: list[BcssEnd], corners: list[BcssCorner]) -> dict:
        out: dict = dict(ends={}, corners={}, hooks={}, counts={})
        categories = sorted({e.category for e in ends})
        out["counts"]["ends"] = {c: sum(e.category == c for e in ends) for c in categories}
        out["counts"]["images_per_category"] = {c: len({e.image for e in ends if e.category == c}) for c in categories}
        for c in END_CATEGORIES:
            rows = [BcssReport.end_values(e) for e in ends if e.category == c]
            out["ends"][c] = {k: Quartiles.of([r[k] for r in rows]) for k in (rows[0] if rows else {})}
        hooks = [e for e in ends if e.category == "hook"]
        measured = [e.hook for e in hooks if e.hook is not None]
        out["hooks"] = dict(classified=len(hooks), measured=len(measured),
                            skipped=[dict(image=e.image, end_id=e.end_id, reason=e.hook_skipped)
                                     for e in hooks if e.hook is None],
                            names={n: sum(e.hook_name == n for e in hooks) for n in HOOK_TYPE.names},
                            angle_deg=Quartiles.of([h.angle_deg for h in measured]),
                            bend_ratio=Quartiles.of([h.bend_ratio for h in measured]),
                            tip_taper=Quartiles.of([h.tip_taper for h in measured]),
                            limb_width_px=Quartiles.of([h.limb_width for h in measured]))
        for label, keep in (("kept", False), ("excluded", True)):
            part = [c for c in corners if c.excluded == keep]
            measured_c = [c.corner for c in part if c.corner is not None]
            out["corners"][label] = dict(
                holes=len(part), measured=len(measured_c),
                skipped=[dict(image=c.image, hole=c.hole, reason=c.skipped) for c in part if c.corner is None],
                shoulder_before=Quartiles.of([c.shoulder_before for c in measured_c]),
                shoulder_after=Quartiles.of([c.shoulder_after for c in measured_c]),
                mitre_inset=Quartiles.of([c.mitre_inset for c in measured_c]),
                width_before_px=Quartiles.of([c.width_before for c in measured_c]),
                width_after_px=Quartiles.of([c.width_after for c in measured_c]),
                turn_deg=Quartiles.of([c.turn_deg for c in measured_c]))
        return out

    @staticmethod
    def print_tables(summary: dict) -> None:
        reference = {r.category: r for r in REFERENCE}
        print("\nEnd categories (count of ends):", summary["counts"]["ends"])
        print("\n| end | n (reference n) | quantity | measured median [IQR] | reference median [IQR] |")
        print("|---|---|---|---|---|")
        for c in END_CATEGORIES:
            values = summary["ends"][c]
            ref = reference[c]
            for k in ("widest", "taper", "skeleton_taper", "tip_extension", "overhang_a", "overhang_b"):
                if k not in values:
                    continue
                key = "taper" if k == "skeleton_taper" else k
                r = ref.values.get(key)
                if k == "taper":
                    r = None  # the reference taper is skeleton-anchored
                rt = "—" if r is None else f"{r.median:.2f} [{r.low:.2f}, {r.high:.2f}]"
                print(f"| {c} | {values[k]['n']} ({ref.n}) | {k} | {Quartiles.text(values[k])} | {rt} |")
        h = summary["hooks"]
        ref = reference["hook"]
        print(f"\nHooks: {h['classified']} classified, {h['measured']} measured; names {h['names']}; skipped "
              f"{h['skipped']}")
        for k in ("angle_deg", "bend_ratio", "tip_taper", "limb_width_px"):
            r = ref.values.get(k)
            rt = "—" if r is None else f"{r.median:.2f} [{r.low:.2f}, {r.high:.2f}]"
            print(f"| hook | {h[k]['n']} ({ref.n}) | {k} | {Quartiles.text(h[k])} | {rt} |")
        ref = reference["横折 corner"]
        for label in ("kept", "excluded"):
            c = summary["corners"][label]
            print(f"\n横折 corners, {label}: {c['holes']} holes, {c['measured']} measured; skipped {c['skipped']}")
            for k in ("shoulder_before", "shoulder_after", "mitre_inset", "width_before_px", "width_after_px",
                      "turn_deg"):
                r = ref.values.get(k)
                rt = "—" if r is None or label == "excluded" else f"{r.median:.2f} [{r.low:.2f}, {r.high:.2f}]"
                print(f"| corner | {c[k]['n']} ({ref.n}) | {k} | {Quartiles.text(c[k])} | {rt} |")


class Gallery:
    """Inspection crops of measured BCSS ends, hooks and corners (written outside the repository)."""

    TILE: int = 160  # px, BCSS tiles
    GLYPH_TILE: int = 240  # px, glyph overlay tiles

    @staticmethod
    def tile(mask: np.ndarray, centre: np.ndarray, half: float, draw: list[tuple[str, np.ndarray, tuple]],
             label: str, tile_px: int = TILE) -> Image.Image:
        r0, c0 = int(centre[0] - half), int(centre[1] - half)
        side = int(2 * half)
        rgb = np.full((side, side, 3), 255, dtype=np.uint8)
        rr = np.clip(np.arange(r0, r0 + side), 0, mask.shape[0] - 1)
        cc = np.clip(np.arange(c0, c0 + side), 0, mask.shape[1] - 1)
        sub = mask[np.ix_(rr, cc)]
        rgb[sub] = (150, 150, 150)
        image = Image.fromarray(rgb).resize((tile_px, tile_px), Image.NEAREST)
        scale = tile_px / side
        d = ImageDraw.Draw(image)

        def xy(p: np.ndarray) -> tuple[float, float]:
            return ((p[1] - c0) * scale, (p[0] - r0) * scale)

        for kind, points, colour in draw:
            if kind == "line" and np.all(np.isfinite(points)):
                d.line([xy(p) for p in points], fill=colour, width=2)
            elif kind == "dot" and np.all(np.isfinite(points)):
                x, y = xy(points)
                d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=colour, width=2)
            elif kind == "circle" and np.all(np.isfinite(points)):
                x, y = xy(points[:2])
                r = points[2] * scale
                d.ellipse([x - r, y - r, x + r, y + r], outline=colour, width=2)
        d.multiline_text((2, 2), label, fill=(200, 0, 0), font=ImageFont.truetype(str(LABEL_FONT), 11, index=2))
        return image

    @staticmethod
    def sheet(tiles: list[Image.Image], path: Path, columns: int = 10) -> None:
        if not tiles:
            return
        side = tiles[0].width
        rows = (len(tiles) + columns - 1) // columns
        out = Image.new("RGB", (columns * side, rows * side), (255, 255, 255))
        for i, t in enumerate(tiles):
            out.paste(t, ((i % columns) * side, (i // columns) * side))
        path.parent.mkdir(parents=True, exist_ok=True)
        out.save(path)

    @staticmethod
    def write(masks: dict[str, np.ndarray], ends: list[BcssEnd], corners: list[BcssCorner], out_dir: Path) -> None:
        for c in (*END_CATEGORIES, "hook"):
            tiles = []
            for e in [e for e in ends if e.category == c][:60]:
                mask = masks[e.image]
                s = e.end
                draw = [("line", e.branch.rc, (60, 90, 220)), ("line", s.widest_rc, (0, 160, 0)),
                        ("dot", s.tip_rc, (220, 0, 0)), ("dot", s.taper_rc, (240, 140, 0))]
                label = f"{e.image[:-4]}#{e.end_id} w{s.widest:.2f} t{s.taper:.2f}"
                if e.hook is not None:
                    draw += [("circle", np.r_[e.hook.bend_centre_rc, 0.5 * e.hook.bend_width], (200, 0, 200))]
                    label = f"{e.image[:-4]}#{e.end_id} a{e.hook.angle_deg:.0f} b{e.hook.bend_ratio:.2f}"
                tiles.append(Gallery.tile(mask, s.tip_rc, max(20.0, 3.0 * s.width), draw, label))
            Gallery.sheet(tiles, out_dir / f"bcss_{c.replace(' ', '_')}.png")
        tiles = []
        for c in [c for c in corners if c.corner is not None]:
            k = c.corner
            draw = [("line", c.median_rc, (60, 90, 220)), ("line", k.edge_before_rc, (200, 0, 200)),
                    ("line", k.edge_after_rc, (200, 0, 200)), ("dot", k.mitre_rc, (220, 0, 0)),
                    ("dot", k.outermost_rc, (240, 140, 0))]
            label = f"{c.image[:-4]}h{c.hole}{' X' if c.excluded else ''} i{k.mitre_inset:.2f}"
            tiles.append(Gallery.tile(masks[c.image], k.mitre_rc, 3.5 * max(k.width_before, k.width_after), draw,
                                      label))
        Gallery.sheet(tiles, out_dir / "bcss_corners.png")


class ShapeScoreSummary:
    """Aggregates of stroke-shape scores (`--scores` of `bcss` and `glyphs`)."""

    @staticmethod
    def distribution(values: list[float]) -> dict[str, float | int | None]:
        q = Quartiles.of(values)
        v = [x for x in values if np.isfinite(x)]
        return dict(**q, mean=float(np.mean(v)) if v else None)

    @staticmethod
    def categories(parts: list[PartScore], reference: ShapeReference) -> dict:
        """Per reference category: counted parts, missing parts, the part score distribution and per feature the
        scored parts, the mean score and the median measured value."""
        out: dict = {}
        for category in (*reference.ends, *reference.corners, *reference.hooks):
            mine = [p for p in parts if p.category == category.name]
            features = {}
            for f in category.features:
                scored = [x for p in mine for x in p.features if x.feature == f.feature]
                features[f.feature] = dict(n=len(scored), reference_median=f.median,
                                           mean_score=float(np.mean([x.score for x in scored])) if scored else None,
                                           median_value=float(np.median([x.value for x in scored])) if scored
                                           else None)
            out[category.name] = dict(parts=len(mine), missing=sum(p.status != "scored" for p in mine),
                                      score=ShapeScoreSummary.distribution([p.score for p in mine]),
                                      features=features)
        return out

    @staticmethod
    def print_categories(title: str, columns: list[tuple[str, dict]]) -> None:
        """One row per category and feature, one column of mean score (median value) per entry of `columns`."""
        print(f"\n{title}\n")
        print("| category | feature | BCSS median | " + " | ".join(name for name, _ in columns) + " |")
        print("|---|---|---|" + "---|" * len(columns))
        first = columns[0][1]
        for category, entry in first.items():
            cells = []
            for _, c in columns:
                d = c[category]["score"]
                cells.append(f"n {c[category]['parts']}: {d['mean']:.2f}" if d["n"] else "—")
            print(f"| {category} | part | — | " + " | ".join(cells) + " |")
            for feature, f in entry["features"].items():
                cells = []
                for _, c in columns:
                    g = c[category]["features"][feature]
                    cells.append(f"{g['mean_score']:.2f} ({g['median_value']:.2f})" if g["n"] else "—")
                print(f"| {category} | {feature} | {f['reference_median']:.2f} | " + " | ".join(cells) + " |")


class BcssScores:
    """The stroke-shape score of the BCSS samples (`bcss --scores`)."""

    @staticmethod
    def samples(ends: list[BcssEnd], corners: list[BcssCorner]) -> list[tuple[str, str, PartSample]]:
        """(image, part name, sample) of every end of the six end categories, measured hook and kept corner."""
        out = [(e.image, f"end {e.end_id}", PartSample(category=e.category, shape=e.end)) for e in ends
               if e.category in END_CATEGORIES and e.end is not None]
        out += [(e.image, f"hook {e.end_id}", PartSample(category="hook", shape=e.hook)) for e in ends
                if e.category == "hook" and e.hook is not None]
        out += [(c.image, f"corner {c.hole}", PartSample(category="横折 corner", shape=c.corner)) for c in corners
                if c.corner is not None and not c.excluded]
        return out

    @staticmethod
    def reference_difference(samples: list[tuple[str, str, PartSample]]) -> dict:
        """The largest |fitted - BCSS_REFERENCE| of the medians and quartiles, and the features whose counts
        differ."""
        fitted = BCSS_REFERENCE.fitted([s for _, _, s in samples], "BCSS refitted")
        largest, counts = 0.0, []
        for a, b in zip((*fitted.ends, *fitted.corners, *fitted.hooks),
                        (*BCSS_REFERENCE.ends, *BCSS_REFERENCE.corners, *BCSS_REFERENCE.hooks)):
            for fa, fb in zip(a.features, b.features):
                largest = max(largest, abs(fa.median - fb.median), abs(fa.low - fb.low), abs(fa.high - fb.high))
                if fa.n != fb.n:
                    counts.append(f"{a.name} {fa.feature}: {fa.n} against {fb.n}")
        return dict(max_abs_difference=largest, count_differences=counts)

    @staticmethod
    def compute(ends: list[BcssEnd], corners: list[BcssCorner]) -> dict:
        samples = BcssScores.samples(ends, corners)
        plain = StrokeShapeScorer(BCSS_REFERENCE, MissingParts.ZERO)
        images = sorted({image for image, _, _ in samples})
        plain_parts: list[PartScore] = []
        loo_parts: list[PartScore] = []
        rows = []
        for image in images:
            mine = [(name, s) for i, name, s in samples if i == image]
            others = [s for i, _, s in samples if i != image]
            loo = StrokeShapeScorer(BCSS_REFERENCE.fitted(others, f"BCSS without {image}"), MissingParts.ZERO)
            a = [plain.part(name, BCSS_REFERENCE.category(s.category), s.shape) for name, s in mine]
            b = [loo.part(name, loo.reference.category(s.category), s.shape) for name, s in mine]
            a = [p for p in a if np.isfinite(p.score)]
            b = [p for p in b if np.isfinite(p.score)]
            plain_parts += a
            loo_parts += b
            rows.append(dict(image=image, parts=len(a), plain=float(np.mean([p.score for p in a])) if a else None,
                             leave_one_out=float(np.mean([p.score for p in b])) if b else None))
        return dict(
            reference=BcssScores.reference_difference(samples), parts=len(plain_parts),
            image_scores=dict(plain=ShapeScoreSummary.distribution([r["plain"] for r in rows
                                                                    if r["plain"] is not None]),
                              leave_one_out=ShapeScoreSummary.distribution([r["leave_one_out"] for r in rows
                                                                            if r["leave_one_out"] is not None])),
            parts_score=dict(plain=ShapeScoreSummary.distribution([p.score for p in plain_parts]),
                             leave_one_out=ShapeScoreSummary.distribution([p.score for p in loo_parts])),
            categories=dict(plain=ShapeScoreSummary.categories(plain_parts, BCSS_REFERENCE),
                            leave_one_out=ShapeScoreSummary.categories(loo_parts, BCSS_REFERENCE)),
            per_image=rows)

    @staticmethod
    def print_scores(scores: dict) -> None:
        r = scores["reference"]
        print(f"\nShape score of the BCSS samples: {scores['parts']} parts; BCSS_REFERENCE against the reference "
              f"fitted on these samples: max |difference| {r['max_abs_difference']:.2e}, count differences "
              f"{r['count_differences'] or 'none'}")
        for label in ("plain", "leave_one_out"):
            i, p = scores["image_scores"][label], scores["parts_score"][label]
            print(f"| {label} | images {i['n']}: {Quartiles.text(i)}, mean {i['mean']:.3f} | parts {p['n']}: "
                  f"{Quartiles.text(p)}, mean {p['mean']:.3f} |")
        ShapeScoreSummary.print_categories("BCSS part scores per category: mean score (median value)",
                                           [(k, v) for k, v in scores["categories"].items()])


def bcss(images: Path, corner_exclude: str, out: Path | None, gallery: Path | None, scores: Path | None) -> None:
    t0 = time.perf_counter()
    excluded = {s for s in corner_exclude.split(",") if s}
    measurer = BcssMeasurer()
    paths = sorted(images.glob("*.png"))
    ends: list[BcssEnd] = []
    corners: list[BcssCorner] = []
    masks: dict[str, np.ndarray] = {}
    for p in paths:
        mask = ImageMasks.ink(p)
        masks[p.name] = ImageMasks.filled(mask)
        ends += measurer.ends(p.name, mask)
        corners += measurer.corners(p.name, mask, excluded)
    wall = time.perf_counter() - t0
    summary = BcssReport.summary(ends, corners)
    print(f"{len(paths)} images, {len(ends)} branches, {len(corners)} counters with outer 横折 corners, "
          f"{wall:.1f} s")
    BcssReport.print_tables(summary)
    if gallery is not None:
        Gallery.write(masks, ends, corners, gallery)
        print(gallery)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        record = dict(images=len(paths), wall_s=wall, corner_exclude=sorted(excluded), summary=summary,
                      reference=[asdict(r) for r in REFERENCE])
        out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        print(out)
    if scores is not None:
        result = BcssScores.compute(ends, corners)
        BcssScores.print_scores(result)
        scores.parent.mkdir(parents=True, exist_ok=True)
        scores.write_text(json.dumps(dict(images=len(paths), corner_exclude=sorted(excluded), **result),
                                     ensure_ascii=False, indent=1) + "\n")
        print(scores)


@dataclass(frozen=True)
class ReplaySettings:
    """What rebuilds the plans of one `write_glyphs.py --replay-only` obs dir."""
    directory: Path
    label: str  # technique ("none", "ends", "ends(non-default)"), "/dragged", "+path..." (module docstring)
    brush: BrushConfig
    motion: MotionSettings
    technique: TechniqueSettings | None
    contact_path: ContactPathSettings | None
    planner_mode: str

    @staticmethod
    def read(directory: Path) -> "ReplaySettings":
        summary = json.loads((directory / "summary.json").read_text())
        if summary["args"]["replay_only"] != "True":
            raise SystemExit(f"{directory}: not a --replay-only obs dir")
        record = summary["motion"]
        motion_fields = [f.name for f in fields(MotionSettings)]
        unknown = sorted(set(record) - set(motion_fields)
                         - {"technique", "technique_settings", "end_settings", "contact_path"})
        if unknown:
            raise SystemExit(f"{directory}: motion record has unknown fields {unknown}")
        motion = MotionSettings(**{name: record[name] for name in motion_fields})
        label = record.get("technique", "none")
        technique = None
        if label == "ends":
            ends = record["end_settings"]
            if StrokeEndSettings(**{**ends, "body_span": tuple(ends["body_span"])}) != StrokeEndSettings.default():
                raise SystemExit(f"{directory}: end settings differ from StrokeEndSettings.default()")
            technique = TechniqueSettings(**record["technique_settings"])
            if technique != TechniqueSettings.default():
                label = "ends(non-default)"
        elif label != "none":
            raise SystemExit(f"{directory}: technique {label!r}")
        planner = summary["planner"]
        if int(planner["substeps"]) != INK_SUBSTEPS or float(planner.get("swing_window", 0.0)) != 0.0:
            raise SystemExit(f"{directory}: planner {planner} is not reproduced by GlyphPlanner")
        brush = ReplaySettings.recorded_brush(summary["brush"])
        if brush.dragged is not None:
            label += "/dragged"
        contact_path = None
        if "contact_path" in record:
            contact_path = ContactPathSettings(**record["contact_path"])
            label += ("+path" if contact_path == ContactPathSettings.default()
                      else f"+path(arc_threshold_deg={contact_path.arc_threshold_deg:g})")
        return ReplaySettings(directory=directory, label=label, brush=brush, motion=motion, technique=technique,
                              contact_path=contact_path, planner_mode=str(planner["mode"]))

    @staticmethod
    def recorded_brush(record: dict) -> BrushConfig:
        """A recorded brush (`summary.json`'s `brush`): the `BrushConfig` fields with the `dragged` object rebuilt as
        a `DraggedFootprintConfig`; without `dragged`, or with null, a kinematic brush (as `report_planning.py`'s
        `EndInputs.brush`)."""
        dragged = record.get(DRAGGED_KEY)
        return BrushConfig(**{**record, "ink_rgb": tuple(record["ink_rgb"]),
                              DRAGGED_KEY: None if dragged is None else DraggedFootprintConfig.from_record(dragged)})


@dataclass(frozen=True)
class StoredEpisode:
    char: str
    replay_iou: float
    replay_precision: float
    replay_recall: float
    steps: int


@dataclass(frozen=True)
class ShapeJob:
    font: str
    size: float  # m, em box side
    chars: tuple[str, ...]
    replay: ReplaySettings | None  # None: the targets
    stored: tuple[StoredEpisode, ...]  # the obs dir's records of `chars`; () for the targets


@dataclass(frozen=True)
class StrokeRef:
    source: str
    mask: str  # TARGET or the obs dir's technique label
    size: float
    char: str
    stroke: int
    code: str  # cnchar code; "" when untyped
    name: str  # chosen stroke-type name; "" when untyped
    in_range: bool  # every limb within its direction range (True when untyped)


@dataclass(frozen=True)
class EndRecord:
    ref: StrokeRef
    category: str
    shape: EndShape


@dataclass(frozen=True)
class CornerRecord:
    ref: StrokeRef
    category: str
    shape: CornerShape


@dataclass(frozen=True)
class HookRecord:
    ref: StrokeRef
    category: str
    shape: HookShape


@dataclass(frozen=True)
class SkipRecord:
    ref: StrokeRef
    part: str  # "stroke", "head", "tail", "corner k", "hook k"
    reason: str


@dataclass(frozen=True)
class GlyphRecord:
    source: str
    mask: str
    size: float
    char: str
    measured: bool
    reason: str  # why not measured
    strokes: int
    typed: bool
    overlap_diff: float  # max |rebuilt - stored| replay iou / precision / recall; NaN for targets
    steps_diff: int  # |rebuilt - stored| rows; 0 for targets
    seconds: float


@dataclass(frozen=True)
class MeasuredStroke:
    ref: StrokeRef
    mask: np.ndarray  # (h, w) uint8 crop that was measured
    median_rc: np.ndarray  # (M, 2) in the crop
    shape: StrokeShape | None  # None when the stroke was skipped as a whole


@dataclass(frozen=True)
class GlyphScoreRecord:
    source: str
    mask: str
    size: float
    char: str
    score: GlyphShapeScore


@dataclass(frozen=True)
class JobResult:
    glyphs: list[GlyphRecord]
    ends: list[EndRecord]
    corners: list[CornerRecord]
    hooks: list[HookRecord]
    skips: list[SkipRecord]
    scores: list[GlyphScoreRecord]  # target glyphs with `--scores`; empty otherwise


class GlyphShapeMeasurer:
    """Per process: glyph sources, stroke types, one workcell per brush, a replay ink model and planners."""

    def __init__(self, fonts: tuple[str, ...], cache_dir: Path | None) -> None:
        self.sources = GlyphSourceSet(GLYPH_ROOT, list(fonts), cache_dir)
        self.types = StrokeTypeTable(CNCHAR / "stroke-order-jian.json", CNCHAR / "stroke-table.json")
        self.cells: dict[BrushConfig, tuple[Workcell, BrushEpisodeMeasures, BrushInk, PlanInkReplay]] = {}
        self.planners: dict[ReplaySettings, GlyphPlanner] = {}

    def tools(self, brush: BrushConfig) -> tuple[Workcell, BrushEpisodeMeasures, BrushInk, PlanInkReplay]:
        if brush not in self.cells:
            cell = Workcell(REPOSITORY_ROOT, brush)
            ink = DrawingRig.tool_ink(cell, DrawingRig.tool_scene(cell, 1, "brush"), "brush")
            if not isinstance(ink, BrushInk):
                raise TypeError("the brush scene has no BrushInk")
            self.cells[brush] = (cell, BrushEpisodeMeasures(cell, brush), ink, PlanInkReplay(cell.canvas, cell.frame))
        return self.cells[brush]

    def glyph(self, font: str, char: str, size: float, replay: ReplaySettings | None,
              stored: StoredEpisode | None) -> tuple[GlyphRecord, list[MeasuredStroke]]:
        t0 = time.perf_counter()
        label = TARGET if replay is None else replay.label
        brush = BrushConfig.load(REPOSITORY_ROOT / BRUSH) if replay is None else replay.brush
        cell, measures, ink_model, replayer = self.tools(brush)
        glyph = self.sources.lookup(font, char).glyph
        if glyph is None:
            return GlyphRecord(source=font, mask=label, size=size, char=char, measured=False,
                               reason="registration failed", strokes=0, typed=False, overlap_diff=float("nan"),
                               steps_diff=0, seconds=time.perf_counter() - t0), []
        placement = GlyphPlacement.centred(np.asarray(cell.canvas.canvas_map.ur3_centre_xy), size)
        glyph_mask, stroke_masks = measures.glyph_masks(glyph, placement)
        overlap_diff, steps_diff = float("nan"), 0
        ink = None
        if replay is not None:
            if replay not in self.planners:
                self.planners[replay] = GlyphPlanner(cell, replay.motion, replay.planner_mode, replay.technique,
                                                     replay.contact_path)
            plan = self.planners[replay].plan(glyph, placement)
            ink = replayer.replay(plan, ink_model).paper_mask
            rebuilt = glyph_overlap(ink, glyph_mask)
            if stored is not None:
                overlap_diff = max(abs(rebuilt.iou - stored.replay_iou),
                                   abs(rebuilt.precision - stored.replay_precision),
                                   abs(rebuilt.recall - stored.replay_recall))
                steps_diff = abs(len(plan.depth) - stored.steps)
        strokes = self.strokes(glyph, placement, measures, label, size, glyph_mask, stroke_masks, ink)
        types = self.types.types(char, len(glyph.strokes))
        return GlyphRecord(source=font, mask=label, size=size, char=char, measured=True, reason="",
                           strokes=len(glyph.strokes), typed=types is not None, overlap_diff=overlap_diff,
                           steps_diff=steps_diff, seconds=time.perf_counter() - t0), strokes

    def strokes(self, glyph: Glyph, placement: GlyphPlacement, measures: BrushEpisodeMeasures, label: str,
                size: float, glyph_mask: np.ndarray, stroke_masks: list[np.ndarray],
                ink: np.ndarray | None) -> list[MeasuredStroke]:
        shapes = GlyphStrokeShapes(measures.raster, measures.frame.origin_world[:2], self.types)
        out = []
        for m in shapes.measure(shapes.inputs(glyph, placement), glyph_mask, stroke_masks, ink):
            s = m.inputs
            ref = StrokeRef(source=glyph.font, mask=label, size=size, char=glyph.char, stroke=s.stroke, code=s.code,
                            name=s.name, in_range=s.in_range)
            out.append(MeasuredStroke(ref=ref, mask=m.mask, median_rc=s.median_rc, shape=m.shape))
        return out

    @staticmethod
    def records(strokes: list[MeasuredStroke]) -> tuple[list[EndRecord], list[CornerRecord], list[HookRecord],
                                                         list[SkipRecord]]:
        ends, corners, hooks, skips = [], [], [], []
        for m in strokes:
            if m.shape is None:
                skips.append(SkipRecord(ref=m.ref, part="stroke", reason="zero-length median or body width"))
                continue
            for e in m.shape.ends:
                kind = "untyped" if e.limb_kind is None else e.limb_kind.value
                ends.append(EndRecord(ref=m.ref, category=f"{e.end} {kind}", shape=e))
            for c in m.shape.corners:
                corners.append(CornerRecord(ref=m.ref, category=f"{c.kinds[0].value}→{c.kinds[1].value}", shape=c))
            for h in m.shape.hooks:
                hooks.append(HookRecord(ref=m.ref, category=f"{h.kinds[0].value}→{h.kinds[1].value}", shape=h))
            skips += [SkipRecord(ref=m.ref, part=s.part, reason=s.reason) for s in m.shape.skipped]
        return ends, corners, hooks, skips


def shape_task(job: ShapeJob, fonts: tuple[str, ...], cache_dir: Path | None, scores: bool) -> JobResult:
    measurer = GlyphShapeMeasurer(fonts, cache_dir)
    scorer = StrokeShapeScorer(BCSS_REFERENCE, MissingParts.ZERO)
    stored = {e.char: e for e in job.stored}
    result = JobResult(glyphs=[], ends=[], corners=[], hooks=[], skips=[], scores=[])
    for char in job.chars:
        glyph, strokes = measurer.glyph(job.font, char, job.size, job.replay, stored.get(char))
        result.glyphs.append(glyph)
        ends, corners, hooks, skips = GlyphShapeMeasurer.records(strokes)
        result.ends.extend(ends)
        result.corners.extend(corners)
        result.hooks.extend(hooks)
        result.skips.extend(skips)
        if scores and job.replay is None and glyph.measured:
            score = scorer.glyph(tuple(scorer.stroke(m.ref.stroke, m.shape, None, m.ref.in_range) for m in strokes))
            result.scores.append(GlyphScoreRecord(source=job.font, mask=TARGET, size=job.size, char=char,
                                                  score=score))
    return result


class GlyphScores:
    """The stroke-shape scores of the target glyphs (`glyphs --scores`)."""

    @staticmethod
    def compute(records: list[GlyphScoreRecord], fonts: tuple[str, ...]) -> dict:
        sizes = sorted({r.size for r in records})
        groups = [(f, z) for z in sizes for f in fonts]
        if set(MAIN_FONTS) <= set(fonts):
            groups += [(MAIN_POOL, z) for z in sizes]
        out = []
        for font, size in groups:
            mine = [r for r in records if r.size == size and (r.source == font if font != MAIN_POOL
                                                              else r.source in MAIN_FONTS)]
            parts = [p for r in mine for s in r.score.strokes for p in s.parts]
            unscored: dict[str, int] = {}
            for r in mine:
                for s in r.score.strokes:
                    for u in s.unscored:
                        key = f"{u.label}: {u.reason}"
                        unscored[key] = unscored.get(key, 0) + 1
            out.append(dict(source=font, size=size, glyphs=len(mine),
                            glyph_score=ShapeScoreSummary.distribution([r.score.score for r in mine]),
                            parts=len(parts), unscored=sum(unscored.values()),
                            unscored_reasons=dict(sorted(unscored.items(), key=lambda kv: -kv[1])),
                            categories=ShapeScoreSummary.categories(parts, BCSS_REFERENCE),
                            per_glyph={r.char: r.score.score for r in mine}))
        return dict(reference=BCSS_REFERENCE.name, missing=MissingParts.ZERO.value, groups=out)

    @staticmethod
    def print_scores(scores: dict) -> None:
        print("\nShape scores of the target glyphs against BCSS: glyphs, glyph score median [IQR] / mean, counted / "
              "unscored parts\n")
        print("| source | box | glyphs | glyph score | mean | parts | unscored |\n|---|---|---|---|---|---|---|")
        for g in scores["groups"]:
            d = g["glyph_score"]
            print(f"| {g['source']} | {100 * g['size']:.0f} cm | {g['glyphs']} | {Quartiles.text(d)} | "
                  f"{d['mean']:.3f} | {g['parts']} | {g['unscored']} |")
        for size in sorted({g["size"] for g in scores["groups"]}):
            columns = [(g["source"], g["categories"]) for g in scores["groups"] if g["size"] == size]
            ShapeScoreSummary.print_categories(f"Target part scores at {100 * size:.0f} cm: mean score (median value)",
                                               columns)


class ShapeTables:
    """Counts and quartiles per (source, mask, box) and category; the four main sources pooled."""

    @staticmethod
    def group_key(ref: StrokeRef | GlyphRecord) -> tuple[str, str, float]:
        return ref.source, ref.mask, ref.size

    @staticmethod
    def values(record: EndRecord | CornerRecord | HookRecord) -> dict[str, float]:
        names = (END_VALUES if isinstance(record, EndRecord) else
                 CORNER_VALUES if isinstance(record, CornerRecord) else HOOK_VALUES)
        return {n: float(getattr(record.shape, n)) for n in names}

    @staticmethod
    def quartiles(records: list) -> dict:
        if not records:
            return {}
        rows = [ShapeTables.values(r) for r in records]
        return {k: Quartiles.of([r[k] for r in rows]) for k in rows[0]}

    @staticmethod
    def build(result: JobResult) -> dict:
        groups = sorted({ShapeTables.group_key(g) for g in result.glyphs},
                        key=lambda k: (k[2], k[1], (*MAIN_FONTS, k[0]).index(k[0])))
        pooled = sorted({(m, s) for _, m, s in groups})
        out: dict = dict(groups=[])

        def select(items: list, source: str | None, mask: str, size: float) -> list:
            return [x for x in items if x.ref.mask == mask and x.ref.size == size
                    and (x.ref.source == source if source is not None else x.ref.source in MAIN_FONTS)]

        for source, mask, size in [*groups, *[(None, m, s) for m, s in pooled]]:
            glyphs = [g for g in result.glyphs if g.mask == mask and g.size == size
                      and (g.source == source if source is not None else g.source in MAIN_FONTS)]
            if source is None and {g.source for g in glyphs} != set(MAIN_FONTS):
                continue
            ends = select(result.ends, source, mask, size)
            corners = select(result.corners, source, mask, size)
            hooks = select(result.hooks, source, mask, size)
            skips = select(result.skips, source, mask, size)
            typed = [x for x in ends if x.ref.in_range and x.ref.code]
            entry: dict = dict(source=source or MAIN_POOL, mask=mask, size=size,
                               glyphs=len(glyphs), measured=sum(g.measured for g in glyphs),
                               failed={g.char: g.reason for g in glyphs if not g.measured},
                               strokes=sum(g.strokes for g in glyphs),
                               untyped_glyphs=sum(g.measured and not g.typed for g in glyphs),
                               out_of_range_strokes=len({(x.ref.char, x.ref.stroke) for x in [*ends, *skips]
                                                         if not x.ref.in_range}),
                               measured_ends=len(ends), measured_corners=len(corners), measured_hooks=len(hooks),
                               typed_ends=len(typed))
            reasons: dict[str, int] = {}
            for x in skips:
                key = f"{x.part.split(' ')[0]}: {x.reason}" + ("" if x.ref.in_range else " (out of range)")
                reasons[key] = reasons.get(key, 0) + 1
            entry["skipped"] = dict(sorted(reasons.items(), key=lambda kv: -kv[1]))
            diffs = [g.overlap_diff for g in glyphs if np.isfinite(g.overlap_diff)]
            entry["replay_overlap_max_abs_diff"] = max(diffs) if diffs else None
            entry["replay_steps_max_abs_diff"] = max((g.steps_diff for g in glyphs), default=0)
            entry["seconds_per_glyph"] = float(np.mean([g.seconds for g in glyphs])) if glyphs else None
            for part, items in (("ends", ends), ("corners", corners), ("hooks", hooks)):
                kept = [x for x in items if x.ref.in_range]
                categories = sorted({x.category for x in kept})
                entry[part] = {c: dict(n=sum(x.category == c for x in kept),
                                       values=ShapeTables.quartiles([x for x in kept if x.category == c]))
                               for c in categories}
            folds = [x for x in corners if x.ref.in_range]
            entry["corners_all"] = dict(n=len(folds), values=ShapeTables.quartiles(folds))
            kept_hooks = [x for x in hooks if x.ref.in_range]
            entry["hooks_all"] = dict(n=len(kept_hooks), values=ShapeTables.quartiles(kept_hooks))
            out["groups"].append(entry)
        return out

    @staticmethod
    def print_tables(tables: dict, bcss: dict | None) -> None:
        def lead(g: dict) -> str:
            return f"| {g['source']} | {g['mask']} | {100 * g['size']:.0f} cm |"

        def cell(entry: dict | None, value: str) -> str:
            if not entry or value not in entry["values"]:
                return "—"
            return Quartiles.text(entry["values"][value])

        groups = tables["groups"]
        print("\nCounts: glyphs measured / listed, strokes, ends / corners / hooks measured, strokes out of range, "
              "rebuilt replay max |overlap diff|, rows diff, s per glyph")
        print("| source | mask | box | glyphs | strokes | ends | corners | hooks | out of range | overlap diff | "
              "rows diff | s / glyph |")
        print("|" + "---|" * 12)
        for g in groups:
            diff = "—" if g["replay_overlap_max_abs_diff"] is None else f"{g['replay_overlap_max_abs_diff']:.1e}"
            print(f"{lead(g)} {g['measured']} / {g['glyphs']} | {g['strokes']} | {g['measured_ends']} | "
                  f"{g['measured_corners']} | {g['measured_hooks']} | {g['out_of_range_strokes']} | {diff} | "
                  f"{g['replay_steps_max_abs_diff']} | {g['seconds_per_glyph']:.2f} |")
        print("\nSkipped parts (part: reason: count)")
        for g in groups:
            print(f"{lead(g)} " + "; ".join(f"{k}: {v}" for k, v in g["skipped"].items()))
        reference = {r.category: r for r in REFERENCE}
        for bcss_category, category, axes in COMPARED_ENDS:
            a, b = axes.split("/")
            ref = reference[bcss_category]
            print(f"\nEnds '{category}' (BCSS '{bcss_category}', reference widest "
                  f"{ref.values['widest'].median:.2f}): n | widest | taper | tip extension | overhang {a} | "
                  f"overhang {b}")
            if bcss is not None:
                v = bcss["ends"][bcss_category]
                print(f"| BCSS (this metric) | brush | — | {v['widest']['n']} | {Quartiles.text(v['widest'])} | "
                      f"{Quartiles.text(v['taper'])} | {Quartiles.text(v['tip_extension'])} | "
                      f"{Quartiles.text(v['overhang_a'])} | {Quartiles.text(v['overhang_b'])} |")
            for g in groups:
                e = g["ends"].get(category)
                print(f"{lead(g)} {0 if e is None else e['n']} | {cell(e, 'widest')} | {cell(e, 'taper')} | "
                      f"{cell(e, 'tip_extension')} | {cell(e, f'overhang_{a}')} | {cell(e, f'overhang_{b}')} |")
        print("\n折 corners '横→竖(折)' and all 折 corners: n | shoulder before | shoulder after | mitre inset | "
              "all: n | mitre inset")
        if bcss is not None:
            c = bcss["corners"]["kept"]
            print(f"| BCSS (this metric) | brush | — | {c['measured']} | {Quartiles.text(c['shoulder_before'])} | "
                  f"{Quartiles.text(c['shoulder_after'])} | {Quartiles.text(c['mitre_inset'])} | — | — |")
        for g in groups:
            e = g["corners"].get("横→竖(折)")
            a = g["corners_all"]
            print(f"{lead(g)} {0 if e is None else e['n']} | {cell(e, 'shoulder_before')} | "
                  f"{cell(e, 'shoulder_after')} | {cell(e, 'mitre_inset')} | {a['n']} | {cell(a, 'mitre_inset')} |")
        print("\nHooks, all kinds: n | angle (deg) | bend ratio | tip taper; per kind n")
        if bcss is not None:
            h = bcss["hooks"]
            print(f"| BCSS (this metric) | brush | — | {h['measured']} | {Quartiles.text(h['angle_deg'])} | "
                  f"{Quartiles.text(h['bend_ratio'])} | {Quartiles.text(h['tip_taper'])} | — |")
        for g in groups:
            a = g["hooks_all"]
            kinds = ", ".join(f"{k} {v['n']}" for k, v in g["hooks"].items())
            print(f"{lead(g)} {a['n']} | {cell(a, 'angle_deg')} | {cell(a, 'bend_ratio')} | {cell(a, 'tip_taper')} | "
                  f"{kinds} |")


class RecordFile:
    COLUMNS: tuple[str, ...] = ("source", "mask", "box_cm", "char", "stroke", "code", "name", "in_range", "part",
                                "category", *END_VALUES, *[v for v in CORNER_VALUES if v not in END_VALUES],
                                *[v for v in HOOK_VALUES if v not in END_VALUES + CORNER_VALUES], "reason",
                                "boundary")

    @staticmethod
    def write(result: JobResult, path: Path) -> None:
        with gzip.open(path, "wt", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(RecordFile.COLUMNS))
            writer.writeheader()
            for part, items in (("end", result.ends), ("corner", result.corners), ("hook", result.hooks)):
                for x in items:
                    row = RecordFile.base(x.ref, part)
                    row["category"] = x.category
                    row.update({k: f"{v:.4g}" for k, v in ShapeTables.values(x).items()})
                    if not isinstance(x, EndRecord):
                        row["boundary"] = str(x.shape.boundary)
                    writer.writerow(row)
            for x in result.skips:
                row = RecordFile.base(x.ref, "skipped")
                row["category"] = x.part
                row["reason"] = x.reason
                writer.writerow(row)

    @staticmethod
    def base(ref: StrokeRef, part: str) -> dict[str, str]:
        return dict(source=ref.source, mask=ref.mask, box_cm=f"{100 * ref.size:.0f}", char=ref.char,
                    stroke=str(ref.stroke), code=ref.code, name=ref.name, in_range=str(ref.in_range), part=part)


class ShapeJobs:
    @staticmethod
    def stored(directory: Path) -> tuple[str, float, tuple[StoredEpisode, ...]]:
        """(font, size, episodes) of an obs dir; one font and size per dir."""
        episodes = []
        keys = set()
        for line in (directory / "episodes.jsonl").read_text().splitlines():
            log = json.loads(line)
            keys.add((log["job"]["font"], float(log["job"]["size"])))
            o = log["replay_overlap"]
            episodes.append(StoredEpisode(char=str(log["job"]["char"]), replay_iou=float(o["iou"]),
                                          replay_precision=float(o["precision"]), replay_recall=float(o["recall"]),
                                          steps=int(log["steps"])))
        if len(keys) != 1:
            raise SystemExit(f"{directory}: expected one font and box, found {sorted(keys)}")
        font, size = keys.pop()
        return font, size, tuple(episodes)

    @staticmethod
    def build(chars: str, fonts: tuple[str, ...], sizes: tuple[float, ...], dirs: list[Path]) -> list[ShapeJob]:
        jobs = []
        for font in fonts:
            for size in sizes:
                for k in range(0, len(chars), TASK_CHARS):
                    jobs.append(ShapeJob(font=font, size=size, chars=tuple(chars[k:k + TASK_CHARS]), replay=None,
                                         stored=()))
        for directory in dirs:
            replay = ReplaySettings.read(directory)
            font, size, stored = ShapeJobs.stored(directory)
            for k in range(0, len(stored), TASK_CHARS):
                part = stored[k:k + TASK_CHARS]
                jobs.append(ShapeJob(font=font, size=size, chars=tuple(e.char for e in part), replay=replay,
                                     stored=part))
        return jobs


def glyphs(chars_file: Path, fonts: tuple[str, ...], sizes: tuple[float, ...], dirs: list[Path],
           cache_dir: Path | None, workers: int, out_dir: Path, bcss_json: Path | None, scores: Path | None) -> None:
    chars = "".join(chars_file.read_text().split())
    jobs = ShapeJobs.build(chars, fonts, sizes, dirs)
    all_fonts = tuple(sorted({j.font for j in jobs}))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        parts = list(pool.map(shape_task, jobs, [all_fonts] * len(jobs), [cache_dir] * len(jobs),
                              [scores is not None] * len(jobs)))
    wall = time.perf_counter() - t0
    result = JobResult(glyphs=[g for p in parts for g in p.glyphs], ends=[e for p in parts for e in p.ends],
                       corners=[c for p in parts for c in p.corners], hooks=[h for p in parts for h in p.hooks],
                       skips=[s for p in parts for s in p.skips], scores=[x for p in parts for x in p.scores])
    tables = ShapeTables.build(result)
    print(f"{len(jobs)} tasks, {workers} workers, {wall:.1f} s wall; {len(result.glyphs)} glyph masks, "
          f"{len(result.ends)} ends, {len(result.corners)} corners, {len(result.hooks)} hooks, "
          f"{len(result.skips)} skipped parts")
    bcss = None if bcss_json is None else json.loads(bcss_json.read_text())["summary"]
    ShapeTables.print_tables(tables, bcss)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = dict(chars=chars, fonts=list(fonts), sizes=list(sizes), dirs=[str(d) for d in dirs],
                  cache_dir=str(cache_dir) if cache_dir else None, workers=workers, wall_s=wall, tables=tables)
    (out_dir / "glyphs.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    RecordFile.write(result, out_dir / "records.csv.gz")
    print(out_dir / "glyphs.json", out_dir / "records.csv.gz")
    if scores is not None:
        summary = GlyphScores.compute(result.scores, fonts)
        GlyphScores.print_scores(summary)
        scores.parent.mkdir(parents=True, exist_ok=True)
        scores.write_text(json.dumps(dict(chars=chars, **summary), ensure_ascii=False, indent=1) + "\n")
        print(scores)


class OverlaySheets:
    """Inspection tiles of the measured parts of a few characters (module docstring, `overlays`)."""

    @staticmethod
    def tiles(strokes: list[MeasuredStroke], label: str) -> dict[str, list[Image.Image]]:
        out: dict[str, list[Image.Image]] = dict(ends=[], corners=[], hooks=[])
        for m in strokes:
            if m.shape is None:
                continue
            mask = m.mask == INK
            name = f"{label} {m.ref.char}{m.ref.stroke} {m.ref.name}"
            for e in m.shape.ends:
                draw = [("line", m.median_rc, (60, 90, 220)), ("line", e.widest_rc, (0, 160, 0)),
                        ("dot", e.tip_rc, (220, 0, 0)), ("dot", e.taper_rc, (240, 140, 0))]
                text = f"{name} {e.end}\nw{e.widest:.2f} t{e.taper:.2f} x{e.tip_extension:.2f}"
                out["ends"].append(Gallery.tile(mask, e.tip_rc, max(20.0, 2.5 * e.width), draw, text,
                                                Gallery.GLYPH_TILE))
            for c in m.shape.corners:
                draw = [("line", m.median_rc, (60, 90, 220)), ("line", c.edge_before_rc, (200, 0, 200)),
                        ("line", c.edge_after_rc, (200, 0, 200)), ("dot", c.mitre_rc, (220, 0, 0)),
                        ("dot", c.outermost_rc, (240, 140, 0))]
                text = f"{name}\ns{c.shoulder_before:.2f}/{c.shoulder_after:.2f} i{c.mitre_inset:.2f}"
                out["corners"].append(Gallery.tile(mask, c.mitre_rc, 3.0 * max(c.width_before, c.width_after),
                                                   draw, text, Gallery.GLYPH_TILE))
            for h in m.shape.hooks:
                draw = [("line", m.median_rc, (60, 90, 220)),
                        ("circle", np.r_[h.bend_centre_rc, 0.5 * h.bend_width], (200, 0, 200)),
                        ("dot", h.tip_rc, (220, 0, 0)), ("dot", h.taper_rc, (240, 140, 0))]
                text = f"{name}\na{h.angle_deg:.0f} b{h.bend_ratio:.2f} t{h.tip_taper:.2f}"
                out["hooks"].append(Gallery.tile(mask, h.bend_centre_rc, 3.5 * h.limb_width, draw, text,
                                                 Gallery.GLYPH_TILE))
        return out


def overlays(chars: str, fonts: tuple[str, ...], size: float, dirs: list[Path], cache_dir: Path | None,
             out_dir: Path) -> None:
    measurer = GlyphShapeMeasurer(fonts, cache_dir)
    replays = [(ReplaySettings.read(d), ShapeJobs.stored(d)) for d in dirs]
    counts: dict[str, int] = {}
    for font in fonts:
        sheets: dict[str, list[Image.Image]] = dict(ends=[], corners=[], hooks=[])
        settings: list[ReplaySettings | None] = [None, *[r for r, (f, s, _) in replays if f == font and s == size]]
        for replay in settings:
            for char in chars:
                _, strokes = measurer.glyph(font, char, size, replay, None)
                label = TARGET if replay is None else replay.label
                for part, tiles in OverlaySheets.tiles(strokes, label).items():
                    sheets[part] += tiles
        for part, tiles in sheets.items():
            Gallery.sheet(tiles, out_dir / f"{font}_{100 * size:.0f}cm_{part}.png", columns=8)
            counts[f"{font} {part}"] = len(tiles)
    print(f"overlay tiles: {counts}")
    print(out_dir)


@dataclass(frozen=True)
class SyntheticCase:
    name: str
    quantity: str
    measured: float
    expected: float
    note: str


class SyntheticShapes:
    """Masks with known geometry on a `SYNTH_SIDE` px raster (pixel centres at i + 0.5)."""

    @staticmethod
    def grid() -> tuple[np.ndarray, np.ndarray]:
        rows, cols = np.mgrid[0:SYNTH_SIDE, 0:SYNTH_SIDE] + 0.5
        return rows, cols

    @staticmethod
    def capsule(a: np.ndarray, b: np.ndarray, half: float) -> np.ndarray:
        """bool: pixel centres within `half` of the segment a-b."""
        rows, cols = SyntheticShapes.grid()
        p = np.stack([rows, cols], axis=-1)
        d = b - a
        t = np.clip(((p - a) @ d) / float(d @ d), 0.0, 1.0)
        return np.linalg.norm(p - (a + t[..., None] * d), axis=-1) <= half

    @staticmethod
    def mitred(points: np.ndarray, half: float) -> np.ndarray:
        """bool: a polyline of three points as a band of half width `half` with mitred joins and flat ends."""
        a, b, c = points
        n1 = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        n2 = np.array([-(c - b)[1], (c - b)[0]]) / np.linalg.norm(c - b)
        ring = []
        for side in (1.0, -1.0):
            p, q = a + side * half * n1, b + side * half * n1
            r, s = b + side * half * n2, c + side * half * n2
            m = np.linalg.solve(np.stack([q - p, -(s - r)], axis=1), r - p)
            mitre = p + m[0] * (q - p)
            ring.append((p, mitre, s))
        polygon = np.array([ring[0][0], ring[0][1], ring[0][2], ring[1][2], ring[1][1], ring[1][0]])
        rows, cols = SyntheticShapes.grid()
        inside = np.zeros(rows.shape, dtype=bool)
        for i in range(len(polygon)):  # even-odd ray casting over the closed polygon
            p, q = polygon[i], polygon[(i + 1) % len(polygon)]
            crosses = (p[0] > rows) != (q[0] > rows)
            with np.errstate(divide="ignore", invalid="ignore"):
                col = p[1] + (rows - p[0]) * (q[1] - p[1]) / (q[0] - p[0])
            inside ^= crosses & (cols < col)
        return inside

    @staticmethod
    def ink(mask: np.ndarray) -> np.ndarray:
        return np.where(mask, INK, 0).astype(np.uint8)

    @staticmethod
    def segmentation(median_rc: np.ndarray, name: str):
        stroke_type = StrokeType(code="?", names=(name,), fold_count=0, limbs=(StrokeNameParser.limbs(name),))
        return LimbSegmenter().segment(median_rc[:, ::-1] / SYNTH_PX_PER_EM, stroke_type)

    @staticmethod
    def cases() -> list[SyntheticCase]:
        out: list[SyntheticCase] = []
        w = 20.0
        rows, cols = SyntheticShapes.grid()
        median = np.array([[200.0, 115.0], [200.0, 285.0]])
        bar = (np.abs(rows - 200.0) <= w / 2) & (cols >= 100.0) & (cols <= 300.0)
        s = stroke_shape(SyntheticShapes.ink(bar), median, w, None, SYNTH_PX_PER_EM)
        tail = s.ends[1]
        out += [SyntheticCase("square end", "widest", tail.widest, 1.0, "band of 20 px"),
                SyntheticCase("square end", "taper", tail.taper, 0.0, ""),
                SyntheticCase("square end", "overhang_above", tail.overhang_above, 0.0, ""),
                SyntheticCase("square end", "tip_extension", tail.tip_extension, 15.0 / w,
                              "median ends 15 px inside the end")]
        capsule = SyntheticShapes.capsule(np.array([200.0, 110.0]), np.array([200.0, 290.0]), w / 2)
        s = stroke_shape(SyntheticShapes.ink(capsule), median, w, None, SYNTH_PX_PER_EM)
        out += [SyntheticCase("round end", "taper", s.ends[1].taper, 0.5 - np.sqrt(0.25 - 0.16),
                              "semicircle: (r - sqrt(r^2 - (0.4 W)^2)) / W")]
        blob = bar | ((rows - 200.0) ** 2 + (cols - 290.0) ** 2 <= 15.0 ** 2)
        s = stroke_shape(SyntheticShapes.ink(blob), median, w, None, SYNTH_PX_PER_EM)
        out += [SyntheticCase("end blob r 15 px", "widest", s.ends[1].widest, 1.5, "2 r / W"),
                SyntheticCase("end blob r 15 px", "overhang_above", s.ends[1].overhang_above, 0.25, "(r - W / 2) / W"),
                SyntheticCase("end blob r 15 px", "overhang_below", s.ends[1].overhang_below, 0.25, "")]
        half = np.where(cols < 240.0, w / 2, (w / 2) * np.clip((300.0 - cols) / 60.0, 0.0, 1.0))
        tapered = (np.abs(rows - 200.0) <= half) & (cols >= 100.0) & (cols <= 300.0)
        s = stroke_shape(SyntheticShapes.ink(tapered), median, w, None, SYNTH_PX_PER_EM)
        out += [SyntheticCase("linear taper over 3 W", "taper", s.ends[1].taper, 0.8 * 3.0,
                              "continuous; pixel centres at x.5 reach 0.8 W one pixel row early")]
        corner_median = np.array([[100.0, 90.0], [100.0, 300.0], [310.0, 300.0]])
        segmentation = SyntheticShapes.segmentation(corner_median, "横折")
        heng = (np.abs(rows - 100.0) <= 8.0) & (cols >= 80.0) & (cols <= 312.0)
        shu = (np.abs(cols - 300.0) <= 12.0) & (rows >= 92.0) & (rows <= 320.0)
        s = stroke_shape(SyntheticShapes.ink(heng | shu), corner_median, 20.0, segmentation, SYNTH_PX_PER_EM)
        c = s.corners[0]
        out += [SyntheticCase("横折 square corner (W 16 / 24)", "shoulder_before", c.shoulder_before, 0.0, ""),
                SyntheticCase("横折 square corner (W 16 / 24)", "shoulder_after", c.shoulder_after, 0.0, ""),
                SyntheticCase("横折 square corner (W 16 / 24)", "mitre_inset", c.mitre_inset, 0.0, "")]
        rho = 20.0
        outside_arc = (rows - 92.0 - rho) ** 2 + (cols - 312.0 + rho) ** 2 > rho ** 2
        cut = (rows < 92.0 + rho) & (cols > 312.0 - rho) & outside_arc
        s = stroke_shape(SyntheticShapes.ink((heng | shu) & ~cut), corner_median, 20.0, segmentation, SYNTH_PX_PER_EM)
        out += [SyntheticCase("横折 corner rounded r 20 px", "mitre_inset", s.corners[0].mitre_inset,
                              (np.sqrt(2.0) - 1.0) * rho / 20.0, "(sqrt 2 - 1) r / mean W")]
        bump = (rows >= 92.0 - 6.0) & (rows < 92.0) & (cols >= 300.0) & (cols <= 312.0)
        s = stroke_shape(SyntheticShapes.ink(heng | shu | bump), corner_median, 20.0, segmentation, SYNTH_PX_PER_EM)
        out += [SyntheticCase("横折 corner with a 6 px shoulder on the 竖", "shoulder_before",
                              s.corners[0].shoulder_before, 6.0 / 16.0, "6 px / W_h")]
        hw = 24.0
        bend = np.array([300.0, 200.0])
        for angle in (45.0, 62.0, 75.0):
            h = np.array([-np.cos(np.radians(angle)), -np.sin(np.radians(angle))])
            points = np.array([[60.0, 200.0], bend, bend + 1.5 * hw * h])
            hook_median = np.array([points[0], bend, bend + 1.2 * hw * h])
            segmentation = SyntheticShapes.segmentation(hook_median, "竖钩")
            for join, mask, expected, note in (
                    ("round outer join", SyntheticShapes.capsule(points[0], bend, hw / 2)
                     | SyntheticShapes.capsule(bend, points[2], hw / 2),
                     2.0 / (1.0 + np.sin(np.radians(angle / 2.0))), "the inner notch limits the disc"),
                    ("mitred", SyntheticShapes.mitred(points, hw / 2),
                     2.0 / (1.0 + np.sin(np.radians(angle / 2.0))), "2 / (1 + sin(angle / 2))"),
                    ("mitred + disc r 0.8 W", SyntheticShapes.mitred(points, hw / 2)
                     | ((rows - bend[0] + 0.3 * hw) ** 2 + (cols - bend[1]) ** 2 <= (0.8 * hw) ** 2),
                     max(1.6, 2.0 / (1.0 + np.sin(np.radians(angle / 2.0)))), "max(1.6, mitred)")):
                s = stroke_shape(SyntheticShapes.ink(mask), hook_median, hw, segmentation, SYNTH_PX_PER_EM)
                if not s.hooks:
                    out.append(SyntheticCase(f"hook {angle:.0f} deg {join}", "skipped", float("nan"), float("nan"),
                                             "; ".join(f"{k.part}: {k.reason}" for k in s.skipped)))
                    continue
                k = s.hooks[0]
                out += [SyntheticCase(f"hook {angle:.0f} deg {join}", "bend_ratio", k.bend_ratio, expected, note),
                        SyntheticCase(f"hook {angle:.0f} deg {join}", "angle_deg", k.angle_deg, angle, "")]
        return out


def synthetic() -> None:
    print("| case | quantity | measured | expected | note |\n|---|---|---|---|---|")
    for c in SyntheticShapes.cases():
        print(f"| {c.name} | {c.quantity} | {c.measured:.3f} | {c.expected:.3f} | {c.note} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="section", required=True)
    p = sub.add_parser("bcss")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--corner-exclude", default="")
    p.add_argument("--out", type=Path)
    p.add_argument("--gallery", type=Path)
    p.add_argument("--scores", type=Path, help="stroke-shape scores of the samples (plain and leave-one-out)")
    p = sub.add_parser("glyphs")
    p.add_argument("--chars", type=Path, required=True)
    p.add_argument("--fonts", nargs="+", default=list(MAIN_FONTS))
    p.add_argument("--sizes", nargs="+", type=float, default=[0.07, 0.15])
    p.add_argument("--dirs", nargs="*", type=Path, default=[])
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bcss", type=Path, help="bcss section output, printed beside the glyph tables")
    p.add_argument("--scores", type=Path, help="stroke-shape scores of the target glyphs")
    p = sub.add_parser("overlays")
    p.add_argument("--chars", required=True)
    p.add_argument("--fonts", nargs="+", default=list(MAIN_FONTS))
    p.add_argument("--size", type=float, default=0.15)
    p.add_argument("--dirs", nargs="*", type=Path, default=[])
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    sub.add_parser("synthetic")
    args = parser.parse_args()
    if args.section == "bcss":
        bcss(args.images, args.corner_exclude, args.out, args.gallery, args.scores)
    elif args.section == "glyphs":
        glyphs(args.chars, tuple(args.fonts), tuple(args.sizes), args.dirs, args.cache_dir, args.workers,
               args.out_dir, args.bcss, args.scores)
    elif args.section == "overlays":
        overlays(args.chars, tuple(args.fonts), args.size, args.dirs, args.cache_dir, args.out_dir)
    elif args.section == "synthetic":
        synthetic()


if __name__ == "__main__":
    main()
