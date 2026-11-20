"""Registration of a stroke-segmented template glyph onto another font's outline of the same character.

Flow (`StrokeRegistrar.register`):
1. Rasterise the template's stroke outlines and the target outline at the alignment size; fit a `DeformationField`
   (template em -> target em) with `FreeFormAligner`.
2. Map every template stroke outline and median into the target em box with the field, then translate each mapped
   stroke onto the target ink (`StrokeSnapper`).
3. At the partition size: assign the target ink to the nearest mapped stroke masks (`StrokePartitioner.nearest`),
   centre each mapped median on its region (`MedianRefiner`), add the stroke's ink tube, and keep the largest
   component of each region (`MaskOutliner`).
4. Join the ink fragments no component covers to the component they touch most (`FragmentMerger`) and outline each
   component.
5. Trim each centred median to the samples between the first and the last one inside its component, and simplify
   it.

Stroke order and count are the template's. A stroke whose region is empty or whose trimmed median has fewer than two
points makes the registration fail: the result has no glyph and the report names the stroke.

Quality measures in `RegistrationReport` (target ink and outlines rasterised at the partition size):
- ink_assigned_share: share of the target ink inside the union of the registered stroke outlines;
- outline_outside_ink_share: share of that union outside the target ink;
- per stroke: area_ratio = registered outline area / template outline area; share_ratio = area_ratio divided by
  (target ink area / template ink area), 1 when the stroke takes the same share of the ink as in the template;
  median_inside = share of median samples (every `metric_spacing_em`) inside the stroke's own outline;
- iou_global, iou_deformed: IoU of the union of the mapped template strokes with the target ink, for the global map
  alone and with the deformation and the snap;
- min_jacobian_det: smallest det(d f / d p) of the field over the template ink pixels of the alignment raster,
  divided by det of the global map (1 for the global map alone, <= 0 where the deformation folds);
- max_snap_em: the largest translation the snap step applied to a stroke;
- merged_fragment_px: ink pixels joined to a stroke by the fragment merge; per stroke, dropped_px counts the region
  pixels outside its largest component before the merge.
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.measure import approximate_polygon, points_in_poly

from glyph_sources.font_outline import FontOutline
from glyph_sources.fragment_merger import FragmentMerger
from glyph_sources.free_form_aligner import AlignerConfig, AlignmentLevel, FreeFormAligner
from glyph_sources.glyph import Glyph, GlyphStroke
from glyph_sources.mask_outline import MaskOutliner
from glyph_sources.median_refiner import MedianRefiner, MedianRefinerConfig
from glyph_sources.polyline import Polyline
from glyph_sources.ring_raster import RingRasterizer
from glyph_sources.stroke_partition import StrokePartitioner
from glyph_sources.stroke_snap import StrokeSnapConfig, StrokeSnapper


@dataclass(frozen=True)
class RegistrationConfig:
    aligner: AlignerConfig
    partition_size: int            # partition raster side, pixels per em
    median: MedianRefinerConfig    # partition pixels
    tube_cap: float                # tube radius cap, multiple of the stroke's median ink half-width
    outline_tolerance_px: float    # Douglas-Peucker tolerance of the stroke outlines, partition pixels
    median_tolerance_px: float     # Douglas-Peucker tolerance of the output medians, partition pixels
    metric_spacing_em: float       # median sampling step of the median_inside measure
    snap: StrokeSnapConfig         # partition pixels

    @staticmethod
    def default() -> "RegistrationConfig":
        return RegistrationConfig(
            aligner=AlignerConfig(size=128,
                                  levels=(AlignmentLevel(blur_px=4.0, grid=3, iterations=60),
                                          AlignmentLevel(blur_px=2.5, grid=5, iterations=60),
                                          AlignmentLevel(blur_px=1.5, grid=7, iterations=60)),
                                  smoothness=1.0, magnitude=0.1),
            partition_size=256,
            median=MedianRefinerConfig(spacing_px=1.5, search_px=12.0, median_window=5, smooth_sigma=2.0),
            tube_cap=1.25,
            outline_tolerance_px=0.5,
            median_tolerance_px=0.3,
            metric_spacing_em=0.005,
            snap=StrokeSnapConfig(radius_px=20, spacing_px=1.5, penalty_per_px2=0.01),
        )


@dataclass(frozen=True)
class StrokeQuality:
    area_ratio: float          # registered outline area / template outline area
    share_ratio: float         # area_ratio / (target ink area / template ink area)
    median_inside: float       # share of median samples inside the stroke's outline
    dropped_px: int            # region pixels outside its largest component, before the fragment merge
    empty: bool                # no region, or a trimmed median of fewer than 2 points


@dataclass(frozen=True)
class RegistrationReport:
    char: str
    font: str
    template_strokes: int
    registered_strokes: int            # strokes that are not empty
    ink_assigned_share: float
    outline_outside_ink_share: float
    iou_global: float
    iou_deformed: float
    min_jacobian_det: float
    max_snap_em: float                 # largest stroke translation of the snap step
    merged_fragment_px: int            # ink pixels joined to strokes by the fragment merge
    strokes: tuple[StrokeQuality, ...]
    failure: str                       # empty when the registration produced a glyph
    seconds: float


@dataclass(frozen=True)
class RegistrationResult:
    glyph: Glyph | None                # None when the registration failed
    mapped_template: Glyph | None      # template strokes mapped into the target em box; None without target ink
    report: RegistrationReport


class StrokeRegistrar:
    def __init__(self, config: RegistrationConfig) -> None:
        self.config = config
        self._aligner = FreeFormAligner(config.aligner)
        self._align_raster = RingRasterizer(config.aligner.size)
        self._raster = RingRasterizer(config.partition_size)
        self._partitioner = StrokePartitioner(config.tube_cap)
        self._refiner = MedianRefiner(config.median)
        self._outliner = MaskOutliner(config.partition_size, config.outline_tolerance_px)
        self._snapper = StrokeSnapper(config.snap)
        self._merger = FragmentMerger()

    def register(self, template: Glyph, target: FontOutline, font: str) -> RegistrationResult:
        start = time.perf_counter()
        cfg = self.config
        size = cfg.partition_size
        template_outlines = [s.outline for s in template.strokes]
        target_small = self._align_raster.mask(target.rings)
        if not target_small.any():
            return self._failed(template, font, "target outline has no ink", start)
        template_small = self._align_raster.mask(template_outlines)
        field = self._aligner.fit(template_small, target_small)
        rows, cols = np.nonzero(template_small)
        centres = np.stack([(cols + 0.5) / cfg.aligner.size, (rows + 0.5) / cfg.aligner.size], axis=1)
        det = field.jacobian_det(centres) / float(np.prod(field.scale))

        ink = self._raster.mask(target.rings)
        template_ink = self._raster.mask(template_outlines)
        ink_ratio = float(ink.sum()) / float(template_ink.sum())
        outside_distance = distance_transform_edt(~ink)
        mapped_outlines: list[np.ndarray] = []
        mapped_medians: list[np.ndarray] = []
        shifts: list[float] = []
        for stroke in template.strokes:
            median_px = field.apply(stroke.median) * size - 0.5
            shift_px = self._snapper.shift(median_px, outside_distance)
            mapped_outlines.append(field.apply(stroke.outline) + shift_px / size)
            mapped_medians.append(field.apply(stroke.median) + shift_px / size)
            shifts.append(float(np.linalg.norm(shift_px)) / size)
        mapped_masks = np.stack([self._raster.mask([o]) for o in mapped_outlines])
        global_outlines = [field.global_only().apply(s.outline) for s in template.strokes]
        iou_deformed = self._iou(mapped_masks.any(axis=0), ink)
        iou_global = self._iou(self._raster.mask(global_outlines), ink)

        nearest = self._partitioner.nearest(ink, mapped_masks)
        ink_distance = distance_transform_edt(ink)
        centred: list[np.ndarray] = []
        components: list[np.ndarray] = []
        dropped: list[int] = []
        for median_em, region_seed in zip(mapped_medians, nearest):
            median_px = self._refiner.refine(median_em * size - 0.5, ink_distance, region_seed)
            region = ink & (region_seed | self._partitioner.tube(median_px, ink_distance))
            first = self._outliner.outline(region)
            centred.append(median_px)
            components.append(first.component)
            dropped.append(first.dropped_px)
        components, merged_px = self._merger.merge(ink, components)

        strokes: list[GlyphStroke] = []
        qualities: list[StrokeQuality] = []
        failure = ""
        for index, (median_px, component, stroke) in enumerate(zip(centred, components, template.strokes)):
            outline = self._outliner.outline(component)
            median = self._trim(median_px, outline.component)
            empty = len(outline.polygon) < 3 or len(median) < 2
            if empty:
                qualities.append(StrokeQuality(0.0, 0.0, 0.0, dropped[index], True))
                if not failure:
                    failure = f"stroke {index}: empty region or median"
                continue
            median_em_out = (approximate_polygon(median, cfg.median_tolerance_px) + 0.5) / size
            area_ratio = Polyline.polygon_area(outline.polygon) / Polyline.polygon_area(stroke.outline)
            samples = Polyline.resample(median_em_out, cfg.metric_spacing_em)
            inside = float(np.mean(points_in_poly(samples, outline.polygon)))
            strokes.append(GlyphStroke(outline=outline.polygon, median=median_em_out))
            qualities.append(StrokeQuality(area_ratio, area_ratio / ink_ratio, inside, dropped[index], False))

        union = self._raster.mask([s.outline for s in strokes]) if strokes else np.zeros_like(ink)
        assigned = float((union & ink).sum()) / float(ink.sum())
        outside = float((union & ~ink).sum()) / float(max(1, union.sum()))
        glyph = None if failure else Glyph(char=template.char, font=font, strokes=tuple(strokes))
        mapped_template = Glyph(char=template.char, font=template.font, strokes=tuple(
            GlyphStroke(outline=o, median=m) for o, m in zip(mapped_outlines, mapped_medians)))
        report = RegistrationReport(
            char=template.char, font=font, template_strokes=len(template.strokes),
            registered_strokes=sum(not q.empty for q in qualities), ink_assigned_share=assigned,
            outline_outside_ink_share=outside, iou_global=iou_global, iou_deformed=iou_deformed,
            min_jacobian_det=float(det.min()), max_snap_em=max(shifts), merged_fragment_px=merged_px,
            strokes=tuple(qualities), failure=failure,
            seconds=time.perf_counter() - start)
        return RegistrationResult(glyph=glyph, mapped_template=mapped_template, report=report)

    @staticmethod
    def _trim(median_px: np.ndarray, component: np.ndarray) -> np.ndarray:
        """Samples from the first to the last one inside `component` (nearest pixel)."""
        height, width = component.shape
        rows = np.clip(np.rint(median_px[:, 1]).astype(int), 0, height - 1)
        cols = np.clip(np.rint(median_px[:, 0]).astype(int), 0, width - 1)
        inside = np.flatnonzero(component[rows, cols])
        if len(inside) == 0:
            return median_px[:0]
        return median_px[inside[0]:inside[-1] + 1]

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        return float((a & b).sum()) / float(max(1, (a | b).sum()))

    @staticmethod
    def _failed(template: Glyph, font: str, reason: str, start: float) -> RegistrationResult:
        report = RegistrationReport(
            char=template.char, font=font, template_strokes=len(template.strokes), registered_strokes=0,
            ink_assigned_share=0.0, outline_outside_ink_share=0.0, iou_global=0.0, iou_deformed=0.0,
            min_jacobian_det=0.0, max_snap_em=0.0, merged_fragment_px=0, strokes=(), failure=reason,
            seconds=time.perf_counter() - start)
        return RegistrationResult(glyph=None, mapped_template=None, report=report)
