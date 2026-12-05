"""The stroke network's samples: single strokes of stroke-segmented glyphs, each in the canvas frame of its glyph.

`StrokeDataBuilder(source_set, brush, knots).build(chars, fonts)`: for each (font, char) the glyph's strokes
(`GlyphSourceSet.glyph`; a failed registration is skipped), normalised together (`StrokeSequence.of`); per stroke a
`StrokeSample`: its outline and median in canvas mm, its `StrokeFrame`, and the imitation label: the start rows
`MaskPathInit` makes from the stroke alone (median, own region), their pressed part resampled by arc length to
`knots` knots in the stroke's normalised frame.
`StrokeData.save(path)` / `load(path)`: one `.npz` (outlines and medians concatenated with offsets; the base knots
when every sample has them). A sample's `base` is the start rows `MaskPathInit` makes from its outline and median, as
knots in its frame (`StrokeDataBuilder.label`), the path a residual network corrects; `with_base(samples)` adds it.
`augment(sample, rng, max_turn_deg, scale)`: the sample rotated by a uniform angle within ±`max_turn_deg` and scaled
by a uniform factor in [1 - `scale`, 1 + `scale`] about its frame's centre (outline, median and label knots in mm,
depth scaled with the size), its frame recomputed from the moved outline and the label renormalised.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from glyph_sources.registered_font import RegistrationError
from glyph_sources.ring_raster import RingRasterizer
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush_learning.mask_path_init import MaskPathInit, MaskPathSettings
from ur3_draw.brush_learning.mask_strokes import MaskStroke
from ur3_draw.brush_learning.norm_mask import CANVAS_MM, PX_PER_MM
from ur3_draw.brush_learning.stroke_frame import StrokeFrame
from ur3_draw.brush_learning.stroke_sequence import StrokeSequence
from ur3_draw.config.brush_config import BrushConfig


@dataclass(frozen=True)
class StrokeSample:
    name: str  # "<font>:<char>#<stroke>"
    outline_mm: np.ndarray  # (N, 2) canvas mm
    median_mm: np.ndarray  # (M, 2) canvas mm, writing direction
    frame: StrokeFrame
    knots: np.ndarray  # (K, 6) imitation label, normalised frame
    base: np.ndarray | None = None  # (K, 6) the rule's start rows as knots, normalised frame


def resample_rows(rows: np.ndarray, k: int) -> np.ndarray:
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(rows[:, :2], axis=0), axis=1))])
    if arc[-1] <= 0.0:
        return np.repeat(rows[:1], k, axis=0)
    at = np.linspace(0.0, arc[-1], k)
    return np.stack([np.interp(at, arc, rows[:, c]) for c in range(rows.shape[1])], axis=1)


class StrokeDataBuilder:
    def __init__(self, source_set: GlyphSourceSet, brush: BrushConfig, knots: int) -> None:
        self.source_set = source_set
        self.knots = knots
        drag = brush.dragged
        self.path = MaskPathSettings()
        self.init = MaskPathInit(self.path, drag.k_width, drag.lag_touch * 1000.0, drag.k_lag,
                                 brush.max_depth * 1000.0)
        self.raster = RingRasterizer(int(round(CANVAS_MM * PX_PER_MM)))

    def stroke_mask(self, outline_mm: np.ndarray) -> np.ndarray:
        return self.raster.mask([outline_mm / CANVAS_MM])

    def label(self, outline_mm: np.ndarray, median_mm: np.ndarray, frame: StrokeFrame) -> np.ndarray:
        region = self.stroke_mask(outline_mm)
        plan = self.init.plan([MaskStroke(centreline_mm=median_mm, region=region)], region, PX_PER_MM)
        pressed = plan.rows[1 + self.path.descend_rows - 1:len(plan.rows) - self.path.lift_rows]
        return frame.to_norm(resample_rows(pressed, self.knots))

    def build(self, chars: list[str], fonts: list[str]) -> list[StrokeSample]:
        samples = []
        for font in fonts:
            for char in chars:
                try:
                    glyph = self.source_set.glyph(font, char)
                except (RegistrationError, KeyError):
                    continue
                seq = StrokeSequence.of([s.outline for s in glyph.strokes], [s.median for s in glyph.strokes])
                for k, (outline, median) in enumerate(zip(seq.outlines_mm, seq.medians_mm)):
                    frame = StrokeFrame.of_outline(outline)
                    samples.append(StrokeSample(name=f"{font}:{char}#{k}", outline_mm=outline, median_mm=median,
                                                frame=frame, knots=self.label(outline, median, frame)))
        return samples


def augment(sample: StrokeSample, rng: np.random.Generator, max_turn_deg: float, scale: float) -> StrokeSample:
    a = np.radians(rng.uniform(-max_turn_deg, max_turn_deg))
    f = rng.uniform(1.0 - scale, 1.0 + scale)
    r = f * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    c = sample.frame.centre_mm

    def move(p: np.ndarray) -> np.ndarray:
        return (p - c) @ r.T + c

    outline = move(sample.outline_mm)
    frame = StrokeFrame.of_outline(outline)

    def renorm(knots: np.ndarray) -> np.ndarray:
        mm = knots.copy()
        mm[:, :2] = move(knots[:, :2] * (sample.frame.size_mm / 2.0) + c)
        mm[:, 2] = knots[:, 2] * sample.frame.size_mm * f
        return frame.to_norm(mm)

    return StrokeSample(name=sample.name, outline_mm=outline, median_mm=move(sample.median_mm), frame=frame,
                        knots=renorm(sample.knots), base=None if sample.base is None else renorm(sample.base))


def with_base(builder: StrokeDataBuilder, samples: list[StrokeSample]) -> list[StrokeSample]:
    return [replace(s, base=builder.label(s.outline_mm, s.median_mm, s.frame)) for s in samples]


class StrokeData:
    @staticmethod
    def save(path: Path, samples: list[StrokeSample]) -> None:
        outlines = [s.outline_mm for s in samples]
        medians = [s.median_mm for s in samples]
        np.savez_compressed(
            path, names=np.array([s.name for s in samples]),
            outlines=np.concatenate(outlines), outline_ends=np.cumsum([len(o) for o in outlines]),
            medians=np.concatenate(medians), median_ends=np.cumsum([len(m) for m in medians]),
            frames=np.array([[*s.frame.centre_mm, s.frame.size_mm] for s in samples]),
            knots=np.stack([s.knots for s in samples]),
            **({"base": np.stack([s.base for s in samples])} if all(s.base is not None for s in samples) else {}))

    @staticmethod
    def load(path: Path) -> list[StrokeSample]:
        d = np.load(path)
        o = np.split(d["outlines"], d["outline_ends"][:-1])
        m = np.split(d["medians"], d["median_ends"][:-1])
        base = d["base"] if "base" in d.files else [None] * len(d["names"])
        return [StrokeSample(name=str(n), outline_mm=oo, median_mm=mm,
                             frame=StrokeFrame(centre_mm=f[:2].copy(), size_mm=float(f[2])), knots=k, base=b)
                for n, oo, mm, f, k, b in zip(d["names"], o, m, d["frames"], d["knots"], base)]
