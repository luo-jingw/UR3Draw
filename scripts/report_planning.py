"""Tables and images of the brush planning observations, from the outputs of `scripts/write_glyphs.py`.

Sections:
- `table --dirs D1 D2 ... [--by size,font] [--ink replay|ink] [--pool LABEL]`: one row per (obs dir, group), or per
  group of all dirs pooled under LABEL, with the episodes'
  glyph overlap (mean iou, precision, recall), the clipped share, the pooled per-sample width error (ink run - own
  glyph run, samples not at a crossing: mean, mean |.|, p95 |.|, missed share), its value in the tip-set band
  (heading within `BAND_DEG` of the tip-set direction), the per-stroke mean width error (p50 / p95 of |stroke mean|),
  and for `ink`: the press-depth error (mean, p95, by planned depth rate), tip error, IK failures, limit counts,
  steps and seconds per character. Printed as a Markdown table and written to `--out` as JSON.
- `arc --out F`: ISSUE-009 on a synthetic stroke: an arc of `ARC_RADIUS`, constant width `ARC_WIDTH`, drawn clockwise
  in the view over `ARC_SWEEP_DEG`, its heading passing the tip-set direction mid-way. Planned naive and with the
  direction term; the ideal-tracking ink (`PlanInkReplay` on a `BrushInk`) is measured across the heading at every
  sample after the first `ARC_SKIP` of travel. Rows: heading minus tip-set direction in bins, measured width and planned depth per planner (mm).
- `images --canonical F [--compare G] --chars C --out-dir D`: per episode of the given characters, a strip of the
  glyph raster, the paper mask and the last `cam_high` and wrist frames of F; with `--compare`, the glyph raster and
  the paper masks of F and G side by side (crops around the glyph).
- `ends [--canonical-files F1 F2 ...] [--dirs D1 ...] [--cache-dir C] [--radius-em R] [--sectors N] [--workers W]
  [--out J]`: stroke-end metrics (`draw_metrics/stroke_end_overlap.py`) of existing episodes.
  - Inputs: canonical brush files (`write_glyphs.py`, `generate_glyph_batch.py`; the arm ink is
    `arrays/paper_mask`) and `write_glyphs.py --replay-only` obs dirs (`summary.json`, `episodes.jsonl`).
  - Per episode, the glyph is rebuilt from its source (`GlyphSourceSet`, through the registration cache under
    `--cache-dir` when given) and the plan from the recorded placement, planner mode, motion, technique and brush.
    Canonical files give these in their episode attributes and generation brush; obs dirs in `summary.json`, with
    the placement centred on the canvas centre. The ideal-tracking ink is recomputed with `PlanInkReplay`.
  - The recorded `motion` (`GlyphPlanner.motion_record`) holds the `MotionSettings` fields and, in files written
    since the stroke-end technique, `technique` ("none" or "ends"), `technique_settings` and `end_settings`; files
    without `technique` were written without a technique. `GlyphPlanner` plans "ends" with
    `StrokeEndSettings.default()`, so a file recording other end settings is refused. Plans with the dragged
    model's contact path also record `contact_path` (`ContactPathSettings`); without it the handle ran on the
    samples.
  - The recomputed whole-glyph overlaps and plan rows are printed against the stored `replay_overlap`,
    `glyph_overlap` and row count.
  - End points (`END_POINTS`): per stroke the first (head) and last (tail) point of the original median ("original")
    and of the median extended to the outline (`StrokeEndAnalyzer(StrokeEndSettings.default())`, "extended"),
    placed with the episode's placement and mapped to raster pixels as `GlyphRasterizer` maps outlines. Every
    measure below is reported for both sets. Each end also gets the stroke's end class from the same analysis:
    entry `exposed` / `hidden` at heads, exit `tapered` / `returning` at tails (`END_CLASSES`), for either technique.
  - Disc radius R = `--radius-em` x the em box side. Per (technique, end points, source, box, ink: replay / arm),
    for head and tail ends and for each end class separately, with the whole-glyph and the own-stroke reference:
    mean per-end IoU / precision / recall, their pooled values (pixel counts summed over the ends), the share of
    ends without ink in the disc, and S3 with `--sectors` sectors (mean per end, and the per-stroke mean of head and
    tail, the paper's S3); steps per character of the rebuilt plans.
  - Width against distance from an end: stations every `END_SPACING_EM` em along the median (original or extended,
    as the end points) from each end, up to `END_REACH_EM` em or half the median; ink width minus own-outline width,
    stations at a crossing (`CROSSING_MARGIN`) or outside their own outline excluded, binned at `END_BIN_EDGES_EM` em.
  - The technique of a group is "none", "ends" (`TechniqueSettings.default()`) or "ends(field=value, ...)" with the
    fields that differ from the default, followed by "+path" for a contact path with `ContactPathSettings.default()`
    or "+path(field=value)" for another, so runs with different settings are not pooled.
  - The four main sources are also pooled per (technique, end points, box). Tables are printed and written to
    `--out` as JSON. The work runs in `--workers` spawned processes, one task per canonical file or per
    `END_TASK_EPISODES` obs-dir episodes.
- `ends-synthetic [--out J]`: the stroke-end metrics on synthetic masks with known overlap, printed next to the
  expected values: continuous areas of the shapes from `SYNTH_SUPERSAMPLE`^2 sub-pixel samples, S3 where it follows
  from the definition, and the width profile of a round-tipped stroke whose ink stops short, from the circle's chord.
  Not asserted.

- `contact [--canonical-files F1 ...] [--dirs D1 ...] [--cache-dir C] [--workers W] [--out J]`: where the
  footprint's contact (`BrushFootprint.centre_xy`, the belly centre; the handle axis for the kinematic model) lies on
  the row of each body sample of the plans rebuilt as in `ends`. Under ideal tracking the plan's tips and yaw
  (`PlanInkReplay`) are fed to `BrushInk` of the recorded brush; for canonical files also the stored tips
  (`obs/pen_tip_world`) and tool yaw (`arrays/yaw`; the episode's `pen_yaw` at every step in files written before the
  yaw was stored), and the rebuilt mask is compared with `arrays/paper_mask`. Per sample: the distance from the contact to the stroke's planned sample
  polyline (the median the handle follows without a contact path and the contact path with one, extended for `ends`)
  and to the sample itself. Corners
  (`MedianGeometry.corners`): a run of samples whose turn between the chords over `CORNER_ARM` of arc before and
  after exceeds `CORNER_DEG` holds one vertex, its largest turn; a corner window holds the samples from a vertex to
  `CORNER_AFTER` of arc after it. Per (model, technique, ink, box, source), and the four main sources pooled: the
  sample count and the lifted samples (no footprint on the row), mean / p95 / max of the distance to the median over
  all samples, at the vertices and in the windows, and of the distance to the own sample. Printed and written to
  `--out` as JSON.

Usage (repository root):
  .venv/bin/python scripts/report_planning.py table --dirs runs/brush/planning/replay/default_naive --by size
  OMP_NUM_THREADS=1 .venv/bin/python scripts/report_planning.py ends --workers 6 --out runs/brush/technique_metrics/x.json \
      --canonical-files data/generated/ur3/phase4_planning/grid_default_direction_15_*.canonical.h5
"""

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from draw_metrics.brush_episode_measures import PROBE_REACH, PROBE_STEP, BrushEpisodeMeasures
from draw_metrics.glyph_overlap import GlyphOverlap, GlyphRasterizer, glyph_overlap
from draw_metrics.stroke_end_overlap import (EndOverlap, EndStations, EndWidthProbe, EndWidthProfile,
                                             end_width_profile, own_stroke_ink, start_end_similarity,
                                             stroke_end_overlap)
from draw_metrics.stroke_width import StrokeWidthProbe
from glyph_sources.font_catalog import FontCatalog
from glyph_sources.glyph import Glyph, GlyphStroke
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from glyph_sources.registered_font import RegisteredFontSource
from glyph_sources.source_set import GlyphSourceSet
from glyph_sources.stroke_registration import RegistrationConfig, StrokeRegistrar
from ur3_draw.brush.footprint_factory import build_footprint_model
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.brush_planning.contact_path import ContactPathSettings
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.glyph_planner import GlyphPlanner
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.press_planner import PressPlanner
from ur3_draw.brush_planning.stroke_ends import EntryKind, ExitKind, StrokeEndAnalyzer, StrokeEndSettings
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler
from ur3_draw.brush_planning.stroke_technique import TechniqueSettings
from ur3_draw.brush_planning.target_builder import BrushPlan, BrushTargetBuilder, MotionSettings
from ur3_draw.config.brush_config import DRAGGED_KEY, BrushConfig
from ur3_draw.config.dragged_footprint_config import DraggedFootprintConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEP_DT, INK_SUBSTEPS, BrushInk
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
TEMPLATE_FONT: str = "makemeahanzi"
BAND_DEG: float = 20.0  # as scripts/write_glyphs.py
CROSSING_MARGIN: float = 0.0003  # m, as scripts/write_glyphs.py
RATE_BINS_MM: tuple[float, ...] = (0.0, 0.1, 0.5, 1.0, 1.5, 2.5)  # planned depth change per step
CROP_MARGIN: float = 0.01  # m around the em box
POOL_STRIDE: int = 100000  # episode index offset per pooled obs dir
LABEL_FONT: Path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
PAPER_RGB: tuple[int, int, int] = (247, 243, 232)
INK_RGB: tuple[int, int, int] = (24, 22, 20)
GLYPH_RGB: tuple[int, int, int] = (190, 60, 40)
ARC_RADIUS: float = 0.03  # m
ARC_WIDTH: float = 0.006  # m
ARC_SWEEP_DEG: float = 330.0
ARC_EM: float = 0.1  # m, em box of the synthetic glyph
ARC_BAND_DEG: float = 30.0  # heading band around the tip-set direction in the summary
ARC_SKIP: float = 0.015  # m of travel after the touch-down left out of the measurement
ARC_BIN_DEG: float = 15.0
ARC_MOTION: MotionSettings = MotionSettings(spacing=0.002, travel_step=0.004, lift_height=0.045, approach_height=0.008,
                                            approach_step=0.002, plunge_step=0.0005, rise_step=0.002, dwell_steps=0,
                                            depth_lead_steps=0)  # as scripts/write_glyphs.py
END_RADIUS_EM: float = 0.04  # default disc radius of the end metrics, em box sides
END_SECTORS: int = 8  # default S3 sectors
END_SPACING_EM: float = 0.005  # station spacing along the median from an end
END_REACH_EM: float = 0.12  # stations up to this arc length from an end, and at most half the median
END_BIN_EDGES_EM: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12)
END_KINDS: tuple[str, str] = ("head", "tail")
END_POINTS: tuple[str, str] = ("original", "extended")  # median end points: as recorded, or extended to the outline
END_CLASSES: tuple[tuple[int, str], ...] = ((0, EntryKind.EXPOSED.value), (0, EntryKind.HIDDEN.value),
                                            (1, ExitKind.TAPERED.value), (1, ExitKind.RETURNING.value))
END_REFERENCES: tuple[str, str] = ("glyph", "own")
END_TASK_EPISODES: int = 25  # obs-dir episodes per worker task
FONT_ORDER: tuple[str, ...] = ("makemeahanzi", "ma_shan_zheng", "lxgw_wenkai", "noto_serif_sc", "zhi_mang_xing")
MAIN_POOL: str = "main four"  # label of the four main sources pooled
CORNER_ARM: float = 0.004  # m of median before and after a sample for its turn angle (contact)
CORNER_DEG: float = 45.0  # turn above which a sample is at a corner (contact)
CORNER_AFTER: float = 0.010  # m of median after a corner vertex in its window (contact)
CONTACT_MODELS: tuple[str, str] = ("kinematic", "dragged")  # indexed by `BrushConfig.dragged is not None`
SYNTH_PX_PER_M: float = 4000.0  # as configs/brush.json
SYNTH_SIDE: float = 0.04  # m, side of the synthetic raster
SYNTH_RADIUS_PX: float = 24.0  # 6 mm, the disc radius at a 15 cm box
SYNTH_HALF_WIDTH_PX: float = 12.0  # half-width of the synthetic stroke, 3 mm
SYNTH_SHIFT_PX: float = 6.0  # tip shortening / overshoot, 1.5 mm
SYNTH_SUPERSAMPLE: int = 16
SYNTH_SPACING: float = 0.00025  # m between width stations
SYNTH_REACH: float = 0.006  # m
SYNTH_BIN_EDGES: tuple[float, ...] = (0.0, 0.0005, 0.001, 0.0015, 0.003, 0.006)  # m


def view_to_world(angle_deg: float | np.ndarray) -> np.ndarray:
    """Unit world xy of top-down view angles (0 = view right = world +y, 90 = view up = world -x)."""
    a = np.radians(angle_deg)
    return np.stack([-np.sin(a), np.cos(a)], axis=-1)


def arc(out: Path | None) -> None:
    brush = BrushConfig.load(REPOSITORY_ROOT / BRUSH)
    cell = Workcell(REPOSITORY_ROOT, brush)
    centre = np.asarray(cell.canvas.canvas_map.ur3_centre_xy)
    placement = GlyphPlacement.centred(centre, ARC_EM)
    crossing = brush.tip_set_angle_deg + 90.0  # polar angle where the clockwise heading equals the tip set
    polar = np.linspace(crossing + ARC_SWEEP_DEG / 2, crossing - ARC_SWEEP_DEG / 2, 661)
    outer = centre + (ARC_RADIUS + ARC_WIDTH / 2) * view_to_world(polar)
    inner = centre + (ARC_RADIUS - ARC_WIDTH / 2) * view_to_world(polar[::-1])
    median = centre + ARC_RADIUS * view_to_world(polar)

    def to_em(painter: np.ndarray) -> np.ndarray:
        rel = (painter - placement.top_left_xy) / placement.size
        return rel[:, ::-1]

    glyph = Glyph(char="arc", font="synthetic", strokes=(GlyphStroke(outline=to_em(np.vstack([outer, inner])),
                                                                     median=to_em(median)),))
    scene = DrawingRig.tool_scene(cell, 1, "brush")
    ink = DrawingRig.tool_ink(cell, scene, "brush")
    raster = PaperRaster(cell.paper_centre, np.asarray(cell.canvas.paper.size_xy), brush.paper_px_per_m)
    probe = StrokeWidthProbe(raster, 0.00005, 0.03)
    planners = {"naive": PressPlanner(brush, False, INK_SUBSTEPS), "direction": PressPlanner(brush, True, INK_SUBSTEPS)}
    replay = PlanInkReplay(cell.canvas, cell.frame)
    columns: dict[str, np.ndarray] = {}
    heading_view = np.zeros(0)
    for name, planner in planners.items():
        model = build_footprint_model(brush, INK_SUBSTEP_DT)
        builder = BrushTargetBuilder(StrokeProfiler(), planner, model, cell.canvas, ARC_MOTION)
        plan = builder.build([(glyph, placement)])
        mask = replay.replay(plan, ink).paper_mask
        stroke = plan.strokes[0]
        h = stroke.profile.heading
        runs = probe.runs(mask, stroke.samples.xy + cell.frame.origin_world[None, :2],
                          np.stack([-h[:, 1], h[:, 0]], axis=1))
        columns[name] = 1e3 * runs.width
        columns[f"{name} depth"] = 1e3 * stroke.profile.depth
        heading_view = np.degrees(np.arctan2(-h[:, 0], h[:, 1])) % 360.0
    travel = np.arange(len(heading_view)) * 2.0
    keep = travel > 1e3 * ARC_SKIP  # past the touch-down transient
    offset = (heading_view - brush.tip_set_angle_deg + 180.0) % 360.0 - 180.0
    names = list(planners)
    print(f"arc R {1e3 * ARC_RADIUS:.0f} mm, width {1e3 * ARC_WIDTH:.1f} mm, clockwise; heading - tip set (deg) | "
          + " | ".join(f"{n} width (mm), depth (mm)" for n in names))
    rows = []
    for lo in np.arange(-180.0, 180.0, ARC_BIN_DEG):
        sel = keep & (offset >= lo) & (offset < lo + ARC_BIN_DEG)
        if not sel.any():
            continue
        row = dict(offset_deg=float(lo + ARC_BIN_DEG / 2), samples=int(sel.sum()),
                   **{n: float(np.nanmean(columns[n][sel])) for n in names},
                   **{f"{n} depth": float(np.mean(columns[f"{n} depth"][sel])) for n in names})
        rows.append(row)
        print(f"{row['offset_deg']:+6.1f} ({row['samples']:2d}) | " + " | ".join(
            f"{row[n]:5.2f}, {row[n + ' depth']:5.2f}" for n in names))
    summary = {n: dict(mean_abs_error_mm=float(np.nanmean(np.abs(columns[n][keep] - 1e3 * ARC_WIDTH))),
                       band_mean_abs_error_mm=float(np.nanmean(np.abs(columns[n][keep & (np.abs(offset) <= ARC_BAND_DEG)]
                                                                       - 1e3 * ARC_WIDTH))),
                       max_mm=float(np.nanmax(columns[n][keep]))) for n in names}
    print(json.dumps(summary, indent=2))
    if out is not None:
        out.write_text(json.dumps(dict(rows=rows, summary=summary), indent=2) + "\n")


@dataclass(frozen=True)
class Episodes:
    logs: list[dict]
    samples: dict[str, np.ndarray]
    rows: dict[str, np.ndarray] | None


def load(directory: Path) -> Episodes:
    logs = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
    samples = dict(np.load(directory / "samples.npz"))
    rows = dict(np.load(directory / "rows.npz")) if (directory / "rows.npz").exists() else None
    return Episodes(logs=logs, samples=samples, rows=rows)


def width_stats(s: dict[str, np.ndarray], keep: np.ndarray, ink: str) -> dict[str, float]:
    crossing = ~np.isfinite(s["glyph_width"]) | (s["union_width"] - s["glyph_width"] > CROSSING_MARGIN)
    free = keep & ~crossing
    width = s[f"{ink}_width"]
    valid = free & np.isfinite(width)
    error = 1e3 * (width - s["glyph_width"])
    band = valid & (s["heading_tipset_deg"] <= BAND_DEG)
    stroke_means = []
    for e, k in set(zip(s["episode"][valid].tolist(), s["stroke"][valid].tolist())):
        sel = valid & (s["episode"] == e) & (s["stroke"] == k)
        stroke_means.append(abs(float(error[sel].mean())))
    nan = float("nan")
    return dict(
        samples=int(free.sum()), missed_share=float((free & ~np.isfinite(width)).sum() / max(1, free.sum())),
        mean_mm=float(error[valid].mean()) if valid.any() else nan,
        mean_abs_mm=float(np.abs(error[valid]).mean()) if valid.any() else nan,
        p95_abs_mm=float(np.percentile(np.abs(error[valid]), 95)) if valid.any() else nan,
        band_samples=int(band.sum()), band_mean_mm=float(error[band].mean()) if band.any() else nan,
        band_mean_abs_mm=float(np.abs(error[band]).mean()) if band.any() else nan,
        stroke_abs_p50_mm=float(np.percentile(stroke_means, 50)) if stroke_means else nan,
        stroke_abs_p95_mm=float(np.percentile(stroke_means, 95)) if stroke_means else nan,
        offset_abs_mm=float(np.abs(1e3 * s[f"{ink}_offset"][valid]).mean()) if valid.any() else nan,
        clipped_share=float(s["clipped"][keep].mean()) if keep.any() else nan)


def depth_stats(rows: dict[str, np.ndarray], episodes: set[int]) -> dict[str, float | list[dict[str, float]]]:
    keep = np.isin(rows["episode"], list(episodes))
    planned, actual = rows["planned"], rows["actual"]
    rate = np.abs(np.diff(planned, prepend=planned[0]))
    first = np.r_[True, rows["episode"][1:] != rows["episode"][:-1]]
    rate[first] = 0.0
    pressed = keep & (planned > 0.0)
    error = 1e3 * np.abs(actual - planned)
    bins = []
    for lo, hi in zip(RATE_BINS_MM[:-1], RATE_BINS_MM[1:]):
        sel = pressed & (1e3 * rate > lo - 1e-9) & (1e3 * rate <= hi + 1e-9) if lo == 0.0 else \
            pressed & (1e3 * rate > lo + 1e-9) & (1e3 * rate <= hi + 1e-9)
        bins.append(dict(rate_mm=f"{lo}-{hi}", rows=int(sel.sum()),
                         mean_mm=float(error[sel].mean()) if sel.any() else float("nan"),
                         p95_mm=float(np.percentile(error[sel], 95)) if sel.any() else float("nan")))
    signed = 1e3 * (actual - planned)
    return dict(rows=int(pressed.sum()), mean_mm=float(error[pressed].mean()), p95_mm=float(np.percentile(
        error[pressed], 95)), signed_mean_mm=float(signed[pressed].mean()), by_rate=bins)


def pooled(dirs: list[Path]) -> Episodes:
    """The episodes of several obs dirs as one set; episode indices of the k-th dir are offset by k * `POOL_STRIDE`."""
    logs: list[dict] = []
    samples: dict[str, list[np.ndarray]] = {}
    rows: dict[str, list[np.ndarray]] = {}
    for k, directory in enumerate(dirs):
        data = load(directory)
        for log in data.logs:
            log["job"]["index"] += k * POOL_STRIDE
            logs.append(log)
        for key, value in data.samples.items():
            samples.setdefault(key, []).append(value + k * POOL_STRIDE if key == "episode" else value)
        if data.rows is not None:
            for key, value in data.rows.items():
                rows.setdefault(key, []).append(value + k * POOL_STRIDE if key == "episode" else value)
    return Episodes(logs=logs, samples={k: np.concatenate(v) for k, v in samples.items()},
                    rows={k: np.concatenate(v) for k, v in rows.items()} if rows else None)


def table(dirs: list[Path], by: list[str], ink: str, out: Path | None, pool: str) -> None:
    results = []
    sets = [(pool, pooled(dirs))] if pool else [(directory.name, load(directory)) for directory in dirs]
    for name, data in sets:
        groups: dict[tuple, list[dict]] = {}
        for log in data.logs:
            key = tuple(log["job"][b] for b in by)
            groups.setdefault(key, []).append(log)
        for key, logs in sorted(groups.items()):
            episodes = {log["job"]["index"] for log in logs}
            keep = np.isin(data.samples["episode"], list(episodes))
            overlap_key = "overlap" if ink == "ink" else "replay_overlap"
            row = dict(dir=name, **dict(zip(by, key)), episodes=len(logs),
                       iou=float(np.mean([log[overlap_key]["iou"] for log in logs])),
                       precision=float(np.mean([log[overlap_key]["precision"] for log in logs])),
                       recall=float(np.mean([log[overlap_key]["recall"] for log in logs])),
                       width=width_stats(data.samples, keep, ink))
            if ink == "ink" and data.rows is not None:
                metrics = [log["metrics"] for log in logs]
                row["depth"] = depth_stats(data.rows, episodes)
                row["tip_error_mean_mm"] = 1e3 * float(np.mean([m["tip_error_mean"] for m in metrics]))
                row["tip_error_p95_mm"] = 1e3 * float(np.mean([m["tip_error_p95"] for m in metrics]))
                row["ik_nonconverged"] = int(sum(m["ik_nonconverged"] for m in metrics))
                row["contact_steps"] = int(sum(m["contact_steps"] for m in metrics))
                row["limit_counts"] = int(sum(m["limits"][k] for m in metrics for k in (
                    "joint_speed_violations", "tip_speed_violations", "elbow_below_min", "elbow_in_band",
                    "wrist_axis_below_min", "wrist_axis_in_band")))
                row["steps_per_char"] = float(np.mean([log["steps"] for log in logs]))
                row["run_s_per_char"] = float(np.mean([log["run_s"] for log in logs]))
                row["wall_s_per_char"] = float(np.mean([log["glyph_s"] + log["plan_s"] + log["replay_s"] + log["run_s"]
                                                        + log["measure_s"] + log["write_s"] for log in logs]))
            results.append(row)
    header = ["dir", *by, "n", "IoU", "prec", "recall", "width err mean / |mean| / p95 (mm)", "band n: err / |err|",
              "stroke |err| p50 / p95", "offset", "missed", "clipped"]
    if ink == "ink":
        header += ["depth err mean / p95", "tip mean / p95", "IK", "limits", "steps", "s/char"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in results:
        w = r["width"]
        cells = [r["dir"], *[str(r[b]) for b in by], str(r["episodes"]), f"{r['iou']:.3f}", f"{r['precision']:.3f}",
                 f"{r['recall']:.3f}", f"{w['mean_mm']:+.2f} / {w['mean_abs_mm']:.2f} / {w['p95_abs_mm']:.2f}",
                 f"{w['band_samples']}: {w['band_mean_mm']:+.2f} / {w['band_mean_abs_mm']:.2f}",
                 f"{w['stroke_abs_p50_mm']:.2f} / {w['stroke_abs_p95_mm']:.2f}", f"{w['offset_abs_mm']:.2f}",
                 f"{w['missed_share']:.3f}", f"{w['clipped_share']:.3f}"]
        if ink == "ink" and "depth" in r:
            cells += [f"{r['depth']['mean_mm']:.2f} / {r['depth']['p95_mm']:.2f}",
                      f"{r['tip_error_mean_mm']:.2f} / {r['tip_error_p95_mm']:.2f}", str(r["ik_nonconverged"]),
                      str(r["limit_counts"]), f"{r['steps_per_char']:.0f}", f"{r['wall_s_per_char']:.2f}"]
        print("| " + " | ".join(cells) + " |")
    if ink == "ink":
        print("\ndepth error by planned depth rate (mm per step): rows, mean / p95 (mm)")
        for r in results:
            if "depth" in r:
                print(r["dir"], *[r[b] for b in by], " | ".join(
                    f"{b['rate_mm']}: {b['rows']}, {b['mean_mm']:.2f} / {b['p95_mm']:.2f}" for b in r["depth"]["by_rate"]),
                    f"| signed mean {r['depth']['signed_mean_mm']:+.2f}")
    if out is not None:
        out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")


class GlyphMasks:
    def __init__(self, cell: Workcell, brush: BrushConfig) -> None:
        catalog = FontCatalog(GLYPH_ROOT)
        self.template = MakeMeAHanziSource(catalog.path(catalog.template()))
        self.catalog = catalog
        self.registrar = StrokeRegistrar(RegistrationConfig.default())
        self.raster = PaperRaster(cell.paper_centre, np.asarray(cell.canvas.paper.size_xy), brush.paper_px_per_m)
        self.rasterizer = GlyphRasterizer(cell.frame)
        self.frame = cell.frame

    def mask(self, font: str, char: str, placement: GlyphPlacement) -> np.ndarray:
        if font == TEMPLATE_FONT:
            glyph = self.template.glyph(char)
        else:
            glyph = RegisteredFontSource(font, self.template, self.catalog.reader(font), self.registrar).glyph(char)
        return self.rasterizer.mask(glyph, placement, self.raster)

    def crop(self, placement: GlyphPlacement) -> tuple[int, int, int, int]:
        lo = placement.top_left_xy - CROP_MARGIN + self.frame.origin_world[:2]
        hi = placement.top_left_xy + placement.size + CROP_MARGIN + self.frame.origin_world[:2]
        a = np.floor(self.raster.world_to_px(lo)).astype(int)
        b = np.ceil(self.raster.world_to_px(hi)).astype(int)
        return int(a[0]), int(b[0]), int(a[1]), int(b[1])


def paper_image(mask: np.ndarray, glyph: np.ndarray | None) -> Image.Image:
    """Ink on paper; with `glyph`, the glyph outline's pixels not inked are tinted."""
    rgb = np.empty((*mask.shape, 3), dtype=np.uint8)
    rgb[:] = PAPER_RGB
    if glyph is not None:
        rgb[(glyph == INK) & (mask != INK)] = (238, 190, 175)
    rgb[mask == INK] = INK_RGB
    return Image.fromarray(rgb)


def labelled(image: Image.Image, text: str, height: int) -> Image.Image:
    scaled = image.resize((max(1, round(image.width * height / image.height)), height), Image.NEAREST)
    canvas = Image.new("RGB", (scaled.width, height + 22), (255, 255, 255))
    canvas.paste(scaled, (0, 22))
    ImageDraw.Draw(canvas).text((4, 2), text, fill=(30, 30, 30), font=ImageFont.truetype(str(LABEL_FONT), 15, index=2))
    return canvas


def row_image(panels: list[Image.Image]) -> Image.Image:
    width = sum(p.width for p in panels) + 6 * (len(panels) - 1)
    out = Image.new("RGB", (width, max(p.height for p in panels)), (255, 255, 255))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + 6
    return out


def column_image(rows: list[Image.Image]) -> Image.Image:
    out = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + 6 * (len(rows) - 1)),
                    (255, 255, 255))
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + 6
    return out


def images(canonical: Path, compare: Path | None, chars: str, out_dir: Path, label: str, compare_label: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(canonical, "r") as f:
        brush = EndInputs.brush(json.loads(f.attrs["generation"])["brush"])
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
    masks = GlyphMasks(cell, brush)
    other = h5py.File(compare, "r") if compare is not None else None
    other_index = {}
    if other is not None:
        for name in other["episodes"]:
            g = other["episodes"][name]
            other_index[(g.attrs["char"], g.attrs["font"], json.loads(g.attrs["placement"])["size"])] = name
    rows_by_font: dict[str, list[Image.Image]] = {}
    with h5py.File(canonical, "r") as f:
        for name in sorted(f["episodes"], key=lambda s: int(s.split("_")[1])):
            g = f["episodes"][name]
            char, font = str(g.attrs["char"]), str(g.attrs["font"])
            if char not in chars:
                continue
            p = json.loads(g.attrs["placement"])
            placement = GlyphPlacement(top_left_xy=np.asarray(p["top_left_xy"]), size=float(p["size"]))
            glyph = masks.mask(font, char, placement)
            r0, r1, c0, c1 = masks.crop(placement)
            ink = g["arrays/paper_mask"][:]
            overlap = json.loads(g.attrs["glyph_overlap"])
            panels = [labelled(paper_image(glyph[r0:r1, c0:c1], None), f"{font} {char}", 200),
                      labelled(paper_image(ink[r0:r1, c0:c1], glyph[r0:r1, c0:c1]),
                               f"{label} IoU {overlap['iou']:.2f}", 200)]
            if other is not None:
                key = (char, font, float(p["size"]))
                h = other["episodes"][other_index[key]]
                ov = json.loads(h.attrs["glyph_overlap"])
                panels.append(labelled(paper_image(h["arrays/paper_mask"][r0:r1, c0:c1], glyph[r0:r1, c0:c1]),
                                       f"{compare_label} IoU {ov['iou']:.2f}", 200))
            else:
                panels.append(labelled(Image.fromarray(g["obs/agentview_rgb"][-1]), "cam_high, last row", 200))
                panels.append(labelled(Image.fromarray(g["obs/eye_in_hand_rgb"][-1]), "wrist, last row", 200))
            rows_by_font.setdefault(font, []).append(row_image(panels))
    if other is not None:
        other.close()
    for font, rows in rows_by_font.items():
        path = out_dir / f"{font}.png"
        column_image(rows).save(path)
        print(path)


@dataclass(frozen=True)
class EndEpisode:
    """One recorded episode to measure: what rebuilds its glyph and plan, and where its arm ink is."""
    char: str
    font: str
    placement: GlyphPlacement
    planner_mode: str
    motion: MotionSettings
    technique: TechniqueSettings | None  # None for technique "none"
    contact_path: ContactPathSettings | None  # None: the handle on the samples
    brush: BrushConfig
    canonical: Path | None  # file holding the arm ink `arrays/paper_mask`; None for a replay-only episode
    episode: str | None  # group under `episodes` in `canonical`
    replay_overlap: GlyphOverlap  # as stored
    overlap: GlyphOverlap | None  # arm overlap as stored; None for a replay-only episode
    stored_steps: int  # rows of the episode as stored


@dataclass(frozen=True)
class EndSettings:
    radius_em: float  # disc radius, em box sides
    sectors: int
    cache_dir: Path | None
    fonts: tuple[str, ...]


@dataclass(frozen=True)
class InkEnds:
    """End metrics of one ink mask of an episode; ends and stations in `EpisodeEnds` order."""
    whole: GlyphOverlap  # recomputed against the glyph raster
    stored: GlyphOverlap
    glyph: EndOverlap  # whole-glyph reference
    own: EndOverlap  # own-stroke reference
    s3_glyph: np.ndarray  # (E,)
    s3_own: np.ndarray  # (E,)
    width: np.ndarray  # (K,) m, ink width at the stations


@dataclass(frozen=True)
class EpisodeEnds:
    """The end metrics of one episode with one set of end points (`END_POINTS`)."""
    char: str
    font: str
    size: float  # m, em box side
    technique: str  # `EndInputs.technique_label`
    end_points: str  # one of `END_POINTS`
    steps: int  # rows of the rebuilt plan
    stored_steps: int  # rows of the episode as stored
    end_kind: np.ndarray  # (E,) int, 0 head, 1 tail; the head and tail of stroke 0, then of stroke 1, ...
    end_class: np.ndarray  # (E,) str, the entry kind value at heads and the exit kind value at tails
    station_end: np.ndarray  # (K,) int, index of the station's end
    station_distance: np.ndarray  # (K,) m from the end along the median
    station_glyph: np.ndarray  # (K,) m, width of the stroke's own outline
    station_union: np.ndarray  # (K,) m, width of the glyph union
    replay: InkEnds
    arm: InkEnds | None
    seconds: float


@dataclass(frozen=True)
class BrushTools:
    cell: Workcell
    ink: BrushInk
    replay: PlanInkReplay
    measures: BrushEpisodeMeasures
    probe: StrokeWidthProbe


class EndInputs:
    """Episodes to measure, read from canonical brush files and `write_glyphs.py --replay-only` obs dirs."""

    @staticmethod
    def brush(record: dict) -> BrushConfig:
        """A recorded brush (the `generation` attribute's `brush`, `summary.json`'s `brush`): the `BrushConfig` fields,
        with the `dragged` object rebuilt as a `DraggedFootprintConfig`; a record without `dragged` (or with null, as
        written before `UR3CanonicalOutput.brush_record`) is a kinematic brush."""
        dragged = record.get(DRAGGED_KEY)
        return BrushConfig(**{**record, "ink_rgb": tuple(record["ink_rgb"]),
                              DRAGGED_KEY: None if dragged is None else DraggedFootprintConfig.from_record(dragged)})

    @staticmethod
    def overlap(record: dict) -> GlyphOverlap:
        return GlyphOverlap(iou=float(record["iou"]), precision=float(record["precision"]),
                            recall=float(record["recall"]))

    @staticmethod
    def motion(record: dict) -> tuple[MotionSettings, TechniqueSettings | None, ContactPathSettings | None]:
        """The motion settings, the technique settings (None for "none") and the contact path settings (None without
        one) of a recorded `motion`. A record without `technique` predates the technique and holds only the
        `MotionSettings` fields; a record without `contact_path` was planned with the handle on the samples."""
        motion_fields = [f.name for f in fields(MotionSettings)]
        technique_keys = ["technique", "technique_settings", "end_settings", "contact_path"]
        unknown = sorted(set(record) - set(motion_fields) - set(technique_keys))
        if unknown:
            raise SystemExit(f"motion record has unknown fields {unknown}")
        motion = MotionSettings(**{name: record[name] for name in motion_fields})
        contact_path = None if "contact_path" not in record else ContactPathSettings(**record["contact_path"])
        technique = record.get("technique", "none")
        if technique == "none":
            return motion, None, contact_path
        if technique != "ends":
            raise SystemExit(f"technique {technique!r}, expected 'none' or 'ends'")
        ends = record["end_settings"]
        recorded = StrokeEndSettings(**{**ends, "body_span": tuple(ends["body_span"])})
        if recorded != StrokeEndSettings.default():
            raise SystemExit(f"end settings {recorded} differ from StrokeEndSettings.default(), "
                             "which GlyphPlanner uses")
        return motion, TechniqueSettings(**record["technique_settings"]), contact_path

    @staticmethod
    def technique_label(technique: TechniqueSettings | None, contact_path: ContactPathSettings | None) -> str:
        """"none", "ends" for `TechniqueSettings.default()`, else "ends(field=value, ...)" with the differing fields;
        with a contact path followed by "+path" (`ContactPathSettings.default()`) or "+path(field=value, ...)"."""
        label = "none"
        if technique is not None:
            default = TechniqueSettings.default()
            changed = [f"{f.name}={getattr(technique, f.name)}" for f in fields(TechniqueSettings)
                       if getattr(technique, f.name) != getattr(default, f.name)]
            label = "ends" if not changed else f"ends({', '.join(changed)})"
        if contact_path is None:
            return label
        path_default = ContactPathSettings.default()
        changed = [f"{f.name}={getattr(contact_path, f.name)}" for f in fields(ContactPathSettings)
                   if getattr(contact_path, f.name) != getattr(path_default, f.name)]
        return f"{label}+path" if not changed else f"{label}+path({', '.join(changed)})"

    @staticmethod
    def planner_mode(record: dict) -> str:
        """The mode of a recorded planner. `GlyphPlanner` reproduces it only with its own substeps and without the
        swing guard of commit `0f44374` (a `swing_window` other than 0)."""
        if int(record["substeps"]) != INK_SUBSTEPS or float(record.get("swing_window", 0.0)) != 0.0:
            raise SystemExit(f"planner {record} is not reproduced by GlyphPlanner")
        return str(record["mode"])

    @staticmethod
    def canonical(path: Path) -> list[EndEpisode]:
        episodes = []
        with h5py.File(path, "r") as f:
            brush = EndInputs.brush(json.loads(f.attrs["generation"])["brush"])
            for name in sorted(f["episodes"], key=lambda s: int(s.split("_")[1])):
                a = f["episodes"][name].attrs
                p = json.loads(a["placement"])
                motion, technique, contact_path = EndInputs.motion(json.loads(a["motion"]))
                episodes.append(EndEpisode(
                    char=str(a["char"]), font=str(a["font"]),
                    placement=GlyphPlacement(top_left_xy=np.asarray(p["top_left_xy"], dtype=float),
                                             size=float(p["size"])),
                    planner_mode=EndInputs.planner_mode(json.loads(a["planner"])), motion=motion,
                    technique=technique, contact_path=contact_path, brush=brush, canonical=path, episode=name,
                    replay_overlap=EndInputs.overlap(json.loads(a["replay_overlap"])),
                    overlap=EndInputs.overlap(json.loads(a["glyph_overlap"])), stored_steps=int(a["num_steps"])))
        return episodes

    @staticmethod
    def replay_dir(directory: Path, centre_xy: np.ndarray) -> list[EndEpisode]:
        """The episodes of a `write_glyphs.py --replay-only` obs dir, placed as `GlyphPlanner.placement`."""
        summary = json.loads((directory / "summary.json").read_text())
        if summary["args"]["replay_only"] != "True":
            raise SystemExit(f"{directory}: not a --replay-only obs dir; its canonical file holds the episodes")
        brush = EndInputs.brush(summary["brush"])
        motion, technique, contact_path = EndInputs.motion(summary["motion"])
        mode = EndInputs.planner_mode(summary["planner"])
        episodes = []
        for line in (directory / "episodes.jsonl").read_text().splitlines():
            log = json.loads(line)
            job = log["job"]
            episodes.append(EndEpisode(char=str(job["char"]), font=str(job["font"]),
                                       placement=GlyphPlacement.centred(centre_xy, float(job["size"])),
                                       planner_mode=mode, motion=motion, technique=technique,
                                       contact_path=contact_path, brush=brush,
                                       canonical=None, episode=None,
                                       replay_overlap=EndInputs.overlap(log["replay_overlap"]), overlap=None,
                                       stored_steps=int(log["steps"])))
        return episodes


class EndMeasurer:
    """Per process: the glyph sources, the stroke-end analyzer, per brush the workcell, a replay ink model and the
    measures, and per (brush, motion, planner mode, technique, contact path) a `GlyphPlanner`."""

    def __init__(self, settings: EndSettings) -> None:
        self.settings = settings
        self.sources = GlyphSourceSet(GLYPH_ROOT, list(settings.fonts), settings.cache_dir)
        self.analyzer = StrokeEndAnalyzer(StrokeEndSettings.default())
        self.tools: dict[BrushConfig, BrushTools] = {}
        self.planners: dict[tuple[BrushConfig, MotionSettings, str, TechniqueSettings | None,
                                  ContactPathSettings | None], GlyphPlanner] = {}

    def brush_tools(self, brush: BrushConfig) -> BrushTools:
        if brush not in self.tools:
            cell = Workcell(REPOSITORY_ROOT, brush)
            ink = DrawingRig.tool_ink(cell, DrawingRig.tool_scene(cell, 1, "brush"), "brush")
            if not isinstance(ink, BrushInk):
                raise TypeError("the brush scene has no BrushInk")
            measures = BrushEpisodeMeasures(cell, brush)
            self.tools[brush] = BrushTools(cell=cell, ink=ink, replay=PlanInkReplay(cell.canvas, cell.frame),
                                           measures=measures,
                                           probe=StrokeWidthProbe(measures.raster, PROBE_STEP, PROBE_REACH))
        return self.tools[brush]

    def plan(self, episode: EndEpisode) -> tuple[BrushTools, Glyph, BrushPlan]:
        """The brush tools, the glyph and the rebuilt plan of one recorded episode."""
        tools = self.brush_tools(episode.brush)
        key = (episode.brush, episode.motion, episode.planner_mode, episode.technique, episode.contact_path)
        if key not in self.planners:
            self.planners[key] = GlyphPlanner(tools.cell, episode.motion, episode.planner_mode, episode.technique,
                                              episode.contact_path)
        glyph = self.sources.lookup(episode.font, episode.char).glyph
        if glyph is None:
            raise RuntimeError(f"{episode.font} {episode.char}: no glyph for a recorded episode")
        return tools, glyph, self.planners[key].plan(glyph, episode.placement)

    def measure(self, episode: EndEpisode) -> list[EpisodeEnds]:
        """The end metrics of one episode, one `EpisodeEnds` per set of `END_POINTS`."""
        t0 = time.perf_counter()
        tools, glyph, plan = self.plan(episode)
        replay_mask = tools.replay.replay(plan, tools.ink).paper_mask
        glyph_mask, stroke_masks = tools.measures.glyph_masks(glyph, episode.placement)
        raster = tools.measures.raster
        scale = raster.world_to_px(np.ones(2)) - raster.world_to_px(np.zeros(2))
        if abs(scale[0] - scale[1]) > 1e-9 * scale[0]:
            raise ValueError(f"raster scale {scale} differs between rows and columns")
        size = episode.placement.size
        radius_px = self.settings.radius_em * size * float(scale[0])
        origin = tools.cell.frame.origin_world[None, :2]
        analyses = [self.analyzer.analyze(s) for s in glyph.strokes]
        end_class = np.array([value for a in analyses for value in (a.entry.value, a.exit.value)])
        arm_mask = None
        if episode.canonical is not None:
            if episode.overlap is None:
                raise ValueError(f"{episode.canonical} {episode.episode}: no stored glyph overlap")
            with h5py.File(episode.canonical, "r") as f:
                arm_mask = f["episodes"][episode.episode]["arrays/paper_mask"][:]
        probe = EndWidthProbe(tools.probe, END_SPACING_EM * size, END_REACH_EM * size)
        sets: dict[str, dict] = {}
        for end_points in END_POINTS:
            medians = [episode.placement.to_painter(s.median if end_points == "original" else a.median) + origin
                       for s, a in zip(glyph.strokes, analyses)]
            ends_px = np.concatenate([raster.world_to_px(m[[0, -1]]) for m in medians])
            stations = [probe.stations(m, from_tail=bool(kind)) for m in medians for kind in (0, 1)]
            arm = None
            if arm_mask is not None and episode.overlap is not None:
                arm = self.ink_ends(arm_mask, episode.overlap, glyph_mask, stroke_masks, ends_px, radius_px, probe,
                                    stations)
            sets[end_points] = dict(
                end_kind=np.tile([0, 1], len(medians)),
                station_end=np.concatenate([np.full(len(st.distance), e) for e, st in enumerate(stations)]),
                station_distance=np.concatenate([st.distance for st in stations]),
                station_glyph=np.concatenate([probe.widths(stroke_masks[e // 2], st) for e, st in enumerate(stations)]),
                station_union=np.concatenate([probe.widths(glyph_mask, st) for st in stations]),
                replay=self.ink_ends(replay_mask, episode.replay_overlap, glyph_mask, stroke_masks, ends_px,
                                     radius_px, probe, stations),
                arm=arm)
        seconds = time.perf_counter() - t0
        return [EpisodeEnds(char=episode.char, font=episode.font, size=size,
                            technique=EndInputs.technique_label(episode.technique, episode.contact_path),
                            end_points=end_points,
                            steps=len(plan.depth), stored_steps=episode.stored_steps, end_class=end_class,
                            seconds=seconds, **sets[end_points]) for end_points in END_POINTS]

    def ink_ends(self, mask: np.ndarray, stored: GlyphOverlap, glyph_mask: np.ndarray, stroke_masks: list[np.ndarray],
                 ends_px: np.ndarray, radius_px: float, probe: EndWidthProbe,
                 stations: list[EndStations]) -> InkEnds:
        sectors = self.settings.sectors
        own_parts = []
        s3_own = []
        for k, stroke_mask in enumerate(stroke_masks):
            own_ink = own_stroke_ink(mask, glyph_mask, stroke_mask)
            points = ends_px[2 * k:2 * k + 2]
            own_parts.append(stroke_end_overlap(own_ink, stroke_mask, points, radius_px))
            s3_own += [start_end_similarity(own_ink, stroke_mask, p, radius_px, sectors) for p in points]
        return InkEnds(whole=glyph_overlap(mask, glyph_mask), stored=stored,
                       glyph=stroke_end_overlap(mask, glyph_mask, ends_px, radius_px),
                       own=EndOverlap.concatenate(own_parts),
                       s3_glyph=np.array([start_end_similarity(mask, glyph_mask, p, radius_px, sectors)
                                          for p in ends_px]),
                       s3_own=np.array(s3_own), width=np.concatenate([probe.widths(mask, st) for st in stations]))


def end_task(episodes: list[EndEpisode], settings: EndSettings) -> list[EpisodeEnds]:
    """One worker task: the episodes of one canonical file or a slice of an obs dir, each with every end-point set."""
    measurer = EndMeasurer(settings)
    return [ends for e in episodes for ends in measurer.measure(e)]


class EndReport:
    """Rows and tables of the measured episodes per (source, box, ink)."""

    @staticmethod
    def values(values: np.ndarray, factor: float) -> list[float | None]:
        return [None if not np.isfinite(v) else float(v) * factor for v in np.asarray(values, dtype=float)]

    @staticmethod
    def profile(profile: EndWidthProfile) -> dict:
        return dict(bin_edges_mm=EndReport.values(profile.bin_edges, 1e3), stations=profile.stations.tolist(),
                    inked_share=EndReport.values(profile.inked_share, 1.0),
                    glyph_width_mm=EndReport.values(profile.glyph_width, 1e3),
                    ink_width_mm=EndReport.values(profile.ink_width, 1e3),
                    mean_error_mm=EndReport.values(profile.mean_error, 1e3),
                    mean_abs_error_mm=EndReport.values(profile.mean_abs_error, 1e3), outside=profile.outside,
                    crossing=profile.crossing)

    @staticmethod
    def part(overlap: EndOverlap, s3: np.ndarray, sel: np.ndarray) -> dict:
        """Per-end means, pooled ratios, no-ink and no-glyph shares and S3 of the selected ends; None without ends."""
        n = int(sel.sum())

        def mean(values: np.ndarray) -> float | None:
            return float(values[sel].mean()) if n else None

        both, inked, covered = (int(overlap.both_px[sel].sum()), int(overlap.ink_px[sel].sum()),
                                int(overlap.glyph_px[sel].sum()))
        return dict(ends=n, iou=mean(overlap.iou), precision=mean(overlap.precision), recall=mean(overlap.recall),
                    pooled_iou=both / max(1, inked + covered - both),
                    pooled_precision=both / max(1, inked), pooled_recall=both / max(1, covered),
                    no_ink_share=mean((overlap.ink_px == 0).astype(float)),
                    no_glyph_share=mean((overlap.glyph_px == 0).astype(float)), s3=mean(s3),
                    s3_p50=float(np.median(s3[sel])) if n else None)

    @staticmethod
    def row(technique: str, end_points: str, font: str, size: float, ink: str, episodes: list[EpisodeEnds],
            radius_em: float) -> dict:
        inks = [e.replay if ink == "replay" else e.arm for e in episodes]
        kind = np.concatenate([e.end_kind for e in episodes])
        end_class = np.concatenate([e.end_class for e in episodes])
        row: dict = dict(technique=technique, end_points=end_points, font=font, size=size, ink=ink,
                         episodes=len(episodes), strokes=int(len(kind) // 2), radius_mm=1e3 * radius_em * size,
                         steps_per_char=float(np.mean([e.steps for e in episodes])),
                         steps_stored_max_abs_diff=int(max(abs(e.steps - e.stored_steps) for e in episodes)))
        row["whole"] = {m: float(np.mean([getattr(i.stored, m) for i in inks])) for m in ("iou", "precision", "recall")}
        row["whole_recomputed_max_abs_diff"] = {
            m: float(np.max([abs(getattr(i.whole, m) - getattr(i.stored, m)) for i in inks]))
            for m in ("iou", "precision", "recall")}
        for ref in END_REFERENCES:
            overlap = EndOverlap.concatenate([i.glyph if ref == "glyph" else i.own for i in inks])
            s3 = np.concatenate([i.s3_glyph if ref == "glyph" else i.s3_own for i in inks])
            part: dict = dict(s3_stroke=float(np.mean(s3.reshape(-1, 2).mean(axis=1))))
            for k, name in enumerate(END_KINDS):
                part[name] = EndReport.part(overlap, s3, kind == k)
            for k, name in END_CLASSES:
                part[name] = EndReport.part(overlap, s3, (kind == k) & (end_class == name))
            row[ref] = part
        station_kind = np.concatenate([e.end_kind[e.station_end] for e in episodes])
        distance = np.concatenate([e.station_distance for e in episodes])
        own = np.concatenate([e.station_glyph for e in episodes])
        union = np.concatenate([e.station_union for e in episodes])
        width = np.concatenate([i.width for i in inks])
        edges = np.asarray(END_BIN_EDGES_EM) * size
        row["width"] = {name: EndReport.profile(end_width_profile(width[station_kind == k], own[station_kind == k],
                                                               union[station_kind == k], distance[station_kind == k],
                                                               edges, CROSSING_MARGIN))
                        for k, name in enumerate(END_KINDS)}
        return row

    @staticmethod
    def rows(results: list[EpisodeEnds], radius_em: float) -> list[dict]:
        """One row per (technique, end points, source or the main four pooled, box, ink), ordered by end points, box,
        source and the techniques' order of appearance."""
        groups: dict[tuple[str, str, str, float], list[EpisodeEnds]] = {}
        for r in results:
            groups.setdefault((r.technique, r.end_points, r.font, r.size), []).append(r)
        for technique, end_points, size in sorted({(t, p, s) for t, p, _, s in groups}):
            if all((technique, end_points, font, size) in groups for font in FONT_ORDER[:4]):
                groups[(technique, end_points, MAIN_POOL, size)] = [
                    e for font in FONT_ORDER[:4] for e in groups[(technique, end_points, font, size)]]
        order = (*FONT_ORDER, MAIN_POOL)
        techniques = list(dict.fromkeys(r.technique for r in results))
        rows = []
        for key in sorted(groups, key=lambda k: (END_POINTS.index(k[1]), k[3], order.index(k[2]),
                                                 techniques.index(k[0]))):
            technique, end_points, font, size = key
            for ink in ("replay", "arm"):
                episodes = [e for e in groups[key] if ink == "replay" or e.arm is not None]
                if episodes:
                    rows.append(EndReport.row(technique, end_points, font, size, ink, episodes, radius_em))
        return rows

    @staticmethod
    def print_tables(rows: list[dict]) -> None:
        def ratios(e: dict, prefix: str) -> str:
            if e["ends"] == 0:
                return "—"
            return f"{e[prefix + 'iou']:.3f} / {e[prefix + 'precision']:.3f} / {e[prefix + 'recall']:.3f}"

        def lead(r: dict) -> str:
            return f"| {r['technique']} | {r['end_points']} | {r['font']} | {100 * r['size']:.0f} cm | {r['ink']} |"

        lead_header = "| technique | end points | source | box | ink |"
        print("\nRebuilt plans against the stored episodes: max |difference| of the whole-glyph IoU / precision / "
              "recall and of the row count")
        print(f"{lead_header} episodes | strokes | whole glyph max abs diff | rows max abs diff | steps / char |")
        print("|" + "---|" * 10)
        for r in rows:
            d = r["whole_recomputed_max_abs_diff"]
            print(f"{lead(r)} {r['episodes']} | {r['strokes']} | {d['iou']:.2e} / {d['precision']:.2e} / "
                  f"{d['recall']:.2e} | {r['steps_stored_max_abs_diff']} | {r['steps_per_char']:.1f} |")
        for ref in END_REFERENCES:
            print(f"\nEnd discs, {ref} reference: mean per end IoU / precision / recall; pooled = pixel counts summed")
            print(f"{lead_header} R (mm) | strokes | whole glyph | head | tail | head pooled | tail pooled | "
                  "no ink head / tail |")
            print("|" + "---|" * 13)
            for r in rows:
                w = r["whole"]
                print(f"{lead(r)} {r['radius_mm']:.1f} | {r['strokes']} | "
                      f"{w['iou']:.3f} / {w['precision']:.3f} / {w['recall']:.3f} | {ratios(r[ref]['head'], '')} | "
                      f"{ratios(r[ref]['tail'], '')} | {ratios(r[ref]['head'], 'pooled_')} | "
                      f"{ratios(r[ref]['tail'], 'pooled_')} | {r[ref]['head']['no_ink_share']:.3f} / "
                      f"{r[ref]['tail']['no_ink_share']:.3f} |")
            print(f"\nEnd discs by end class, {ref} reference: ends, mean per end IoU / precision / recall")
            print(f"{lead_header} " + " | ".join(f"{name} {END_KINDS[k]}s" for k, name in END_CLASSES) + " |")
            print("|" + "---|" * (5 + len(END_CLASSES)))
            for r in rows:
                print(f"{lead(r)} " + " | ".join(f"{r[ref][name]['ends']}: {ratios(r[ref][name], '')}"
                                                 for _, name in END_CLASSES) + " |")
        print("\nS3 (mean per end; stroke = mean of the per-stroke head and tail mean, the paper's S3)")
        print(f"{lead_header} glyph: head / tail / stroke | own: head / tail / stroke |\n" + "|" + "---|" * 7)
        for r in rows:
            g, o = r["glyph"], r["own"]
            print(f"{lead(r)} {g['head']['s3']:.3f} / {g['tail']['s3']:.3f} / {g['s3_stroke']:.3f} | "
                  f"{o['head']['s3']:.3f} / {o['tail']['s3']:.3f} / {o['s3_stroke']:.3f} |")
        print("\nWidth error ink - own outline (mm) against distance from the end (bins in em; mm = em x box), "
              "cells: mean error (inked share); last column: stations, excluded at a crossing / outside")
        edges = END_BIN_EDGES_EM
        header = " | ".join(f"{a:.2f}-{b:.2f}" for a, b in zip(edges[:-1], edges[1:]))
        print(f"{lead_header} end | {header} | stations, crossing / outside |")
        print("|" + "---|" * (len(edges) + 6))
        for r in rows:
            for name in END_KINDS:
                p = r["width"][name]
                values = " | ".join("—" if m is None else f"{m:+.2f} ({s:.2f})"
                                    for m, s in zip(p["mean_error_mm"], p["inked_share"]))
                print(f"{lead(r)} {name} | {values} | {sum(p['stations'])}, {p['crossing']} / {p['outside']} |")


def ends(canonical: list[Path], dirs: list[Path], cache_dir: Path | None, radius_em: float, sectors: int,
         workers: int, out: Path | None) -> None:
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
    centre = np.asarray(cell.canvas.canvas_map.ur3_centre_xy)
    tasks = [EndInputs.canonical(p) for p in canonical]
    for directory in dirs:
        episodes = EndInputs.replay_dir(directory, centre)
        tasks += [episodes[k:k + END_TASK_EPISODES] for k in range(0, len(episodes), END_TASK_EPISODES)]
    tasks = [t for t in tasks if t]
    settings = EndSettings(radius_em=radius_em, sectors=sectors, cache_dir=cache_dir,
                           fonts=tuple(sorted({e.font for t in tasks for e in t})))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = [r for part in pool.map(end_task, tasks, [settings] * len(tasks)) for r in part]
    wall = time.perf_counter() - t0
    rows = EndReport.rows(results, radius_em)
    episodes = [r for r in results if r.end_points == END_POINTS[0]]
    print(f"{len(episodes)} episodes, {sum(len(r.end_kind) for r in episodes)} ends, {len(tasks)} tasks, "
          f"{workers} workers, {wall:.1f} s wall, {np.mean([r.seconds for r in episodes]):.2f} s per episode")
    EndReport.print_tables(rows)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        record = dict(settings=dict(radius_em=radius_em, sectors=sectors, spacing_em=END_SPACING_EM,
                                    reach_em=END_REACH_EM, bin_edges_em=list(END_BIN_EDGES_EM),
                                    crossing_margin_m=CROSSING_MARGIN, probe_step_m=PROBE_STEP,
                                    probe_reach_m=PROBE_REACH, cache_dir=str(cache_dir) if cache_dir else None),
                      end_points=list(END_POINTS),
                      inputs=dict(canonical=[str(p) for p in canonical], dirs=[str(d) for d in dirs]),
                      episodes=len(episodes), wall_s=wall, rows=rows)
        out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        print(out)


class MedianGeometry:
    """Distances to, and corners of, a planned sample polyline (world xy, m)."""

    @staticmethod
    def distance(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
        """(N,) distance of each point (N, 2) to the polyline (M, 2); NaN for a NaN point."""
        a, b = polyline[:-1], polyline[1:]
        ab = b - a
        length2 = np.maximum(np.sum(ab * ab, axis=1), 1e-24)
        rel = points[:, None, :] - a[None, :, :]
        t = np.clip(np.sum(rel * ab[None], axis=2) / length2[None], 0.0, 1.0)
        nearest = a[None] + t[..., None] * ab[None]
        return np.min(np.linalg.norm(points[:, None, :] - nearest, axis=2), axis=1)

    @staticmethod
    def corners(polyline: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,) bool corner vertices and (N,) bool corner windows of the samples of a polyline. The turn at a sample is
        the angle between the chords from `CORNER_ARM` of arc before it to it and from it to `CORNER_ARM` after it
        (no turn within `CORNER_ARM` of either end); a run of samples turning more than `CORNER_DEG` holds one vertex,
        its largest turn; a window holds the samples from a vertex to `CORNER_AFTER` of arc after it."""
        seg = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n = len(polyline)
        turn = np.zeros(n)
        inner = (s >= CORNER_ARM) & (s <= s[-1] - CORNER_ARM)
        if inner.any():
            before = np.stack([np.interp(s[inner] - CORNER_ARM, s, polyline[:, i]) for i in range(2)], axis=1)
            after = np.stack([np.interp(s[inner] + CORNER_ARM, s, polyline[:, i]) for i in range(2)], axis=1)
            u, v = polyline[inner] - before, after - polyline[inner]
            cos = np.sum(u * v, axis=1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-24)
            turn[inner] = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        vertex = np.zeros(n, dtype=bool)
        window = np.zeros(n, dtype=bool)
        above = turn > CORNER_DEG
        k = 0
        while k < n:
            if not above[k]:
                k += 1
                continue
            end = k
            while end + 1 < n and above[end + 1]:
                end += 1
            v_k = k + int(np.argmax(turn[k:end + 1]))
            vertex[v_k] = True
            window |= (s >= s[v_k]) & (s <= s[v_k] + CORNER_AFTER)
            k = end + 1
        return vertex, window


@dataclass(frozen=True)
class EpisodeContact:
    """The contact (footprint centre) on the row of every body sample of one episode, for one ink."""
    char: str
    font: str
    size: float  # m, em box side
    technique: str  # `EndInputs.technique_label`
    model: str  # `CONTACT_MODELS`
    ink: str  # "replay" (ideal tracking) or "arm"
    median_distance: np.ndarray  # (N,) m, contact to the stroke's planned sample polyline; NaN while lifted
    sample_distance: np.ndarray  # (N,) m, contact to its own sample (the planned handle xy without a contact path,
    # the planned contact with one); NaN while lifted
    vertex: np.ndarray  # (N,) bool, corner vertices (`MedianGeometry.corners`)
    window: np.ndarray  # (N,) bool, corner windows
    differing_px: int | None  # arm: rebuilt mask against `arrays/paper_mask`; None for the replay


class ContactMeasurer:
    """Per process: an `EndMeasurer` for the glyphs, brush tools and rebuilt plans; per episode the footprint centre
    after the row of each body sample (`BrushInk.footprint`), under ideal tracking (the plan's tips and yaw,
    `PlanInkReplay`) and, for canonical files, from the stored tips and yaw (`obs/pen_tip_world[t]` is the tip after
    step t - 1, so row t is rebuilt from row t + 1's observation and `arrays/yaw[t]`, and the last row is not
    rebuilt)."""

    def __init__(self, settings: EndSettings) -> None:
        self.plans = EndMeasurer(settings)

    @staticmethod
    def centres(ink: BrushInk, tips_after_rows: np.ndarray, yaws_after_rows: np.ndarray, rows: int) -> np.ndarray:
        """(rows, 2) world footprint centre after each row; NaN while lifted and for rows without a tip."""
        out = np.full((rows, 2), np.nan)
        ink.reset()
        for t, (tip, yaw) in enumerate(zip(tips_after_rows, yaws_after_rows, strict=True)):
            ink.update(tip, float(yaw))
            footprint = ink.footprint()
            if footprint is not None:
                out[t] = footprint.centre_xy
        return out

    def measure(self, episode: EndEpisode) -> list[EpisodeContact]:
        tools, _, plan = self.plans.plan(episode)
        origin = tools.cell.frame.origin_world[:2]
        rows = len(plan.depth)
        paths: dict[str, tuple[np.ndarray, int | None]] = {
            "replay": (ContactMeasurer.centres(tools.ink, tools.replay.tips_world(plan), tools.replay.yaws(plan),
                                               rows), None)}
        if episode.canonical is not None:
            with h5py.File(episode.canonical, "r") as f:
                g = f["episodes"][episode.episode]
                tips = g["obs/pen_tip_world"][()]
                stored = g["arrays/paper_mask"][()]
                yaws = g["arrays/yaw"][()] if "yaw" in g["arrays"] else np.full(len(tips), float(g.attrs["pen_yaw"]))
            if len(tips) != rows:
                raise ValueError(f"{episode.canonical} {episode.episode}: {len(tips)} rows, plan {rows}")
            centres = ContactMeasurer.centres(tools.ink, tips[1:], yaws[:-1], rows)
            paths["arm"] = (centres, int((tools.ink.record().paper_mask != stored).sum()))
        model = CONTACT_MODELS[episode.brush.dragged is not None]
        out = []
        for ink_name, (centres, differing) in paths.items():
            parts: dict[str, list[np.ndarray]] = {"median": [], "sample": [], "vertex": [], "window": []}
            for stroke in plan.strokes:
                xy = stroke.samples.xy + origin[None, :]
                contact = centres[stroke.rows]
                vertex, window = MedianGeometry.corners(xy)
                parts["median"].append(MedianGeometry.distance(contact, xy))
                parts["sample"].append(np.linalg.norm(contact - xy, axis=1))
                parts["vertex"].append(vertex)
                parts["window"].append(window)
            out.append(EpisodeContact(
                char=episode.char, font=episode.font, size=episode.placement.size,
                technique=EndInputs.technique_label(episode.technique, episode.contact_path), model=model,
                ink=ink_name,
                median_distance=np.concatenate(parts["median"]), sample_distance=np.concatenate(parts["sample"]),
                vertex=np.concatenate(parts["vertex"]), window=np.concatenate(parts["window"]),
                differing_px=differing))
        return out


def contact_task(episodes: list[EndEpisode], settings: EndSettings) -> list[EpisodeContact]:
    measurer = ContactMeasurer(settings)
    return [c for e in episodes for c in measurer.measure(e)]


class ContactReport:
    @staticmethod
    def stats(values: np.ndarray) -> dict[str, float | int | None]:
        """Count, mean, p95 and max (mm) of the finite values."""
        v = values[np.isfinite(values)]
        if len(v) == 0:
            return dict(samples=0, mean_mm=None, p95_mm=None, max_mm=None)
        return dict(samples=int(len(v)), mean_mm=1e3 * float(np.mean(v)), p95_mm=1e3 * float(np.percentile(v, 95)),
                    max_mm=1e3 * float(np.max(v)))

    @staticmethod
    def row(model: str, technique: str, font: str, size: float, ink: str, group: list[EpisodeContact]) -> dict:
        median = np.concatenate([c.median_distance for c in group])
        sample = np.concatenate([c.sample_distance for c in group])
        vertex = np.concatenate([c.vertex for c in group])
        window = np.concatenate([c.window for c in group])
        differing = [c.differing_px for c in group if c.differing_px is not None]
        return dict(model=model, technique=technique, font=font, size=size, ink=ink, episodes=len(group),
                    samples=int(len(median)), lifted=int(np.sum(~np.isfinite(median))),
                    median=ContactReport.stats(median), corners=int(vertex.sum()),
                    vertex=ContactReport.stats(median[vertex]), window=ContactReport.stats(median[window]),
                    sample=ContactReport.stats(sample),
                    rebuilt_differing_px_max=max(differing) if differing else None)

    @staticmethod
    def rows(results: list[EpisodeContact]) -> list[dict]:
        groups: dict[tuple[str, str, str, float, str], list[EpisodeContact]] = {}
        for c in results:
            groups.setdefault((c.model, c.technique, c.font, c.size, c.ink), []).append(c)
            if c.font in FONT_ORDER[:4]:
                groups.setdefault((c.model, c.technique, MAIN_POOL, c.size, c.ink), []).append(c)
        order = {f: i for i, f in enumerate((*FONT_ORDER, MAIN_POOL))}
        keys = sorted(groups, key=lambda k: (k[0], k[1], k[4], k[3], order.get(k[2], len(order))))
        return [ContactReport.row(*key, groups[key]) for key in keys]

    @staticmethod
    def print_table(rows: list[dict]) -> None:
        def cell(st: dict) -> str:
            if st["samples"] == 0:
                return "-"
            return f"{st['mean_mm']:.2f} / {st['p95_mm']:.2f} / {st['max_mm']:.2f}"

        print("Contact (footprint centre) on the row of each body sample: distance to the stroke's planned sample "
              f"polyline, mean / p95 / max (mm); corners: turn > {CORNER_DEG:.0f} deg over +-{1e3 * CORNER_ARM:.0f} "
              f"mm chords, window {1e3 * CORNER_AFTER:.0f} mm after each vertex")
        print("| model | technique | ink | box | source | episodes | samples (lifted) | to median | corners "
              "| at vertex | corner window (samples) | to own sample | rebuilt px differing (max) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['model']} | {r['technique']} | {r['ink']} | {100 * r['size']:.0f} cm | {r['font']} | "
                  f"{r['episodes']} | {r['samples']} ({r['lifted']}) | {cell(r['median'])} | {r['corners']} | "
                  f"{cell(r['vertex'])} | {cell(r['window'])} ({r['window']['samples']}) | {cell(r['sample'])} | "
                  f"{'-' if r['rebuilt_differing_px_max'] is None else r['rebuilt_differing_px_max']} |")


def contact(canonical: list[Path], dirs: list[Path], cache_dir: Path | None, workers: int, out: Path | None) -> None:
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
    centre = np.asarray(cell.canvas.canvas_map.ur3_centre_xy)
    tasks = [EndInputs.canonical(p) for p in canonical]
    for directory in dirs:
        episodes = EndInputs.replay_dir(directory, centre)
        tasks += [episodes[k:k + END_TASK_EPISODES] for k in range(0, len(episodes), END_TASK_EPISODES)]
    tasks = [t for t in tasks if t]
    settings = EndSettings(radius_em=END_RADIUS_EM, sectors=END_SECTORS, cache_dir=cache_dir,
                           fonts=tuple(sorted({e.font for t in tasks for e in t})))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = [r for part in pool.map(contact_task, tasks, [settings] * len(tasks)) for r in part]
    wall = time.perf_counter() - t0
    rows = ContactReport.rows(results)
    print(f"{sum(1 for r in results if r.ink == 'replay')} episodes, {len(tasks)} tasks, {workers} workers, "
          f"{wall:.1f} s wall")
    ContactReport.print_table(rows)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        record = dict(settings=dict(corner_arm_m=CORNER_ARM, corner_deg=CORNER_DEG, corner_after_m=CORNER_AFTER,
                                    cache_dir=str(cache_dir) if cache_dir else None),
                      inputs=dict(canonical=[str(p) for p in canonical], dirs=[str(d) for d in dirs]), wall_s=wall,
                      rows=rows)
        out.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        print(out)


class SyntheticShapes:
    """Boolean shapes over (row, column) offsets in px from the end point, evaluated at given points."""

    @staticmethod
    def nothing(dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
        return np.zeros(np.shape(dr), dtype=bool)

    @staticmethod
    def disc(dr: np.ndarray, dc: np.ndarray, radius: float, shift_col: float) -> np.ndarray:
        return dr * dr + (dc - shift_col) ** 2 <= radius * radius

    @staticmethod
    def half_disc(dr: np.ndarray, dc: np.ndarray, radius: float) -> np.ndarray:
        """The disc's half at columns below the end point."""
        return (dr * dr + dc * dc <= radius * radius) & (dc < 0.0)

    @staticmethod
    def round_tip(dr: np.ndarray, dc: np.ndarray, half: float, tip_col: float) -> np.ndarray:
        """A stroke of half-width `half` along -column ending in a round cap centred at column `tip_col`."""
        return ((np.abs(dr) <= half) & (dc <= tip_col)) | (dr * dr + (dc - tip_col) ** 2 <= half * half)

    @staticmethod
    def band(dr: np.ndarray, dc: np.ndarray, centre_col: float, half: float) -> np.ndarray:
        """A stroke along the rows, columns within `half` of `centre_col`."""
        return np.abs(dc - centre_col) <= half

    @staticmethod
    def square(dr: np.ndarray, dc: np.ndarray, angle_deg: float, distance: float, half: float) -> np.ndarray:
        r0 = distance * np.sin(np.radians(angle_deg))
        c0 = distance * np.cos(np.radians(angle_deg))
        return (np.abs(dr - r0) <= half) & (np.abs(dc - c0) <= half)

    @staticmethod
    def junction(dr: np.ndarray, dc: np.ndarray, half: float, centre_col: float, band_half: float) -> np.ndarray:
        """A round-tipped stroke ending at the end point and a stroke along the rows across its tip."""
        return SyntheticShapes.round_tip(dr, dc, half, 0.0) | SyntheticShapes.band(dr, dc, centre_col, band_half)


@dataclass(frozen=True)
class SyntheticCase:
    name: str
    glyph: Callable[[np.ndarray, np.ndarray], np.ndarray]  # the glyph union
    own: Callable[[np.ndarray, np.ndarray], np.ndarray]  # the measured stroke's own outline
    ink: Callable[[np.ndarray, np.ndarray], np.ndarray]
    s3_expected: float | None  # where it follows from the definition


class EndSynthetic:
    """Synthetic masks with known overlap and their expected stroke-end metrics."""

    @staticmethod
    def cases() -> list[SyntheticCase]:
        s = SyntheticShapes
        r, h, d = SYNTH_RADIUS_PX, SYNTH_HALF_WIDTH_PX, SYNTH_SHIFT_PX

        def disc(shift: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
            def shape(dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
                return s.disc(dr, dc, r, shift)
            return shape

        def tip(col: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
            def shape(dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
                return s.round_tip(dr, dc, h, col)
            return shape

        def blob(angle: float) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
            def shape(dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
                return s.square(dr, dc, angle, 12.0, 1.5)
            return shape

        def junction(dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
            return s.junction(dr, dc, h, 4.0, 6.0)

        def crossing(dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
            return s.band(dr, dc, 4.0, 6.0)

        def half(dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
            return s.half_disc(dr, dc, r)

        return [
            SyntheticCase("disc fully inked", disc(0.0), disc(0.0), disc(0.0), 1.0),
            SyntheticCase("disc, half inked", disc(0.0), disc(0.0), half, None),
            SyntheticCase(f"disc, ink offset {0.25 * r:.0f} px (0.25 R)", disc(0.0), disc(0.0), disc(0.25 * r), None),
            SyntheticCase(f"disc, ink offset {0.5 * r:.0f} px (0.5 R)", disc(0.0), disc(0.0), disc(0.5 * r), None),
            SyntheticCase("disc, no ink", disc(0.0), disc(0.0), s.nothing, 0.0),
            SyntheticCase("ink, no glyph", s.nothing, s.nothing, disc(0.0), 0.0),
            SyntheticCase("round tip fully inked", tip(0.0), tip(0.0), tip(0.0), 1.0),
            SyntheticCase(f"round tip, ink stops {d:.0f} px short", tip(0.0), tip(0.0), tip(-d), None),
            SyntheticCase("round tip, ink stops 16 px short", tip(0.0), tip(0.0), tip(-16.0), None),
            SyntheticCase(f"round tip, ink overshoots {d:.0f} px", tip(0.0), tip(0.0), tip(d), None),
            SyntheticCase("junction, both strokes inked", junction, tip(0.0), junction, 1.0),
            SyntheticCase("junction, own stroke inked", junction, tip(0.0), tip(0.0), None),
            SyntheticCase("junction, crossing stroke inked", junction, tip(0.0), crossing, None),
            SyntheticCase("3x3 blobs in sectors 0 and 4 of 8", blob(22.5), blob(22.5), blob(202.5), 0.5),
        ]

    @staticmethod
    def expected(case: SyntheticCase, centre_px: np.ndarray, radius_px: float) -> dict[str, dict[str, float]]:
        """IoU / precision / recall of both references from continuous areas: `SYNTH_SUPERSAMPLE`^2 sub-pixel samples
        of the shapes and of the disc |x - p| <= R."""
        n = SYNTH_SUPERSAMPLE
        span = np.arange(-int(np.ceil(radius_px)) - 1, int(np.ceil(radius_px)) + 1, 1.0 / n) + 0.5 / n
        dr, dc = np.meshgrid(span, span, indexing="ij")
        disc = dr * dr + dc * dc <= radius_px * radius_px
        glyph, own, ink = case.glyph(dr, dc) & disc, case.own(dr, dc) & disc, case.ink(dr, dc) & disc
        own_ink = ink & ~(glyph & ~own)

        def ratios(i: np.ndarray, g: np.ndarray) -> dict[str, float]:
            both, inked, covered = int((i & g).sum()), int(i.sum()), int(g.sum())
            union = inked + covered - both
            return dict(iou=both / union if union else 0.0, precision=both / inked if inked else 0.0,
                        recall=both / covered if covered else 0.0)

        return dict(glyph=ratios(ink, glyph), own=ratios(own_ink, own))

    @staticmethod
    def width(raster: PaperRaster, shift_px: float) -> list[dict]:
        """Width profile of the round-tipped stroke from the end point along -column, ink stopping `shift_px` short,
        against the chord of the ink's cap: ink width 2 sqrt(h^2 - (s - t)^2) for s - h <= t < s, 0 for t < s - h, 2 h
        beyond s; glyph width 2 h."""
        px = 1.0 / SYNTH_PX_PER_M
        h, s = SYNTH_HALF_WIDTH_PX * px, shift_px * px
        rows, cols = raster.mask().shape
        i, j = np.meshgrid(np.arange(rows) + 0.5, np.arange(cols) + 0.5, indexing="ij")
        centre = raster.world_to_px(np.zeros(2))
        dr, dc = i - centre[0], j - centre[1]
        glyph = np.where(SyntheticShapes.round_tip(dr, dc, SYNTH_HALF_WIDTH_PX, 0.0), INK, 0).astype(np.uint8)
        ink = np.where(SyntheticShapes.round_tip(dr, dc, SYNTH_HALF_WIDTH_PX, -shift_px), INK, 0).astype(np.uint8)
        probe = EndWidthProbe(StrokeWidthProbe(raster, PROBE_STEP, PROBE_REACH), SYNTH_SPACING, SYNTH_REACH)
        median = np.array([[0.0, 0.0], [0.0, -0.015]])  # world: from the end point along -y (raster -column)
        stations = probe.stations(median, from_tail=False)
        glyph_w = probe.widths(glyph, stations)
        ink_w = probe.widths(ink, stations)
        t = stations.distance
        cap = 2.0 * np.sqrt(np.maximum(0.0, h * h - (s - t) ** 2))
        chord = np.where(t >= s, 2.0 * h, np.where(t >= s - h, cap, 0.0))
        edges = np.asarray(SYNTH_BIN_EDGES)
        measured = end_width_profile(ink_w, glyph_w, glyph_w, t, edges, CROSSING_MARGIN)
        out = []
        for b in range(len(edges) - 1):
            sel = (t >= edges[b]) & ((t < edges[b + 1]) | ((b == len(edges) - 2) & (t == edges[b + 1])))
            out.append(dict(bin_mm=f"{1e3 * edges[b]:.2f}-{1e3 * edges[b + 1]:.2f}", stations=int(measured.stations[b]),
                            expected_error_mm=1e3 * float(np.mean(chord[sel] - 2.0 * h)),
                            measured_error_mm=1e3 * float(measured.mean_error[b]),
                            expected_inked_share=float(np.mean(chord[sel] > 0.0)),
                            measured_inked_share=float(measured.inked_share[b]),
                            measured_glyph_width_mm=1e3 * float(measured.glyph_width[b])))
        return out


def ends_synthetic(out: Path | None) -> None:
    raster = PaperRaster(np.zeros(2), np.array([SYNTH_SIDE, SYNTH_SIDE]), SYNTH_PX_PER_M)
    rows, cols = raster.mask().shape
    centre = raster.world_to_px(np.zeros(2))
    i, j = np.meshgrid(np.arange(rows) + 0.5, np.arange(cols) + 0.5, indexing="ij")
    dr, dc = i - centre[0], j - centre[1]
    r = SYNTH_RADIUS_PX
    print(f"raster {rows} x {cols} px at {SYNTH_PX_PER_M:.0f} px/m, end point at px ({centre[0]:.1f}, {centre[1]:.1f}),"
          f" R = {r:.0f} px ({1e3 * r / SYNTH_PX_PER_M:.1f} mm), stroke half-width {SYNTH_HALF_WIDTH_PX:.0f} px, "
          f"{END_SECTORS} sectors")
    print("| case | reference | expected IoU / precision / recall | measured IoU / precision / recall | "
          "glyph / ink px | expected S3 | measured S3 |\n|---|---|---|---|---|---|---|")
    cases = []
    for case in EndSynthetic.cases():
        glyph = np.where(case.glyph(dr, dc), INK, 0).astype(np.uint8)
        own = np.where(case.own(dr, dc), INK, 0).astype(np.uint8)
        ink = np.where(case.ink(dr, dc), INK, 0).astype(np.uint8)
        expected = EndSynthetic.expected(case, centre, r)
        measured = {"glyph": (ink, glyph), "own": (own_stroke_ink(ink, glyph, own), own)}
        record = dict(case=case.name, s3_expected=case.s3_expected)
        for ref, (ink_ref, glyph_ref) in measured.items():
            m = stroke_end_overlap(ink_ref, glyph_ref, centre[None, :], r)
            s3 = start_end_similarity(ink_ref, glyph_ref, centre, r, END_SECTORS)
            e = expected[ref]
            record[ref] = dict(expected=e, measured=dict(iou=float(m.iou[0]), precision=float(m.precision[0]),
                                                          recall=float(m.recall[0])),
                               glyph_px=int(m.glyph_px[0]), ink_px=int(m.ink_px[0]), s3=s3)
            s3_text = "—" if case.s3_expected is None else f"{case.s3_expected:.3f}"
            print(f"| {case.name} | {ref} | {e['iou']:.3f} / {e['precision']:.3f} / {e['recall']:.3f} | "
                  f"{m.iou[0]:.3f} / {m.precision[0]:.3f} / {m.recall[0]:.3f} | {m.glyph_px[0]} / {m.ink_px[0]} | "
                  f"{s3_text} | {s3:.3f} |")
        cases.append(record)
    widths = {}
    for shift in (SYNTH_SHIFT_PX, 16.0):
        rows_w = EndSynthetic.width(raster, shift)
        widths[f"{shift:.0f}px"] = rows_w
        print(f"\nWidth profile, round tip of half-width {SYNTH_HALF_WIDTH_PX:.0f} px "
              f"({1e3 * SYNTH_HALF_WIDTH_PX / SYNTH_PX_PER_M:.1f} mm), ink stopping {shift:.0f} px "
              f"({1e3 * shift / SYNTH_PX_PER_M:.2f} mm) short; stations every {1e3 * SYNTH_SPACING:.2f} mm")
        print("| distance (mm) | stations | expected error (mm) | measured error (mm) | expected inked share | "
              "measured inked share | measured glyph width (mm) |\n|---|---|---|---|---|---|---|")
        for w in rows_w:
            print(f"| {w['bin_mm']} | {w['stations']} | {w['expected_error_mm']:+.3f} | "
                  f"{w['measured_error_mm']:+.3f} | {w['expected_inked_share']:.2f} | "
                  f"{w['measured_inked_share']:.2f} | {w['measured_glyph_width_mm']:.2f} |")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(radius_px=r, sectors=END_SECTORS, cases=cases, widths=widths),
                                  ensure_ascii=False, indent=2) + "\n")
        print(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("section", choices=("table", "arc", "images", "ends", "ends-synthetic", "contact"))
    parser.add_argument("--dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--by", default="size")
    parser.add_argument("--ink", choices=("replay", "ink"), default="replay")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pool", default="", help="table: pool all --dirs into one set with this label")
    parser.add_argument("--canonical", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--label", default="sim ink")
    parser.add_argument("--compare-label", default="compare")
    parser.add_argument("--chars", default="永你好世界")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--canonical-files", type=Path, nargs="*", default=[],
                        help="ends, contact: canonical brush files")
    parser.add_argument("--cache-dir", type=Path, help="ends, contact: registration cache of the glyph sources")
    parser.add_argument("--radius-em", type=float, default=END_RADIUS_EM, help="ends: disc radius, em box sides")
    parser.add_argument("--sectors", type=int, default=END_SECTORS, help="ends: S3 angular sectors")
    parser.add_argument("--workers", type=int, default=1, help="ends, contact: worker processes")
    args = parser.parse_args()
    if args.section == "table":
        table(args.dirs, [b for b in args.by.split(",") if b], args.ink, args.out, args.pool)
    elif args.section == "arc":
        arc(args.out)
    elif args.section == "ends":
        ends(args.canonical_files, args.dirs, args.cache_dir, args.radius_em, args.sectors, args.workers, args.out)
    elif args.section == "ends-synthetic":
        ends_synthetic(args.out)
    elif args.section == "contact":
        contact(args.canonical_files, args.dirs, args.cache_dir, args.workers, args.out)
    else:
        if args.canonical is None or args.out_dir is None:
            raise SystemExit("images needs --canonical and --out-dir")
        images(args.canonical, args.compare, args.chars, args.out_dir, args.label, args.compare_label)


if __name__ == "__main__":
    main()
