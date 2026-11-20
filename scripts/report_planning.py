"""Tables and images of the brush planning observations (plan Phase 4), from the outputs of `scripts/write_glyphs.py`.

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

Usage (repository root):
  .venv/bin/python scripts/report_planning.py table --dirs runs/phase4_planning/replay/default_naive --by size
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from draw_metrics.glyph_overlap import GlyphRasterizer
from draw_metrics.stroke_width import StrokeWidthProbe
from glyph_sources.font_catalog import FontCatalog
from glyph_sources.glyph import Glyph, GlyphStroke
from glyph_sources.hanzi_graphics import MakeMeAHanziSource
from glyph_sources.registered_font import RegisteredFontSource
from glyph_sources.stroke_registration import RegistrationConfig, StrokeRegistrar
from ur3_draw.brush.footprint_model import BrushFootprintModel
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.plan_replay import PlanInkReplay
from ur3_draw.brush_planning.press_planner import PressPlanner
from ur3_draw.brush_planning.stroke_profile import StrokeProfiler
from ur3_draw.brush_planning.target_builder import BrushTargetBuilder, MotionSettings
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.brush_ink import INK_SUBSTEPS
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
        builder = BrushTargetBuilder(StrokeProfiler(), planner, BrushFootprintModel(brush), cell.canvas, ARC_MOTION)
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
        brush = BrushConfig(**{**json.loads(f.attrs["generation"])["brush"],
                               "ink_rgb": tuple(json.loads(f.attrs["generation"])["brush"]["ink_rgb"])})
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("section", choices=("table", "arc", "images"))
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
    args = parser.parse_args()
    if args.section == "table":
        table(args.dirs, [b for b in args.by.split(",") if b], args.ink, args.out, args.pool)
    elif args.section == "arc":
        arc(args.out)
    else:
        if args.canonical is None or args.out_dir is None:
            raise SystemExit("images needs --canonical and --out-dir")
        images(args.canonical, args.compare, args.chars, args.out_dir, args.label, args.compare_label)


if __name__ == "__main__":
    main()
