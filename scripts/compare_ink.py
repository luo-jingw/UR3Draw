"""UR3 ink against BURGER's ManiSkill run and against the targets, per SVG, in BURGER's painter frame (xy, mm).

For each episode of the UR3 canonical file (matched to the ManiSkill episode of the same `svg_index`; the SVG file
names must agree):
- UR3 ink: `arrays/ink_dots_xyz` (world) -> `PainterFrame.to_painter` (origin `pen_tip_world[0] -
  pen_tip_painter[0]`) -> `CanvasMap.to_burger` with the episode's `canvas_map` attribute.
- ManiSkill ink: ManiSkill stores no dot array. Its dots are `obs/pen_tip_world[t]` at the rows t where
  `obs/ink_count` rises (by one), converted to its painter frame with `pen_tip_world[0] - pen_tip_painter[0]`; their
  count must equal the episode's `ink_count` attribute.
- Targets: the pen-down targets of the input sequence (`arrays/burger_targets_painter`, z < `TOUCH_Z_THRESHOLD`).
- `InkMetrics.chamfer` of UR3 ink to ManiSkill ink, UR3 ink to the targets, and ManiSkill ink to the targets (the
  reference run's own distance); `InkMetrics.coverage` of the ManiSkill ink (radius 8 mm), next to UR3's attribute.
- Tracking: UR3's after-step tip errors from the episode attributes, also divided by the canvas scale (BURGER units),
  next to ManiSkill's `tip_error_after_step_mean_m` / `_p95_m`.

Outputs under `--out`: `compare_ink.csv` (one row per SVG) and `compare_ink.json` (min / p50 / p95 / max of every
column and the five largest UR3-to-ManiSkill Chamfer distances).

Usage: .venv/bin/python scripts/compare_ink.py [--ur3 <canonical>] [--maniskill <canonical>] [--out runs/burger/generator]
"""

import argparse
import csv
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import h5py
import numpy as np
from burger.pipeline.svg_trajectory import BRUSH_RADIUS, TOUCH_Z_THRESHOLD

from draw_metrics.ink_metrics import InkMetrics
from ur3_draw.config.canvas_config import CanvasMap
from ur3_draw.kinematics.painter_frame import PainterFrame

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
UR3: Path = REPOSITORY_ROOT / "data/generated/ur3/svg_samples/svg_samples.canonical.h5"
MANISKILL: Path = REPOSITORY_ROOT / "data/generated/burger/maniskill/svg_samples/maniskill/svg_samples.canonical.h5"
OUT: Path = REPOSITORY_ROOT / "runs/burger/generator"
MM: float = 1e3
LARGEST: int = 5


@dataclass(frozen=True)
class InkRow:
    svg_index: int
    category: str
    steps: int
    pen_down_targets: int
    ur3_ink: int
    maniskill_ink: int
    chamfer_ur3_maniskill_mm: float
    chamfer_ur3_targets_mm: float
    chamfer_maniskill_targets_mm: float
    ur3_ink_coverage: float
    maniskill_ink_coverage: float
    ur3_tip_error_mean_mm: float  # UR3 frame
    ur3_tip_error_p95_mm: float
    ur3_tip_error_max_mm: float
    ur3_tip_error_pen_down_mean_mm: float
    ur3_tip_error_mean_burger_mm: float  # divided by the canvas scale
    ur3_tip_error_p95_burger_mm: float
    maniskill_tip_error_mean_mm: float
    maniskill_tip_error_p95_mm: float
    ur3_ik_nonconverged: int
    ur3_contact_steps: int


class ManiSkillInk:
    @staticmethod
    def painter_xy(g: h5py.Group) -> np.ndarray:
        """(N, 2) dots of one ManiSkill episode in its painter frame."""
        count = g["obs/ink_count"][:].astype(np.int64)
        rise = np.diff(count)
        if count[0] != 0 or np.any(rise < 0) or np.any(rise > 1):
            raise ValueError(f"{g.name}: obs/ink_count does not start at 0 and rise by at most 1 per row")
        rows = np.nonzero(rise)[0] + 1
        if len(rows) != int(g.attrs["ink_count"]):
            raise ValueError(f"{g.name}: {len(rows)} rebuilt dots, ink_count attribute {int(g.attrs['ink_count'])}")
        tip_world = g["obs/pen_tip_world"][:].astype(np.float64)
        base = tip_world[0] - g["obs/pen_tip_painter"][0].astype(np.float64)
        return (tip_world[rows] - base)[:, :2]


class UR3Ink:
    @staticmethod
    def burger_xy(g: h5py.Group) -> tuple[np.ndarray, CanvasMap]:
        """(N, 2) dots of one UR3 episode in BURGER's painter frame, and the episode's canvas map."""
        raw = json.loads(g.attrs["canvas_map"])
        canvas_map = CanvasMap(scale=float(raw["scale"]), burger_centre_xy=tuple(raw["burger_centre_xy"]),
                               ur3_centre_xy=tuple(raw["ur3_centre_xy"]), paper_top_z=float(raw["paper_top_z"]))
        frame = PainterFrame(origin_world=g["obs/pen_tip_world"][0] - g["obs/pen_tip_painter"][0])
        dots = g["arrays/ink_dots_xyz"][:]
        return canvas_map.to_burger(frame.to_painter(dots))[:, :2], canvas_map


def compare(ur3: Path, maniskill: Path) -> list[InkRow]:
    rows = []
    with h5py.File(ur3, "r") as fu, h5py.File(maniskill, "r") as fm:
        for name in sorted(fu["episodes"], key=lambda s: int(s.split("_")[1])):
            g = fu["episodes"][name]
            index = int(g.attrs["svg_index"])
            source = json.loads(g.attrs["source"])
            h = fm["episodes"][f"ep_{index}"]
            if int(h.attrs["svg_index"]) != index or Path(str(h.attrs["svg_file"])).name != Path(source["path"]).name:
                raise ValueError(f"{name}: ManiSkill ep_{index} is {h.attrs['svg_file']}, UR3 source {source['path']}")
            ur3_xy, canvas_map = UR3Ink.burger_xy(g)
            ms_xy = ManiSkillInk.painter_xy(h)
            targets = g["arrays/burger_targets_painter"][:]
            down = targets[targets[:, 2] < TOUCH_Z_THRESHOLD, :2]
            s = canvas_map.scale
            rows.append(InkRow(
                svg_index=index, category=Path(source["path"]).parent.name, steps=int(g.attrs["num_steps"]),
                pen_down_targets=len(down), ur3_ink=len(ur3_xy), maniskill_ink=len(ms_xy),
                chamfer_ur3_maniskill_mm=MM * InkMetrics.chamfer(ur3_xy, ms_xy),
                chamfer_ur3_targets_mm=MM * InkMetrics.chamfer(ur3_xy, down),
                chamfer_maniskill_targets_mm=MM * InkMetrics.chamfer(ms_xy, down),
                ur3_ink_coverage=float(g.attrs["ink_coverage"]),
                maniskill_ink_coverage=InkMetrics.coverage(down, ms_xy, 2 * BRUSH_RADIUS),
                ur3_tip_error_mean_mm=MM * float(g.attrs["tip_error_mean"]),
                ur3_tip_error_p95_mm=MM * float(g.attrs["tip_error_p95"]),
                ur3_tip_error_max_mm=MM * float(g.attrs["tip_error_max"]),
                ur3_tip_error_pen_down_mean_mm=MM * float(g.attrs["tip_error_pen_down_mean"]),
                ur3_tip_error_mean_burger_mm=MM * float(g.attrs["tip_error_mean"]) / s,
                ur3_tip_error_p95_burger_mm=MM * float(g.attrs["tip_error_p95"]) / s,
                maniskill_tip_error_mean_mm=MM * float(h.attrs["tip_error_after_step_mean_m"]),
                maniskill_tip_error_p95_mm=MM * float(h.attrs["tip_error_after_step_p95_m"]),
                ur3_ik_nonconverged=int(g.attrs["ik_nonconverged"]), ur3_contact_steps=int(g.attrs["contact_steps"])))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ur3", type=Path, default=UR3)
    parser.add_argument("--maniskill", type=Path, default=MANISKILL)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = compare(args.ur3, args.maniskill)
    names = [f.name for f in fields(InkRow)]
    with open(args.out / "compare_ink.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=names)
        writer.writeheader()
        writer.writerows(asdict(r) for r in rows)
    stats = {}
    for n in names[2:]:
        v = np.array([getattr(r, n) for r in rows], dtype=float)
        stats[n] = dict(min=float(v.min()), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)),
                        max=float(v.max()), mean=float(v.mean()))
    largest = sorted(rows, key=lambda r: -r.chamfer_ur3_maniskill_mm)[:LARGEST]
    summary = dict(ur3=str(args.ur3), maniskill=str(args.maniskill), episodes=len(rows), stats=stats,
                   largest_chamfer_ur3_maniskill=[asdict(r) for r in largest])
    (args.out / "compare_ink.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: stats[k] for k in ("chamfer_ur3_maniskill_mm", "chamfer_ur3_targets_mm",
                                            "chamfer_maniskill_targets_mm", "ur3_ink_coverage",
                                            "ur3_tip_error_mean_burger_mm")}, indent=2))


if __name__ == "__main__":
    main()
