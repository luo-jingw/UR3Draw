"""Reachability of leaned brush poses over the brush canvas: IK convergence on the branch, rig boundary margins, joint
ranges, the wrist singularity, contacts and the table clearance, per tool lean and lean azimuth.

Scene: the brush scene of `configs/brush_dragged.json` (`DrawingRig.tool_scene`; the tip site, IK and limits are the
pen's), the left arm at the teleoperation home, both grippers at the pen closure. Orientation of a cell:
`ToolOrientation(pen_yaw + yaw offset, lean, lean azimuth)` (`ur3_draw/kinematics/tool_orientation.py`): leans 0 ...
`--max-lean-deg` in `--lean-step-deg` steps (default 0 ... 30 deg in 5 deg steps), azimuths 0 ... 360 deg in
`--azimuth-step-deg` steps (default 45 deg; lean 0 once, at azimuth 0), yaw offsets `--yaw-offsets-deg` (default 0).
Grid: painter xy over the paper (`CanvasConfig.paper`) in `--step` (default 0.01 m) steps, aligned to the canvas
centre (`CanvasMap.ur3_centre_xy`, where glyphs are centred). Three heights: the deepest press (paper top -
`BrushConfig.max_depth`), the paper top and the glyph planner's lift height above it (`ADOPTED_MOTION.lift_height`).

Per cell:
1. press height: `PenIK.solve_from_seeds`; paper top: `PenIK.solve` warm-started from the press solution, then
   `on_branch`; lift height: warm-started from the paper-top solution, then `on_branch`;
2. `LimitMonitor.margins` at the three solutions (elbow bend and wrist-axis distance against the rig boundary plus its
   band), the minimum over the three;
3. joints: the smallest distance of a limited joint to its range (rad) and the largest |wrist_3| over the three; the
   wrist singularity distance, min |wrist_2 - k pi| (deg);
4. contacts of the right arm's collision geoms with the table top or the left arm (`ReachabilityScan.contacts`), summed
   over the three solutions; the clearance at the press height: the smallest `mj_geomDistance` of the right arm's
   collision geoms to the table top (the paper top is 0.5 mm above it), capped at `CLEARANCE_CAP`.
A cell is ok when all three heights converge on the branch, both margins are >= 0 and no solution has a contact; it
is write-ok when the same holds for the press height and the paper top (the heights of writing; travel in the air may
use another lean). Margins, joints and contacts are taken over the heights that converged.

Outputs under `--out`: `lean_reach.npz` (axes and per-cell arrays, (n_yaw, n_lean, n_azimuth, n_x, n_y)),
`lean_reach.json` (per orientation: ok share and minimum margins over the 7 cm box, the 15 cm box and the paper),
`lean_reach.md` (tables), `map_ok.png` (rows: leans, columns: azimuths, one panel per orientation of the first yaw
offset, view right = painter +y, view up = painter -x; dark green ok, light green write-ok only, orange converged at
the writing heights but outside the rig boundary, red contact, grey not converged at the writing heights; the 7 and
15 cm boxes outlined).

Usage (repository root):
  PYTHONPATH=. .venv/bin/python scripts/scan_lean_reachability.py --workers 12 --out runs/brush/tilt/reach
"""

import argparse
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ur3_draw.brush_planning.glyph_planner import ADOPTED_MOTION
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.kinematics.pen_ik import PenIK
from ur3_draw.kinematics.reachability import ReachabilityScan
from ur3_draw.kinematics.rig_limits import LimitMonitor, RigLimits
from ur3_draw.kinematics.tool_orientation import ToolOrientation
from ur3_draw.runtime.drawing_rig import (IK_DAMPING, IK_ITERATIONS, IK_MAX_STEP, IK_TOL_POS, IK_TOL_ROT, DrawingRig,
                                          Workcell)

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
BRUSH: str = "configs/brush_dragged.json"
TABLE_GEOM: str = "table_top"
CLEARANCE_CAP: float = 0.1  # m, largest clearance measured
BOXES: tuple[tuple[str, float], ...] = (("box_7cm", 0.07), ("box_15cm", 0.15))  # em boxes at the canvas centre
WRIST_2: int = 4
WRIST_3: int = 5


@dataclass(frozen=True)
class ScanJob:
    yaw_index: int
    lean_index: int
    azimuth_index: int
    yaw: float  # rad, absolute
    lean: float  # rad
    lean_azimuth: float  # rad
    x: np.ndarray  # (n_x,) painter m
    y: np.ndarray  # (n_y,) painter m


@dataclass(frozen=True)
class ScanPart:
    job: ScanJob
    converged: np.ndarray  # (n_x, n_y) bool, the three heights on the branch
    heights: np.ndarray  # (n_x, n_y) int, heights converged on the branch in order: press, paper top, lift (0 ... 3)
    ok: np.ndarray  # (n_x, n_y) bool, the three heights
    write_ok: np.ndarray  # (n_x, n_y) bool, the press height and the paper top (the writing heights)
    elbow_margin: np.ndarray  # (n_x, n_y) deg, minimum over the converged heights, NaN where none converged
    wrist_margin: np.ndarray  # (n_x, n_y) m
    joint_range_margin: np.ndarray  # (n_x, n_y) rad
    wrist_3_abs: np.ndarray  # (n_x, n_y) rad
    singularity_deg: np.ndarray  # (n_x, n_y) deg, wrist_2 from its singular angles
    contacts: np.ndarray  # (n_x, n_y) int
    clearance: np.ndarray  # (n_x, n_y) m, at the press height
    pos_err: np.ndarray  # (n_x, n_y) m, largest over the three solutions
    wall_s: float


class LeanCell:
    """Brush scene, IK, monitor, contact check and the scan heights of the repository's workcell."""

    def __init__(self) -> None:
        self.cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH))
        scene = DrawingRig.tool_scene(self.cell, 1, "brush").arm_scene
        self.model = scene.model
        self.right = scene.right
        self.ik = PenIK(scene, IK_ITERATIONS, IK_TOL_POS, IK_TOL_ROT, IK_DAMPING, IK_MAX_STEP)
        self.monitor = LimitMonitor(scene, RigLimits())
        self.contacts = ReachabilityScan(scene, self.ik, self.monitor, self.cell.frame, self.cell.layout.home_left)
        self.data = mujoco.MjData(self.model)
        self.table = self.model.geom(TABLE_GEOM).id
        joints = self.model.dof_jntid[self.right.dof_adr]
        self.limited = self.model.jnt_limited[joints].astype(bool)
        self.lo = self.model.jnt_range[joints, 0]
        self.hi = self.model.jnt_range[joints, 1]
        top = self.cell.canvas.canvas_map.paper_top_z
        self.heights = (top - self.cell.brush.max_depth, top, top + ADOPTED_MOTION.lift_height)

    def grid(self, step: float) -> tuple[np.ndarray, np.ndarray]:
        """Painter x and y over the paper in `step` steps, aligned to the canvas centre."""
        centre = np.asarray(self.cell.canvas.canvas_map.ur3_centre_xy, dtype=float)
        paper_c = np.asarray(self.cell.canvas.paper.centre_xy, dtype=float)
        half = 0.5 * np.asarray(self.cell.canvas.paper.size_xy, dtype=float)
        axes = []
        for k in range(2):
            lo = math.ceil((paper_c[k] - half[k] - centre[k]) / step - 1e-9)
            hi = math.floor((paper_c[k] + half[k] - centre[k]) / step + 1e-9)
            axes.append(np.round(centre[k] + step * np.arange(lo, hi + 1), 6))
        return axes[0], axes[1]

    def clearance(self, q: np.ndarray) -> float:
        d = self.data
        d.qpos[self.right.qpos_adr] = q
        mujoco.mj_kinematics(self.model, d)
        fromto = np.zeros(6)
        return min(float(mujoco.mj_geomDistance(self.model, d, int(g), self.table, CLEARANCE_CAP, fromto))
                   for g in self.right.geom_ids)


class ScanWorker:
    @staticmethod
    def run(job: ScanJob) -> ScanPart:
        t0 = time.perf_counter()
        lc = LeanCell()
        quat = ToolOrientation(job.yaw, job.lean, job.lean_azimuth).quat()
        shape = (len(job.x), len(job.y))
        converged = np.zeros(shape, dtype=bool)
        heights = np.zeros(shape, dtype=np.int64)
        ok = np.zeros(shape, dtype=bool)
        write_ok = np.zeros(shape, dtype=bool)
        elbow, wrist, joint_margin, wrist_3, singular, clearance, pos_err = (np.full(shape, np.nan) for _ in range(7))
        contacts = np.zeros(shape, dtype=np.int64)
        for i, x in enumerate(job.x):
            for j, y in enumerate(job.y):
                solutions, errors = ScanWorker._solve(lc, np.array([x, y]), quat)
                heights[i, j] = len(solutions)
                if not solutions:
                    continue
                converged[i, j] = len(solutions) == len(lc.heights)
                margins = [lc.monitor.margins(q) for q in solutions]
                within = [m.elbow_deg >= 0.0 and m.wrist_axis >= 0.0 for m in margins]
                touching = [lc.contacts.contacts(q) for q in solutions]
                elbow[i, j] = min(m.elbow_deg for m in margins)
                wrist[i, j] = min(m.wrist_axis for m in margins)
                q_all = np.array(solutions)
                limited = q_all[:, lc.limited]
                joint_margin[i, j] = float(np.min(np.minimum(limited - lc.lo[lc.limited], lc.hi[lc.limited] - limited)))
                wrist_3[i, j] = float(np.max(np.abs(q_all[:, WRIST_3])))
                w2 = q_all[:, WRIST_2]
                singular[i, j] = float(np.degrees(np.min(np.abs(w2 - np.pi * np.round(w2 / np.pi)))))
                contacts[i, j] = sum(touching)
                clearance[i, j] = lc.clearance(solutions[0])
                pos_err[i, j] = max(errors)
                write_ok[i, j] = len(solutions) >= 2 and all(within[:2]) and sum(touching[:2]) == 0
                ok[i, j] = converged[i, j] and all(within) and contacts[i, j] == 0
        return ScanPart(job=job, converged=converged, heights=heights, ok=ok, write_ok=write_ok, elbow_margin=elbow,
                        wrist_margin=wrist,
                        joint_range_margin=joint_margin, wrist_3_abs=wrist_3, singularity_deg=singular,
                        contacts=contacts, clearance=clearance, pos_err=pos_err, wall_s=time.perf_counter() - t0)

    @staticmethod
    def _solve(lc: LeanCell, xy: np.ndarray, quat: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        """Solutions at the press height, the paper top and the lift height, each warm-started from the one before,
        up to the first height that does not converge on the branch."""
        frame = lc.cell.frame
        first = lc.ik.solve_from_seeds(frame.to_world(np.array([xy[0], xy[1], lc.heights[0]])), quat)
        if not first.converged:
            return [], []
        solutions, errors = [first.q], [first.pos_err]
        for z in lc.heights[1:]:
            result = lc.ik.solve(frame.to_world(np.array([xy[0], xy[1], z])), quat, solutions[-1])
            if not (result.converged and lc.ik.on_branch(result.q)):
                break
            solutions.append(result.q)
            errors.append(result.pos_err)
        return solutions, errors


class Summary:
    """Per-orientation shares and minima over the regions (the boxes at the canvas centre and the paper)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, centre: np.ndarray) -> None:
        xx, yy = np.meshgrid(x, y, indexing="ij")
        self.regions = {"paper": np.ones(xx.shape, dtype=bool)}
        for name, size in BOXES:
            half = 0.5 * size + 1e-9
            self.regions[name] = (np.abs(xx - centre[0]) <= half) & (np.abs(yy - centre[1]) <= half)

    def of(self, part: ScanPart) -> dict[str, object]:
        out: dict[str, object] = dict(yaw_deg=math.degrees(part.job.yaw), lean_deg=math.degrees(part.job.lean),
                                      lean_azimuth_deg=math.degrees(part.job.lean_azimuth), wall_s=part.wall_s)
        for name, region in self.regions.items():
            conv = (part.heights > 0) & region
            values = dict(points=int(region.sum()), ok=int((part.ok & region).sum()),
                          write_ok=int((part.write_ok & region).sum()),
                          converged=int((part.converged & region).sum()),
                          press_converged=int(((part.heights >= 1) & region).sum()),
                          top_converged=int(((part.heights >= 2) & region).sum()),
                          contact_points=int(((part.contacts > 0) & region).sum()))
            if conv.any():
                values.update(min_elbow_margin_deg=float(np.nanmin(part.elbow_margin[conv])),
                              min_wrist_margin_m=float(np.nanmin(part.wrist_margin[conv])),
                              min_joint_range_margin_rad=float(np.nanmin(part.joint_range_margin[conv])),
                              max_wrist_3_abs_rad=float(np.nanmax(part.wrist_3_abs[conv])),
                              min_singularity_deg=float(np.nanmin(part.singularity_deg[conv])),
                              min_clearance_m=float(np.nanmin(part.clearance[conv])),
                              max_pos_err_m=float(np.nanmax(part.pos_err[conv])))
            out[name] = values
        return out


class Tables:
    """Markdown tables of the per-orientation records (`Summary.of`)."""

    @staticmethod
    def write(path: Path, records: list[dict[str, object]]) -> None:
        lines = ["# Lean reachability", ""]
        for yaw in sorted({r["yaw_deg"] for r in records}):
            rows = [r for r in records if r["yaw_deg"] == yaw]
            lines += [f"## Yaw {yaw:.0f} deg", "", "Per lean, over its azimuths: azimuths with every point ok, the "
                      "smallest ok share, and the minima over the converged points of each region.", "",
                      "| Lean (deg) | Region | Azimuths all ok | Min ok share | Azimuths all write-ok | Min write-ok "
                      "share | Min elbow margin (deg) | Min wrist-axis margin (m) | Min wrist_2 from singular (deg) | "
                      "Max \\|wrist_3\\| (rad) | Min clearance (mm) |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for lean in sorted({r["lean_deg"] for r in rows}):
                group = [r for r in rows if r["lean_deg"] == lean]
                for region in ("box_7cm", "box_15cm", "paper"):
                    values = [r[region] for r in group]
                    all_ok = sum(v["ok"] == v["points"] for v in values)
                    share = min(v["ok"] / v["points"] for v in values)
                    all_write = sum(v["write_ok"] == v["points"] for v in values)
                    write_share = min(v["write_ok"] / v["points"] for v in values)
                    conv = [v for v in values if "min_elbow_margin_deg" in v]
                    lines.append(
                        f"| {lean:.0f} | {region} | {all_ok} / {len(values)} | {share:.3f} | {all_write} / "
                        f"{len(values)} | {write_share:.3f} | "
                        f"{min(v['min_elbow_margin_deg'] for v in conv):.1f} | "
                        f"{min(v['min_wrist_margin_m'] for v in conv):.4f} | "
                        f"{min(v['min_singularity_deg'] for v in conv):.1f} | "
                        f"{max(v['max_wrist_3_abs_rad'] for v in conv):.2f} | "
                        f"{1000 * min(v['min_clearance_m'] for v in conv):.1f} |")
            lines += ["", "Per orientation: ok (write-ok) / points of the 7 cm box, the 15 cm box and the paper; on "
                      "the paper the points converged at the press height, at the paper top and at all three heights, "
                      "and those with a contact.", "",
                      "| Lean (deg) | Azimuth (deg) | 7 cm ok | 15 cm ok | Paper ok | Paper press / top / all three "
                      "converged | Paper contact points | Min elbow margin, paper (deg) | Min wrist-axis margin, paper (m) "
                      "| Min clearance, 15 cm box (mm) |", "|---|---|---|---|---|---|---|---|---|---|"]
            for r in sorted(rows, key=lambda r: (r["lean_deg"], r["lean_azimuth_deg"])):
                small, box, paper = r["box_7cm"], r["box_15cm"], r["paper"]
                elbow = f"{paper['min_elbow_margin_deg']:.1f}" if "min_elbow_margin_deg" in paper else "-"
                wrist = f"{paper['min_wrist_margin_m']:.4f}" if "min_wrist_margin_m" in paper else "-"
                clear = f"{1000 * box['min_clearance_m']:.1f}" if "min_clearance_m" in box else "-"
                lines.append(f"| {r['lean_deg']:.0f} | {r['lean_azimuth_deg']:.0f} | {small['ok']} ({small['write_ok']}) "
                             f"/ {small['points']} | {box['ok']} ({box['write_ok']}) / {box['points']} | {paper['ok']} "
                             f"({paper['write_ok']}) / {paper['points']} | "
                             f"{paper['press_converged']} / {paper['top_converged']} / {paper['converged']} | "
                             f"{paper['contact_points']} | {elbow} | {wrist} | {clear} |")
            lines.append("")
        path.write_text("\n".join(lines))


class MapImage:
    CELL_PX: int = 4
    GAP_PX: int = 6
    LABEL_PX: int = 14

    @staticmethod
    def save(path: Path, parts: dict[tuple[int, int], ScanPart], leans: np.ndarray, azimuths: np.ndarray,
             x: np.ndarray, y: np.ndarray, summary: Summary) -> None:
        nx, ny = len(x), len(y)
        pw, ph = ny * MapImage.CELL_PX, nx * MapImage.CELL_PX  # view right = +y, view up = -x
        cols = len(azimuths)
        width = MapImage.LABEL_PX * 3 + cols * (pw + MapImage.GAP_PX)
        height = MapImage.LABEL_PX + len(leans) * (ph + MapImage.GAP_PX)
        image = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        for c, az in enumerate(azimuths):
            draw.text((MapImage.LABEL_PX * 3 + c * (pw + MapImage.GAP_PX), 0), f"az {math.degrees(az):.0f}",
                      fill=(0, 0, 0))
        for r, lean in enumerate(leans):
            oy = MapImage.LABEL_PX + r * (ph + MapImage.GAP_PX)
            draw.text((0, oy + ph // 2), f"{math.degrees(lean):.0f}deg", fill=(0, 0, 0))
            for c in range(cols):
                part = parts.get((r, c))
                if part is None:
                    continue
                ox = MapImage.LABEL_PX * 3 + c * (pw + MapImage.GAP_PX)
                colours = np.full((nx, ny, 3), 170, dtype=np.uint8)
                colours[part.heights >= 2] = (240, 160, 40)
                colours[(part.heights >= 2) & (part.contacts > 0)] = (220, 40, 40)
                colours[part.write_ok] = (150, 210, 150)
                colours[part.ok] = (40, 150, 60)
                # image row i = x index i and column j = y index j: view up = -x, view right = +y
                block = np.repeat(np.repeat(colours, MapImage.CELL_PX, axis=0), MapImage.CELL_PX, axis=1)
                image.paste(Image.fromarray(block), (ox, oy))
                for name, _ in BOXES:
                    region = summary.regions[name]
                    ii, jj = np.nonzero(region)
                    draw.rectangle([ox + jj.min() * MapImage.CELL_PX, oy + ii.min() * MapImage.CELL_PX,
                                    ox + (jj.max() + 1) * MapImage.CELL_PX - 1,
                                    oy + (ii.max() + 1) * MapImage.CELL_PX - 1], outline=(30, 30, 200))
        image.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--step", type=float, default=0.01, help="m, grid step")
    parser.add_argument("--max-lean-deg", type=float, default=30.0)
    parser.add_argument("--lean-step-deg", type=float, default=5.0)
    parser.add_argument("--azimuth-step-deg", type=float, default=45.0)
    parser.add_argument("--yaw-offsets-deg", default="0", help="comma-separated offsets from pen_yaw")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lc = LeanCell()
    x, y = lc.grid(args.step)
    leans = np.radians(np.arange(0.0, args.max_lean_deg + 1e-9, args.lean_step_deg))
    azimuths = np.radians(np.arange(0.0, 360.0 - 1e-9, args.azimuth_step_deg))
    yaws = lc.cell.canvas.pen_yaw + np.radians([float(v) for v in args.yaw_offsets_deg.split(",") if v])
    jobs = [ScanJob(k, i, a, float(yaw), float(lean), float(az), x, y)
            for k, yaw in enumerate(yaws) for i, lean in enumerate(leans) for a, az in enumerate(azimuths)
            if lean > 0.0 or a == 0]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        parts = list(pool.map(ScanWorker.run, jobs))
    wall = time.perf_counter() - t0
    shape = (len(yaws), len(leans), len(azimuths), len(x), len(y))
    arrays = {name: np.full(shape, np.nan) for name in ("elbow_margin", "wrist_margin", "joint_range_margin",
                                                          "wrist_3_abs", "singularity_deg", "clearance", "pos_err")}
    converged = np.zeros(shape, dtype=bool)
    heights = np.zeros(shape, dtype=np.int64)
    ok = np.zeros(shape, dtype=bool)
    write_ok = np.zeros(shape, dtype=bool)
    contacts = np.zeros(shape, dtype=np.int64)
    for part in parts:
        j = part.job
        targets = [(j.yaw_index, j.lean_index, a) for a in range(len(azimuths))] if j.lean == 0.0 else \
            [(j.yaw_index, j.lean_index, j.azimuth_index)]
        for index in targets:  # lean 0: the same cell for every azimuth
            converged[index], heights[index], ok[index], contacts[index] = (part.converged, part.heights, part.ok,
                                                                              part.contacts)
            write_ok[index] = part.write_ok
            for name in arrays:
                arrays[name][index] = getattr(part, name)
    np.savez_compressed(args.out / "lean_reach.npz", x=x, y=y, leans=leans, azimuths=azimuths, yaws=yaws,
                        converged=converged, heights=heights, ok=ok, write_ok=write_ok, contacts=contacts,
                        **arrays)
    summary = Summary(x, y, np.asarray(lc.cell.canvas.canvas_map.ur3_centre_xy, dtype=float))
    records = [summary.of(part) for part in parts]
    (args.out / "lean_reach.json").write_text(json.dumps(dict(
        wall_s=wall, workers=args.workers, cells=int(sum(p.converged.size for p in parts)),
        heights_painter_z=list(lc.heights), grid=dict(x=[float(x[0]), float(x[-1]), len(x)],
                                                     y=[float(y[0]), float(y[-1]), len(y)], step=args.step),
        orientations=records), indent=2) + "\n")
    first = {(p.job.lean_index, p.job.azimuth_index): p for p in parts if p.job.yaw_index == 0}
    for (r, c0), part in list(first.items()):
        if part.job.lean == 0.0:
            for c in range(len(azimuths)):
                first[(r, c)] = part
    MapImage.save(args.out / "map_ok.png", first, leans, azimuths, x, y, summary)
    Tables.write(args.out / "lean_reach.md", records)
    print(json.dumps(dict(wall_s=wall, orientations=len(parts)), indent=2))


if __name__ == "__main__":
    main()
