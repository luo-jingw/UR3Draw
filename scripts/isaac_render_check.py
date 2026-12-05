"""Isaac Sim against MuJoCo on the same states of the sheet scene: render time, the server's memory, where known world
points land in both renderers' images, and whether a texture or pose change shows in the next image.

Usage: MUJOCO_GL=egl .venv/bin/python scripts/isaac_render_check.py --out runs/isaac_render/check

- Scene: `SheetSession` as `brush_sheet_student.py` builds it (paper at (6, -4) mm and 3 deg, 1 mm thicker than
  assumed, the cameras at the model's poses), with the Isaac renderer; a MuJoCo `CameraRenderer` of the same sizes
  beside it.
- States: the tool vertical `HOVER_HEIGHT` above the paper's centre (the survey pose), and the 8 hand-eye shot poses of
  `SheetCameraCalibration.shot_poses`, each held `SETTLE_ROWS` rows.
- Time: per camera and size (`cam_high` 1080 x 1920 and 360 x 640, the wrist camera 720 x 1280 with and without depth
  and 360 x 640), one render at each of the 8 shot poses in turn: the client's wall time per image, the server's
  (`render_s`), and MuJoCo's for the same images. The server's GPU memory (nvidia-smi) after all renders.
- Markers: `MARKER_MM` squares of ink colour written into the paper texture on a grid of `MARKER_PITCH` over the
  paper, `MARKER_INSET` in from its edges (texels from the paper geom's pose). At the survey pose, in `cam_high`
  (1080 x 1920) and the wrist camera (720 x 1280): within `WINDOW[camera]` px of each marker's pinhole projection, the
  dark connected component nearest to it (at least `MIN_AREA` px; darker than the middle of the window's grey range),
  in both images, for the markers in view and not hidden (MuJoCo's depth at the projected pixel not more than
  `OCCLUSION` nearer than the marker); the pixel distance between MuJoCo's and Isaac's centroids, and each against the
  projection (median, 90th percentile, largest, the count within 1 px). In
  `cam_high` also the paper corners found by `PaperView.corners` in both images (or, where it fails, its message).
- Switching: `SWITCHES` images in a row, cycling through the five camera and size kinds above at the survey pose:
  whether all complete, the client's median time per image, and per kind the mean grey of its first and last colour
  image (MuJoCo's beside them).
- Depth: at the survey pose, the wrist camera's true depth (720 x 1280) from both, over the pixels within
  `DEPTH_RANGE` in MuJoCo's: the Isaac minus MuJoCo difference (median, 5th and 95th percentiles, mm) and the median
  ratio.
- Next image: after the markers are written and synced, the first Isaac render is the one measured above. A pose
  change: at each shot pose three Isaac wrist images of the same state, the first against the second and the second
  against the third (pixels whose largest channel difference exceeds `DIFF_LEVEL` levels).
Writes `<out>/check.json`, `<out>/markers_cam_high.png` and `<out>/markers_wrist.png` (MuJoCo | Isaac, the projection
as a cross, the centroids as circles), and `<out>/isaac_server.log`.
"""

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ur3_draw.brush_pipeline.sheet_camera_calibration import SheetCameraCalibration
from ur3_draw.brush_pipeline.sheet_session import (ISAAC_RENDERER, ISAAC_STEPS, SURVEY_SIZE, VIDEO_CAM, VIDEO_WRIST,
                                                   WRIST_SIZE, SheetSession)
from ur3_draw.brush_pipeline.sheet_writer import HOVER_HEIGHT, SETTLE_ROWS
from ur3_draw.isaac_render.isaac_camera_renderer import IsaacCameraRenderer, IsaacDepthSource
from ur3_draw.kinematics.tool_orientation import ToolOrientation
from ur3_draw.runtime.camera_offset import camera_world_pose
from ur3_draw.runtime.camera_renderer import CameraRenderer
from ur3_draw.runtime.depth_renderer import DepthRenderer, MujocoDepthSource
from ur3_draw.runtime.depth_sensor_model import DepthSensorModel
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT as REPO

BRUSH: str = "configs/brush_dragged_lean.json"
STATION: str = "configs/ink_station.json"
CANVAS: str = "configs/canvas_sheet.json"
DEPTH: str = "configs/wrist_depth.json"
PAPER_GEOM: str = "paper"
MARKER_MM: float = 4.0
MARKER_PITCH: float = 0.025  # m
MARKER_INSET: float = 0.02  # m
MIN_AREA: int = 5
OCCLUSION: float = 0.005  # m
DEPTH_RANGE: tuple[float, float] = (0.07, 1.0)  # m
SWITCHES: int = 600
MARKER_RGB: tuple[int, int, int] = (24, 22, 20)
WINDOW: dict[str, int] = {CAM_HIGH: 20, WRIST_CAMERA: 40}
DIFF_LEVEL: int = 10
SIZES: tuple[tuple[str, str, tuple[int, int], bool], ...] = (
    ("cam_high 1080x1920", CAM_HIGH, SURVEY_SIZE, False),
    ("cam_high 360x640", CAM_HIGH, VIDEO_CAM, False),
    ("wrist 720x1280", WRIST_CAMERA, WRIST_SIZE, False),
    ("wrist 720x1280 depth", WRIST_CAMERA, WRIST_SIZE, True),
    ("wrist 360x640", WRIST_CAMERA, VIDEO_WRIST, False),
)


def project(model: mujoco.MjModel, data: mujoco.MjData, camera: str, size: tuple[int, int],
            points: np.ndarray) -> np.ndarray:
    """(N, 2) px (x right, y down; pixel i covers [i, i + 1)) of world points through the camera's pinhole."""
    rotation, position = camera_world_pose(model, data, camera)
    local = (points - position) @ rotation
    f = size[0] / 2.0 / math.tan(math.radians(float(model.cam_fovy[model.camera(camera).id])) / 2.0)
    return np.stack([size[1] / 2.0 + f * local[:, 0] / -local[:, 2],
                     size[0] / 2.0 - f * local[:, 1] / -local[:, 2]], axis=1)


def centroid(image: np.ndarray, at: np.ndarray, window: int) -> np.ndarray | None:
    """Centroid (px) of the dark connected component nearest to `at` within `window` px of it."""
    h, w = image.shape[:2]
    x0, y0 = int(at[0]) - window, int(at[1]) - window
    if x0 < 0 or y0 < 0 or x0 + 2 * window >= w or y0 + 2 * window >= h:
        return None
    grey = image[y0:y0 + 2 * window, x0:x0 + 2 * window].astype(float).mean(axis=2)
    lo, hi = np.percentile(grey, 1), np.percentile(grey, 99)
    if hi - lo < 40:
        return None
    labels, n = ndimage.label(grey < (lo + hi) / 2.0)
    best, best_d = None, float("inf")
    for k in range(1, n + 1):
        ys, xs = np.nonzero(labels == k)
        if len(xs) < MIN_AREA:
            continue
        c = np.array([x0 + xs.mean() + 0.5, y0 + ys.mean() + 0.5])
        if np.linalg.norm(c - at) < best_d:
            best, best_d = c, float(np.linalg.norm(c - at))
    return best


def write_markers(session: SheetSession, points: np.ndarray) -> None:
    m, d = session.model, session.data
    t = session.rig.scene.paper_texture_id
    start, h, w = int(m.tex_adr[t]), int(m.tex_height[t]), int(m.tex_width[t])
    texels = m.tex_data[start:start + h * w * 3].reshape(h, w, 3)
    g = m.geom(PAPER_GEOM).id
    hx, hy = m.geom_size[g][0], m.geom_size[g][1]
    local = (points - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
    half = MARKER_MM / 1000.0 / 2.0
    for x, y in local[:, :2]:
        c0, c1 = int((x - half + hx) / (2 * hx) * w), int(math.ceil((x + half + hx) / (2 * hx) * w))
        r0, r1 = int((hy - y - half) / (2 * hy) * h), int(math.ceil((hy - y + half) / (2 * hy) * h))
        texels[r0:r1, c0:c1] = MARKER_RGB


def marker_points(session: SheetSession) -> np.ndarray:
    """World points on the paper's top: a grid of `MARKER_PITCH` centred on the paper, `MARKER_INSET` in from its
    edges."""
    m, d = session.model, session.data
    g = m.geom(PAPER_GEOM).id
    hx, hy, hz = m.geom_size[g]
    nx, ny = int((hx - MARKER_INSET) // MARKER_PITCH), int((hy - MARKER_INSET) // MARKER_PITCH)
    local = np.array([(i * MARKER_PITCH, j * MARKER_PITCH, hz) for i in range(-nx, nx + 1) for j in range(-ny, ny + 1)])
    return d.geom_xpos[g] + local @ d.geom_xmat[g].reshape(3, 3).T


def compare(model: mujoco.MjModel, data: mujoco.MjData, camera: str, size: tuple[int, int], points: np.ndarray,
            mj: np.ndarray, isaac: np.ndarray, out: Path) -> dict[str, object]:
    proj = project(model, data, camera, size, points)
    source = MujocoDepthSource(model, camera, size)
    depth = source.true_depth(data)
    source.close()
    rotation, position = camera_world_pose(model, data, camera)
    along = -((points - position) @ rotation)[:, 2]
    inside = (proj[:, 0] >= 0) & (proj[:, 0] < size[1]) & (proj[:, 1] >= 0) & (proj[:, 1] < size[0])
    shown = np.zeros(len(points), dtype=bool)
    for k in np.nonzero(inside)[0]:
        shown[k] = depth[int(proj[k, 1]), int(proj[k, 0])] > along[k] - OCCLUSION
    proj = proj[shown]
    window = WINDOW[camera]
    rows = []
    for p in proj:
        a, b = centroid(mj, p, window), centroid(isaac, p, window)
        if a is not None and b is not None:
            rows.append((p, a, b))
    pairs = np.array([[np.linalg.norm(a - b), np.linalg.norm(a - p), np.linalg.norm(b - p)] for p, a, b in rows])
    side = Image.fromarray(np.concatenate([mj, isaac], axis=1))
    draw = ImageDraw.Draw(side)
    for p, a, b in rows:
        for offset, c in ((0, a), (size[1], b)):
            x, y = p[0] + offset, p[1]
            draw.line((x - 10, y, x + 10, y), fill=(30, 30, 230), width=2)
            draw.line((x, y - 10, x, y + 10), fill=(30, 30, 230), width=2)
            draw.ellipse((c[0] + offset - 7, c[1] - 7, c[0] + offset + 7, c[1] + 7), outline=(220, 40, 40), width=2)
    side.save(out)
    stats = {"markers_in_view": int(inside.sum()), "markers_shown": int(shown.sum()),
             "markers_found_mujoco": int(sum(centroid(mj, q, window) is not None for q in proj)),
             "markers_found_isaac": int(sum(centroid(isaac, q, window) is not None for q in proj)),
             "markers_found_in_both": len(rows)}
    for k, name in enumerate(("mujoco_vs_isaac_px", "mujoco_vs_projection_px", "isaac_vs_projection_px")):
        stats[name] = {"median": float(np.median(pairs[:, k])), "p90": float(np.percentile(pairs[:, k], 90)),
                       "max": float(pairs[:, k].max()), "within_1px": int((pairs[:, k] <= 1.0).sum())} \
            if len(rows) else None
    mean = np.mean([b - a for _, a, b in rows], axis=0) if rows else None
    stats["isaac_minus_mujoco_mean_px"] = None if mean is None else [float(v) for v in mean]
    return stats


def gpu_mib(pid: int) -> float | None:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False).stdout
    for line in out.strip().splitlines():
        p, mib = (s.strip() for s in line.split(","))
        if int(p) == pid:
            return float(mib)
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    session = SheetSession(REPO, BRUSH, STATION, CANVAS, 0.001, SheetPose(0.006, -0.004, math.radians(3.0)), 1000000,
                           lambda row: None, None, ISAAC_RENDERER, args.out / "isaac_server.log")
    server = session.render_server
    started_s = time.perf_counter() - t0
    model, data, cell, writer = session.model, session.data, session.cell, session.writer
    texture_id = session.rig.scene.paper_texture_id
    mj = CameraRenderer(model, {CAM_HIGH: SURVEY_SIZE, WRIST_CAMERA: WRIST_SIZE})
    centre = np.asarray(cell.paper_centre, dtype=float)
    hover = np.array([centre[0], centre[1], cell.paper_top + HOVER_HEIGHT])
    writer.start(hover, writer.vertical)

    def settle(tip: np.ndarray, orientation: ToolOrientation) -> None:
        writer.transit(tip, orientation)
        writer.run(np.repeat(tip[None], SETTLE_ROWS, axis=0), [orientation] * SETTLE_ROWS)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)

    depth = DepthRenderer(session.depth_source(WRIST_CAMERA, WRIST_SIZE), DepthSensorModel.load(REPO / DEPTH), seed=0)
    shots = SheetCameraCalibration(session, depth).shot_poses()
    timing = {}
    for label, camera, size, depth in SIZES:
        isaac_r = IsaacCameraRenderer(server, {camera: size})
        isaac_d = IsaacDepthSource(server, camera, size)
        mj_r = CameraRenderer(model, {camera: size})
        mj_d = MujocoDepthSource(model, camera, size)
        client, srv, mjt = [], [], []
        for tip, orientation in shots:
            settle(tip, orientation)
            isaac_r.upload_texture(texture_id)
            mj_r.upload_texture(texture_id)
            t = time.perf_counter()
            if depth:
                isaac_d.true_depth(data)
            else:
                isaac_r.render(data, camera)
            client.append(time.perf_counter() - t)
            srv.append(server.last_render_s)
            t = time.perf_counter()
            if depth:
                mj_d.true_depth(data)
            else:
                mj_r.render(data, camera)
            mjt.append(time.perf_counter() - t)
        mj_r.close()
        mj_d.close()
        timing[label] = {"isaac_client_ms": [round(v * 1e3, 1) for v in client],
                         "isaac_client_median_ms": float(np.median(client) * 1e3),
                         "isaac_server_median_ms": float(np.median(srv) * 1e3),
                         "mujoco_median_ms": float(np.median(mjt) * 1e3)}
        print(label, json.dumps(timing[label]), flush=True)

    ghost = []
    probe = IsaacCameraRenderer(server, {CAM_HIGH: SURVEY_SIZE, WRIST_CAMERA: WRIST_SIZE})
    for tip, orientation in shots:
        settle(tip, orientation)
        probe.upload_texture(texture_id)
        first, second, third = (probe.render(data, WRIST_CAMERA).astype(int) for _ in range(3))
        entry = {}
        for name, a, b in (("first_vs_second", first, second), ("second_vs_third", second, third)):
            diff = np.abs(a - b).max(axis=2)
            entry[name] = {"pixels_over": int((diff > DIFF_LEVEL).sum()), "mean_abs": float(diff.mean())}
        ghost.append(entry)
    print("ghost", json.dumps(ghost), flush=True)

    settle(hover, writer.vertical)
    kinds = [(IsaacCameraRenderer(server, {camera: size}), IsaacDepthSource(server, camera, size), camera, depth)
             for _, camera, size, depth in SIZES]
    switch_s = []
    grey: dict[str, list[float]] = {}
    for k in range(SWITCHES):
        renderer, source, camera, depth = kinds[k % len(kinds)]
        t = time.perf_counter()
        if depth:
            source.true_depth(data)
        else:
            image = renderer.render(data, camera)
            grey.setdefault(SIZES[k % len(kinds)][0], []).append(float(image.mean()))
        switch_s.append(time.perf_counter() - t)
    mean_grey = {}
    for label, camera, size, _ in SIZES:
        if label in grey:
            r = CameraRenderer(model, {camera: size})
            r.upload_texture(texture_id)
            mean_grey[label] = {"isaac_first": grey[label][0], "isaac_last": grey[label][-1],
                                "mujoco": float(r.render(data, camera).mean())}
            r.close()
    switching = {"images": len(switch_s), "client_median_ms": float(np.median(switch_s) * 1e3),
                 "mean_grey": mean_grey}
    print("switching", json.dumps(switching), flush=True)
    source = MujocoDepthSource(model, WRIST_CAMERA, WRIST_SIZE)
    d_mj = source.true_depth(data)
    source.close()
    d_isaac = IsaacDepthSource(server, WRIST_CAMERA, WRIST_SIZE).true_depth(data)
    use = (d_mj > DEPTH_RANGE[0]) & (d_mj < DEPTH_RANGE[1])
    diff_mm = (d_isaac[use] - d_mj[use]) * 1000.0
    depth_check = {"pixels": int(use.sum()), "isaac_minus_mujoco_mm": {
        "median": float(np.median(diff_mm)), "p5": float(np.percentile(diff_mm, 5)),
        "p95": float(np.percentile(diff_mm, 95))}, "ratio_median": float(np.median(d_isaac[use] / d_mj[use]))}
    print("depth", json.dumps(depth_check), flush=True)
    points = marker_points(session)
    write_markers(session, points)
    probe.upload_texture(texture_id)
    mj.upload_texture(texture_id)
    markers = {}
    for camera, size, name in ((CAM_HIGH, SURVEY_SIZE, "cam_high"), (WRIST_CAMERA, WRIST_SIZE, "wrist")):
        isaac_image = probe.render(data, camera)
        mj_image = mj.render(data, camera)
        markers[name] = compare(model, data, camera, size, points, mj_image, isaac_image,
                                args.out / f"markers_{name}.png")
        if camera == CAM_HIGH:
            found, failed = {}, {}
            for renderer, image in (("mujoco", mj_image), ("isaac", isaac_image)):
                try:
                    found[renderer] = session.view.corners(image)
                except ValueError as error:
                    failed[renderer] = str(error)
            if failed:
                markers[name]["paper_corners_failed"] = failed
            else:
                markers[name]["paper_corners_mujoco_vs_isaac_px"] = [
                    float(v) for v in np.linalg.norm(found["mujoco"] - found["isaac"], axis=1)]
        print(name, json.dumps(markers[name]), flush=True)
    mib = gpu_mib(server.pid)
    summary = {"server_start_s": started_s, "server_gpu_mib": mib, "steps_per_image": ISAAC_STEPS, "timing": timing,
               "pose_change": ghost, "switching": switching, "wrist_depth": depth_check, "markers": markers,
               "marker_mm": MARKER_MM, "wall_s": time.perf_counter() - t0, "host_pid": os.getpid()}
    (args.out / "check.json").write_text(json.dumps(summary, indent=1) + "\n")
    mj.close()
    session.close()
    print(json.dumps({k: summary[k] for k in ("server_start_s", "server_gpu_mib", "wall_s")}))


if __name__ == "__main__":
    main()
