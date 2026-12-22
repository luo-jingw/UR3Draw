"""Write a glyph with the brush the left gripper holds: a tool path plan (VlaDrawingWriting `scripts/real_brush_plan.py`)
followed segment by segment through the robot server (`docs/real_robot.md`, Brush writing; runner
`pick_anything/real/tool_path_runner.py`). `--check`: offline, the server's own guard on the left arm.

`--lower-mm` moves the whole path down (the paper top found by `scripts/brush_touch.py` below the plan's: its
`lower_mm`). `--only a-b` runs segments a to b (1-based, as listed).

Usage (robot host, the server running with --arm left --tool-tip-mm 0 0 255):
    .venv/bin/python scripts/follow_tool_path.py --plan runs/brush_writing/yong_left_plan.json [--lower-mm 1.5] [--check]"""

import argparse
import os
import sys
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2

import numpy as np

from pick_anything.calibration import site_facts
from pick_anything.real.tool_path import ToolPath
from pick_anything.real.tool_path_runner import make_run

VIDEO_FPS = 30.0  # the wrist stream's rate
TELEIMAGER_SRC = os.environ.get("TELEIMAGER_SRC", os.path.expanduser("~/workspace/UR3/third_party/teleimager/src"))
TOOL_TIP_MM = (0.0, 0.0, 255.0)  # the brush gripped 26 cm over the table, its tip on the stand's 5 mm floor
TRANSIT_OVER_TABLE = 0.05  # m: the least height of the tip while crossing


class RawFrames:
    """The camera server's newest top and wrist frames at full resolution (teleimager's client)."""

    def __init__(self) -> None:
        sys.path.insert(0, os.environ.get("TELEIMAGER_SRC", TELEIMAGER_SRC))
        from teleimager.image_client import ImageClient
        self.client = ImageClient(host="127.0.0.1", request_port=60000, request_bgr=True)

    def save(self, stem: Path) -> None:
        for name, get in (("top", self.client.get_head_frame), ("wrist", self.client.get_left_wrist_frame)):
            frame = None
            for _ in range(10):
                f = get()
                if f is not None and f.bgr is not None:
                    frame = f.bgr
                time.sleep(0.03)
            if frame is not None:
                cv2.imwrite(f"{stem}_{name}.png", frame)

    def close(self) -> None:
        self.client.close()


class WristVideo:
    """The wrist camera's raw stream written to an mp4 by a thread, each new frame once, until `stop`; then re-encoded
    as H.264 (`h264`: OpenCV here writes only MPEG-4 part 2, which many players do not play)."""

    def __init__(self, path: Path) -> None:
        self.path, self.frames, self.running = path, 0, True
        self.raw = path.with_name(path.stem + ".mpeg4.mp4")
        self.camera = RawFrames()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.t0 = time.time()
        self.thread.start()

    def _loop(self) -> None:
        writer, last = None, None
        while self.running:
            f = self.camera.client.get_left_wrist_frame()
            img = None if f is None else f.bgr
            if img is not None and (last is None or not np.array_equal(img, last)):
                if writer is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(self.raw), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS,
                                             (img.shape[1], img.shape[0]))
                writer.write(img)
                self.frames += 1
                last = img
            time.sleep(0.005)
        if writer is not None:
            writer.release()

    def stop(self) -> str:
        self.running = False
        self.thread.join(timeout=5.0)
        self.camera.close()
        seconds = time.time() - self.t0
        why = h264(self.raw, self.path) if self.frames else "no frames"
        return (f"video {self.path}: {self.frames} frames in {seconds:.0f} s ({self.frames / max(seconds, 1e-6):.1f} fps)"
                + (f"; not re-encoded ({why}), the MPEG-4 file is {self.raw}" if why else ""))


def h264(src: Path, dst: Path) -> str:
    """`src` re-encoded to `dst` as H.264 (yuv420p, moov first) by imageio-ffmpeg's binary, `src` then removed;
    '' or why not."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # noqa: BLE001 - reported, the MPEG-4 file is kept
        return f"no ffmpeg: {e}"
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "fast",
                        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return r.stderr.strip()[-200:]
    src.unlink()
    return ""


def selected(path: ToolPath, only: str | None) -> ToolPath:
    if not only:
        return path
    a, _, b = only.partition("-")
    return ToolPath(path.glyph, path.paper_top, path.segments[int(a) - 1:int(b or a)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--tool-tip-mm", type=float, nargs=3, default=TOOL_TIP_MM)
    ap.add_argument("--tool-floor-mm", type=float, default=-12.0)
    ap.add_argument("--lower-mm", type=float, default=0.0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--max-joint-vel", type=float, default=0.4)
    ap.add_argument("--max-joint-acc", type=float, default=1.5)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--continuous", action="store_true", help="the whole glyph as one motion (no stop between strokes)")
    ap.add_argument("--no-face-home", action="store_true",
                    help="--continuous: no wrist 3 turn to face the world as at home before and after the glyph")
    ap.add_argument("--video", type=Path, default=None, help="the wrist camera's raw stream recorded here (mp4)")
    ap.add_argument("--max-seconds", type=float, default=300.0, help="offline: the motion time cap (the server's)")
    ap.add_argument("--photos", type=Path, default=None,
                    help="after each segment, the camera server's raw top and wrist frames saved here")
    a = ap.parse_args()
    table = site_facts.table_z()
    path = selected(ToolPath.load(a.plan).lowered(a.lower_mm / 1000), a.only)
    run, _ = make_run(a.check, np.asarray(a.tool_tip_mm), a.tool_floor_mm, table + TRANSIT_OVER_TABLE, table,
                      a.max_joint_vel, a.max_joint_acc, True, a.log)
    if a.photos is not None and not a.check:
        a.photos.mkdir(parents=True, exist_ok=True)
        camera = RawFrames()
        count = iter(range(1, 1000))
        run.after = lambda label: camera.save(a.photos / f"{next(count):02d}_{label.replace(' ', '_')}")
    else:
        camera = None
    print(f"{path.glyph}: paper top {path.paper_top:.4f} m; " + ", ".join(s.label for s in path.segments))
    recorder = WristVideo(a.video) if a.video is not None and not a.check else None
    if a.no_face_home:
        run.face = None
    if a.check and a.continuous:
        run.guard.limits = replace(run.guard.limits, max_seconds=a.max_seconds)
    try:
        why = (run.run_joined(path) if a.check else run.run_joined(path, a.max_joint_vel, a.max_joint_acc)) \
            if a.continuous else run.run(path)
    finally:
        if recorder is not None:
            print(recorder.stop())
        if a.photos is not None and not a.check and camera is not None:
            camera.close()
    print("finished" if not why else f"stopped at {why}")
    if a.check:
        print(f"total {run.total:.1f} s of motion")


if __name__ == "__main__":
    main()
