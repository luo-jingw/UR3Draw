"""Video of one stored brush episode: cam_high | wrist | top-down ink rebuilt step by step from the stored tip path.

Usage (repository root):
  .venv/bin/python scripts/brush_episode_video.py <canonical.h5> <episode> <title> <out.mp4>

`<episode>` is a group under `episodes` (e.g. `ep_0`). Frame t shows observation row t of the episode, the state
before step t (`EpisodeRunner`): `obs/agentview_rgb` (cam_high, scaled 2x), `obs/eye_in_hand_rgb` (wrist, scaled
1.5x), and the paper seen from above. The top-down ink is the episode's own ink model, `BrushInk` of the brush scene
(`DrawingRig.tool_ink`) with the brush recorded in the file's `generation` attribute (kinematic without a `dragged`
object or with null, the dragged-contact model with one; `build_footprint_model`): reset before row 0, then at
row t >= 1 updated with `obs/pen_tip_world[t]`, the tool tip after step t - 1, and `arrays/yaw[t - 1]`, the tool yaw
after step t - 1 (a file written before the yaw was stored: the episode's `pen_yaw` at every step), and for a leaned
episode `arrays/lean[t - 1]` and `arrays/lean_azimuth[t - 1]` (otherwise the vertical tool), so frame t shows the ink
of steps 0 ... t - 1 as the cameras do. While the brush presses, the footprint of that update's last sub-step
(`BrushInk.footprint`) is drawn from the model's own outline (`BrushFootprint.polygon_xy`) in red, with the handle
axis (`BrushFootprint.handle_xy`) as a blue dot; for the kinematic model the dot is the belly centre, for the
dragged model the contact trails it. The panel is a square crop of the paper raster around the em box (`placement`
attribute) with `CROP_MARGIN` on each side.

The tip after the last step is not stored, so the last step's update is not rebuilt; its stored press depth
(`arrays/press_depth`, last row) is printed. After the last frame the rebuilt mask is compared with the stored
`arrays/paper_mask`: the count of differing pixels, the inked pixel counts, and the largest difference between the
rebuilt and stored press depth per step are printed.

The header reads "UR3 brush <title> step i/N" and the recording rate; the video runs at twice the control rate
(`control_freq` file attribute, 20 Hz: 40 fps) and holds the last frame for `FINAL_HOLD_S`. Frames are 1520 x 450
(header 50, panels 400), encoded as H.264 yuv420p with `+faststart` by the ffmpeg binary of the BURGER LeRobot export
environment (`FFMPEG`).
"""

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ur3_draw.brush.footprint_protocol import BrushFootprint
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.config.brush_config import DRAGGED_KEY, BrushConfig
from ur3_draw.config.dragged_footprint_config import DraggedFootprintConfig
from ur3_draw.runtime.brush_ink import BrushInk
from ur3_draw.runtime.drawing_rig import DrawingRig, Workcell

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
FFMPEG: Path = REPOSITORY_ROOT / ("third_party/BURGER/.venv-lerobot-export/lib/python3.10/site-packages/imageio_ffmpeg/"
                                  "binaries/ffmpeg-linux-x86_64-v9.0.2")
LABEL_FONT: Path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
LABEL_FONT_INDEX: int = 2  # Simplified Chinese face of the collection
HEADER: int = 50  # px
PANEL: int = 400  # px, panel height and top-down panel side
CAM_HIGH_PX: tuple[int, int] = (640, 360)  # width, height on the frame
WRIST_PX: tuple[int, int] = (480, 360)
FRAME_PX: tuple[int, int] = (CAM_HIGH_PX[0] + WRIST_PX[0] + PANEL, PANEL + HEADER)
SPEED: float = 2.0  # video frames per second / control rate
FINAL_HOLD_S: float = 1.0
CRF: int = 23
CROP_MARGIN: float = 0.01  # m around the em box
HANDLE_DOT: float = 3.0  # px, radius of the handle-axis dot on the panel
BACKGROUND_RGB: tuple[int, int, int] = (16, 16, 16)
PAPER_RGB: np.ndarray = np.array([247, 243, 232], dtype=np.uint8)
INK_RGB: np.ndarray = np.array([24, 22, 20], dtype=np.uint8)
OUTLINE_RGB: tuple[int, int, int] = (200, 60, 40)
HANDLE_RGB: tuple[int, int, int] = (40, 90, 220)
TEXT_RGB: tuple[int, int, int] = (235, 235, 235)
LABEL_RGB: tuple[int, int, int] = (255, 255, 0)


@dataclass(frozen=True)
class StoredEpisode:
    tip_world: np.ndarray  # (T, 3) world m, tool tip of each observation row
    cam_high: np.ndarray  # (T, H, W, 3) uint8
    wrist: np.ndarray  # (T, H, W, 3) uint8
    paper_mask: np.ndarray  # (rows, cols) uint8, the ink after the episode
    press_depth: np.ndarray  # (T,) m, press depth after each step
    yaw: np.ndarray  # (T,) rad, tool yaw after each step; the episode's pen_yaw where `arrays/yaw` is not stored
    lean: np.ndarray  # (T,) rad, tool lean after each step; zeros where `arrays/lean` is not stored (not leaned)
    lean_azimuth: np.ndarray  # (T,) rad; zeros where `arrays/lean_azimuth` is not stored
    brush: BrushConfig
    top_left_xy: np.ndarray  # (2,) painter m of the em box
    size: float  # m, em box side
    control_freq: float  # Hz
    glyph_overlap: dict[str, float]

    @staticmethod
    def load(path: Path, episode: str) -> "StoredEpisode":
        with h5py.File(path, "r") as f:
            record = json.loads(f.attrs["generation"])["brush"]
            dragged = record.get(DRAGGED_KEY)  # absent or null: kinematic
            dragged_config = None if dragged is None else DraggedFootprintConfig.from_record(dragged)
            g = f["episodes"][episode]
            placement = json.loads(g.attrs["placement"])
            steps = len(g["obs/pen_tip_world"])
            yaw = g["arrays/yaw"][()] if "yaw" in g["arrays"] else np.full(steps, float(g.attrs["pen_yaw"]))
            leaned = "lean" in g["arrays"]
            lean = g["arrays/lean"][()] if leaned else np.zeros(steps)
            lean_azimuth = g["arrays/lean_azimuth"][()] if leaned else np.zeros(steps)
            return StoredEpisode(
                tip_world=g["obs/pen_tip_world"][()], cam_high=g["obs/agentview_rgb"][()],
                wrist=g["obs/eye_in_hand_rgb"][()], paper_mask=g["arrays/paper_mask"][()],
                press_depth=g["arrays/press_depth"][()], yaw=yaw, lean=lean, lean_azimuth=lean_azimuth,
                brush=BrushConfig(**{**record, "ink_rgb": tuple(record["ink_rgb"]), DRAGGED_KEY: dragged_config}),
                top_left_xy=np.asarray(placement["top_left_xy"], dtype=float), size=float(placement["size"]),
                control_freq=float(f.attrs["control_freq"]), glyph_overlap=json.loads(g.attrs["glyph_overlap"]))


class TopDownPanel:
    """The square crop of the paper raster around the em box, drawn with the current footprint."""

    def __init__(self, raster: PaperRaster, origin_xy: np.ndarray, top_left_xy: np.ndarray, size: float) -> None:
        lo = np.floor(raster.world_to_px(origin_xy + top_left_xy - CROP_MARGIN)).astype(int)
        hi = np.ceil(raster.world_to_px(origin_xy + top_left_xy + size + CROP_MARGIN)).astype(int)
        self.side = int(max(hi - lo))
        self.r0, self.c0 = int(lo[0]), int(lo[1])
        self.raster = raster

    def image(self, mask: np.ndarray, footprint: BrushFootprint | None) -> Image.Image:
        crop = np.zeros((self.side, self.side), dtype=np.uint8)
        rows, cols = mask.shape
        a0, b0 = max(self.r0, 0), max(self.c0, 0)
        a1, b1 = min(self.r0 + self.side, rows), min(self.c0 + self.side, cols)
        crop[a0 - self.r0:a1 - self.r0, b0 - self.c0:b1 - self.c0] = mask[a0:a1, b0:b1]
        rgb = np.where(crop[..., None] == INK, INK_RGB, PAPER_RGB).astype(np.uint8)
        panel = Image.fromarray(rgb).resize((PANEL, PANEL), Image.LANCZOS)
        if footprint is not None:
            scale = PANEL / self.side
            draw = ImageDraw.Draw(panel)
            px = self.raster.world_to_px(footprint.polygon_xy)
            draw.polygon([((c - self.c0) * scale, (r - self.r0) * scale) for r, c in px], outline=OUTLINE_RGB,
                         width=2)
            r, c = self.raster.world_to_px(footprint.handle_xy)
            x, y = (c - self.c0) * scale, (r - self.r0) * scale
            draw.ellipse([x - HANDLE_DOT, y - HANDLE_DOT, x + HANDLE_DOT, y + HANDLE_DOT], fill=HANDLE_RGB)
        return panel


class FrameComposer:
    def __init__(self, title: str, rate_text: str) -> None:
        self.title = title
        self.rate_text = rate_text
        self.font = ImageFont.truetype(str(LABEL_FONT), 20, index=LABEL_FONT_INDEX)
        self.small = ImageFont.truetype(str(LABEL_FONT), 15, index=LABEL_FONT_INDEX)

    def frame(self, cam_high: np.ndarray, wrist: np.ndarray, panel: Image.Image, step: int, steps: int) -> bytes:
        frame = Image.new("RGB", FRAME_PX, BACKGROUND_RGB)
        top = HEADER + (PANEL - CAM_HIGH_PX[1]) // 2
        frame.paste(Image.fromarray(cam_high).resize(CAM_HIGH_PX, Image.BILINEAR), (0, top))
        frame.paste(Image.fromarray(wrist).resize(WRIST_PX, Image.BILINEAR), (CAM_HIGH_PX[0], top))
        frame.paste(panel, (CAM_HIGH_PX[0] + WRIST_PX[0], HEADER))
        draw = ImageDraw.Draw(frame)
        draw.text((12, 12), f"UR3 brush  {self.title}   step {step}/{steps}   {self.rate_text}", fill=TEXT_RGB,
                  font=self.font)
        draw.text((12, PANEL + 26), "cam_high", fill=LABEL_RGB, font=self.small)
        draw.text((CAM_HIGH_PX[0] + 12, PANEL + 26), "right wrist camera", fill=LABEL_RGB, font=self.small)
        draw.text((CAM_HIGH_PX[0] + WRIST_PX[0] + 8, PANEL + 26), "Paper (red: footprint, blue: handle axis)",
                  fill=LABEL_RGB, font=self.small)
        return np.asarray(frame).tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("episode")
    parser.add_argument("title")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    stored = StoredEpisode.load(args.canonical, args.episode)
    cell = Workcell(REPOSITORY_ROOT, stored.brush)
    ink = DrawingRig.tool_ink(cell, DrawingRig.tool_scene(cell, 1, "brush"), "brush")
    if not isinstance(ink, BrushInk):
        raise TypeError("the brush scene has no BrushInk")
    raster = PaperRaster(cell.paper_centre, np.asarray(cell.canvas.paper.size_xy), stored.brush.paper_px_per_m)
    panel = TopDownPanel(raster, cell.frame.origin_world[:2], stored.top_left_xy, stored.size)
    fps = SPEED * stored.control_freq
    composer = FrameComposer(args.title, f"recorded at {stored.control_freq:.0f} Hz, {SPEED:.0f}× speed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        [str(FFMPEG), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{FRAME_PX[0]}x{FRAME_PX[1]}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-crf", str(CRF), "-movflags", "+faststart", str(args.out)], stdin=subprocess.PIPE)
    if encoder.stdin is None:
        raise RuntimeError("ffmpeg has no stdin")
    steps = len(stored.tip_world)
    ink.reset()
    frame = b""
    for t in range(steps):
        if t > 0:
            ink.update(stored.tip_world[t], float(stored.yaw[t - 1]), float(stored.lean[t - 1]),
                       float(stored.lean_azimuth[t - 1]))
        record = ink.record()
        footprint = ink.footprint() if t > 0 else None
        frame = composer.frame(stored.cam_high[t], stored.wrist[t], panel.image(record.paper_mask, footprint), t + 1,
                               steps)
        encoder.stdin.write(frame)
    for _ in range(int(round(FINAL_HOLD_S * fps))):
        encoder.stdin.write(frame)
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f"ffmpeg exited with {encoder.returncode}")
    record = ink.record()
    rebuilt = record.paper_mask
    differing = int((rebuilt != stored.paper_mask).sum())
    depth_diff = float(np.max(np.abs(record.press_depth - stored.press_depth[:steps - 1]))) if steps > 1 else 0.0
    print(f"{args.out}: {steps} rows, {steps / fps + FINAL_HOLD_S:.1f} s at {fps:g} fps, "
          f"{args.out.stat().st_size / 1e6:.2f} MB")
    print(f"rebuilt ink against arrays/paper_mask: {differing} differing px of {rebuilt.size}; inked px rebuilt "
          f"{int((rebuilt == INK).sum())}, stored {int((stored.paper_mask == INK).sum())}; press depth per step max "
          f"|rebuilt - stored| {depth_diff:.3e} m over steps 0..{steps - 2}; stored depth after the last step "
          f"{stored.press_depth[-1]:.3e} m; glyph overlap {stored.glyph_overlap}")


if __name__ == "__main__":
    main()
