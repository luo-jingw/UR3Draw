"""Video of one stored pencil sketch episode: cam_high and the wrist camera on the left; on the right a 2 x 2 grid of
the drawing box: the drawing (rebuilt row by row from the stored tips) | the target, and both Gaussian-blurred, with
the live blurred MAE and correlation of drawing against target.

Usage (repository root):
  MUJOCO_GL=egl .venv/bin/python scripts/sketch_episode_video.py <canonical.h5> <episode> <title> <subtitle> \
      <out.mp4> [--every 10] [--sigma 0.002] [--original <image file>] [--plain]

`<episode>` is a group under `episodes` (e.g. `ep_0`) written by `scripts/write_sketches.py`: it needs
`arrays/target_image` (uint8 darkness) and the attribute `placement` (`top_left_xy`, `size`: the drawing box in the
painter frame). The pencil is the one of the file's `generation` attribute.

Frame k shows observation row t = k * `--every` (and the last row): `obs/agentview_rgb` (cam_high) and
`obs/eye_in_hand_rgb` (wrist), the state before step t (`EpisodeRunner`). The drawing is the episode's own ink
model, `PencilInk` of the pencil scene (`DrawingRig.tool_ink`), reset before row 0 and at row t >= 1 updated with
`obs/pen_tip_world[t]`, the tip after step t - 1, so frame t shows the graphite of steps 0 ... t - 1 as the cameras
do; a circle marks the tip (red below the paper top, blue above). Drawing box and target as in
`SketchEpisodeFactory` (`SketchBox`: the box window of the paper raster, the target bilinear at its pixel centres);
blur is `BlurredTone.blur` at `--sigma`: the target is blurred once, the drawing once per frame, and the live score is
the MAE and Pearson r of these two blurred images (the formulas of `BlurredTone.compare`, without its SSIM). Panels
show paper (`PAPER_RGB`) mixed with the pencil's `graphite_rgb` by the darkness.

`--overlap` shows, instead of the MAE, the soft IoU of the drawing against the target (`ToneOverlap`: the drawing
blurred at `OVERLAP_SIGMA`, the target not, each normalised to its 0.5th-99.5th percentiles), with r as before.

`--plain` drops the blurred row and the live score: the right side holds the drawing and the target (or original) as
two `PLAIN_PANEL` px panels side by side; nothing is blurred per frame.

`--original` names the image file the episode's target was loaded from with `ImageFileTarget`
(`sketch_targets/image_file.py`). The file is loaded again at the stored target's longer side, as its centred square
when the stored target is square and the file is not, whole otherwise; its `darkness_uint8()` must equal
`arrays/target_image` (`ValueError` otherwise). The upper right panel then shows the file's colour pixels of that part
(`ImageFileSource.crop_box`, Pillow "RGB" after compositing an alpha channel over white) instead of the target; the
lower right panel stays the blurred target, i.e. the original's luminance blurred.

Panels are squares: the drawing box window (the target's rectangle, `SketchBox`) is scaled so that its longer side
fills the panel and centred, the rest background (`PanelPainter`).

The tip after the last step is not stored, so the last step's update is not rebuilt (a sketch ends lifted). After the
last frame the rebuilt `paper_tone` is compared with the stored `arrays/paper_tone` (differing pixels printed), and
the rebuilt box's scores at `SIGMAS` with the stored `blurred_scores` attribute (largest difference printed). The
last frame is held `HOLD_S` and saved as `<out>.last.png`. Frames are encoded as H.264 yuv420p with `+faststart` by
the ffmpeg binary of the BURGER LeRobot export environment (`FFMPEG`).
"""

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from draw_metrics.blurred_tone import CONSTANT_RANGE, BlurredTone
from draw_metrics.tone_overlap import ToneOverlap
from sketch_targets.image_file import ALPHA_MODES, FULL, SQUARE, ImageFileSource, ImageFileTarget
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.config.pencil_config import PencilConfig
from ur3_draw.pencil.graphite_canvas import GraphiteCanvas
from ur3_draw.runtime.drawing_rig import BRUSH, DrawingRig, Workcell
from ur3_draw.runtime.pencil_ink import PencilInk
from ur3_draw.sketch_planning.sketch_episode import SIGMAS, TONE_SCALE, SketchBox

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
FFMPEG: Path = REPOSITORY_ROOT / ("third_party/BURGER/.venv-lerobot-export/lib/python3.10/site-packages/imageio_ffmpeg/"
                                  "binaries/ffmpeg-linux-x86_64-v9.0.2")
LABEL_FONT: Path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
LABEL_FONT_INDEX: int = 2  # Simplified Chinese face of the collection
HEADER: int = 60  # px
LEFT_W: int = 640  # px, width of the camera column
CAM_HIGH_PX: tuple[int, int] = (640, 360)  # width, height on the frame
WRIST_PX: tuple[int, int] = (480, 360)
PANEL: int = 340  # px, side of a drawing-box panel
PANEL_GAP: int = 16  # px between panels
LABEL_H: int = 36  # px above a panel row
FRAME_PX: tuple[int, int] = (LEFT_W + 2 * PANEL + 50, HEADER + 2 * PANEL + 130)
PLAIN_PANEL: int = 520  # px, side of a panel with --plain
PLAIN_FRAME_PX: tuple[int, int] = (LEFT_W + 2 * PLAIN_PANEL + 3 * PANEL_GAP, HEADER + 2 * CAM_HIGH_PX[1])
FPS: float = 40.0
OVERLAP_SIGMA: float = 0.001  # m, drawing blur of the soft IoU of `--overlap`
HOLD_S: float = 4.0
CRF: int = 22
TIP_MARK: float = 5.0  # px, radius of the tip circle
PAPER_RGB: np.ndarray = np.array([246, 243, 236], dtype=np.float32)
BACKGROUND_RGB: tuple[int, int, int] = (255, 255, 255)
PRESSED_RGB: tuple[int, int, int] = (220, 40, 40)
LIFTED_RGB: tuple[int, int, int] = (60, 110, 220)
TEXT_RGB: tuple[int, int, int] = (30, 30, 30)
LABEL_RGB: tuple[int, int, int] = (60, 60, 60)
SUBTITLE_RGB: tuple[int, int, int] = (90, 90, 90)
SCORE_RGB: tuple[int, int, int] = (165, 30, 42)
CAMERA_LABEL_RGB: tuple[int, int, int] = (255, 255, 255)


@dataclass(frozen=True)
class StoredSketch:
    tip_world: np.ndarray  # (T, 3) world m, tool tip of each observation row
    cam_high: h5py.Dataset  # (T, H, W, 3) uint8, read frame by frame
    wrist: h5py.Dataset  # (T, H, W, 3) uint8
    paper_tone: np.ndarray  # (rows, cols) uint8, the tone after the episode
    target_image: np.ndarray  # (H, W) uint8 darkness
    placement: GlyphPlacement
    blurred_scores: list[dict[str, float]]  # stored scores of the episode tone, per sigma of SIGMAS
    pencil: PencilConfig
    control_freq: float  # Hz

    @staticmethod
    def read(f: h5py.File, episode: str) -> "StoredSketch":
        g = f["episodes"][episode]
        record = json.loads(f.attrs["generation"])["pencil"]
        pencil = PencilConfig(**{**record, "rgba": tuple(record["rgba"]),
                                 "graphite_rgb": tuple(record["graphite_rgb"])})
        placement = json.loads(g.attrs["placement"])
        return StoredSketch(tip_world=g["obs/pen_tip_world"][()], cam_high=g["obs/agentview_rgb"],
                            wrist=g["obs/eye_in_hand_rgb"], paper_tone=g["arrays/paper_tone"][()],
                            target_image=g["arrays/target_image"][()],
                            placement=GlyphPlacement(top_left_xy=np.asarray(placement["top_left_xy"], dtype=float),
                                                     size=float(placement["size"])),
                            blurred_scores=json.loads(g.attrs["blurred_scores"]), pencil=pencil,
                            control_freq=float(f.attrs["control_freq"]))


class OriginalPanel:
    """Colour image of the file an episode's target was loaded from, over the target's part of the file."""

    @staticmethod
    def image(path: Path, target_image: np.ndarray) -> Image.Image:
        height, width = target_image.shape
        with Image.open(path) as probe:
            file_square = probe.size[0] == probe.size[1]
        crop = SQUARE if height == width and not file_square else FULL
        target = ImageFileTarget.load(path, max(height, width), crop)
        if not np.array_equal(target.darkness_uint8(), target_image):
            raise ValueError(f"{path} does not give the stored target image")
        source = target.source
        if not isinstance(source, ImageFileSource):
            raise TypeError("ImageFileTarget gave no ImageFileSource")
        with Image.open(path) as image:
            image.load()
            if image.mode in ALPHA_MODES:
                rgba = image.convert("RGBA")
                image = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
            rgb = image.convert("RGB")
        return rgb.crop(source.crop_box)


class PanelPainter:
    """Darkness images of the drawing box as square panel images: the window's rectangle scaled so that its longer
    side fills the panel, centred, the rest `BACKGROUND_RGB`."""

    def __init__(self, pencil: PencilConfig, side: int, shape: tuple[int, int]) -> None:
        """`shape`: (rows, cols) of the drawing box window."""
        self.graphite = np.array(pencil.graphite_rgb, dtype=np.float32) * np.float32(TONE_SCALE)
        self.side = side
        self.scale = side / float(max(shape))  # panel px per window px
        self.size = (max(1, round(shape[1] * self.scale)), max(1, round(shape[0] * self.scale)))  # (w, h)
        self.offset = ((side - self.size[0]) // 2, (side - self.size[1]) // 2)  # (x, y)

    def fit(self, image: Image.Image) -> Image.Image:
        panel = Image.new("RGB", (self.side, self.side), BACKGROUND_RGB)
        panel.paste(image.convert("RGB").resize(self.size, Image.LANCZOS), self.offset)
        return panel

    def image(self, darkness: np.ndarray) -> Image.Image:
        d = darkness[..., None].astype(np.float32)
        rgb = (PAPER_RGB * (1.0 - d) + self.graphite * d).clip(0, 255).astype(np.uint8)
        return self.fit(Image.fromarray(rgb))

    def to_panel(self, row: float, col: float) -> tuple[float, float]:
        """(x, y) panel px of a window (row, column) position."""
        return col * self.scale + self.offset[0], row * self.scale + self.offset[1]


class LiveScore:
    """MAE and Pearson r of a blurred drawing against the blurred target, as `BlurredTone.compare` computes them."""

    def __init__(self, target_blurred: np.ndarray) -> None:
        self.target = target_blurred
        self.target_centred = target_blurred - target_blurred.mean()
        self.target_norm = float(np.sum(self.target_centred * self.target_centred))

    def scores(self, drawn_blurred: np.ndarray) -> tuple[float, float]:
        mae = float(np.mean(np.abs(drawn_blurred - self.target)))
        if np.ptp(drawn_blurred) <= CONSTANT_RANGE or np.ptp(self.target) <= CONSTANT_RANGE:
            return mae, float("nan")
        centred = drawn_blurred - drawn_blurred.mean()
        r = float(np.sum(centred * self.target_centred) / np.sqrt(np.sum(centred * centred) * self.target_norm))
        return mae, r


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("episode")
    parser.add_argument("title")
    parser.add_argument("subtitle")
    parser.add_argument("out", type=Path)
    parser.add_argument("--every", type=int, default=10, help="observation rows per video frame")
    parser.add_argument("--sigma", type=float, default=SIGMAS[0], help="m, blur of the lower panels and the score")
    parser.add_argument("--original", type=Path, help="image file of the target (ImageFileTarget); shown in colour")
    parser.add_argument("--plain", action="store_true", help="drawing and target only, no blurred row or score")
    parser.add_argument("--overlap", action="store_true",
                        help="live score: soft IoU (`ToneOverlap`, drawing blurred OVERLAP_SIGMA) and r, not MAE")
    args = parser.parse_args()
    f = h5py.File(args.canonical, "r")
    stored = StoredSketch.read(f, args.episode)
    pencil = stored.pencil
    steps = len(stored.tip_world)
    cell = Workcell(REPOSITORY_ROOT, BrushConfig.load(REPOSITORY_ROOT / BRUSH), pencil)
    ink = DrawingRig.tool_ink(cell, DrawingRig.tool_scene(cell, 1, "pencil"), "pencil")
    if not isinstance(ink, PencilInk):
        raise TypeError("the pencil scene has no PencilInk")
    raster = GraphiteCanvas(cell.paper_centre, np.asarray(cell.canvas.paper.size_xy), pencil.paper_px_per_m, pencil)
    box = SketchBox(cell, pencil, stored.placement, stored.target_image.shape)
    window = (box.rows.stop - box.rows.start, box.cols.stop - box.cols.start)
    target = box.resample(stored.target_image.astype(np.float32) / np.float32(TONE_SCALE))
    panel = PLAIN_PANEL if args.plain else PANEL
    painter = PanelPainter(pencil, panel, window)
    target_panel = painter.image(target)
    target_label, target_blur_label = "Target", "Target, blurred"
    if args.original is not None:
        target_panel = painter.fit(OriginalPanel.image(args.original, stored.target_image))
        target_label, target_blur_label = "Original", "Original in grey, blurred"
    target_blurred = BlurredTone.blur(target, args.sigma, pencil.paper_px_per_m)
    target_blur_panel = painter.image(target_blurred)
    live = LiveScore(target_blurred)
    overlap = ToneOverlap(OVERLAP_SIGMA, 0.5, 99.5, ())
    font = ImageFont.truetype(str(LABEL_FONT), 22, index=LABEL_FONT_INDEX)
    small = ImageFont.truetype(str(LABEL_FONT), 16, index=LABEL_FONT_INDEX)
    speed = args.every * FPS / stored.control_freq
    size = PLAIN_FRAME_PX if args.plain else FRAME_PX
    frame_size = (size[0] + size[0] % 2, size[1] + size[1] % 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen([str(FFMPEG), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                f"{frame_size[0]}x{frame_size[1]}", "-r", f"{FPS:g}", "-i", "-", "-c:v", "libx264",
                                "-pix_fmt", "yuv420p", "-crf", str(CRF), "-movflags", "+faststart", str(args.out)],
                               stdin=subprocess.PIPE)
    if encoder.stdin is None:
        raise RuntimeError("ffmpeg has no stdin")
    paper_top = cell.paper_top
    ink.reset()
    frame = b""
    image = Image.new("RGB", frame_size, BACKGROUND_RGB)
    score_text = ""
    frames = 0
    x0, y0 = LEFT_W + PANEL_GAP, HEADER + 30
    for t in range(steps):
        if t > 0:
            ink.update(stored.tip_world[t], float(cell.canvas.pen_yaw))
        if t % args.every and t != steps - 1:
            continue
        tone = ink.record().paper_tone
        if tone is None:
            raise TypeError("PencilInk records no paper tone")
        drawn = box.crop(tone).astype(np.float64) / TONE_SCALE
        drawn_panel = painter.image(drawn)
        mark = ImageDraw.Draw(drawn_panel)
        tip = raster.world_to_px(stored.tip_world[t][:2]) - np.array([box.rows.start, box.cols.start])
        x, y = painter.to_panel(tip[0], tip[1])
        if 0 <= tip[0] < window[0] and 0 <= tip[1] < window[1]:
            colour = PRESSED_RGB if stored.tip_world[t][2] < paper_top else LIFTED_RGB
            mark.ellipse([x - TIP_MARK, y - TIP_MARK, x + TIP_MARK, y + TIP_MARK], outline=colour, width=3)
        image = Image.new("RGB", frame_size, BACKGROUND_RGB)
        image.paste(Image.fromarray(stored.cam_high[t]).resize(CAM_HIGH_PX, Image.BILINEAR), (0, HEADER))
        image.paste(Image.fromarray(stored.wrist[t]).resize(WRIST_PX, Image.BILINEAR),
                    ((LEFT_W - WRIST_PX[0]) // 2, HEADER + CAM_HIGH_PX[1]))
        image.paste(drawn_panel, (x0, y0))
        image.paste(target_panel, (x0 + panel + PANEL_GAP, y0))
        draw = ImageDraw.Draw(image)
        draw.text((x0, y0 - 24), "Arm drawing (red: down, blue: up)", fill=LABEL_RGB, font=small)
        draw.text((x0 + panel + PANEL_GAP, y0 - 24), target_label, fill=LABEL_RGB, font=small)
        if not args.plain:
            drawn_blurred = BlurredTone.blur(drawn, args.sigma, pencil.paper_px_per_m)
            image.paste(painter.image(drawn_blurred), (x0, y0 + PANEL + LABEL_H))
            image.paste(target_blur_panel, (x0 + PANEL + PANEL_GAP, y0 + PANEL + LABEL_H))
            draw.text((x0, y0 + PANEL + 12), f"Blurred (σ = {args.sigma * 1e3:g} mm)", fill=LABEL_RGB, font=small)
            draw.text((x0 + PANEL + PANEL_GAP, y0 + PANEL + 12), target_blur_label, fill=LABEL_RGB, font=small)
            mae, correlation = live.scores(drawn_blurred)
            score_text = f"Blurred MAE {mae:.3f}   r {correlation:.3f}"
            if args.overlap:
                iou = overlap.compare(drawn, target, pencil.paper_px_per_m).soft_iou
                score_text = f"Normalised IoU {iou:.3f}   r {correlation:.3f}"
            draw.text((x0, y0 + 2 * PANEL + LABEL_H + 10), score_text, fill=SCORE_RGB, font=font)
        draw.text((12, 6), args.title, fill=TEXT_RGB, font=font)
        draw.text((12, 36), f"{args.subtitle}   step {t + 1}/{steps}   recorded at {stored.control_freq:.0f} Hz, {speed:g}× speed",
                  fill=SUBTITLE_RGB, font=small)
        draw.text((10, HEADER + 6), "cam_high", fill=CAMERA_LABEL_RGB, font=small)
        draw.text(((LEFT_W - WRIST_PX[0]) // 2 + 8, HEADER + CAM_HIGH_PX[1] + 6), "right wrist camera", fill=CAMERA_LABEL_RGB,
                  font=small)
        frame = np.asarray(image).tobytes()
        encoder.stdin.write(frame)
        frames += 1
    for _ in range(int(HOLD_S * FPS)):
        encoder.stdin.write(frame)
        frames += 1
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    image.save(args.out.with_suffix(".last.png"))
    rebuilt = ink.record().paper_tone
    if rebuilt is None:
        raise TypeError("PencilInk records no paper tone")
    differing = int(np.count_nonzero(rebuilt != stored.paper_tone))
    scores = BlurredTone(SIGMAS).compare(box.crop(rebuilt).astype(np.float64) / TONE_SCALE, target,
                                         pencil.paper_px_per_m).scales
    score_gap = max(max(abs(s.mae - r["mae"]), abs(s.correlation - r["correlation"]))
                    for s, r in zip(scores, stored.blurred_scores))
    f.close()
    print(json.dumps(dict(video=str(args.out), rows=steps, megabytes=args.out.stat().st_size / 1e6, speed=speed,
                          frames=frames,
                          rebuilt_vs_stored_differing_px=differing, graphite_px=int(np.count_nonzero(rebuilt)),
                          score_gap_to_stored=score_gap, last=score_text), ensure_ascii=False))


if __name__ == "__main__":
    main()
