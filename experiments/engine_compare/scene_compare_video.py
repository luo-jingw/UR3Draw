"""Side-by-side video of a recorded sheet run rendered by MuJoCo and re-rendered by Isaac Sim (`isaac_scene_render.py`).

Usage: .venv/bin/python experiments/engine_compare/scene_compare_video.py --scene runs/.../scene
           [--columns mujoco=LABEL isaac=LABEL ...] [--rows high close] [--name render_compare]
Reads `<tag>_<view>/` per column (`--columns`: tag=label, default `COLUMNS`) and row (`--rows`: views top to bottom,
default `high close`) and the captions of
`scene_frames.npz`; writes `<scene>/<name>.mp4` (`FPS` frames per second) and `<scene>/<name>_still.png` (frame
`--still`).

Layout: a caption bar (the run's step); one row per view (`high`: `cam_high`, `close`: the tracking close-up,
`wrist`: the wrist camera), one column per renderer, each panel `PANEL` px, with its label.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FFMPEG = REPO / ("third_party/BURGER/.venv-lerobot-export/lib/python3.10/site-packages/imageio_ffmpeg/"
                 "binaries/ffmpeg-linux-x86_64-v9.0.2")
FPS = 30
PANEL = (360, 640)  # height, width
BAR = 34
COLUMNS = ("mujoco=MuJoCo（当前渲染）", "isaac=Isaac Sim 6.2 RTX 重渲染")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--still", type=int, default=569)
    p.add_argument("--columns", nargs="+", default=list(COLUMNS), help="tag=label per column")
    p.add_argument("--rows", nargs="+", default=["high", "close"], help="view per row, top to bottom")
    p.add_argument("--name", default="render_compare")
    args = p.parse_args()
    columns = [c.split("=", 1) for c in args.columns]
    captions = np.load(args.scene / "scene_frames.npz")["captions"]
    font = ImageFont.truetype(FONT, 20)
    small = ImageFont.truetype(FONT, 16)
    h, w = PANEL
    frames_dir = args.scene / f"{args.name}_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir()
    for k in range(len(captions)):
        canvas = Image.new("RGB", (len(columns) * w, BAR + len(args.rows) * h), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 5), str(captions[k]), fill=(255, 255, 255), font=font)
        for row, view in enumerate(args.rows):
            for col, (tag, label) in enumerate(columns):
                im = Image.open(args.scene / f"{tag}_{view}" / f"{k:06d}.png").convert("RGB").resize((w, h),
                                                                                                    Image.LANCZOS)
                canvas.paste(im, (col * w, BAR + row * h))
                box = draw.textbbox((col * w + 12, BAR + row * h + 8), label, font=small)
                draw.rectangle((col * w + 6, BAR + row * h + 6, box[2] + 6, BAR + row * h + 32), fill=(0, 0, 0))
                draw.text((col * w + 12, BAR + row * h + 8), label, fill=(255, 255, 255), font=small)
        canvas.save(frames_dir / f"{k:06d}.png")
        if k == args.still:
            canvas.save(args.scene / f"{args.name}_still.png")
    subprocess.run([str(FFMPEG), "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    str(frames_dir / "%06d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart",
                    str(args.scene / f"{args.name}.mp4")], check=True)
    shutil.rmtree(frames_dir)


if __name__ == "__main__":
    main()
