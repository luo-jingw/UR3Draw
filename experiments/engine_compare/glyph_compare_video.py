"""Side-by-side video of a glyph's brush motion written in MuJoCo and replayed in Isaac Sim (`isaac_glyph_replay.py`).

Usage: .venv/bin/python experiments/engine_compare/glyph_compare_video.py --replay runs/engines/isaac_glyph/<char>
Reads `replay.npz`, `isaac.npz`, `isaac_summary.json`, `mujoco_closeup/`, `isaac_closeup/`; writes `compare.mp4`
(`FPS` frames per second, one frame per recorded close-up, the last held `HOLD` frames) and `compare_final.png`.

Layout: a caption bar; the two engines' close-ups (MuJoCo left, Isaac Sim right) with a title each; below each, the
glyph cell (target grey, ink inside it black, ink outside it red) as it stands at that frame.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FFMPEG = REPO / ("third_party/BURGER/.venv-lerobot-export/lib/python3.10/site-packages/imageio_ffmpeg/"
                 "binaries/ffmpeg-linux-x86_64-v9.0.2")
FPS = 15
HOLD = 40
CELL = 360
BAR = 34
TITLE = 30
PANEL = (360, 480)  # px, height and width of each close-up in the video


def overlay(ink: np.ndarray, target: np.ndarray) -> np.ndarray:
    img = np.full(ink.shape + (3,), 255, np.uint8)
    img[target] = (200, 200, 200)
    img[ink & target] = (25, 25, 25)
    img[ink & ~target] = (215, 60, 45)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--char", default="孩")
    args = p.parse_args()
    rec = np.load(args.replay / "replay.npz")
    isaac = np.load(args.replay / "isaac.npz")
    summary = json.loads((args.replay / "isaac_summary.json").read_text())
    side = int(rec["side"])
    target = rec["target"].astype(bool)
    n = len(rec["frame_rows"])
    h, w = PANEL
    font = ImageFont.truetype(FONT, 18)
    small = ImageFont.truetype(FONT, 16)
    titles = (f"MuJoCo 3.17：运动学笔印模型（当前流程）  IoU {summary['iou_mujoco']:.3f}",
              f"Isaac Sim 6.2：PhysX FEM 笔毛  IoU {summary['iou_isaac']:.3f}")
    caption = (f"同一条笔尖轨迹写「{args.char}」：MuJoCo 里传感学生闭环写出，Isaac 按记录的笔杆位姿回放"
               "（灰=目标，黑=目标内的墨，红=出界）")
    frames_dir = args.replay / "compare_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir()
    canvas = None
    for k in range(n):
        mj = Image.open(args.replay / "mujoco_closeup" / f"{k:06d}.png").convert("RGB")
        ic = Image.open(args.replay / "isaac_closeup" / f"{k:06d}.png").convert("RGB")
        inks = (np.unpackbits(rec["inks_packed"][k])[:side * side].reshape(side, side).astype(bool),
                np.unpackbits(isaac["inks_packed"][k])[:side * side].reshape(side, side).astype(bool))
        canvas = Image.new("RGB", (2 * w, BAR + TITLE + h + CELL), (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), caption, fill=(255, 255, 255), font=small)
        for col, (close, ink, title) in enumerate(zip((mj, ic), inks, titles)):
            x = col * w
            draw.text((x + 8, BAR + 4), title, fill=(255, 255, 255), font=font)
            canvas.paste(close.resize((w, h)), (x, BAR + TITLE))
            cell = Image.fromarray(overlay(ink, target)).resize((CELL, CELL), Image.NEAREST)
            canvas.paste(Image.new("RGB", (w, CELL), (255, 255, 255)), (x, BAR + TITLE + h))
            canvas.paste(cell, (x + (w - CELL) // 2, BAR + TITLE + h))
        draw.line([(w, BAR), (w, canvas.height)], fill=(0, 0, 0), width=3)
        canvas.save(frames_dir / f"{k:06d}.png")
    for k in range(n, n + HOLD):
        canvas.save(frames_dir / f"{k:06d}.png")
    canvas.save(args.replay / "compare_final.png")
    subprocess.run([str(FFMPEG), "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    str(frames_dir / "%06d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.replay / "compare.mp4")], check=True)
    shutil.rmtree(frames_dir)


if __name__ == "__main__":
    main()
