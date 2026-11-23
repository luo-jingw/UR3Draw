"""Burns a playback-speed badge ("<factor>× speed") into the top-right corner of a video.

Usage (repository root):
  .venv/bin/python scripts/video_speed_badge.py <in.mp4> <out.mp4> <factor>

The badge is a rounded red box (`BADGE_RGBA`) with white bold text, its height `BADGE_HEIGHT_SHARE` of the frame
height (at least `BADGE_MIN_PX`), drawn with Pillow and overlaid by the ffmpeg binary of the BURGER LeRobot export
environment (`FFMPEG`, filter `overlay=W-w-m:m`, m = `MARGIN_SHARE` of the frame width, at least `MARGIN_MIN_PX`).
Output: H.264 yuv420p, CRF `CRF`, `+faststart`, no audio; frame rate and length are the input's. Prints the output
path, the frame size and the badge size as JSON. `<factor>` is the speed-up written on the badge, e.g. 40 for a
video that shows 40 s of the episode per second.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
FFMPEG: Path = REPOSITORY_ROOT / ("third_party/BURGER/.venv-lerobot-export/lib/python3.10/site-packages/imageio_ffmpeg/"
                                  "binaries/ffmpeg-linux-x86_64-v9.0.2")
BADGE_FONT: Path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
BADGE_FONT_INDEX: int = 2  # Simplified Chinese face of the collection
BADGE_HEIGHT_SHARE: float = 0.075
BADGE_MIN_PX: int = 36
TEXT_HEIGHT_SHARE: float = 0.62  # font size as a share of the badge height
PAD_SHARE: float = 0.35  # horizontal padding as a share of the badge height
MARGIN_SHARE: float = 0.015
MARGIN_MIN_PX: int = 6
BADGE_RGBA: tuple[int, int, int, int] = (196, 30, 42, 235)
TEXT_RGBA: tuple[int, int, int, int] = (255, 255, 255, 255)
CRF: int = 22


def frame_size(video: Path) -> tuple[int, int]:
    """(width, height) px of the first video stream, from ffprobe-style output of `ffmpeg -i`."""
    out = subprocess.run([str(FFMPEG), "-hide_banner", "-i", str(video)], capture_output=True, text=True).stderr
    for line in out.splitlines():
        if "Video:" not in line:
            continue
        for token in line.replace(",", " ").split():
            parts = token.split("x")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                return int(parts[0]), int(parts[1])
    raise RuntimeError(f"no video stream size in {video}")


def badge_image(factor: str, height: int) -> Image.Image:
    font = ImageFont.truetype(str(BADGE_FONT), round(height * TEXT_HEIGHT_SHARE), index=BADGE_FONT_INDEX)
    text = f"{factor}× speed"
    pad = round(height * PAD_SHARE)
    badge = Image.new("RGBA", (font.getbbox(text)[2] + 2 * pad, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge)
    draw.rounded_rectangle([0, 0, badge.width - 1, height - 1], radius=height // 4, fill=BADGE_RGBA)
    draw.text((pad, height / 2), text, font=font, fill=TEXT_RGBA, anchor="lm")
    return badge


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("factor", help="speed-up written on the badge, e.g. 40")
    args = parser.parse_args()
    width, height = frame_size(args.source)
    badge = badge_image(args.factor, max(BADGE_MIN_PX, round(BADGE_HEIGHT_SHARE * height)))
    margin = max(MARGIN_MIN_PX, round(MARGIN_SHARE * width))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "badge.png"
        badge.save(png)
        subprocess.run([str(FFMPEG), "-y", "-loglevel", "error", "-i", str(args.source), "-i", str(png),
                        "-filter_complex", f"[0:v][1:v]overlay=W-w-{margin}:{margin}", "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", str(CRF), "-movflags", "+faststart", "-an", str(args.out)],
                       check=True)
    print(json.dumps(dict(out=str(args.out), frame=[width, height], badge=[badge.width, badge.height],
                          factor=args.factor)))


if __name__ == "__main__":
    main()
