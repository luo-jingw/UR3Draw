"""A glyph's saved canvas rows as a tool-tip path in the real workcell (`ur3_draw/real_writing/tool_plan.py`), written as
JSON for the robot side, with a top-down picture of the path and a summary.

Defaults (`docs/real_writing.md`): the paper of `configs/canvas_sheet.json` moved to the left arm's side (world y
mirrored); the brush vertical; the tool's twist reference along world +x (pen yaw 0), which keeps the left arm's
wrist 3 near the middle of its range; the paper top 0.5 mm over the table top.

Usage: .venv/bin/python scripts/real_brush_plan.py --rows runs/brush_sheet/yong3/net/rows/永_kai_net.npy --glyph 永 \
    --out runs/real_writing/yong_left/plan.json"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ur3_draw.real_writing.tool_plan import RealPlacement, plan_glyph

TABLE_TOP: float = 0.75  # m, world (`assets/workcell/real_20261103.json`)
RIGHT_BASE_XY = np.array([-0.3, -0.36])  # m, the painter frame's origin


def picture(plan, path: Path, px_per_mm: float = 6.0) -> None:
    c = np.asarray(plan.placement.centre_xy)
    size = int(120 * px_per_mm)
    img = Image.new("RGB", (size, size), (250, 250, 245))
    d = ImageDraw.Draw(img)

    def uv(p: np.ndarray) -> tuple[float, float]:
        # drawn as the top camera sees it: world +y to the right, world -x up
        return (size / 2 + (p[1] - c[1]) * 1000 * px_per_mm, size / 2 + (p[0] - c[0]) * 1000 * px_per_mm)

    half = 50 * px_per_mm
    d.rectangle([size / 2 - half, size / 2 - half, size / 2 + half, size / 2 + half], outline=(180, 180, 180))
    top = plan.placement.paper_top
    for s in plan.segments:
        for a, b, pa, pb in zip(s.tip[:-1], s.tip[1:], s.pressed[:-1], s.pressed[1:]):
            if pa and pb:
                w = max(1, int(round((top - (a[2] + b[2]) / 2) * 1000 * px_per_mm * 0.8)))
                d.line([uv(a), uv(b)], fill=(30, 30, 30), width=w)
            else:
                d.line([uv(a), uv(b)], fill=(90, 150, 230), width=1)
        if s.kind == "stroke":
            d.text(uv(s.tip[0]), s.label.split(" of ")[0].replace("stroke ", ""), fill=(200, 40, 40))
    img.save(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--glyph", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--canvas", type=Path, default=Path("configs/canvas_sheet.json"))
    p.add_argument("--centre", type=float, nargs=2, default=None, help="m, world xy of the glyph's centre")
    p.add_argument("--paper-top", type=float, default=TABLE_TOP + 0.0005, help="m, world z")
    p.add_argument("--pen-yaw-deg", type=float, default=0.0)
    p.add_argument("--turn-deg", type=float, default=0.0)
    p.add_argument("--depth-scale", type=float, default=1.0)
    p.add_argument("--max-depth-mm", type=float, default=8.0)
    p.add_argument("--row-seconds", type=float, default=0.1)
    p.add_argument("--scale", type=float, default=1.0, help="the glyph's size in x, y against the rows'")
    p.add_argument("--twist-limit-deg", type=float, default=None, help="the twist clipped to ± this")
    p.add_argument("--twist-centre", action="store_true",
                   help="each stroke's twist about its own mid value (turns kept, absolute twist dropped)")
    p.add_argument("--keep-orientation", action="store_true", help="keep the rows' twist and lean (not vertical)")
    p.add_argument("--lean-scale", type=float, default=1.0, help="the rows' lean times this")
    a = p.parse_args()
    canvas = json.loads(a.canvas.read_text())
    sheet = RIGHT_BASE_XY + np.asarray(canvas["paper"]["centre_xy"])
    centre = np.asarray(a.centre) if a.centre else sheet * np.array([1.0, -1.0])
    yaw = math.radians(a.pen_yaw_deg)
    placement = RealPlacement((float(centre[0]), float(centre[1])), a.paper_top, yaw, math.radians(a.turn_deg),
                              a.depth_scale, a.max_depth_mm, not a.keep_orientation, a.scale,
                              math.radians(a.twist_limit_deg) if a.twist_limit_deg is not None else float("inf"),
                              a.twist_centre, a.lean_scale)
    rows = np.load(a.rows)
    plan = plan_glyph(rows, placement, a.row_seconds, a.glyph, str(a.rows))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    plan.save(a.out)
    picture(plan, a.out.with_suffix(".png"))
    tips = np.concatenate([s.tip for s in plan.segments])
    pressed = np.concatenate([s.pressed for s in plan.segments])
    print(f"{a.glyph}: {len(rows)} rows, {sum(s.kind == 'stroke' for s in plan.segments)} strokes, "
          f"{len(plan.segments)} segments, {plan.duration():.1f} s at the rows' pace")
    print(f"centre ({centre[0]:.3f}, {centre[1]:.3f}) m, pen yaw {math.degrees(yaw):.1f}°, paper top {a.paper_top:.4f} m, "
          f"{'twist and lean kept' if a.keep_orientation else 'vertical'}")
    print(f"tip x {tips[:, 0].min():.3f}..{tips[:, 0].max():.3f}, y {tips[:, 1].min():.3f}..{tips[:, 1].max():.3f}, "
          f"lowest {1000 * (tips[:, 2].min() - a.paper_top):.1f} mm from the paper top; pressed rows {int(pressed.sum())}")
    print(f"wrote {a.out} and {a.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
