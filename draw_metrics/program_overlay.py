"""Overlay of a stroke program for an agent: its keypoints over the glyph outline and, when given, over an ink mask.

`ProgramOverlay(cell, brush).image(program, plan, frame, glyph, ink_mask, title)` -> (H, W, 3) uint8, on the grid of
the paper raster as `GlyphDiagnostics.overlay` (the em box with a margin of `MARGIN_EM`, each raster pixel enlarged so
that the box spans at least `BOX_PX`), in the top-down view (x right, y down: the glyph frame of the program):
- ground: with an ink mask, ink on the glyph grey, glyph pixels without ink light orange (missing), ink outside the
  glyph light blue (excess); without one, the glyph light grey; each stroke's own outline green;
- per program stroke the compiled path (`ProgramPlan.strokes[n].path_xy`: the contact samples of a contact stroke, the
  pressed handle rows of a handle stroke) as a thin black line, and for a contact stroke the handle's pressed rows as a
  thin grey line;
- keypoints: a disc whose radius grows with the press depth (`RADIUS_PX` + `RADIUS_PX_PER_MM` per mm) and whose
  colour runs from yellow (touching) to dark red (`DEPTH_SCALE_MM` and deeper); a keypoint in the air is a hollow
  blue ring; keypoints at the same position are drawn once, deepest on top;
- labels: the keypoint number (1-based within its stroke) beside each keypoint (every `LABEL_EVERY`-th, the first and
  the last when a stroke has more than `LABEL_ALL` keypoints), several numbers joined by "/" at one position; the
  program stroke number (1-based) and its glyph stroke in a red box at the first keypoint ("2" when they agree, "2:s3"
  when program stroke 2 writes glyph stroke 3);
- direction: an arrowhead at the middle of each segment longer than `ARROW_MIN_MM` between consecutive keypoints,
  pointing along the travel (back-moves point back);
- dwell: a square around a keypoint with dwell rows and "xN" (N rows) beside it;
- pose: a twist other than 0 adds "t<deg>" to the label; a lean other than 0 an arrow from the keypoint towards the
  azimuth (painter +x is down in the view, +y right), `LEAN_PX_PER_DEG` per degree;
- header: the title and the legend with the depth colour scale.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from draw_metrics.glyph_diagnostics import BOX_PX, MARGIN_EM, GlyphDiagnostics
from glyph_sources.glyph import Glyph
from ur3_draw.brush.paper_raster import INK
from ur3_draw.brush_planning.program_compiler import ProgramPlan
from ur3_draw.brush_planning.program_frame import ProgramFrame
from ur3_draw.brush_planning.stroke_program import GlyphProgram
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import Workcell

HEADER_PX: int = 70
RADIUS_PX: float = 3.0
RADIUS_PX_PER_MM: float = 1.6
DEPTH_SCALE_MM: float = 8.0
LABEL_ALL: int = 40
LABEL_EVERY: int = 10
ARROW_MIN_MM: float = 1.5
LEAN_PX_PER_DEG: float = 1.5
INK_ON_GLYPH: tuple[int, int, int] = (150, 150, 150)
MISSING: tuple[int, int, int] = (250, 200, 140)
EXCESS: tuple[int, int, int] = (150, 190, 245)
GLYPH: tuple[int, int, int] = (225, 225, 225)
OUTLINE: tuple[int, int, int] = (0, 150, 80)
PATH: tuple[int, int, int] = (0, 0, 0)
HANDLE: tuple[int, int, int] = (120, 120, 120)
AIR: tuple[int, int, int] = (30, 90, 220)
LABEL: tuple[int, int, int] = (20, 20, 120)
STROKE: tuple[int, int, int] = (210, 0, 0)
DWELL: tuple[int, int, int] = (120, 0, 160)
LEAN: tuple[int, int, int] = (0, 130, 130)
WHITE: tuple[int, int, int] = (255, 255, 255)
BLACK: tuple[int, int, int] = (0, 0, 0)


class ProgramOverlay:
    def __init__(self, cell: Workcell, brush: BrushConfig) -> None:
        self.diagnostics = GlyphDiagnostics(cell, brush, 1)
        self.raster = self.diagnostics.raster
        self.px_per_m = brush.paper_px_per_m
        self.origin = cell.frame.origin_world[:2]
        self.top = cell.canvas.canvas_map.paper_top_z

    @staticmethod
    def depth_colour(depth_mm: float) -> tuple[int, int, int]:
        """Yellow at 0 to dark red at `DEPTH_SCALE_MM` and deeper."""
        a = min(max(depth_mm / DEPTH_SCALE_MM, 0.0), 1.0)
        low, high = np.array([250, 220, 40]), np.array([140, 0, 0])
        return tuple(int(v) for v in np.round(low + (high - low) * a))

    def image(self, program: GlyphProgram, plan: ProgramPlan, frame: ProgramFrame, glyph: Glyph,
              ink_mask: np.ndarray | None, title: str) -> np.ndarray:
        placement = frame.placement
        glyph_mask, _ = self.diagnostics.masks(glyph, placement)
        corners = self._px_raw(placement.to_painter(np.array([[-MARGIN_EM, -MARGIN_EM],
                                                              [1.0 + MARGIN_EM, 1.0 + MARGIN_EM]])))
        rows, cols = glyph_mask.shape
        r0, r1 = max(0, int(np.floor(corners[:, 0].min()))), min(rows, int(np.ceil(corners[:, 0].max())))
        c0, c1 = max(0, int(np.floor(corners[:, 1].min()))), min(cols, int(np.ceil(corners[:, 1].max())))
        target = glyph_mask[r0:r1, c0:c1] == INK
        rgb = np.full(target.shape + (3,), 255, dtype=np.uint8)
        if ink_mask is None:
            rgb[target] = GLYPH
        else:
            ink = np.asarray(ink_mask)[r0:r1, c0:c1] == INK
            rgb[ink & target] = INK_ON_GLYPH
            rgb[target & ~ink] = MISSING
            rgb[ink & ~target] = EXCESS
        box_px = placement.size * self.px_per_m
        scale = max(1, int(np.ceil(BOX_PX / box_px)))
        mm_px = scale * self.px_per_m * 1e-3
        body = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
        image = Image.new("RGB", (body.shape[1], body.shape[0] + HEADER_PX), WHITE)
        image.paste(Image.fromarray(body), (0, HEADER_PX))
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=13)
        small = ImageFont.load_default(size=11)
        number_font = ImageFont.load_default(size=max(14, int(round(0.03 * box_px * scale))))

        def px(painter_xy: np.ndarray) -> list[tuple[float, float]]:
            p = self._px_raw(painter_xy)
            return [(float((c - c0) * scale), float((r - r0) * scale + HEADER_PX)) for r, c in p]

        for stroke in glyph.strokes:
            outline = px(placement.to_painter(stroke.outline))
            draw.line(outline + outline[:1], fill=OUTLINE, width=2)
        for compiled in plan.strokes:
            if compiled.positions == "contact":
                span = plan.painter[compiled.first_row:compiled.last_row + 1]
                pressed = span[self.top - span[:, 2] > 0.0]
                if len(pressed) > 1:
                    draw.line(px(pressed[:, :2]), fill=HANDLE, width=1)
            if len(compiled.path_xy) > 1:
                draw.line(px(compiled.path_xy), fill=PATH, width=1)
        for n, stroke in enumerate(program.strokes):
            points = [frame.painter_xy(k.x_mm, k.y_mm) for k in stroke.keypoints]
            screen = px(np.array(points))
            for i in range(1, len(points)):
                a, b = np.array(screen[i - 1]), np.array(screen[i])
                if np.linalg.norm(b - a) >= ARROW_MIN_MM * mm_px:
                    self._arrow(draw, a, b)
            labels: dict[tuple[float, float], list[tuple[int, str]]] = {}
            order = sorted(range(len(points)), key=lambda i: float(stroke.keypoints[i].depth_mm))
            many = len(points) > LABEL_ALL
            for i in order:
                k = stroke.keypoints[i]
                x, y = screen[i]
                depth = float(k.depth_mm)
                r = RADIUS_PX + RADIUS_PX_PER_MM * max(depth, 0.0)
                if depth < 0.0:
                    draw.ellipse((x - r, y - r, x + r, y + r), outline=AIR, width=2)
                else:
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=self.depth_colour(depth), outline=BLACK)
                if k.dwell > 0:
                    q = r + 3
                    draw.rectangle((x - q, y - q, x + q, y + q), outline=DWELL, width=2)
                    draw.text((x + q + 2, y + q - 2), f"x{k.dwell}", fill=DWELL, font=small)
                if k.lean_deg != 0.0:
                    az = np.radians(k.azimuth_deg)
                    tip = (x + LEAN_PX_PER_DEG * k.lean_deg * np.sin(az), y + LEAN_PX_PER_DEG * k.lean_deg * np.cos(az))
                    draw.line((x, y) + tip, fill=LEAN, width=2)
                if not many or i % LABEL_EVERY == 0 or i == len(points) - 1:
                    text = str(i + 1) + (f" t{k.twist_deg:+.0f}" if k.twist_deg != 0.0 else "")
                    labels.setdefault((round(x), round(y)), []).append((i, text))
            for (x, y), texts in labels.items():
                draw.text((x + 6, y - 14), "/".join(t for _, t in sorted(texts)), fill=LABEL, font=small)
            x, y = screen[0]
            label = str(n + 1) if stroke.stroke == n else f"{n + 1}:s{stroke.stroke + 1}"
            box = draw.textbbox((x - 18, y - 18), label, font=number_font, anchor="mm")
            draw.rectangle((box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1), fill=WHITE, outline=STROKE)
            draw.text((x - 18, y - 18), label, fill=STROKE, font=number_font, anchor="mm")
        draw.text((6, 4), title, fill=BLACK, font=font)
        x = 6
        for d in (0.0, 2.0, 4.0, 6.0, 8.0):
            r = RADIUS_PX + RADIUS_PX_PER_MM * d
            draw.ellipse((x, 32 - r, x + 2 * r, 32 + r), fill=self.depth_colour(d), outline=BLACK)
            draw.text((x + 2 * r + 3, 26), f"{d:g}{'+' if d == DEPTH_SCALE_MM else ''} mm", fill=BLACK, font=small)
            x += int(2 * r) + 48
        draw.ellipse((x, 26, x + 12, 38), outline=AIR, width=2)
        draw.text((x + 16, 26), "air", fill=BLACK, font=small)
        x += 44
        draw.rectangle((x, 26, x + 12, 38), outline=DWELL, width=2)
        draw.text((x + 16, 26), "dwell xN rows", fill=BLACK, font=small)
        x += 110
        draw.line((x, 32, x + 24, 32), fill=PATH, width=1)
        draw.text((x + 28, 26), "contact / handle path", fill=BLACK, font=small)
        draw.text((6, 48), "keypoint numbers per stroke, arrows = direction of travel, red box = stroke number "
                           "(program:glyph stroke), grey = handle (contact strokes)", fill=BLACK, font=small)
        return np.asarray(image)

    def _px_raw(self, painter_xy: np.ndarray) -> np.ndarray:
        """(N, 2) continuous (row, column) of painter points on the paper raster."""
        world = np.asarray(painter_xy, dtype=float).reshape(-1, 2) + self.origin[None, :]
        return self.raster.world_to_px(world)

    @staticmethod
    def _arrow(draw: ImageDraw.ImageDraw, a: np.ndarray, b: np.ndarray) -> None:
        mid = 0.5 * (a + b)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        tip = mid + 5.0 * d
        left = mid - 4.0 * d + 4.0 * n
        right = mid - 4.0 * d - 4.0 * n
        draw.polygon([tuple(tip), tuple(left), tuple(right)], fill=PATH)
