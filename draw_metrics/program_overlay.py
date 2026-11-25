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

With a `ProgramProcess` (`process`, `draw_metrics/program_process.py`) the process layer is drawn on top and the
header gets a second legend line:
- keypoint discs are filled by the tip lag at the keypoint's row instead of the depth (their radius still grows with
  the depth): white at 0, red at `LAG_SCALE_MM` behind and more, blue at `LAG_SCALE_MM` / 2 ahead and more; grey
  without a traced row;
- the executed contact path of each stroke (the belly centre per row) as a magenta line;
- at each keypoint: the tip error (executed - planned tip at the keypoint's row) as a black arrow from the keypoint;
  the executed contact at that row as a magenta ring joined to the keypoint by a thin magenta line; the bristle tick, a
  brown line from that contact along the deflection u to the bristle tip (its reach R).
"""

from collections.abc import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from draw_metrics.glyph_diagnostics import BOX_PX, MARGIN_EM, GlyphDiagnostics
from draw_metrics.program_process import ProgramProcess
from glyph_sources.glyph import Glyph
from ur3_draw.brush.paper_raster import INK
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.program_compiler import ProgramPlan
from ur3_draw.brush_planning.program_frame import ProgramFrame
from ur3_draw.brush_planning.stroke_program import GlyphProgram
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import Workcell

HEADER_PX: int = 70
PROCESS_HEADER_PX: int = 22  # second legend line of the process layer
LAG_SCALE_MM: float = 4.0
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
CONTACT: tuple[int, int, int] = (200, 0, 160)
BRISTLE: tuple[int, int, int] = (130, 70, 0)
UNTRACED: tuple[int, int, int] = (170, 170, 170)
LAG_BEHIND: tuple[int, int, int] = (200, 0, 0)
LAG_AHEAD: tuple[int, int, int] = (40, 90, 220)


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

    @staticmethod
    def lag_colour(lag_mm: float) -> tuple[int, int, int]:
        """White at 0, `LAG_BEHIND` at `LAG_SCALE_MM` and more, `LAG_AHEAD` at -`LAG_SCALE_MM` / 2 and less;
        `UNTRACED` for NaN."""
        if lag_mm != lag_mm:
            return UNTRACED
        end, a = (LAG_BEHIND, lag_mm / LAG_SCALE_MM) if lag_mm >= 0.0 else (LAG_AHEAD, -2.0 * lag_mm / LAG_SCALE_MM)
        a = min(a, 1.0)
        return tuple(int(round(255 + (e - 255) * a)) for e in end)

    def image(self, program: GlyphProgram, plan: ProgramPlan, frame: ProgramFrame, glyph: Glyph,
              ink_mask: np.ndarray | None, title: str, process: ProgramProcess | None = None) -> np.ndarray:
        placement = frame.placement
        header = HEADER_PX + (0 if process is None else PROCESS_HEADER_PX)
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
        image = Image.new("RGB", (body.shape[1], body.shape[0] + header), WHITE)
        image.paste(Image.fromarray(body), (0, header))
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=13)
        small = ImageFont.load_default(size=11)
        number_font = ImageFont.load_default(size=max(14, int(round(0.03 * box_px * scale))))

        def px(painter_xy: np.ndarray) -> list[tuple[float, float]]:
            p = self._px_raw(painter_xy)
            return [(float((c - c0) * scale), float((r - r0) * scale + header)) for r, c in p]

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
                    fill = (self.depth_colour(depth) if process is None
                            else self.lag_colour(process.strokes[n].keypoints[i].tip_lag_mm))
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=fill, outline=BLACK)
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
        if process is not None:
            self._process_layer(draw, process, placement, px)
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
        if process is not None:
            self._process_legend(draw, small, HEADER_PX - 4)
        return np.asarray(image)

    def _process_layer(self, draw: ImageDraw.ImageDraw, process: ProgramProcess, placement: GlyphPlacement,
                       px: Callable[[np.ndarray], list[tuple[float, float]]]) -> None:
        """The process layer (module docstring); `px` maps painter points to image pixels."""

        def painter(mm: np.ndarray) -> np.ndarray:
            return ProgramOverlay.painter_xy(placement, mm)

        for stroke in process.strokes:
            path = stroke.contact_path_mm
            finite = np.all(np.isfinite(path), axis=1)
            start = None
            for j in range(len(path) + 1):
                if j < len(path) and finite[j]:
                    start = j if start is None else start
                    continue
                if start is not None and j - start > 1:
                    draw.line(px(painter(path[start:j])), fill=CONTACT, width=2)
                start = None
        for stroke in process.strokes:
            for k in stroke.keypoints:
                (x, y), = px(painter(k.position_mm[None, :]))
                if np.all(np.isfinite(k.contact_mm)):
                    (cx, cy), = px(painter(k.contact_mm[None, :]))
                    draw.line((x, y, cx, cy), fill=CONTACT, width=1)
                    draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), outline=CONTACT, width=2)
                    if np.isfinite(k.reach_mm) and np.all(np.isfinite(k.bristle_dir)):
                        (bx, by), = px(painter((k.contact_mm + k.reach_mm * k.bristle_dir)[None, :]))
                        draw.line((cx, cy, bx, by), fill=BRISTLE, width=2)
                if np.all(np.isfinite(k.tip_error_mm)) and np.linalg.norm(k.tip_error_mm) > 0.0:
                    (ex, ey), = px(painter((k.position_mm + k.tip_error_mm)[None, :]))
                    a, b = np.array([x, y]), np.array([ex, ey])
                    draw.line((x, y, ex, ey), fill=BLACK, width=2)
                    if np.linalg.norm(b - a) >= 6.0:
                        d = (b - a) / np.linalg.norm(b - a)
                        n = np.array([-d[1], d[0]])
                        draw.polygon([tuple(b), tuple(b - 5.0 * d + 3.0 * n), tuple(b - 5.0 * d - 3.0 * n)],
                                     fill=BLACK)

    def _process_legend(self, draw: ImageDraw.ImageDraw, font: ImageFont.ImageFont, y: int) -> None:
        x = 6
        for lag in (-LAG_SCALE_MM / 2.0, 0.0, LAG_SCALE_MM / 2.0, LAG_SCALE_MM):
            draw.ellipse((x, y + 2, x + 12, y + 14), fill=self.lag_colour(lag), outline=BLACK)
            draw.text((x + 16, y + 2), f"{lag:+g}{'+' if lag == LAG_SCALE_MM else ''}", fill=BLACK, font=font)
            x += 52
        draw.text((x, y + 2), "mm tip lag (fill)", fill=BLACK, font=font)
        x += 112
        for name, colour in (("executed contact path, contact at the kp row", CONTACT), ("bristle u to tip", BRISTLE),
                             ("tip error at the kp row", BLACK)):
            draw.line((x, y + 8, x + 22, y + 8), fill=colour, width=2)
            draw.text((x + 26, y + 2), name, fill=BLACK, font=font)
            x += 34 + int(draw.textlength(name, font=font))

    @staticmethod
    def painter_xy(placement: GlyphPlacement, glyph_mm: np.ndarray) -> np.ndarray:
        """(N, 2) glyph-frame mm -> (N, 2) painter m (painter x = top-left x + y_mm / 1000, y = top-left y + x_mm /
        1000)."""
        mm = np.asarray(glyph_mm, dtype=float).reshape(-1, 2)
        return placement.top_left_xy[None, :] + 1e-3 * mm[:, ::-1]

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
