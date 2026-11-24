"""Today's glyph plan (`BrushTargetBuilder`) as a stroke program (`ur3_draw/brush_planning/stroke_program.py`).

`ProgramExporter(canvas)`:
- `motion(motion, arm_lag, contact_path)` -> `ProgramMotion`: the plan's air moves in mm (lift and approach heights,
  travel, approach and rise steps), `touch_dwell` of the arm-lag settings (0 without), the plunge step, and for
  contact strokes the corner-arc spacing (`MotionSettings.spacing`) and threshold (`ContactPathSettings`, its default
  without a contact path). Refuses a depth lead (`depth_lead_steps` > 0), which a program does not express.
- `dense(font, char, placement, painter, stroke_index, glyph_strokes, motion, air)`: every row of the plan a keypoint
  in handle positions, one row each (step None, dwell 0, pose 0: today's plans have no twist or lean). `painter` and
  `stroke_index` are the plan's rows (`BrushTargetBuilder.painter_rows`, `BrushPlan.stroke_index`). Air "explicit":
  every row, air rows included, stroke n holding the rows after stroke n - 1's lift-off up to the end of its own; air
  "auto": per stroke the rows from its first pressed row up to the row from which the compiler's lift-off (rise to the
  approach height at `rise_step`, then to the lift height) gives the plan's following rows bit for bit; the travel,
  approach and lift-off rows are the compiler's. The positions and depths are the exact decimals of the row floats
  (`ProgramFrame`), so the program compiles to the plan's rows bit for bit (checked by the caller).
- `simplified(font, char, placement, written, motion, positions, spacing, slow_spacing, plunge_step, tolerance_mm)`:
  few keypoints per stroke from the written paths (`BrushTargetBuilder.written_strokes`), positions "contact" (plans
  with a contact path: the written samples are the contact) or "handle":
  1. kept samples: the first and last, every sample with held rows and the sample after held rows that end at
     another depth (so a press releases within one sample, as in the plan), every reversal (consecutive moves more
     than 90 deg apart), and the ends of the slow-step stretches; between them the samples that Ramer-Douglas-Peucker
     keeps on the polyline (x_mm, y_mm, depth_mm) with `tolerance_mm`;
  2. each kept sample a keypoint at its position and depth rounded to `SIMPLE_DIGITS_MM` (1 um); the step of the
     segment into it `slow_spacing` when the plan moves into any sample of the segment at the slow step
     (`WrittenStroke.slow` of it or of its predecessor), else `spacing`; the first keypoint's step `plunge_step` with
     handle positions (the plunge from the paper top), None with contact positions (the compiler's touch-down);
  3. the rows held at a sample: those at its (rounded) depth first as its `dwell`, then the remaining depths as
     keypoints at the same position, a run of equal depth changes per row one keypoint at the run's end depth with the
     rounded change per row as its step (so the compiler makes the run's rows), rows at that depth after it as its
     dwell (a press ramp and its dwell: one keypoint).
  Between keypoints the compiler interpolates position and depth linearly; that is the simplification.
"""

from decimal import Decimal

import numpy as np

from ur3_draw.brush_planning.contact_path import ContactPathSettings
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.brush_planning.program_frame import ProgramFrame
from ur3_draw.brush_planning.program_rows import ROW_EPS, SAME_POINT, ProgramPose, ProgramRows
from ur3_draw.brush_planning.stroke_program import EXACT, GlyphProgram, ProgramKeypoint, ProgramMotion, StrokeProgram
from ur3_draw.brush_planning.target_builder import ArmLagSettings, MotionSettings, WrittenStroke
from ur3_draw.config.canvas_config import CanvasConfig

ZERO_POSE: ProgramPose = ProgramPose(twist_deg=0.0, lean_deg=0.0, azimuth_deg=0.0)
REVERSAL_DEG: float = 90.0  # consecutive moves further apart than this are a reversal, kept as a keypoint
RAMP_EPS: float = 1e-12  # m, equal depth changes per row within this
SIMPLE_DIGITS_MM: Decimal = Decimal("0.001")  # mm, rounding of the simplified export's positions and depths


class ProgramExporter:
    def __init__(self, canvas: CanvasConfig) -> None:
        self.canvas = canvas

    @staticmethod
    def motion(motion: MotionSettings, arm_lag: ArmLagSettings | None,
               contact_path: ContactPathSettings | None) -> ProgramMotion:
        if motion.depth_lead_steps != 0:
            raise ValueError("a depth lead is not expressed in a program")
        mm = ProgramExporter._mm
        out = ProgramMotion(lift_height_mm=mm(motion.lift_height), approach_height_mm=mm(motion.approach_height),
                            travel_step_mm=mm(motion.travel_step), approach_step_mm=mm(motion.approach_step),
                            rise_step_mm=mm(motion.rise_step),
                            touch_dwell=0 if arm_lag is None else arm_lag.touch_dwell,
                            plunge_step_mm=mm(motion.plunge_step), arc_step_mm=mm(motion.spacing),
                            arc_threshold_deg=(ContactPathSettings.default() if contact_path is None
                                               else contact_path).arc_threshold_deg)
        return out

    @staticmethod
    def _mm(m: float) -> float:
        """A length in m as a float of mm whose conversion back (`ProgramFrame.metres`) gives `m`."""
        out = float(ProgramFrame.millimetres(m))
        if ProgramFrame.metres(out) != m:
            raise ValueError(f"{m!r} m has no float in mm that converts back")
        return out

    def dense(self, font: str, char: str, placement: GlyphPlacement, painter: np.ndarray, stroke_index: np.ndarray,
              glyph_strokes: list[int], motion: ProgramMotion, air: str) -> GlyphProgram:
        frame = ProgramFrame(placement, self.canvas.canvas_map.paper_top_z)
        painter = np.asarray(painter, dtype=float)
        bounds = self._stroke_rows(painter, stroke_index, len(glyph_strokes), motion)
        strokes = []
        previous_end = -1
        for n, (first, keep_end, end) in enumerate(bounds):
            rows = range(previous_end + 1, end + 1) if air == "explicit" else range(first, keep_end + 1)
            keypoints = tuple(self._keypoint(frame, painter[r]) for r in rows)
            strokes.append(StrokeProgram(stroke=glyph_strokes[n], positions="handle", air=air, keypoints=keypoints))
            previous_end = end
        if previous_end != len(painter) - 1:
            raise ValueError(f"rows {previous_end + 1}..{len(painter) - 1} after the last stroke")
        size = ProgramFrame.millimetres(placement.size)
        return GlyphProgram(font=font, char=char, size_mm=size, author="export",
                            note=f"dense export: every row a keypoint, air {air}", motion=motion,
                            strokes=tuple(strokes))

    def _stroke_rows(self, painter: np.ndarray, stroke_index: np.ndarray, strokes: int,
                     motion: ProgramMotion) -> list[tuple[int, int, int]]:
        """Per plan stroke: its first pressed row, the row from which the compiler's lift-off gives the following
        rows, and the last row of that lift-off."""
        out = []
        for n in range(strokes):
            pressed = np.flatnonzero(stroke_index == n)
            if len(pressed) == 0:
                raise ValueError(f"stroke {n} has no pressed row")
            first, last = int(pressed[0]), int(pressed[-1])
            limit = min(len(painter) - 1, last + 1)
            for e in range(first, limit + 1):
                lift = self._lift_off(painter[e], motion)
                stop = e + len(lift)
                if stop < len(painter) and np.array_equal(painter[e + 1:stop + 1], lift):
                    out.append((first, e, stop))
                    break
            else:
                raise ValueError(f"stroke {n}: no row from which the lift-off gives the plan's rows")
        return out

    def _lift_off(self, row: np.ndarray, motion: ProgramMotion) -> np.ndarray:
        """The compiler's lift-off rows after `row` (`ProgramCompiler`, step 3)."""
        top = self.canvas.canvas_map.paper_top_z
        rows = ProgramRows()
        rows.start(row, ZERO_POSE, 0)
        approach = ProgramFrame.metres(motion.approach_height_mm)
        if row[2] < top + approach:
            rows.go(np.array([row[0], row[1], top + approach]), ProgramFrame.metres(motion.rise_step_mm), None, 0)
        rows.go(np.array([row[0], row[1], top + ProgramFrame.metres(motion.lift_height_mm)]),
                ProgramFrame.metres(motion.travel_step_mm), None, 0)
        return np.array(rows.xyz[1:]).reshape(-1, 3)

    @staticmethod
    def _keypoint(frame: ProgramFrame, row: np.ndarray) -> ProgramKeypoint:
        """The keypoint of one plan row (dense export): exact position and depth, one row, pose 0."""
        x, y = frame.glyph_xy(row[:2])
        return ProgramKeypoint(x_mm=x, y_mm=y, depth_mm=frame.depth_mm(row[2]), twist_deg=0.0, lean_deg=0.0,
                               azimuth_deg=0.0, dwell=0, step_mm=None)

    def simplified(self, font: str, char: str, placement: GlyphPlacement, written: tuple[WrittenStroke, ...],
                   motion: ProgramMotion, positions: str, spacing: float, slow_spacing: float | None,
                   plunge_step: float, tolerance_mm: float) -> GlyphProgram:
        frame = ProgramFrame(placement, self.canvas.canvas_map.paper_top_z)
        strokes = tuple(StrokeProgram(stroke=w.stroke, positions=positions, air="auto",
                                      keypoints=self._simple_stroke(frame, w, positions, spacing, slow_spacing,
                                                                    plunge_step, tolerance_mm))
                        for w in written)
        return GlyphProgram(font=font, char=char, size_mm=ProgramFrame.millimetres(placement.size), author="export",
                            note=f"simplified export: Ramer-Douglas-Peucker {tolerance_mm:g} mm, {positions} positions",
                            motion=motion, strokes=strokes)

    def _simple_stroke(self, frame: ProgramFrame, w: WrittenStroke, positions: str, spacing: float,
                       slow_spacing: float | None, plunge_step: float,
                       tolerance_mm: float) -> tuple[ProgramKeypoint, ...]:
        k_count = len(w.xy)
        slow_move = np.zeros(k_count, dtype=bool)  # the move into sample k takes the slow step
        if slow_spacing is not None and k_count > 1:
            slow_move[1:] = w.slow[1:] | w.slow[:-1]
        kept = self._kept_samples(frame, w, slow_move, tolerance_mm)
        keypoints: list[ProgramKeypoint] = []
        to_mm = ProgramFrame.millimetres
        for i, k in enumerate(kept):
            step: float | None
            if i == 0:
                step = float(to_mm(plunge_step)) if positions == "handle" else None
            else:
                step = float(to_mm(slow_spacing if slow_spacing is not None
                                   and slow_move[kept[i - 1] + 1:k + 1].any() else spacing))
            held = np.asarray(w.held[k], dtype=float)
            depth = self._rounded_depth(float(w.depth[k]))
            same = 0
            while same < len(held) and self._rounded_depth(float(held[same])) == depth:
                same += 1
            x, y = frame.glyph_xy(w.xy[k])
            x, y = x.quantize(SIMPLE_DIGITS_MM, context=EXACT), y.quantize(SIMPLE_DIGITS_MM, context=EXACT)
            keypoints.append(ProgramKeypoint(x_mm=x, y_mm=y, depth_mm=depth,
                                             twist_deg=0.0, lean_deg=0.0, azimuth_deg=0.0, dwell=same,
                                             step_mm=step))
            keypoints.extend(self._held_keypoints(x, y, float(w.depth[k]), held[same:]))
        return tuple(keypoints)

    @staticmethod
    def _rounded_depth(depth: float) -> Decimal:
        return ProgramFrame.millimetres(depth).quantize(SIMPLE_DIGITS_MM, context=EXACT)

    @staticmethod
    def _held_keypoints(x: Decimal, y: Decimal, depth: float, held: np.ndarray) -> list[ProgramKeypoint]:
        """Keypoints at (x, y) mm for held rows at the depths `held` (m) after a row at `depth` (m) (step 3)."""
        out: list[ProgramKeypoint] = []
        current = depth
        j = 0
        while j < len(held):
            change = float(held[j] - current)
            end = j
            while end + 1 < len(held) and abs(float(held[end + 1] - held[end]) - change) <= RAMP_EPS:
                end += 1
            dwell = 0
            while end + 1 + dwell < len(held) and held[end + 1 + dwell] == held[end]:
                dwell += 1
            start = ProgramExporter._rounded_depth(current)
            target = ProgramExporter._rounded_depth(float(held[end]))
            rows = end - j + 1
            if target == start and out:
                out[-1] = out[-1].with_values(out[-1].depth_mm, out[-1].dwell + rows + dwell, out[-1].step_mm)
            else:
                out.append(ProgramKeypoint(x_mm=x, y_mm=y, depth_mm=target, twist_deg=0.0, lean_deg=0.0,
                                           azimuth_deg=0.0, dwell=dwell,
                                           step_mm=float(abs(target - start)) / rows))
            current = float(held[end])
            j = end + 1 + dwell
        return out

    @staticmethod
    def _kept_samples(frame: ProgramFrame, w: WrittenStroke, slow_move: np.ndarray, tolerance_mm: float) -> list[int]:
        """Indices of the written samples kept as keypoints (step 1)."""
        k_count = len(w.xy)
        g = frame.glyph_xy_float(w.xy)
        points = np.column_stack([g, 1e3 * np.asarray(w.depth, dtype=float)])
        must = {0, k_count - 1}
        for k in range(k_count):
            if len(w.held[k]):
                must.add(k)
                if w.held[k][-1] != w.depth[k] and k + 1 < k_count:
                    must.add(k + 1)
        moves = np.diff(np.asarray(w.xy, dtype=float), axis=0)
        length = np.linalg.norm(moves, axis=1)
        moving = np.flatnonzero(length > SAME_POINT)
        cos_limit = np.cos(np.radians(REVERSAL_DEG))
        for a, b in zip(moving[:-1], moving[1:]):
            if float(np.dot(moves[a], moves[b])) < cos_limit * length[a] * length[b]:
                must.add(int(b))
        for k in range(1, k_count - 1):
            if slow_move[k] != slow_move[k + 1]:
                must.add(k)
        anchors = sorted(must)
        kept = [anchors[0]]
        for a, b in zip(anchors[:-1], anchors[1:]):
            kept.extend(ProgramExporter._douglas_peucker(points, a, b, tolerance_mm))
            kept.append(b)
        return kept

    @staticmethod
    def _douglas_peucker(points: np.ndarray, a: int, b: int, tolerance: float) -> list[int]:
        """Indices strictly between a and b kept by Ramer-Douglas-Peucker on the (K, 3) polyline `points`."""
        if b - a < 2:
            return []
        p, q = points[a], points[b]
        inner = points[a + 1:b]
        chord = q - p
        length = float(np.linalg.norm(chord))
        if length <= ROW_EPS:
            distance = np.linalg.norm(inner - p, axis=1)
        else:
            t = np.clip((inner - p) @ chord / length ** 2, 0.0, 1.0)
            distance = np.linalg.norm(inner - (p + t[:, None] * chord), axis=1)
        worst = int(np.argmax(distance))
        if distance[worst] <= tolerance:
            return []
        k = a + 1 + worst
        return (ProgramExporter._douglas_peucker(points, a, k, tolerance) + [k]
                + ProgramExporter._douglas_peucker(points, k, b, tolerance))
