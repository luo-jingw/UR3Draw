"""Markdown table of a program run's process diagnostics (`ProgramProcess`, `draw_metrics/program_process.py`), the
text an agent reads beside the process overlay.

`ProcessTable.markdown(title, notes, process)` -> str: a heading with `title`, the lines of `notes` (e.g. the rebuild
check), the sign conventions, then per program stroke a summary line and one row per keypoint:
- `kp` the keypoint number (1-based, as in the overlay), `row` its row, `Δrows` the rows since the previous keypoint,
  `dwell`;
- `depth` planned / executed press depth (mm) at the keypoint's row / executed when the brush leaves it, after its
  dwell rows;
- `tip lag / cross` the executed tip against the planned one (mm; lag > 0 behind, cross > 0 left of the motion);
- `contact lag / cross` the executed contact against the keypoint (mm, same signs along the contact direction);
- `miss @ late` the closest approach of the executed contact path to the keypoint (mm) and the rows after the
  keypoint's row at which it comes (negative: before);
- `u°` the deflection from trailing (+ tip on the left of the contact direction), `p` the press level at the
  keypoint's row / when the brush leaves it, `ρ / R` the belly radius and the bristle reach (mm);
- for a stroke with a planned twist or lean (`StrokeProcess.posed`) also twist and lean planned / executed and the lean
  azimuths planned / executed (deg; an azimuth only where its lean is at least `AZIMUTH_LEAN_DEG`).
Missing values (lifted, not traced) are "–".
"""

from draw_metrics.program_process import KeypointProcess, ProgramProcess, StrokeProcess

MISSING: str = "–"
AZIMUTH_LEAN_DEG: float = 0.1  # least lean whose azimuth the table shows
CONVENTIONS: str = ("Glyph frame mm (x right, y down). lag > 0: behind the plan along its motion; cross > 0: left of "
                    "the motion; leave: after the keypoint's dwell rows; u° from trailing, + tip on the left; p press "
                    "level; ρ belly radius, R bristle reach.")


class ProcessTable:
    @staticmethod
    def markdown(title: str, notes: list[str], process: ProgramProcess) -> str:
        lines = [f"# {title}", ""]
        lines += [f"- {n}" for n in notes]
        lines += [f"- rows {process.rows}, traced {process.traced}", f"- {CONVENTIONS}", ""]
        for stroke in process.strokes:
            lines += ProcessTable._stroke(stroke)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _stroke(s: StrokeProcess) -> list[str]:
        f = ProcessTable._number
        head = (f"## Stroke {s.program_stroke + 1} (glyph stroke {s.stroke + 1}, {s.positions}): rows {s.first_row}–"
                f"{s.last_row}, {s.pressed_rows} pressed; tip error mean {f(s.tip_error_mean_mm, 2)} mm; max tip lag "
                f"{f(s.tip_lag_max_mm, 2)}, max \\|cross\\| {f(s.tip_cross_max_mm, 2)}, max contact miss "
                f"{f(s.contact_miss_max_mm, 2)}, max \\|depth error\\| {f(s.depth_error_max_mm, 2)} mm")
        columns = ["kp", "row", "Δrows", "dwell", "depth plan / exec / leave", "tip lag / cross",
                   "contact lag / cross", "miss @ late", "u°", "p / leave", "ρ / R"]
        if s.posed:
            columns += ["twist plan / exec", "lean plan / exec", "azimuth plan / exec"]
        out = [head, "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for k in s.keypoints:
            out.append("| " + " | ".join(ProcessTable._cells(k, s.posed)) + " |")
        return out + [""]

    @staticmethod
    def _cells(k: KeypointProcess, posed: bool) -> list[str]:
        f = ProcessTable._number
        late = MISSING if k.contact_late_rows != k.contact_late_rows else f"{k.contact_late_rows:+.1f}"
        previous = MISSING if k.rows_from_previous is None else str(k.rows_from_previous)
        cells = [str(k.keypoint + 1), str(k.row), previous, str(k.dwell),
                 f"{f(k.depth_planned_mm, 2)} / {f(k.depth_mm, 2)} / {f(k.depth_leave_mm, 2)}",
                 f"{f(k.tip_lag_mm, 2)} / {f(k.tip_cross_mm, 2)}",
                 f"{f(k.contact_lag_mm, 2)} / {f(k.contact_cross_mm, 2)}", f"{f(k.contact_miss_mm, 2)} @ {late}",
                 f(k.bristle_deg, 0), f"{f(k.press_level, 2)} / {f(k.press_leave, 2)}",
                 f"{f(k.radius_mm, 2)} / {f(k.reach_mm, 2)}"]
        if posed:
            cells += [f"{f(k.twist_planned_deg, 1)} / {f(k.twist_deg, 1)}",
                      f"{f(k.lean_planned_deg, 1)} / {f(k.lean_deg, 1)}",
                      f"{ProcessTable._azimuth(k.azimuth_planned_deg, k.lean_planned_deg)} / "
                      f"{ProcessTable._azimuth(k.azimuth_deg, k.lean_deg)}"]
        return cells

    @staticmethod
    def _azimuth(azimuth_deg: float, lean_deg: float) -> str:
        return ProcessTable._number(azimuth_deg, 0) if lean_deg >= AZIMUTH_LEAN_DEG else MISSING

    @staticmethod
    def _number(v: float, digits: int) -> str:
        """`v` with `digits` decimals (-0 as 0), `MISSING` for NaN."""
        return MISSING if v != v else f"{round(v, digits) + 0.0:.{digits}f}"
