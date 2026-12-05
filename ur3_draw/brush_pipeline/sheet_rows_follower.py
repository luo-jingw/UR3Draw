"""Saved glyph rows followed open loop on the sheet, slowed down so the servos keep up.

`SheetRowsFollower(writer, stretch)`:
- `writer` (`SheetWriter`) runs each commanded row: IK, the scene's servos, the run's video frames;
- `stretch`: the rows are resampled to `stretch` steps per saved step (linear in every axis), so the arm writes the
  same path `stretch` times slower.

`write(frame, rows)`: the glyph's rows (T, 6, canvas mm: x, y, depth, twist, lean) on the paper as `frame`
(`GlyphFrame`: the estimated paper pose and the calibrated paper top) places them: transit to the first row,
`SETTLE` rows held there, then one resampled row per step. Returns the poses the controller read from the joints (the
tool-tip site and its orientation mapped to the canvas row by `frame.row`). Nothing is read from the simulated brush,
the ink raster or the true paper pose.
"""

import numpy as np

from ur3_draw.brush_pipeline.glyph_frame import GlyphFrame
from ur3_draw.brush_pipeline.sheet_writer import SheetWriter

SETTLE: int = 10  # rows held at the first row


class SheetRowsFollower:
    def __init__(self, writer: SheetWriter, stretch: int) -> None:
        self.writer = writer
        self.stretch = stretch

    def resample(self, rows: np.ndarray) -> np.ndarray:
        steps = np.arange(len(rows))
        at = np.linspace(0, len(rows) - 1, self.stretch * (len(rows) - 1) + 1)
        return np.stack([np.interp(at, steps, rows[:, c]) for c in range(rows.shape[1])], axis=1)

    def write(self, frame: GlyphFrame, rows: np.ndarray) -> np.ndarray:
        commands = self.resample(rows)
        first_tip, first_orientation = frame.tip(commands[0]), frame.orientation(commands[0])
        self.writer.transit(first_tip, first_orientation)
        self.writer.run(np.repeat(first_tip[None], SETTLE, axis=0), [first_orientation] * SETTLE)
        poses = []
        for command in commands[1:]:
            self.writer.run(frame.tip(command)[None], [frame.orientation(command)])
            poses.append(frame.row(self.writer.tip(), self.writer.rig.env.tool_orientation()))
        return np.array(poses)
