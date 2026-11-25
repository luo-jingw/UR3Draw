"""A stroke-program episode on the arm: the rows the arm was commanded and what it executed, as `program_glyphs.py arm`
writes them (`docs/ur3_brush.md` -> Stroke programs, Runtime -> Episode outputs).

`ProgramEpisode.load(path, group)` reads an episode group (`episodes/ep_<k>`) of a canonical file;
`ProgramEpisode.of(obs, arrays, program_text)` takes the same data from an episode in memory (`Episode.obs`,
`Episode.arrays` and the program's JSON text). Rows t = 0 ... T - 1:
- commanded: `targets_world` (`arrays/targets_world`, the tip-site targets), `depth_planned`
  (`arrays/press_depth_planned`), `yaw_planned` (`arrays/yaw_planned`, absolute rad), `lean_planned` and
  `azimuth_planned` (`arrays/lean_planned`, `arrays/lean_azimuth_planned`; zeros for an episode without a lean),
  `stroke_index` (`arrays/stroke_index`);
- executed: `tip_world` (`obs/pen_tip_world`, row t the tool tip before step t), the pose given to the ink after each
  step `yaw`, `lean`, `azimuth` (`arrays/yaw`, `arrays/lean`, `arrays/lean_azimuth`; zeros for the lean of an episode
  without one), `press_depth` (`arrays/press_depth`) and the final ink `paper_mask`.
`ink_inputs()` gives the inputs of `InkTracer.trace` that rebuild the episode's ink (`draw_metrics/ink_trace.py`):
rows 0 ... T - 2 with the tip after each step, `obs/pen_tip_world[t + 1]`, and the pose of step t.
`groups(path)` lists a file's episode groups in index order, `program_of(path, group)` reads one episode's program and
`brush_record(path)` the file's brush record (`generation` attribute) without the arrays.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from ur3_draw.brush_planning.stroke_program import GlyphProgram


@dataclass(frozen=True)
class ProgramEpisode:
    program: GlyphProgram
    program_text: str
    targets_world: np.ndarray  # (T, 3) world m, commanded tip-site targets
    depth_planned: np.ndarray  # (T,) m
    yaw_planned: np.ndarray  # (T,) rad, absolute
    lean_planned: np.ndarray  # (T,) rad
    azimuth_planned: np.ndarray  # (T,) rad
    stroke_index: np.ndarray  # (T,) int
    tip_world: np.ndarray  # (T, 3) world m, tool tip before each step
    yaw: np.ndarray  # (T,) rad, tool yaw after each step as given to the ink
    lean: np.ndarray  # (T,) rad
    azimuth: np.ndarray  # (T,) rad
    press_depth: np.ndarray  # (T,) m, after each step
    paper_mask: np.ndarray  # (H, W) uint8

    @staticmethod
    def of(obs: dict[str, np.ndarray], arrays: dict[str, np.ndarray], program_text: str) -> "ProgramEpisode":
        rows = len(arrays["targets_world"])
        leaned = "lean" in arrays
        zeros = np.zeros(rows)
        return ProgramEpisode(
            program=GlyphProgram.loads(program_text), program_text=program_text,
            targets_world=np.asarray(arrays["targets_world"], dtype=float),
            depth_planned=np.asarray(arrays["press_depth_planned"], dtype=float),
            yaw_planned=np.asarray(arrays["yaw_planned"], dtype=float),
            lean_planned=np.asarray(arrays["lean_planned"], dtype=float) if leaned else zeros,
            azimuth_planned=np.asarray(arrays["lean_azimuth_planned"], dtype=float) if leaned else zeros,
            stroke_index=np.asarray(arrays["stroke_index"], dtype=np.int64),
            tip_world=np.asarray(obs["pen_tip_world"], dtype=float), yaw=np.asarray(arrays["yaw"], dtype=float),
            lean=np.asarray(arrays["lean"], dtype=float) if leaned else zeros,
            azimuth=np.asarray(arrays["lean_azimuth"], dtype=float) if leaned else zeros,
            press_depth=np.asarray(arrays["press_depth"], dtype=float),
            paper_mask=np.asarray(arrays["paper_mask"], dtype=np.uint8))

    @staticmethod
    def load(path: Path, group: str) -> "ProgramEpisode":
        with h5py.File(path, "r") as f:
            g = f["episodes"][group]
            names = ("targets_world", "press_depth_planned", "yaw_planned", "stroke_index", "yaw", "press_depth",
                     "paper_mask", "lean_planned", "lean_azimuth_planned", "lean", "lean_azimuth")
            arrays = {name: g["arrays"][name][()] for name in names if name in g["arrays"]}
            obs = dict(pen_tip_world=g["obs/pen_tip_world"][()])
            text = g.attrs["program"]
            return ProgramEpisode.of(obs, arrays, text if isinstance(text, str) else text.decode("utf-8"))

    @staticmethod
    def program_of(path: Path, group: str) -> GlyphProgram:
        """The program of one episode group, read from its `program` attribute alone."""
        with h5py.File(path, "r") as f:
            text = f["episodes"][group].attrs["program"]
            return GlyphProgram.loads(text if isinstance(text, str) else text.decode("utf-8"))

    @staticmethod
    def brush_record(path: Path) -> dict[str, object]:
        """The brush record of a canonical file (`generation` attribute, `UR3CanonicalOutput.brush_record`)."""
        with h5py.File(path, "r") as f:
            return json.loads(f.attrs["generation"])["brush"]

    @staticmethod
    def groups(path: Path) -> list[str]:
        """The episode groups of a canonical file in index order (`ep_<k>`)."""
        with h5py.File(path, "r") as f:
            return sorted(f["episodes"], key=lambda name: int(name.split("_")[1]))

    def rows(self) -> int:
        return len(self.targets_world)

    def leaned(self) -> bool:
        return bool(np.any(self.lean_planned > 0.0))

    def ink_inputs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """(tips (T - 1, 3) world m, yaw (T - 1,), lean, azimuth (T - 1,) or None for an episode without a lean)."""
        if self.leaned():
            return self.tip_world[1:], self.yaw[:-1], self.lean[:-1], self.azimuth[:-1]
        return self.tip_world[1:], self.yaw[:-1], None, None
