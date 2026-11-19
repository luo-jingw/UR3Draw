"""Pen-tip target sequences in BURGER's painter frame, from an SVG (through BURGER) or a published episode.

The painter frame is the robot-base frame of BURGER's waypoints (`burger.pipeline.svg_trajectory`): canvas centre at
x = 0.515 m, canvas top and drawing height at z = 0.02 m, lift height z = 0.11 m.

Published action layouts:
- `PAINTER_TARGET_8D` (painter-absolute-target-v1, `painter-libero-single-v6`): `[x, y, z, π, 0, 0, 1, end]`; every
  row is a target.
- `MANISKILL_HISTORICAL_7D` (`maniskill/single`): `[x, y, z, π, 0, 0, end]`. The last six rows are not drawing targets:
  row T−6 holds the world-frame TCP position (`action[:3] == state[:3]`), rows T−5 … T−1 are the raise command
  (0, 0, 0.35, π, 0, 0, 1).
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

import numpy as np
from burger.pipeline.svg_trajectory import build_ee_waypoints, read_svg_path_string

from burger_repro.published_dataset import PublishedEpisode

PAINTER_TARGET_DIM: int = 8
MANISKILL_HISTORICAL_DIM: int = 7
MANISKILL_TERMINAL_ROWS: int = 6
# float32, as stored in the published Parquet files
MANISKILL_RAISE_ROW: np.ndarray = np.array([0.0, 0.0, 0.35, np.pi, 0.0, 0.0, 1.0], dtype=np.float32)


class PublishedActionLayout(Enum):
    PAINTER_TARGET_8D = "painter-absolute-target-v1"  # painter-libero-single-v6: every row is a target
    MANISKILL_HISTORICAL_7D = "maniskill-historical-7d"  # maniskill/single: the last 6 rows are hold + raise rows

    @staticmethod
    def for_collection(collection: str) -> "PublishedActionLayout":
        if collection == "painter-libero-single-v6":
            return PublishedActionLayout.PAINTER_TARGET_8D
        if collection == "maniskill/single":
            return PublishedActionLayout.MANISKILL_HISTORICAL_7D
        raise ValueError(f"collection {collection!r} has no pen-tip target layout")


@dataclass(frozen=True)
class TargetSource:
    kind: Literal["svg", "published"]
    path: str  # SVG file or published dataset directory
    episode_index: int  # -1 for an SVG
    trimmed_rows: int  # terminal rows removed from the published actions; 0 for an SVG


@dataclass(frozen=True)
class TargetSequence:
    targets: np.ndarray  # (T, 3) pen-tip targets, BURGER painter frame, m
    language: str
    source: TargetSource


@dataclass(frozen=True)
class SvgWaypointSettings:  # BURGER generate defaults
    max_draw_dist: float = 0.008
    end_lift_z: float = 0.085
    rot_image: bool = True
    scale_mode: Literal["fixed", "max"] = "fixed"


class TargetSequenceFactory:
    def from_svg(self, svg_file: Path, language: str, settings: SvgWaypointSettings) -> TargetSequence:
        targets = build_ee_waypoints(read_svg_path_string(svg_file), settings.max_draw_dist, settings.end_lift_z,
                                     rot_image=settings.rot_image, xy_offset=(0.0, 0.0), scale_mode=settings.scale_mode)
        return TargetSequence(targets=np.asarray(targets, dtype=np.float64), language=language,
                              source=TargetSource(kind="svg", path=str(svg_file), episode_index=-1, trimmed_rows=0))

    def from_published(self, episode: PublishedEpisode, dataset_dir: Path, layout: PublishedActionLayout) -> TargetSequence:
        steps, dim = episode.action.shape
        if layout is PublishedActionLayout.PAINTER_TARGET_8D:
            if dim != PAINTER_TARGET_DIM:
                raise ValueError(f"{dataset_dir} episode {episode.episode_index}: action dim {dim}, "
                                 f"{layout.value} needs {PAINTER_TARGET_DIM}")
            targets = episode.action[:, :3]
            trimmed = 0
        else:
            if dim != MANISKILL_HISTORICAL_DIM:
                raise ValueError(f"{dataset_dir} episode {episode.episode_index}: action dim {dim}, "
                                 f"{layout.value} needs {MANISKILL_HISTORICAL_DIM}")
            if steps <= MANISKILL_TERMINAL_ROWS:
                raise ValueError(f"{dataset_dir} episode {episode.episode_index}: {steps} rows, no drawing rows "
                                 f"before the {MANISKILL_TERMINAL_ROWS} terminal rows")
            hold = steps - MANISKILL_TERMINAL_ROWS
            if not np.array_equal(episode.action[hold, :3], episode.state[hold, :3]):
                raise ValueError(f"{dataset_dir} episode {episode.episode_index}: row T-6 = {hold} is not a hold row "
                                 f"(action xyz {episode.action[hold, :3]}, state xyz {episode.state[hold, :3]})")
            raise_rows = episode.action[hold + 1:].astype(np.float32)
            if not np.all(raise_rows == MANISKILL_RAISE_ROW):
                raise ValueError(f"{dataset_dir} episode {episode.episode_index}: rows T-5..T-1 are not the raise "
                                 f"row {MANISKILL_RAISE_ROW.tolist()}")
            targets = episode.action[:hold, :3]
            trimmed = MANISKILL_TERMINAL_ROWS
        return TargetSequence(targets=np.array(targets, dtype=np.float64), language=episode.task,
                              source=TargetSource(kind="published", path=str(dataset_dir),
                                                  episode_index=episode.episode_index, trimmed_rows=trimmed))
