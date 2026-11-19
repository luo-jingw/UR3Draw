"""Reads episodes of one published BURGER LeRobot v2.1 directory.

A directory holds `meta/info.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl` and
`data/chunk-*/episode_*.parquet`. Only the numeric columns are read; videos are not decoded.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

CODEBASE_VERSION: str = "v2.1"
STATE_KEY: str = "observation.state"
ACTION_KEY: str = "action"
STATE_DIM: int = 8


@dataclass(frozen=True)
class PublishedEpisode:
    collection: str  # "painter-libero-single-v6" | "maniskill/single" | "painter-real/<subset>"
    category: str  # directory name: the object category, or the subset for painter-real
    episode_index: int
    task: str
    fps: int
    state: np.ndarray  # (T, 8) float64
    action: np.ndarray  # (T, A) float64


class PublishedDatasetReader:
    def __init__(self, dataset_dir: Path, collection: str, category: str) -> None:
        self._dir = dataset_dir
        self._collection = collection
        self._category = category
        info = json.loads((dataset_dir / "meta/info.json").read_text())
        if info["codebase_version"] != CODEBASE_VERSION:
            raise ValueError(f"{dataset_dir}: codebase_version {info['codebase_version']}, expected {CODEBASE_VERSION}")
        state_shape = info["features"][STATE_KEY]["shape"]
        if state_shape != [STATE_DIM]:
            raise ValueError(f"{dataset_dir}: {STATE_KEY} shape {state_shape}, expected [{STATE_DIM}]")
        (self._action_dim,) = info["features"][ACTION_KEY]["shape"]
        self._fps = int(info["fps"])
        self._data_path = str(info["data_path"])
        self._chunks_size = int(info["chunks_size"])
        self._tasks: dict[int, str] = {}
        for line in (dataset_dir / "meta/tasks.jsonl").read_text().splitlines():
            row = json.loads(line)
            self._tasks[int(row["task_index"])] = str(row["task"])
        self._lengths: dict[int, int] = {}
        for line in (dataset_dir / "meta/episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            self._lengths[int(row["episode_index"])] = int(row["length"])
        if len(self._lengths) != int(info["total_episodes"]):
            raise ValueError(f"{dataset_dir}: {len(self._lengths)} episodes listed, info declares {info['total_episodes']}")

    def episode_indices(self) -> list[int]:
        return sorted(self._lengths)

    def load(self, episode_index: int) -> PublishedEpisode:
        length = self._lengths[episode_index]
        path = self._dir / self._data_path.format(episode_chunk=episode_index // self._chunks_size,
                                                  episode_index=episode_index)
        table = pq.read_table(path, columns=[STATE_KEY, ACTION_KEY, "frame_index", "episode_index", "task_index"])
        state = np.asarray(table.column(STATE_KEY).to_pylist(), dtype=np.float64)
        action = np.asarray(table.column(ACTION_KEY).to_pylist(), dtype=np.float64)
        frame_index = table.column("frame_index").to_numpy()
        episode_column = table.column("episode_index").to_numpy()
        task_indices = np.unique(table.column("task_index").to_numpy())
        if state.shape != (length, STATE_DIM) or action.shape != (length, self._action_dim):
            raise ValueError(f"{path}: state {state.shape}, action {action.shape}; episodes.jsonl length {length}, "
                             f"action dim {self._action_dim}")
        if not np.array_equal(frame_index, np.arange(length)) or np.any(episode_column != episode_index):
            raise ValueError(f"{path}: frame_index or episode_index columns are not contiguous for episode {episode_index}")
        if len(task_indices) != 1:
            raise ValueError(f"{path}: task_index takes {len(task_indices)} values")
        return PublishedEpisode(collection=self._collection, category=self._category, episode_index=episode_index,
                                task=self._tasks[int(task_indices[0])], fps=self._fps, state=state, action=action)
