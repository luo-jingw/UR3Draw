"""Profiles the downloaded BURGER data and writes `configs/burger_region.json`.

Observations (Phase 2):
1. The 10 categories of `painter-real/real_10class_100` and their episode counts in the downloaded
   `painter-libero-single-v6` and `maniskill/single` directories.
2. Features and shapes of every downloaded dataset directory, from `meta/info.json`.
3. Action layouts over every downloaded episode:
   - `painter-libero-single-v6`: dims 3-6 constant at (π, 0, 0, 1) and the end flag (dim 7) on exactly the last 5 rows;
   - `maniskill/single`: the six-row terminal pattern (`TargetSequenceFactory.from_published`), and the hold row's z.
4. `EpisodeProfile` of every target sequence (published episodes through `from_published`, the 132 SVG samples
   through `from_svg`): per-episode CSV and per-category p5 / p50 / p95.
5. The 7-D real actions: per-dimension range, and the offset between the next state's pen-tip position and the
   action target; the same offset for the two simulated collections.
6. The 132 SVG samples against the published episodes: step count against the per-category distribution, and the
   published episodes whose first rows equal the SVG targets after float32 conversion.
7. `configs/burger_region.json` from the SVG samples and the `painter-libero-single-v6` episodes: per source the p0.5 /
   p99.5 of pen-down target xy (z < 0.035); the region is the minimum of the p0.5 and the maximum of the p99.5.

Usage: .venv/bin/python scripts/profile_published.py [--data data/burger_hf] [--out runs/burger/published]
"""

import argparse
import csv
import json
import re
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from burger.pipeline.svg_trajectory import TOUCH_Z_THRESHOLD

from burger_repro.episode_profile import EpisodeProfile, EpisodeProfiler
from burger_repro.published_dataset import PublishedDatasetReader, PublishedEpisode
from burger_repro.target_sequence import (
    MANISKILL_RAISE_ROW,
    MANISKILL_TERMINAL_ROWS,
    PublishedActionLayout,
    SvgWaypointSettings,
    TargetSequence,
    TargetSequenceFactory,
)

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
LIBERO: str = "painter-libero-single-v6"
MANISKILL: str = "maniskill/single"
REAL: str = "painter-real/real_10class_100"
SVG: str = "svg_samples"
REGION_SOURCES: tuple[str, ...] = (SVG, LIBERO)
REGION_PERCENTILES: tuple[float, float] = (0.5, 99.5)
SUMMARY_PERCENTILES: tuple[float, float, float] = (5.0, 50.0, 95.0)
END_SIGNAL_STEPS: int = 5
PAINTER_FIXED_DIMS: np.ndarray = np.array([np.pi, 0.0, 0.0, 1.0], dtype=np.float32)  # action dims 3-6
SEVEN_D_FIXED_DIMS: np.ndarray = np.array([np.pi, 0.0, 0.0], dtype=np.float32)  # action dims 3-5
Z_LEVEL_SUMMARY: int = 5


@dataclass(frozen=True)
class ProfileRow:
    collection: str
    category: str
    episode_index: int  # -1 for an SVG
    trimmed_rows: int
    profile: EpisodeProfile


@dataclass(frozen=True)
class ManiskillTerminal:
    category: str
    episode_index: int
    steps: int
    pattern: bool  # TargetSequenceFactory.from_published accepted the episode
    hold_x: float  # action x of row T-6
    hold_z: float  # action z of row T-6
    hold_max_abs_diff: float  # max |action[T-6, :3] - state[T-6, :3]|, m
    raise_rows_match: bool  # rows T-5..T-1 equal (0, 0, 0.35, π, 0, 0, 1) in float32
    end_last_5: bool
    reason: str  # empty when the pattern is present


@dataclass(frozen=True)
class SvgMatch:
    category: str
    svg_steps: int
    collection: str
    matching_episodes: tuple[int, ...]  # episodes whose first svg_steps targets equal the SVG targets in float32
    extra_rows: tuple[int, ...]  # published rows after the matching prefix, per matching episode


@dataclass(frozen=True)
class RegionJson:  # configs/burger_region.json
    xy_min: tuple[float, float]
    xy_max: tuple[float, float]
    sources: tuple[str, ...]
    episodes: int


class CategoryList:
    """Real task "a backpack" -> category "backpack"; "an alarm clock" -> "alarm_clock"."""

    @staticmethod
    def of_task(task: str) -> str:
        match = re.fullmatch(r"(?:a|an) ([a-z ]+)", task)
        if match is None:
            raise ValueError(f"task {task!r} is not 'a <category>' or 'an <category>'")
        return match.group(1).replace(" ", "_")

    @staticmethod
    def from_tasks(tasks_jsonl: Path) -> list[str]:
        return [CategoryList.of_task(json.loads(line)["task"]) for line in tasks_jsonl.read_text().splitlines()]


class LayoutCheck:
    @staticmethod
    def end_on_last_steps(end: np.ndarray) -> bool:
        expected = np.zeros(len(end), dtype=np.float32)
        expected[-END_SIGNAL_STEPS:] = 1.0
        return bool(np.array_equal(end.astype(np.float32), expected))

    @staticmethod
    def painter_target_8d(episode: PublishedEpisode) -> bool:
        fixed = episode.action[:, 3:7].astype(np.float32)
        return bool(np.all(fixed == PAINTER_FIXED_DIMS)) and LayoutCheck.end_on_last_steps(episode.action[:, 7])

    @staticmethod
    def seven_d_fixed(episode: PublishedEpisode) -> bool:
        return bool(np.all(episode.action[:, 3:6].astype(np.float32) == SEVEN_D_FIXED_DIMS))

    @staticmethod
    def maniskill_terminal(category: str, episode: PublishedEpisode, pattern: bool, reason: str) -> ManiskillTerminal:
        steps = len(episode.action)
        hold = steps - MANISKILL_TERMINAL_ROWS
        return ManiskillTerminal(
            category=category, episode_index=episode.episode_index, steps=steps, pattern=pattern,
            hold_x=float(episode.action[hold, 0]), hold_z=float(episode.action[hold, 2]),
            hold_max_abs_diff=float(np.abs(episode.action[hold, :3] - episode.state[hold, :3]).max()),
            raise_rows_match=bool(np.all(episode.action[hold + 1:].astype(np.float32) == MANISKILL_RAISE_ROW)),
            end_last_5=LayoutCheck.end_on_last_steps(episode.action[:, 6]), reason=reason)


class Percentiles:
    @staticmethod
    def of(values: np.ndarray, qs: tuple[float, ...]) -> list[float]:
        return [float(v) for v in np.percentile(values, qs)]


class TerminalStats:
    @staticmethod
    def z(terminals: list[ManiskillTerminal]) -> dict[str, float]:
        if not terminals:
            return {}
        z = np.array([t.hold_z for t in terminals])
        return dict(episodes=len(z), min=float(z.min()), p5=float(np.percentile(z, 5)), p50=float(np.percentile(z, 50)),
                    p95=float(np.percentile(z, 95)), max=float(z.max()),
                    below_touch_threshold=int((z < TOUCH_Z_THRESHOLD).sum()))


class ProfileTable:
    """Flattens `EpisodeProfile` rows into CSV columns and summarises them per category."""

    def __init__(self) -> None:
        self.rows: list[ProfileRow] = []

    @staticmethod
    def flat(profile: EpisodeProfile) -> dict[str, float]:
        out: dict[str, float] = {}
        for f in fields(EpisodeProfile):
            value = getattr(profile, f.name)
            if f.name == "z_levels":
                continue
            if isinstance(value, tuple):
                for axis, v in zip("xyz", value):
                    out[f"{f.name}_{axis}"] = float(v)
            else:
                out[f.name] = float(value)
        return out

    def write_episodes(self, path: Path) -> None:
        columns = ["collection", "category", "episode_index", "trimmed_rows", *self.flat(self.rows[0].profile), "z_levels"]
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            for r in self.rows:
                writer.writerow([r.collection, r.category, r.episode_index, r.trimmed_rows,
                                 *[f"{v:.6g}" for v in self.flat(r.profile).values()],
                                 ";".join(f"{z:.4f}" for z in r.profile.z_levels)])

    def summary(self, collection: str) -> list[dict[str, object]]:
        out = []
        for category in sorted({r.category for r in self.rows if r.collection == collection}):
            rows = [r for r in self.rows if r.collection == collection and r.category == category]
            flat = [self.flat(r.profile) for r in rows]
            entry: dict[str, object] = dict(collection=collection, category=category, episodes=len(rows))
            for key in flat[0]:
                entry[key] = Percentiles.of(np.array([f[key] for f in flat]), SUMMARY_PERCENTILES)
            levels: dict[float, int] = {}
            for r in rows:
                for z in r.profile.z_levels:
                    levels[z] = levels.get(z, 0) + 1
            entry["z_levels_episodes"] = sorted(levels.items(), key=lambda kv: (-kv[1], kv[0]))[:Z_LEVEL_SUMMARY]
            out.append(entry)
        return out


class TargetOffset:
    """Offset between the next state's pen-tip xyz and the action target xyz, over rows t with a next state."""

    @staticmethod
    def rows(episode: PublishedEpisode, steps: int) -> np.ndarray:
        return episode.state[1:steps, :3] - episode.action[:steps - 1, :3]

    @staticmethod
    def summary(offsets: np.ndarray) -> dict[str, object]:
        median = np.median(offsets, axis=0)
        residual_xy = np.linalg.norm(offsets[:, :2] - median[:2], axis=1)
        return dict(rows=len(offsets), p5=np.percentile(offsets, 5, axis=0).tolist(),
                    p50=median.tolist(), p95=np.percentile(offsets, 95, axis=0).tolist(),
                    residual_xy_p50=float(np.percentile(residual_xy, 50)),
                    residual_xy_p95=float(np.percentile(residual_xy, 95)))


class RealActionProfile:
    """Per-dimension statistics of the 7-D real actions and their relation to the state."""

    @staticmethod
    def measure(episodes: list[PublishedEpisode]) -> dict[str, object]:
        action = np.concatenate([e.action for e in episodes])
        state = np.concatenate([e.state for e in episodes])
        offsets = np.concatenate([TargetOffset.rows(e, len(e.action)) for e in episodes])
        next_z = np.concatenate([e.state[1:, 2] for e in episodes])
        target_z = np.concatenate([e.action[:-1, 2] for e in episodes])
        below = target_z < TOUCH_Z_THRESHOLD
        per_dim = [dict(dim=d, min=float(action[:, d].min()), p0_5=float(np.percentile(action[:, d], 0.5)),
                        p50=float(np.percentile(action[:, d], 50)), p99_5=float(np.percentile(action[:, d], 99.5)),
                        max=float(action[:, d].max()), unique=int(len(np.unique(action[:, d]))))
                   for d in range(action.shape[1])]
        return dict(
            episodes=len(episodes), rows=len(action), action_dims=per_dim,
            fixed_dims_3_5=sum(LayoutCheck.seven_d_fixed(e) for e in episodes),
            end_last_5=sum(LayoutCheck.end_on_last_steps(e.action[:, 6]) for e in episodes),
            state_dims=[dict(dim=d, p0_5=float(np.percentile(state[:, d], 0.5)), p50=float(np.percentile(state[:, d], 50)),
                             p99_5=float(np.percentile(state[:, d], 99.5))) for d in range(state.shape[1])],
            next_state_minus_target=TargetOffset.summary(offsets),
            pen_down_rows=dict(rows=int(below.sum()),
                               target_z=Percentiles.of(target_z[below], (0.5, 5.0, 50.0, 95.0)),
                               next_state_z=Percentiles.of(next_z[below], (0.5, 5.0, 50.0, 95.0))),
        )


class SvgPrefixMatch:
    @staticmethod
    def find(svg: TargetSequence, episodes: list[PublishedEpisode]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        reference = svg.targets.astype(np.float32)
        n = len(reference)
        matches = [e for e in episodes
                   if len(e.action) >= n and np.array_equal(e.action[:n, :3].astype(np.float32), reference)]
        return tuple(e.episode_index for e in matches), tuple(len(e.action) - n for e in matches)


class RegionSource:
    @staticmethod
    def pen_down_xy(sequence: TargetSequence) -> np.ndarray:
        return sequence.targets[sequence.targets[:, 2] < TOUCH_Z_THRESHOLD, :2]

    @staticmethod
    def percentiles(xy: np.ndarray) -> dict[str, object]:
        low, high = REGION_PERCENTILES
        return dict(pen_down_targets=len(xy), p0_5=np.percentile(xy, low, axis=0).tolist(),
                    p99_5=np.percentile(xy, high, axis=0).tolist(), min=xy.min(axis=0).tolist(),
                    max=xy.max(axis=0).tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=REPOSITORY_ROOT / "data/burger_hf")
    parser.add_argument("--out", type=Path, default=REPOSITORY_ROOT / "runs/burger/published")
    parser.add_argument("--region", type=Path, default=REPOSITORY_ROOT / "configs/burger_region.json")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    factory = TargetSequenceFactory()
    profiler = EpisodeProfiler()
    table = ProfileTable()
    region_xy: dict[str, list[np.ndarray]] = {SVG: [], LIBERO: [], MANISKILL: []}
    sequence_count: dict[str, int] = {SVG: 0, LIBERO: 0, MANISKILL: 0}

    # 1. Categories and presence.
    categories = CategoryList.from_tasks(args.data / REAL / "meta/tasks.jsonl")
    real_reader = PublishedDatasetReader(args.data / REAL, REAL, REAL.split("/")[1])
    real_episodes = [real_reader.load(i) for i in real_reader.episode_indices()]
    presence = []
    readers: dict[tuple[str, str], PublishedDatasetReader] = {}
    for category in categories:
        row: dict[str, object] = dict(category=category,
                                      real_episodes=sum(CategoryList.of_task(e.task) == category for e in real_episodes))
        for collection in (LIBERO, MANISKILL):
            directory = args.data / collection / category
            readers[(collection, category)] = PublishedDatasetReader(directory, collection, category)
            row[collection] = len(readers[(collection, category)].episode_indices())
        presence.append(row)

    # 2. Features.
    features = []
    for directory in [args.data / REAL, *[args.data / c / k for c in (LIBERO, MANISKILL) for k in categories]]:
        info = json.loads((directory / "meta/info.json").read_text())
        features.append(dict(directory=str(directory.relative_to(args.data)), codebase_version=info["codebase_version"],
                             robot_type=info["robot_type"], fps=info["fps"], total_episodes=info["total_episodes"],
                             total_frames=info["total_frames"],
                             features={k: [v["dtype"], v["shape"]] for k, v in info["features"].items()}))

    # 3-4. Published episodes: layouts, target sequences, profiles.
    libero_layout = dict(episodes=0, painter_target_8d=0, failing=[])
    terminals: list[ManiskillTerminal] = []
    offsets: dict[str, list[np.ndarray]] = {LIBERO: [], MANISKILL: []}
    published: dict[tuple[str, str], list[PublishedEpisode]] = {}
    for (collection, category), reader in readers.items():
        layout = PublishedActionLayout.for_collection(collection)
        episodes = [reader.load(i) for i in reader.episode_indices()]
        published[(collection, category)] = episodes
        for episode in episodes:
            if collection == LIBERO:
                libero_layout["episodes"] += 1
                if LayoutCheck.painter_target_8d(episode):
                    libero_layout["painter_target_8d"] += 1
                else:
                    libero_layout["failing"].append([category, episode.episode_index])
            try:
                sequence = factory.from_published(episode, args.data / collection / category, layout)
            except ValueError as error:
                if collection != MANISKILL:
                    raise
                terminals.append(LayoutCheck.maniskill_terminal(category, episode, False, str(error)))
                continue
            if collection == MANISKILL:
                terminals.append(LayoutCheck.maniskill_terminal(category, episode, True, ""))
            offsets[collection].append(TargetOffset.rows(episode, len(sequence.targets)))
            table.rows.append(ProfileRow(collection, category, episode.episode_index, sequence.source.trimmed_rows,
                                         profiler.profile(sequence)))
            region_xy[collection].append(RegionSource.pen_down_xy(sequence))
            sequence_count[collection] += 1

    # 4. SVG samples.
    svg_files = sorted((args.data / SVG / "single").glob("*/*.svg"))
    svg_sequences: dict[str, TargetSequence] = {}
    for svg_file in svg_files:
        category = svg_file.parent.name
        sequence = factory.from_svg(svg_file, f"draw a {category.replace('_', ' ')}", SvgWaypointSettings())
        svg_sequences[category] = sequence
        table.rows.append(ProfileRow(SVG, category, -1, 0, profiler.profile(sequence)))
        region_xy[SVG].append(RegionSource.pen_down_xy(sequence))
        sequence_count[SVG] += 1

    # 5. Real actions.
    real = RealActionProfile.measure(real_episodes)
    target_offsets = {c: TargetOffset.summary(np.concatenate(v)) for c, v in offsets.items()}

    # 6. SVG samples against published episodes.
    matches = []
    for category in categories:
        for collection in (LIBERO, MANISKILL):
            found, extra = SvgPrefixMatch.find(svg_sequences[category], published[(collection, category)])
            matches.append(SvgMatch(category, len(svg_sequences[category].targets), collection, found, extra))
    manifest = json.loads((args.data / MANISKILL / "manifest.json").read_text())
    maniskill_mean_trimmed = {d["path"].split("/")[-1]: d["frames"] / d["episodes"] - MANISKILL_TERMINAL_ROWS
                              for d in manifest["datasets"]}
    svg_vs_manifest = [dict(category=c, svg_steps=len(s.targets), maniskill_mean_trimmed_steps=maniskill_mean_trimmed[c],
                            ratio=len(s.targets) / maniskill_mean_trimmed[c]) for c, s in svg_sequences.items()]

    # 7. Region.
    sources = {c: RegionSource.percentiles(np.concatenate(v)) for c, v in region_xy.items()}
    for c in sources:
        sources[c]["sequences"] = sequence_count[c]
    region = RegionJson(
        xy_min=tuple(float(v) for v in np.min([sources[c]["p0_5"] for c in REGION_SOURCES], axis=0)),
        xy_max=tuple(float(v) for v in np.max([sources[c]["p99_5"] for c in REGION_SOURCES], axis=0)),
        sources=REGION_SOURCES, episodes=sum(sequence_count[c] for c in REGION_SOURCES))
    args.region.write_text(json.dumps(asdict(region), indent=2) + "\n")

    # Outputs.
    table.write_episodes(args.out / "profile_episodes.csv")
    with_pattern = [t for t in terminals if t.pattern]
    without_pattern = [t for t in terminals if not t.pattern]
    report = dict(
        categories=categories, presence=presence, features=features,
        libero_layout=libero_layout,
        maniskill_terminal=dict(
            episodes=len(terminals), pattern=len(with_pattern), without_pattern=len(without_pattern),
            end_last_5=sum(t.end_last_5 for t in terminals),
            raise_rows_match=dict(pattern=sum(t.raise_rows_match for t in with_pattern),
                                  without_pattern=sum(t.raise_rows_match for t in without_pattern)),
            without_pattern_by_category={c: sum(t.category == c for t in without_pattern) for c in categories},
            hold_max_abs_diff_without_pattern=Percentiles.of(np.array([t.hold_max_abs_diff for t in without_pattern]),
                                                             (0.0, 50.0, 100.0)) if without_pattern else [],
            hold_z_pattern=TerminalStats.z(with_pattern), hold_z_without_pattern=TerminalStats.z(without_pattern),
            hold_x_all=Percentiles.of(np.array([t.hold_x for t in terminals]), (0.0, 5.0, 50.0, 95.0, 100.0))),
        profile_summary={c: table.summary(c) for c in (LIBERO, MANISKILL, SVG)},
        real_actions=real, next_state_minus_target=target_offsets,
        svg_prefix_matches=[asdict(m) for m in matches], svg_vs_maniskill_manifest=svg_vs_manifest,
        region_sources=sources, region=asdict(region), wall_s=round(time.time() - t0, 1))
    (args.out / "profile_published.json").write_text(json.dumps(report, indent=1) + "\n")
    with (args.out / "maniskill_terminal.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([f.name for f in fields(ManiskillTerminal)])
        for t in terminals:
            writer.writerow([getattr(t, f.name) for f in fields(ManiskillTerminal)])
    print(json.dumps(dict(region=asdict(region), maniskill_pattern=report["maniskill_terminal"]["pattern"],
                          maniskill_episodes=len(terminals), libero_layout_ok=libero_layout["painter_target_8d"],
                          libero_episodes=libero_layout["episodes"], wall_s=report["wall_s"]), indent=1))


if __name__ == "__main__":
    main()
