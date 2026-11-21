"""Renders a named set of seeded still lifes, writes it with `TargetSet`, and reports tone, determinism and line maps.

Usage (repository root):
  MUJOCO_GL=egl PYTHONPATH=<repository> .venv/bin/python scripts/render_targets.py [--name still_life_v1]
      [--count 24] [--first-seed 0] [--root data/sketch_targets] [--out runs/sketch/phase2]

Steps:
1. renders seeds first-seed ... first-seed + count - 1 with the default `StillLifeSettings`; the time of each image is
   the wall time of `StillLifeRenderer.render` (scene draw, spec compile, GL context, render, read-back, tone curve);
2. renders every seed a second time in the same process and compares the checksums and the float32 darkness;
3. saves the set with `TargetSet` when `<root>/<name>/` does not exist; when it exists, nothing is written and the
   stored checksums are compared with the rendered ones; then loads the set and measures the largest absolute
   darkness difference between loaded and rendered targets (the uint8 quantisation);
4. tone: share of pixels per darkness band `TONE_BANDS` and mean darkness, per target and over the set;
5. line maps at every `LINE_SETTINGS` entry: mask pixels, skeleton pixels, skeleton components, components of fewer
   than `SHORT_COMPONENT_PX` pixels, end points (one 8-neighbour) and junction pixels (three or more), and time.

Writes into --out:
  summary.json          settings, per-target records and set statistics;
  tables.txt            the same as text tables;
  contact_sheet.png     every target as lightness (255 - stored darkness), with name, primitives and mean darkness;
  tone_bands.png        per target a bar of its band shares, darkest band right;
  line_maps_<setting>.png   sheet of the overlays of one setting;
  line_maps/<name>.png  full resolution: target | overlay per setting. Overlays show the target lightened to half
                        contrast, the mask in light red and the skeleton in blue.
All values are observations; nothing is asserted.
"""

import argparse
import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from sketch_targets import (LineMap, LineMapResult, LineMapSettings, StillLifeRenderer, StillLifeSettings,
                            TargetImage, TargetSet)

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
TONE_BANDS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)   # band k: [edge k, edge k + 1), the last includes 1
LINE_SETTINGS: dict[str, LineMapSettings] = {
    "fine": LineMapSettings(sigma_px=1.0, k=1.6, tau=1.0, epsilon=-0.01, min_component_px=20),
    "coarse": LineMapSettings(sigma_px=2.0, k=1.6, tau=1.0, epsilon=-0.02, min_component_px=60),
}
SHORT_COMPONENT_PX: int = 30
PRIMITIVE_LABELS: dict[str, str] = dict(sphere="Sp", box="Bx", cylinder="Cy", capsule="Ca", ellipsoid="El")
SHEET_COLUMNS: int = 6
TILE_PX: int = 256
LABEL_PX: int = 22
LABEL_FONT: Path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
MASK_RGB: tuple[int, int, int] = (255, 150, 150)
SKELETON_RGB: tuple[int, int, int] = (0, 0, 220)
EIGHT_CONNECTED: np.ndarray = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class LineStats:
    mask_px: int
    skeleton_px: int
    skeleton_components: int
    short_components: int      # skeleton components of fewer than SHORT_COMPONENT_PX pixels
    end_points: int            # skeleton pixels with one 8-neighbour
    junction_px: int           # skeleton pixels with three or more 8-neighbours
    seconds: float


@dataclass(frozen=True)
class TargetRecord:
    name: str
    seed: int
    primitives: list[str]
    render_s: float
    rerender_s: float
    checksum: str
    rerender_checksum_equal: bool
    rerender_float_equal: bool
    stored_checksum_equal: bool
    load_max_abs_diff: float
    bands: list[float]
    mean_darkness: float
    lines: dict[str, LineStats]


class ToneBands:
    @staticmethod
    def shares(darkness: np.ndarray) -> list[float]:
        edges = np.asarray(TONE_BANDS)
        index = np.clip(np.searchsorted(edges, darkness.ravel(), side="right") - 1, 0, len(edges) - 2)
        counts = np.bincount(index, minlength=len(edges) - 1)
        return [float(c) / darkness.size for c in counts]


class SkeletonStats:
    @staticmethod
    def measure(result: LineMapResult, seconds: float) -> LineStats:
        skeleton = result.skeleton
        neighbours = ndimage.convolve(skeleton.astype(np.int32), EIGHT_CONNECTED.astype(np.int32),
                                      mode="constant") - skeleton.astype(np.int32)
        labels, count = ndimage.label(skeleton, structure=EIGHT_CONNECTED)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        return LineStats(mask_px=int(result.mask.sum()), skeleton_px=int(skeleton.sum()), skeleton_components=count,
                         short_components=int((sizes < SHORT_COMPONENT_PX).sum()),
                         end_points=int((skeleton & (neighbours == 1)).sum()),
                         junction_px=int((skeleton & (neighbours >= 3)).sum()), seconds=seconds)


class Figures:
    def __init__(self) -> None:
        self.font = ImageFont.truetype(str(LABEL_FONT), 14, index=2)

    @staticmethod
    def lightness(target: TargetImage) -> np.ndarray:
        """(H, W) uint8, 255 - stored darkness."""
        return 255 - target.darkness_uint8()

    @staticmethod
    def overlay(target: TargetImage, result: LineMapResult) -> np.ndarray:
        """(H, W, 3) uint8: target at half contrast, mask light red, skeleton blue."""
        base = (0.5 * Figures.lightness(target).astype(np.float64) + 127.5).astype(np.uint8)
        rgb = np.repeat(base[:, :, None], 3, axis=2)
        rgb[result.mask] = MASK_RGB
        rgb[result.skeleton] = SKELETON_RGB
        return rgb

    def sheet(self, tiles: list[np.ndarray], labels: list[str], tile_px: int) -> Image.Image:
        rows = (len(tiles) + SHEET_COLUMNS - 1) // SHEET_COLUMNS
        sheet = Image.new("RGB", (SHEET_COLUMNS * tile_px, rows * (tile_px + LABEL_PX)), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        for k, (tile, label) in enumerate(zip(tiles, labels)):
            x, y = (k % SHEET_COLUMNS) * tile_px, (k // SHEET_COLUMNS) * (tile_px + LABEL_PX)
            image = Image.fromarray(tile)
            if image.size != (tile_px, tile_px):
                image = image.resize((tile_px, tile_px), Image.Resampling.LANCZOS)
            sheet.paste(image.convert("RGB"), (x, y + LABEL_PX))
            draw.text((x + 4, y + 2), label, fill=(20, 20, 20), font=self.font)
        return sheet

    def tone_bars(self, names: list[str], shares: list[list[float]]) -> Image.Image:
        bar_px, row_px, name_px = 700, 24, 120
        image = Image.new("RGB", (name_px + bar_px + 10, row_px * (len(names) + 1) + 10), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        bands = len(TONE_BANDS) - 1
        for i, (name, row) in enumerate(zip(names, shares)):
            y = 5 + i * row_px
            draw.text((4, y + 3), name, fill=(20, 20, 20), font=self.font)
            x = float(name_px)
            for k, share in enumerate(row):
                grey = int(round(255 * (1.0 - (k + 0.5) / bands)))
                width = share * bar_px
                draw.rectangle([int(x), y + 2, int(x + width), y + row_px - 3], fill=(grey, grey, grey),
                               outline=(120, 120, 120))
                if width > 34:
                    draw.text((int(x) + 4, y + 3), f"{100 * share:.0f}%", fill=(200, 0, 0), font=self.font)
                x += width
        return image


class Report:
    def __init__(self, name: str, seeds: list[int], root: Path, out: Path) -> None:
        self.name, self.seeds, self.root, self.out = name, seeds, root, out
        self.settings = StillLifeSettings()
        self.renderer = StillLifeRenderer(self.settings)
        self.figures = Figures()

    def run(self) -> None:
        targets, times = self._render()
        second, second_times = self._render()
        target_set = TargetSet(self.root)
        wrote = not target_set.directory(self.name).exists()
        if wrote:
            target_set.save(self.name, targets)
        stored = json.loads((target_set.directory(self.name) / "targets.json").read_text())
        stored_checksums = {r["name"]: r["sha256"] for r in stored["targets"]}
        loaded = {t.name: t for t in target_set.load(self.name)}
        records = []
        line_results: dict[str, list[LineMapResult]] = {k: [] for k in LINE_SETTINGS}
        for seed, target, again, t1, t2 in zip(self.seeds, targets, second, times, second_times):
            lines = {}
            for key, settings in LINE_SETTINGS.items():
                start = time.perf_counter()
                result = LineMap(settings).compute(target)
                lines[key] = SkeletonStats.measure(result, time.perf_counter() - start)
                line_results[key].append(result)
            diff = np.abs(loaded[target.name].darkness.astype(np.float64) - target.darkness.astype(np.float64))
            records.append(TargetRecord(
                name=target.name, seed=seed, primitives=[o.primitive for o in self.renderer.compose(seed).objects],
                render_s=t1, rerender_s=t2, checksum=target.checksum(),
                rerender_checksum_equal=target.checksum() == again.checksum(),
                rerender_float_equal=bool(np.array_equal(target.darkness, again.darkness)),
                stored_checksum_equal=stored_checksums.get(target.name) == target.checksum(),
                load_max_abs_diff=float(diff.max()), bands=ToneBands.shares(target.darkness),
                mean_darkness=float(target.darkness.mean()), lines=lines))
        self._figures(targets, records, line_results)
        summary = self._summary(records, wrote)
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        tables = self._tables(records, summary)
        (self.out / "tables.txt").write_text(tables)
        print(tables)

    def _render(self) -> tuple[list[TargetImage], list[float]]:
        targets, times = [], []
        for seed in self.seeds:
            start = time.perf_counter()
            targets.append(self.renderer.render(seed))
            times.append(time.perf_counter() - start)
        return targets, times

    def _figures(self, targets: list[TargetImage], records: list[TargetRecord],
                 line_results: dict[str, list[LineMapResult]]) -> None:
        labels = [f"{r.name}  {' '.join(PRIMITIVE_LABELS[p] for p in r.primitives)}  mean {r.mean_darkness:.2f}"
                  for r in records]
        sheet = self.figures.sheet([Figures.lightness(t) for t in targets], labels, TILE_PX)
        sheet.save(self.out / "contact_sheet.png")
        names = [r.name for r in records] + ["all"]
        all_bands = list(np.mean([r.bands for r in records], axis=0))
        self.figures.tone_bars(names, [r.bands for r in records] + [all_bands]).save(self.out / "tone_bands.png")
        (self.out / "line_maps").mkdir(exist_ok=True)
        for key, results in line_results.items():
            overlays = [Figures.overlay(t, r) for t, r in zip(targets, results)]
            line_labels = [f"{rec.name}  skeleton {rec.lines[key].skeleton_px} px" for rec in records]
            size = targets[0].shape[0]
            self.figures.sheet(overlays, line_labels, size).save(self.out / f"line_maps_{key}.png")
        for k, target in enumerate(targets):
            light = np.repeat(Figures.lightness(target)[:, :, None], 3, axis=2)
            panels = [light] + [Figures.overlay(target, line_results[key][k]) for key in LINE_SETTINGS]
            gap = np.full((light.shape[0], 6, 3), 255, dtype=np.uint8)
            row = np.concatenate([p for panel in panels for p in (panel, gap)][:-1], axis=1)
            Image.fromarray(row).save(self.out / "line_maps" / f"{target.name}.png")

    def _summary(self, records: list[TargetRecord], wrote: bool) -> dict[str, object]:
        render = np.array([r.render_s for r in records])
        rerender = np.array([r.rerender_s for r in records])
        lines = {}
        for key in LINE_SETTINGS:
            skeleton = np.array([r.lines[key].skeleton_px for r in records])
            lines[key] = dict(settings=dataclasses.asdict(LINE_SETTINGS[key]), skeleton_px_mean=float(skeleton.mean()),
                              skeleton_px_min=int(skeleton.min()), skeleton_px_max=int(skeleton.max()),
                              short_components_total=int(sum(r.lines[key].short_components for r in records)),
                              seconds_mean=float(np.mean([r.lines[key].seconds for r in records])))
        return dict(
            name=self.name, set_directory=str(TargetSet(self.root).directory(self.name)), wrote_set=wrote,
            settings=dataclasses.asdict(self.settings), tone_bands=list(TONE_BANDS),
            bands_mean=list(np.mean([r.bands for r in records], axis=0)),
            mean_darkness_mean=float(np.mean([r.mean_darkness for r in records])),
            render_s=dict(first=float(render[0]), median=float(np.median(render)), min=float(render.min()),
                          max=float(render.max()), rerender_median=float(np.median(rerender))),
            rerender_checksum_equal=int(sum(r.rerender_checksum_equal for r in records)),
            rerender_float_equal=int(sum(r.rerender_float_equal for r in records)),
            stored_checksum_equal=int(sum(r.stored_checksum_equal for r in records)),
            load_max_abs_diff=float(max(r.load_max_abs_diff for r in records)), count=len(records),
            short_component_px=SHORT_COMPONENT_PX, lines=lines, targets=[dataclasses.asdict(r) for r in records])

    def _tables(self, records: list[TargetRecord], summary: dict[str, object]) -> str:
        bands = [f"[{a:.1f},{b:.1f})" for a, b in zip(TONE_BANDS[:-1], TONE_BANDS[1:])]
        out = [f"set {self.name}: {len(records)} targets, wrote set: {summary['wrote_set']}", "",
               "name            primitives        render s  " + "  ".join(f"{b:>9}" for b in bands) + "   mean",
               ]
        for r in records:
            prims = " ".join(PRIMITIVE_LABELS[p] for p in r.primitives)
            out.append(f"{r.name:<15} {prims:<17} {r.render_s:8.3f}  "
                       + "  ".join(f"{100 * s:8.1f}%" for s in r.bands) + f"  {r.mean_darkness:.3f}")
        out.append(f"{'all':<15} {'':<17} {'':8}  " + "  ".join(f"{100 * s:8.1f}%" for s in summary["bands_mean"])
                   + f"  {summary['mean_darkness_mean']:.3f}")
        render = summary["render_s"]
        out += ["", f"render s: first {render['first']:.3f}, median {render['median']:.3f}, min {render['min']:.3f}, "
                    f"max {render['max']:.3f}; second pass median {render['rerender_median']:.3f}",
                f"re-render equal: checksum {summary['rerender_checksum_equal']}/{len(records)}, float32 "
                f"{summary['rerender_float_equal']}/{len(records)}; stored checksum equal "
                f"{summary['stored_checksum_equal']}/{len(records)}; load max |diff| "
                f"{summary['load_max_abs_diff']:.6f}",
                "", "checksums (SHA-256 of the uint8 darkness):"]
        out += [f"  {r.name}  {r.checksum}" for r in records]
        for key in LINE_SETTINGS:
            s = LINE_SETTINGS[key]
            out += ["", f"line map {key}: sigma {s.sigma_px} px, k {s.k}, tau {s.tau}, epsilon {s.epsilon}, "
                        f"min component {s.min_component_px} px",
                    "name             mask px  skeleton px  components  short  ends  junction px  ms"]
            for r in records:
                ls = r.lines[key]
                out.append(f"{r.name:<15} {ls.mask_px:8d} {ls.skeleton_px:12d} {ls.skeleton_components:11d} "
                           f"{ls.short_components:6d} {ls.end_points:5d} {ls.junction_px:12d} {1000 * ls.seconds:5.0f}")
            line = summary["lines"][key]
            out.append(f"skeleton px mean {line['skeleton_px_mean']:.0f}, min {line['skeleton_px_min']}, max "
                       f"{line['skeleton_px_max']}; short components (< {SHORT_COMPONENT_PX} px) total "
                       f"{line['short_components_total']}")
        return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="still_life_v1")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--root", type=Path, default=REPOSITORY_ROOT / "data" / "sketch_targets")
    parser.add_argument("--out", type=Path, default=REPOSITORY_ROOT / "runs" / "sketch" / "phase2")
    args = parser.parse_args()
    if os.environ.get("MUJOCO_GL") != "egl":
        raise SystemExit("set MUJOCO_GL=egl")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.first_seed, args.first_seed + args.count))
    Report(args.name, seeds, args.root.resolve(), out).run()


if __name__ == "__main__":
    main()
