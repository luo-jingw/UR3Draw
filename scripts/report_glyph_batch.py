"""Tables, projections and the contact sheet of glyph batches written by `scripts/generate_glyph_batch.py`.

Sections:
- `tables --runs D1 D2 ... --storage D --plan P --out F`: from the obs dirs of batch runs (`run_summary.json`,
  `worker_*.json[l]`, `chunks_*.jsonl`):
  - `throughput`: per run, workers, cache mode, characters, steps, generation wall time, steps/s and characters per
    hour in total and per worker (busy and wall time), the mean seconds per character of each stage, the episode
    loop's steps/s per worker, GPU MiB per worker and in total, worker peak RSS;
  - `storage` (episodes of the obs dir `--storage`): the stored bytes of every dataset of every episode, grouped as
    images (`obs/*_rgb`), `arrays/paper_mask`, other arrays, other observations and actions, per character and per
    row, plus file overhead; the paper mask's size raw, bit-packed (`np.packbits` along rows), gzip-4 and lzf (HDF5
    filters, one chunk per mask) and bit-packed + gzip-4, measured on the stored masks;
  - `quality`: per font of all runs' written episodes, the glyph overlap (iou, precision, recall: mean, min, p5, p25,
    p50, p75, p95), the replay overlap, the clipped share, the width and depth errors, tip errors;
  - `failures`: per font, the job categories with counts and example characters, the share of registration-flagged
    characters by flag kind, and the IoU of flagged and unflagged characters;
  - `registration`: per run and font, mean `glyph_s` and cache hits;
  - `projection`: rows of the template plan (`--plan`, `plan_steps.csv` of `generate_glyph_batch.py plan`) for GB2312
    level 1 and all Make Me a Hanzi characters, scaled per font by the measured row ratio (font rows / template rows,
    same characters), times the measured bytes and worker seconds per row and per character; per font and for the
    four fonts together, with and without images and with the bit-packed gzip mask. Worker seconds per character =
    rows x worker seconds per row (lookup excluded; from the `--storage` run's jobs of the source, or from the
    source's jobs in the `--quality` runs when the `--storage` run has none) + the lookup: the measured registration
    time (first run) or the mean cache read of all `--runs` (cached; the template needs neither).
- `sheet --runs D1 ... --cache-dir C --out F`: per font a row of `--sample` random written characters and the
  `--lowest` lowest-IoU ones: the simulated `arrays/paper_mask` around the em box, ink on the glyph dark, ink off the
  glyph red, glyph pixels not inked light blue, labelled with the character and the IoU.

Usage (repository root):
  .venv/bin/python scripts/report_glyph_batch.py tables --runs runs/phase5_batch/main \
      --storage runs/phase5_batch/main --plan runs/phase5_batch/plan/size_15cm --out runs/phase5_batch/report.json
  .venv/bin/python scripts/report_glyph_batch.py sheet --runs runs/phase5_batch/main runs/phase5_batch/zhi_mang_xing \
      --cache-dir data/generated/ur3/phase5_glyph_cache --out runs/phase5_batch/contact_sheet.png
"""

import argparse
import csv
import io
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from draw_metrics.glyph_overlap import GlyphRasterizer
from glyph_sources.font_catalog import FontCatalog
from glyph_sources.source_set import GlyphSourceSet
from ur3_draw.brush.paper_raster import INK, PaperRaster
from ur3_draw.brush_planning.glyph_placement import GlyphPlacement
from ur3_draw.config.brush_config import BrushConfig
from ur3_draw.runtime.drawing_rig import BRUSH, Workcell

REPOSITORY_ROOT: Path = Path(__file__).resolve().parents[1]
GLYPH_ROOT: Path = REPOSITORY_ROOT / "data/glyph_sources"
LABEL_FONT: Path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
QUANTILES: tuple[float, ...] = (5, 25, 50, 75, 95)
EXAMPLES: int = 8
CROP_MARGIN: float = 0.006  # m around the em box
TILE_PX: int = 132
LABEL_PX: int = 20
PAPER_RGB: tuple[int, int, int] = (247, 243, 232)
INK_ON_RGB: tuple[int, int, int] = (24, 22, 20)
INK_OFF_RGB: tuple[int, int, int] = (200, 55, 40)
MISSED_RGB: tuple[int, int, int] = (150, 190, 235)
GZIP_LEVEL: int = 4
FONT_ORDER: tuple[str, ...] = ("makemeahanzi", "ma_shan_zheng", "lxgw_wenkai", "noto_serif_sc", "zhi_mang_xing")
MAIN_FONTS: tuple[str, ...] = FONT_ORDER[:4]


@dataclass(frozen=True)
class Distribution:
    n: int
    mean: float
    min: float
    p5: float
    p25: float
    p50: float
    p75: float
    p95: float
    max: float

    @staticmethod
    def of(values: list[float]) -> "Distribution":
        a = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
        if len(a) == 0:
            nan = float("nan")
            return Distribution(0, nan, nan, nan, nan, nan, nan, nan, nan)
        q = np.percentile(a, QUANTILES)
        return Distribution(n=int(len(a)), mean=float(a.mean()), min=float(a.min()), p5=float(q[0]), p25=float(q[1]),
                            p50=float(q[2]), p75=float(q[3]), p95=float(q[4]), max=float(a.max()))


class BatchRun:
    """The outputs of one `generate_glyph_batch.py run` obs dir."""

    def __init__(self, obs_dir: Path) -> None:
        self.obs_dir = obs_dir
        self.name = obs_dir.name
        self.summary = json.loads((obs_dir / "run_summary.json").read_text())
        ranks = range(int(self.summary["workers"]))
        self.workers = [json.loads((obs_dir / f"worker_{r}.json").read_text()) for r in ranks]
        self.jobs = [json.loads(line) for r in ranks
                     for line in (obs_dir / f"worker_{r}.jsonl").read_text(encoding="utf-8").splitlines()]
        self.chunks = [json.loads(line) for r in ranks
                       for line in (obs_dir / f"chunks_{r}.jsonl").read_text().splitlines()]

    def written(self) -> list[dict]:
        return [j for j in self.jobs if j["status"] == "written"]

    def chunk_path(self, font: str, chunk: int) -> Path:
        for c in self.chunks:
            if c["font"] == font and c["chunk"] == chunk:
                return Path(c["path"])
        raise KeyError(f"{self.name}: no chunk {chunk} of {font}")


class Throughput:
    @staticmethod
    def row(run: BatchRun) -> dict:
        s = run.summary
        jobs = run.jobs
        written = run.written()
        hours = s["wall_s"]["generate"] / 3600.0
        stage = {k: float(np.mean([j[k] for j in jobs])) for k in ("wall_s", "glyph_s", "plan_s", "replay_s",
                                                                    "run_s", "measure_s", "write_s")}
        gpu = list(s["gpu"]["peak_per_worker_mib"].values())
        return dict(
            run=run.name, workers=s["workers"], cache="none" if not s["cache_dir"] else "on",
            cache_hits=sum(j["cache_hit"] for j in jobs), characters=len(jobs), episodes=len(written),
            steps=s["steps"], steps_per_character=s["steps"] / max(1, len(written)),
            generate_s=s["wall_s"]["generate"], steps_per_s=s["steps_per_s"],
            characters_per_hour=s["characters_per_hour"],
            per_worker_steps_per_busy_s=Distribution.of([w["steps"] / w["busy_s"] for w in run.workers]),
            per_worker_steps_per_wall_s=Distribution.of([w["steps"] / w["wall_s"] for w in run.workers]),
            per_worker_characters_per_hour=Distribution.of([(w["episodes"] + w["failed"]) / (w["wall_s"] / 3600.0)
                                                            for w in run.workers]),
            characters_per_hour_per_worker=len(jobs) / hours / s["workers"],
            episode_loop_steps_per_s=Distribution.of([j["steps"] / j["run_s"] for j in written]),
            seconds_per_character=stage, setup_s=Distribution.of([w["setup_s"] for w in run.workers]),
            gpu_mib_per_worker=Distribution.of([float(v) for v in gpu]), gpu_run_peak_mib=s["gpu"]["peak_run_mib"],
            device_peak_mib=s["gpu"]["peak_device_used_mib"], device_min_free_mib=s["gpu"]["min_free_mib"],
            peak_rss_mib=Distribution.of([w["peak_rss_mib"] for w in run.workers]))


class Storage:
    @staticmethod
    def of(run: BatchRun) -> dict:
        groups = ("images", "paper_mask", "arrays", "obs", "actions")
        per_episode: list[dict[str, float]] = []
        mask_options: dict[str, list[int]] = dict(raw=[], packbits=[], gzip=[], lzf=[], packbits_gzip=[])
        file_bytes = dataset_bytes = 0
        rows = 0
        datasets: dict[str, int] = {}
        for c in run.chunks:
            if c["status"] != "written":
                continue
            path = Path(c["path"])
            file_bytes += path.stat().st_size
            with h5py.File(path, "r") as f:
                for name in f["episodes"]:
                    g = f["episodes"][name]
                    sizes: dict[str, int] = {}
                    g.visititems(lambda key, obj: sizes.update({key: obj.id.get_storage_size()})
                                 if isinstance(obj, h5py.Dataset) else None)
                    for key, size in sizes.items():
                        datasets[key] = datasets.get(key, 0) + size
                    dataset_bytes += sum(sizes.values())
                    steps = int(g.attrs["num_steps"])
                    rows += steps
                    entry = {k: 0.0 for k in groups}
                    for key, size in sizes.items():
                        entry[Storage._group(key)] += size
                    entry["steps"] = steps
                    per_episode.append(entry)
                    mask = np.asarray(g["arrays/paper_mask"])
                    for option, size in Storage.mask_sizes(mask).items():
                        mask_options[option].append(size)
        n = len(per_episode)
        totals = {k: float(sum(e[k] for e in per_episode)) for k in groups}
        stored = sum(totals.values())
        no_images = stored - totals["images"]
        mask_mean = {k: float(np.mean(v)) for k, v in mask_options.items()}
        return dict(
            episodes=n, rows=rows, file_bytes=file_bytes, dataset_bytes=dataset_bytes,
            overhead_bytes_per_character=(file_bytes - dataset_bytes) / n,
            bytes_per_character={k: v / n for k, v in totals.items()},
            bytes_per_row={k: v / rows for k, v in totals.items()},
            file_bytes_per_character=file_bytes / n, file_bytes_per_row=file_bytes / rows,
            stored_per_character=stored / n, without_images_per_character=no_images / n,
            without_images_packed_mask_per_character=(no_images - totals["paper_mask"]) / n
            + mask_mean["packbits_gzip"],
            datasets_per_character={k: v / n for k, v in sorted(datasets.items(), key=lambda kv: -kv[1])},
            paper_mask_per_episode=mask_mean)

    @staticmethod
    def _group(key: str) -> str:
        if key.startswith("obs/") and key.endswith("_rgb"):
            return "images"
        if key == "arrays/paper_mask":
            return "paper_mask"
        if key.startswith("arrays/"):
            return "arrays"
        if key.startswith("obs/"):
            return "obs"
        return "actions"

    @staticmethod
    def mask_sizes(mask: np.ndarray) -> dict[str, int]:
        packed = np.packbits(mask == INK, axis=1)
        buffer = io.BytesIO()
        with h5py.File(buffer, "w") as f:
            sizes = dict(raw=int(mask.nbytes), packbits=int(packed.nbytes))
            for name, data, compression in (("gzip", mask, "gzip"), ("lzf", mask, "lzf"),
                                            ("packbits_gzip", packed, "gzip")):
                options = dict(compression_opts=GZIP_LEVEL) if compression == "gzip" else {}
                d = f.create_dataset(name, data=data, chunks=data.shape, compression=compression, **options)
                sizes[name] = int(d.id.get_storage_size())
        return sizes


class Quality:
    @staticmethod
    def by_font(runs: list[BatchRun]) -> dict:
        out = {}
        for font in FONT_ORDER:
            jobs = [j for r in runs for j in r.written() if j["font"] == font]
            if not jobs:
                continue
            out[font] = dict(
                episodes=len(jobs),
                iou=Distribution.of([j["overlap"]["iou"] for j in jobs]),
                precision=Distribution.of([j["overlap"]["precision"] for j in jobs]),
                recall=Distribution.of([j["overlap"]["recall"] for j in jobs]),
                replay_iou=Distribution.of([j["replay_overlap"]["iou"] for j in jobs]),
                clipped_share=Distribution.of([j["clipped_share"] for j in jobs]),
                characters_with_clipping=float(np.mean([j["clipped_share"] > 0 for j in jobs])),
                width_error_mean_mm=Distribution.of([j["width"]["mean_error_mm"] for j in jobs]),
                width_error_mean_abs_mm=Distribution.of([j["width"]["mean_abs_error_mm"] for j in jobs]),
                depth_error_mean_mm=Distribution.of([j["depth"]["error_mean_mm"] for j in jobs]),
                tip_error_mean_mm=Distribution.of([1e3 * j["metrics"]["tip_error_mean"] for j in jobs]),
                tip_error_p95_mm=Distribution.of([1e3 * j["metrics"]["tip_error_p95"] for j in jobs]),
                steps=Distribution.of([j["steps"] for j in jobs]),
                strokes=Distribution.of([j["strokes"] for j in jobs]),
                lowest_iou=[(j["char"], round(j["overlap"]["iou"], 3)) for j in
                            sorted(jobs, key=lambda j: j["overlap"]["iou"])[:EXAMPLES]])
        return out

    @staticmethod
    def iou_floor_shares(runs: list[BatchRun], floors: tuple[float, ...]) -> dict:
        out = {}
        for font in FONT_ORDER:
            ious = np.array([j["overlap"]["iou"] for r in runs for j in r.written() if j["font"] == font])
            if len(ious):
                out[font] = {f"{f:.2f}": float(np.mean(ious < f)) for f in floors}
        return out


class Failures:
    @staticmethod
    def by_font(runs: list[BatchRun]) -> dict:
        out = {}
        for font in FONT_ORDER:
            jobs = [j for r in runs for j in r.jobs if j["font"] == font]
            if not jobs:
                continue
            categories: dict[str, list[str]] = {}
            for j in jobs:
                for c in j["categories"]:
                    categories.setdefault(c, []).append(j["char"])
            registered = [j for j in jobs if j["registration"] is not None and j["status"] == "written"]
            flags = [j["registration"]["flags"] for j in registered]
            flagged_iou = [j["overlap"]["iou"] for j in registered if j["registration"]["flags"]["reasons"]]
            unflagged_iou = [j["overlap"]["iou"] for j in registered if not j["registration"]["flags"]["reasons"]]
            out[font] = dict(
                characters=len(jobs),
                categories={c: dict(count=len(v), share=len(v) / len(jobs), examples="".join(v[:EXAMPLES]))
                            for c, v in sorted(categories.items())},
                registration_failures=[(j["char"], j["failure"]) for j in jobs
                                       if j["status"] == "registration_failure"],
                flagged_share=float(np.mean([bool(f["reasons"]) for f in flags])) if flags else 0.0,
                flag_kinds={k: float(np.mean([f[k] for f in flags])) if flags else 0.0
                            for k in ("ink_assigned", "fold", "share_ratio", "median_inside")},
                iou_flagged=Distribution.of(flagged_iou), iou_unflagged=Distribution.of(unflagged_iou),
                limits_max=dict(max_joint_speed=max((j["metrics"]["limits"]["max_joint_speed"] for j in jobs
                                                     if j["metrics"]), default=float("nan")),
                                min_elbow_deg=min((j["metrics"]["limits"]["min_elbow_deg"] for j in jobs
                                                   if j["metrics"]), default=float("nan"))))
        return out


class Registration:
    @staticmethod
    def by_run(runs: list[BatchRun]) -> dict:
        out = {}
        for r in runs:
            out[r.name] = {font: dict(characters=len(js), cache_hits=sum(j["cache_hit"] for j in js),
                                      glyph_s_mean=float(np.mean([j["glyph_s"] for j in js])),
                                      wall_s_mean=float(np.mean([j["wall_s"] for j in js])))
                           for font in FONT_ORDER
                           if (js := [j for j in r.jobs if j["font"] == font])}
        return out


def is_template(font: str) -> bool:
    """The template source needs no registration, so it has nothing to cache."""
    return font == FONT_ORDER[0]


class Projection:
    @staticmethod
    def of(runs: list[BatchRun], storage: dict, plan_dir: Path, reference: BatchRun, cache_runs: list[BatchRun]) -> dict:
        plan = list(csv.DictReader((plan_dir / "plan_steps.csv").open(encoding="utf-8")))
        template_rows = {r["char"]: int(r["steps"]) for r in plan}
        sets = dict(gb2312_level1=[r["char"] for r in plan if r["gb2312_level1"] == "True"],
                    makemeahanzi=[r["char"] for r in plan])
        written = [j for r in runs for j in r.written()]
        coverage = Projection._coverage()
        row_bytes = storage["bytes_per_row"]
        per_row_with_images = sum(row_bytes.values()) - row_bytes["paper_mask"]
        per_row_without_images = per_row_with_images - row_bytes["images"]
        mask = storage["paper_mask_per_episode"]
        overhead = storage["overhead_bytes_per_character"]
        workers = int(reference.summary["workers"])
        cache_read_s = float(np.mean([j["glyph_s"] for r in cache_runs for j in r.jobs if j["cache_hit"]]))
        out: dict = dict(reference_run=reference.name, workers=workers, cache_read_s=cache_read_s, per_font={},
                         total={})
        for font in MAIN_FONTS + ("zhi_mang_xing",):
            jobs = [j for j in written if j["font"] == font]
            if not jobs:
                continue
            ratio = float(np.sum([j["steps"] for j in jobs]) / np.sum([template_rows[j["char"]] for j in jobs]))
            ref_jobs = [j for j in reference.jobs if j["font"] == font and j["status"] == "written"]
            ref_jobs = ref_jobs or jobs
            s_per_row = float(np.sum([j["wall_s"] - j["glyph_s"] for j in ref_jobs]) /
                              np.sum([j["steps"] for j in ref_jobs]))
            glyph_cold = float(np.mean([j["glyph_s"] for j in jobs if not j["cache_hit"]]))
            glyph_warm = glyph_cold if is_template(font) else cache_read_s
            failure_share = float(np.mean([j["status"] == "registration_failure"
                                           for r in runs for j in r.jobs if j["font"] == font]))
            out["per_font"][font] = {}
            for set_name, chars in sets.items():
                covered = [c for c in chars if font not in coverage or c in coverage[font]]
                characters = len(covered) * (1.0 - failure_share)
                rows = ratio * sum(template_rows[c] for c in covered) * (1.0 - failure_share)
                worker_s_cold = rows * s_per_row + len(covered) * glyph_cold
                worker_s_warm = rows * s_per_row + len(covered) * glyph_warm
                out["per_font"][font][set_name] = dict(
                    covered=len(covered), episodes=characters, row_ratio_to_template=ratio, rows=rows,
                    hours_first_run=worker_s_cold / workers / 3600.0, hours_cached=worker_s_warm / workers / 3600.0,
                    bytes_as_stored=rows * per_row_with_images + characters * (mask["raw"] + overhead),
                    bytes_without_images=rows * per_row_without_images + characters * (mask["raw"] + overhead),
                    bytes_without_images_packed_mask=rows * per_row_without_images
                    + characters * (mask["packbits_gzip"] + overhead),
                    bytes_images_packed_mask=rows * per_row_with_images + characters * (mask["packbits_gzip"]
                                                                                       + overhead),
                    worker_s_per_row=s_per_row, glyph_s_first_run=glyph_cold, glyph_s_cached=glyph_warm,
                    registration_failure_share=failure_share)
        for set_name in sets:
            keys = ("episodes", "rows", "hours_first_run", "hours_cached", "bytes_as_stored", "bytes_without_images",
                    "bytes_without_images_packed_mask", "bytes_images_packed_mask")
            out["total"][set_name] = {k: float(sum(out["per_font"][f][set_name][k] for f in MAIN_FONTS
                                                   if f in out["per_font"])) for k in keys}
        return out

    @staticmethod
    def _coverage() -> dict[str, set[str]]:
        catalog = FontCatalog(GLYPH_ROOT)
        return {spec.source.font: set(catalog.reader(spec.source.font).chars()) for spec in catalog.fonts()}


class ContactSheet:
    def __init__(self, cache_dir: Path) -> None:
        brush = BrushConfig.load(REPOSITORY_ROOT / BRUSH)
        cell = Workcell(REPOSITORY_ROOT, brush)
        self.frame = cell.frame
        self.raster = PaperRaster(cell.paper_centre, np.asarray(cell.canvas.paper.size_xy), brush.paper_px_per_m)
        self.rasterizer = GlyphRasterizer(cell.frame)
        self.sources = GlyphSourceSet(GLYPH_ROOT, list(FONT_ORDER), cache_dir)
        self.label_font = ImageFont.truetype(str(LABEL_FONT), 14, index=2)

    def tile(self, run: BatchRun, job: dict) -> Image.Image:
        path = run.chunk_path(job["font"], job["chunk"])
        with h5py.File(path, "r") as f:
            g = f["episodes"][f"ep_{job['index']}"]
            mask = np.asarray(g["arrays/paper_mask"])
            placement_record = json.loads(g.attrs["placement"])
        placement = GlyphPlacement(top_left_xy=np.asarray(placement_record["top_left_xy"]),
                                   size=float(placement_record["size"]))
        glyph = self.sources.glyph(job["font"], job["char"])
        glyph_mask = self.rasterizer.mask(glyph, placement, self.raster)
        lo = placement.top_left_xy - CROP_MARGIN + self.frame.origin_world[:2]
        hi = placement.top_left_xy + placement.size + CROP_MARGIN + self.frame.origin_world[:2]
        a = np.floor(self.raster.world_to_px(lo)).astype(int)
        b = np.ceil(self.raster.world_to_px(hi)).astype(int)
        ink = mask[a[0]:b[0], a[1]:b[1]] == INK
        on = glyph_mask[a[0]:b[0], a[1]:b[1]] == INK
        rgb = np.empty((*ink.shape, 3), dtype=np.uint8)
        rgb[:] = PAPER_RGB
        rgb[on & ~ink] = MISSED_RGB
        rgb[ink & ~on] = INK_OFF_RGB
        rgb[ink & on] = INK_ON_RGB
        image = Image.fromarray(rgb).resize((TILE_PX, TILE_PX), Image.LANCZOS)
        canvas = Image.new("RGB", (TILE_PX, TILE_PX + LABEL_PX), (255, 255, 255))
        canvas.paste(image, (0, LABEL_PX))
        ImageDraw.Draw(canvas).text((3, 1), f"{job['char']} IoU {job['overlap']['iou']:.3f}", fill=(30, 30, 30),
                                    font=self.label_font)
        return canvas

    def write(self, runs: list[BatchRun], sample: int, lowest: int, seed: int, out: Path) -> dict[str, list[str]]:
        rows: list[Image.Image] = []
        chosen: dict[str, list[str]] = {}
        gap = 14
        for font in FONT_ORDER:
            pairs = [(r, j) for r in runs for j in r.written() if j["font"] == font]
            if not pairs:
                continue
            picked = random.Random(seed).sample(pairs, min(sample, len(pairs)))
            worst = sorted(pairs, key=lambda p: p[1]["overlap"]["iou"])[:lowest]
            tiles = [self.tile(r, j) for r, j in picked] + [self.tile(r, j) for r, j in worst]
            chosen[font] = ["".join(j["char"] for _, j in picked), "".join(j["char"] for _, j in worst)]
            width = len(tiles) * (TILE_PX + 4) + gap
            row = Image.new("RGB", (width, TILE_PX + LABEL_PX + 22), (255, 255, 255))
            draw = ImageDraw.Draw(row)
            draw.text((3, 2), f"{font}: {len(picked)} random of {len(pairs)} | {len(worst)} lowest IoU",
                      fill=(20, 20, 20), font=self.label_font)
            x = 0
            for k, t in enumerate(tiles):
                if k == len(picked):
                    x += gap
                row.paste(t, (x, 22))
                x += TILE_PX + 4
            rows.append(row)
        sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height + 8 for r in rows)), (255, 255, 255))
        y = 0
        for r in rows:
            sheet.paste(r, (0, y))
            y += r.height + 8
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out)
        return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sections = parser.add_subparsers(dest="section", required=True)
    tables = sections.add_parser("tables")
    tables.add_argument("--runs", type=Path, nargs="+", required=True)
    tables.add_argument("--storage", type=Path, required=True, help="obs dir whose canonical files are measured")
    tables.add_argument("--plan", type=Path, required=True, help="output dir of generate_glyph_batch.py plan")
    tables.add_argument("--quality", type=Path, nargs="+", required=True, help="obs dirs pooled for quality")
    tables.add_argument("--out", type=Path, required=True)
    sheet = sections.add_parser("sheet")
    sheet.add_argument("--runs", type=Path, nargs="+", required=True)
    sheet.add_argument("--cache-dir", type=Path, required=True)
    sheet.add_argument("--sample", type=int, default=12)
    sheet.add_argument("--lowest", type=int, default=6)
    sheet.add_argument("--seed", type=int, default=0)
    sheet.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.section == "tables":
        runs = [BatchRun(d) for d in args.runs]
        quality_runs = [BatchRun(d) for d in args.quality]
        storage_run = BatchRun(args.storage)
        storage = Storage.of(storage_run)
        report = dict(throughput=[Throughput.row(r) for r in runs], storage=storage,
                      quality=Quality.by_font(quality_runs),
                      iou_below=Quality.iou_floor_shares(quality_runs, (0.6, 0.65, 0.7, 0.75, 0.8)),
                      failures=Failures.by_font(quality_runs), registration=Registration.by_run(runs),
                      projection=Projection.of(quality_runs, storage, args.plan, storage_run, runs))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=asdict) + "\n")
        print(json.dumps(dict(throughput=[{k: v for k, v in t.items() if not isinstance(v, (dict, Distribution))}
                                          for t in report["throughput"]],
                              storage=storage["bytes_per_character"], mask=storage["paper_mask_per_episode"]),
                         ensure_ascii=False, indent=1))
    else:
        runs = [BatchRun(d) for d in args.runs]
        chosen = ContactSheet(args.cache_dir).write(runs, args.sample, args.lowest, args.seed, args.out)
        args.out.with_suffix(".json").write_text(json.dumps(chosen, ensure_ascii=False, indent=1) + "\n")
        print(json.dumps(chosen, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
