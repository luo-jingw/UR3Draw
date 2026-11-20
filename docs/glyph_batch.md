# Glyph Batch

Batch generation of brush episodes over characters × fonts: the pipeline from a glyph source to canonical files, the
settings of the batch, and the measured throughput, storage and quality of a batch of GB2312 level-1 characters in
five sources, with projections to full character sets.

Files:
- `scripts/generate_glyph_batch.py`: sections `run` (the batch) and `plan` (plan-only step counts);
- `scripts/report_glyph_batch.py`: sections `tables` (throughput, storage, quality, failures, projections) and
  `sheet` (contact sheet);
- `scripts/profile_glyph_episodes.py`: cProfile of the episode loop in one process;
- package modules shared with `scripts/write_glyphs.py`:
  - `ur3_draw/brush_planning/glyph_planner.py`: `GlyphPlanner`, `ADOPTED_MOTION`;
  - `ur3_draw/brush_planning/glyph_episode.py`: `GlyphJob`, `GlyphEpisode`, `GlyphEpisodeFactory`, `LANGUAGE`;
  - `draw_metrics/brush_episode_measures.py`: `BrushEpisodeMeasures`, `StrokeSampleTable`, `WidthSummary`,
    `DepthSummary`;
  - `glyph_sources/source_set.py` (`GlyphSourceSet`, `GlyphLookup`), `registration_cache.py`
    (`RegistrationCache`), `cached_font.py` (`CachedFontSource`), `registration_flags.py` (`GlyphFlags`);
  - `ur3_draw/runtime/gpu_sampler.py`: `GpuSampler`, shared with `scripts/generate_ur3.py`.

## Pipeline

One character of one font, in a worker process that built the rig, the sources and the factory once:

| Stage | Code | Content | Timing field |
|---|---|---|---|
| Glyph source | `GlyphSourceSet.lookup` | the template glyph (`MakeMeAHanziSource`), a registration of the template onto the font's outline (`RegisteredFontSource`, `docs/glyph_sources.md`), or that registration read from the cache (`CachedFontSource`) | `glyph_s` |
| Registration QA | `GlyphFlags.of` | failure text and flags: ink assigned < 0.97, min Jacobian det < 0.05, a stroke share ratio outside [0.5, 2], a stroke with < 0.9 of its median inside its outline | — |
| Placement | `GlyphPlanner.placement` | em box of the batch size centred on the canvas centre | `plan_s` |
| Press planning | `GlyphPlanner.plan` | `BrushTargetBuilder`, direction planner, `ADOPTED_MOTION` → `BrushPlan` | `plan_s` |
| Ideal-tracking ink | `PlanInkReplay.replay` | replay mask on the rig's `BrushInk` | `replay_s` |
| Simulation | `EpisodeRunner.run` | IK, 20 Hz × 30 substeps, `BrushInk`, `cam_high` and wrist camera every row | `run_s` |
| Measures | `BrushEpisodeMeasures` | glyph raster, overlap of the replay and episode ink, width and depth errors | `measure_s` |
| Canonical output | `UR3CanonicalOutput.add` | `ep_<index>` with the brush arrays, `arrays/press_depth_planned`, `arrays/yaw_planned`, `arrays/stroke_index` and the attributes `char`, `font`, `placement`, `planner`, `motion`, `glyph_overlap`, `replay_overlap`, `clipped_share`, `width_error` | `write_s` |
| QA | `JobLog.categories`, `report_glyph_batch.py` | job categories, overlap distributions, contact sheet | — |

`GlyphEpisodeFactory` is also the episode construction of `scripts/write_glyphs.py`. Run on 永你心 in
`makemeahanzi` and `lxgw_wenkai` (episodes) and in `makemeahanzi` and `noto_serif_sc` (replay only), `write_glyphs.py`
gives the same outputs with the code before and after the shared modules: the canonical file (108 datasets, 151
attributes), `episodes.jsonl` without the timing fields, `samples.npz`, `rows.npz`, `failures.json` and
`summary.json`. `generate_ur3.py svg --limit 3` (pen) gives equal canonical files (39 datasets, 55 attributes), and
`profile_glyph_sources.py --sample 20` equal flag files and summaries without the timing fields
(`runs/phase5_batch/regression/`).

## Batch layout

`generate_glyph_batch.py run`:
- Characters: `--charset gb2312_level1` (3,755, `CharSets.gb2312_level1`, code order) or `makemeahanzi` (9,574, file
  order); `--sample N --seed S` draws N positions with `random.Random(S).sample` and keeps them in set order. The
  episode index (`svg_index`) of a character is its position in the set, equal in every font.
- Jobs: per font the sampled characters the font maps (`FontOutlineReader.chars`; Ma Shan Zheng and Zhi Mang Xing map
  6,763 of the 9,574 template characters, all of GB2312 level 1), cut into chunks of `--chunk` characters. One chunk
  is one canonical file, `data/generated/ur3/<run>/<font>/chunk_<k>.canonical.h5`, one language ("write the
  character with a brush"); the character and font are the episode attributes `char` and `font`. The queue holds
  the chunks chunk-major (chunk 0 of every font, then chunk 1, …).
- Workers: `--workers` spawned processes, one OpenMP / BLAS thread each. Each builds the brush `DrawingRig`, the
  `GlyphSourceSet` and the `GlyphEpisodeFactory` once and takes chunks until the queue is empty; with
  `--deadline-s`, no chunk is started after the deadline (a time-bounded batch; skipped chunks are logged). A chunk
  file is created at its first written episode and validated (`validate_file(require_painter=True)`) when closed.
- GPU budget: before the spawn, `--workers` × 432 MiB must fit `--gpu-max-mib` (default 3,584) with
  `--min-free-mib` (default 12,288) of the device left free; during the run `GpuSampler` samples `nvidia-smi` every
  second and terminates the workers when either limit is broken.
- Logs under `--obs-dir`: `jobs.json` (characters, indices, chunks), `worker_<rank>.jsonl` (one `JobLog` per
  character), `chunks_<rank>.jsonl` (`ChunkLog`), `worker_<rank>.json` (`WorkerSummary` with peak RSS),
  `gpu_samples.csv`, `run_summary.json`.

`JobLog`: font, character, index, chunk, status (`written`, `registration_failure`), categories, failure text, cache
hit, registration summary (ink assigned, outline outside ink, deformed IoU, min Jacobian det, stroke counts,
registration seconds, `GlyphFlags`), steps, strokes, samples, clipped share, glyph and replay overlap, width and depth
summaries, `EpisodeMetrics`, and the seconds of each stage (`wall_s` = from the lookup to the written episode).

Job categories:

| Category | Condition | Episode written |
|---|---|---|
| `registration_failure` | the registration produced no glyph (a stroke with an empty region or median) | no |
| `planning_clip` | clipped share > 0: a sample whose width needs more than `max_depth` | yes |
| `ik` | `ik_nonconverged` > 0 | yes |
| `limits` | joint- or tip-speed violations, elbow or wrist-axis entries below the limit or in the band | yes |
| `contact` | arm contact steps > 0 | yes |
| `registration_flag` | a `GlyphFlags` flag | yes |

`generate_glyph_batch.py plan`: every character of the set in the template source, planned at `--size` without the
arm (`GlyphPlanner`), in `--workers` CPU processes; `plan_steps.csv` (index, character, GB2312 level-1 membership,
strokes, samples, rows, pressed rows, clipped share) and `plan_summary.json`.

## Registration cache

`RegistrationCache(root, font, key)` stores one `RegistrationResult` per (font, character) in
`<root>/<font>/<key>/U+XXXX.npz`: the report as JSON and the registered and mapped-template strokes as float64
arrays; a failed registration is stored with its report. The key is the first 16 hex digits of the SHA-256 of the
`RegistrationConfig`, the template file's and the font file's SHA-256, and the face index and axis location, so a
changed configuration or font version starts an empty directory. Entries are written to a temporary name and
renamed. `CachedFontSource` reads an entry when it exists and otherwise registers and writes it;
`GlyphSourceSet(root, fonts, cache_root)` uses it for every registered font when `cache_root` is given. The batch
cache is `data/generated/ur3/phase5_glyph_cache/`.

## Settings

| Setting | Value | Reason (measured in Phase 4, `docs/ur3_brush.md` → Brush planning) |
|---|---|---|
| Brush | `configs/brush.json` (k_radius 0.5, k_tail 0.6, turn length 4 mm, tip set 0.5 at view 150°, max depth 14 mm) | the fitted footprint was worse or equal in every measure: IoU on the arm 0.666 against 0.736 (6 cm, direction) |
| Planner | direction (`PressPlanner(direction=True)`, 8 substeps) | width error mean abs 0.77 against 0.98 mm and per-stroke p95 1.15 against 1.76 mm on the arm at 6 cm; IoU −0.011 against naive |
| Motion | `ADOPTED_MOTION`: samples 2 mm apart (4 cm/s), plunge and rise 0.5 mm per row, dwell 2 rows, no depth lead, lift 45 mm, travel 4 mm per row, approach 8 mm at 2 mm per row | the best cell of the plunge × rise × dwell × lead factorial (IoU 0.741, 25 characters, 7 cm) |
| Em box | 15 cm, centred on the canvas centre | below |
| Images | `cam_high` 180 × 320, wrist 240 × 320, lzf | as `scripts/generate_ur3.py` |
| Chunk | 20 characters per canonical file | about 0.8 GB per file at 15 cm |
| Workers | 8 | the GPU cap of 3.5 GB holds 8 × 432 MiB |

Em box size, from the Phase 4 measurements (25 characters × four sources, default brush, direction planner) and the
plan-only step counts of this batch:

| Box | IoU on the arm | IoU, ideal tracking | Loss to tracking | Clipped samples on the arm | `cam_high` px across the em box (320 × 180, 4.8–7.0 mm per px) | Rows per GB2312 character (template plan) |
|---|---|---|---|---|---|---|
| 6 cm | 0.736 | 0.850 | 0.114 | 0 | 9–12 | 616 |
| 10 cm | not measured | not measured | — | — (template plan: 0) | 14–21 | 740 |
| 15 cm | 0.827 | 0.861 | 0.034 | 0.033 | 21–31 | 895 |

The 15 cm box gains 0.091 IoU on the arm over 6 cm, cuts the loss to tracking (ISSUE-019) to a third and makes a
character span about 21–31 px instead of 9–12 px in the stored `cam_high` image, for 1.45 times the rows per
character. It is the largest box measured on the arm; at 15 cm the heaviest strokes need more than the maximum press
depth (clipping), which the batch counts per character.

## Measurements

Measured on 2026-11-20 with MuJoCo 3.17.0 (`.venv`), EGL on the RTX 5090, AMD Ryzen 9 9950X3D (16 cores, 32
threads). Another user's GPU jobs held 0–5.6 GB of the device during the runs (device memory used 1.4–10.2 GB in the
main batch, at least 22.4 GB free); load average 3–9. Raw output in `runs/phase5_batch/`: `main/` and
`zhi_mang_xing/` (the batch), `slices/` (worker counts and cache), `plan/` (plan-only step counts), `profile/`,
`regression/`, `report.json` (all tables below), `contact_sheet.png` and `contact_sheet.json`.

Runs, all at 15 cm with the settings above:

| Run | Characters | Sources | Chunk | Workers | Registration cache |
|---|---|---|---|---|---|
| `main` | 300 of GB2312 level 1, seed 0 | `makemeahanzi`, `ma_shan_zheng`, `lxgw_wenkai`, `noto_serif_sc` | 20 | 8 | on, cold (9 hits of 900 registrations: characters shared with the slices) |
| `zhi_mang_xing` | 100 of GB2312 level 1, seed 0 | `zhi_mang_xing` | 13 | 8 | on, cold |
| `slices/nocache_w8` | 32 of GB2312 level 1, seed 1 | the four of `main` | 4 | 8 | none |
| `slices/cachecold_w8` | same | same | 4 | 8 | on, empty before the run |
| `slices/cachewarm_w8`, `_w4`, `_w2` | same | same | 4 | 8, 4, 2 | on, every registration cached |

The main batch wrote 1,191 episodes (1,123,856 rows) of 1,200 jobs into 60 canonical files of 674–1,021 MB, and
the stress run 98 episodes of 100 into 8 files; every file passes `validate_file(require_painter=True)`. The slices'
canonical files were removed after measuring.

### Throughput

| Run | Workers | Steps per character | Generation wall (s) | Steps/s, total | Characters/h, total | Characters/h per worker | Steps/s per worker (busy time) | Episode loop steps/s per worker, mean | GPU MiB per worker; run peak | Peak RSS per worker (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `cachewarm_w2` | 2 | 1,018 | 167.5 | 778 | 2,752 | 1,376 | 398 | 549 | 432; 864 | 1,827 |
| `cachewarm_w4` | 4 | 1,018 | 114.3 | 1,141 | 4,032 | 1,008 | 302 | 399 | 432; 1,728 | 1,752–1,819 |
| `cachewarm_w8` | 8 | 1,018 | 86.9 | 1,500 | 5,304 | 663 | 197 | 237 | 432; 3,456 | 1,718–1,837 |
| `cachecold_w8` | 8 | 1,018 | 85.5 | 1,525 | 5,392 | 674 | 204 | 259 | 432; 3,456 | 1,713–1,922 |
| `nocache_w8` | 8 | 1,018 | 90.9 | 1,434 | 5,069 | 634 | 191 | 242 | 432; 3,456 | 1,718–1,882 |
| `main` | 8 | 944 | 726.6 | 1,547 | 5,946 | 743 | 202 | 264 | 432; 3,456 | 1,895–2,110 |
| `zhi_mang_xing` | 8 | 881 | 57.3 | 1,507 | 6,281 | 785 | 210 | 275 | 432; 3,456 | 1,477–1,708 |

Mean seconds per character by stage:

| Run | Lookup | Plan | Replay | Episode on the arm | Measures | Write | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cachewarm_w2` | 0.001 | 0.041 | 0.194 | 1.901 | 0.054 | 0.363 | 2.555 |
| `cachewarm_w4` | 0.001 | 0.043 | 0.201 | 2.672 | 0.057 | 0.391 | 3.367 |
| `cachewarm_w8` | 0.002 | 0.044 | 0.210 | 4.431 | 0.060 | 0.421 | 5.168 |
| `cachecold_w8` | 0.267 | 0.044 | 0.207 | 3.996 | 0.060 | 0.420 | 4.993 |
| `nocache_w8` | 0.272 | 0.045 | 0.211 | 4.315 | 0.061 | 0.426 | 5.330 |
| `main` | 0.260 | 0.042 | 0.196 | 3.679 | 0.057 | 0.389 | 4.624 |
| `zhi_mang_xing` | 0.312 | 0.034 | 0.174 | 3.193 | 0.047 | 0.348 | 4.108 |

- From 2 to 4 workers the total rises 1.47 times, from 4 to 8 workers 1.31 times; per worker it falls from 398 to
  302 to 197–204 steps/s. The episode on the arm is 74–86 % of a character's time.
- Worker setup (rig, renderers, sources): 1.2–1.8 s. Main batch, per source: 4.00 s (`makemeahanzi`, 866 steps),
  4.58 s (`ma_shan_zheng`, 910), 5.08 s (`lxgw_wenkai`, 1,005), 4.97 s (`noto_serif_sc`, 995) per character.
- The summed job time of the main batch divided by 8 is 694 s against 727 s of generation wall time: worker setup
  and the last chunks add 4.8 %.
- GPU: 432 MiB per worker in every sample; the main batch peaked at 3,456 MiB for 8 workers.

### Registration cache

Slices of 32 characters × the three registered sources (96 registrations), 8 workers:

| Run | Lookup s per registered character (`ma_shan_zheng` / `lxgw_wenkai` / `noto_serif_sc`) | Total s per character, all four sources | Generation wall (s) |
|---|---|---:|---:|
| no cache | 0.354 / 0.364 / 0.367 | 5.330 | 90.9 |
| cold (register and write) | 0.351 / 0.359 / 0.354 | 4.993 | 85.5 |
| warm (read) | 0.0015 / 0.0014 / 0.0014 | 5.168 | 86.9 |

- A cache read takes 1.4 ms (mean of every hit of the runs); writing an entry adds no measurable time to the
  registration. One entry takes 41 KB (1,087 entries, 44.6 MB).
- The cache removes 0.35–0.37 s per registered character, 0.27 s per character over the four sources (5 % of the
  worker time at 8 workers). The generation wall time of the three 8-worker runs differs by up to 5.4 s, because the
  episode on the arm took 4.0–4.4 s per character between them, so the saving (0.27 s × 128 / 8 = 4.3 s expected)
  is not separable in the wall time of a 128-character run.
- Episodes from cached registrations equal the registered ones: the 32 canonical files of the cold and the warm run
  are equal in every dataset and attribute (`check_brush.py pen-regression`, `slices/cache_equal.txt`).

### Where the time goes

`scripts/profile_glyph_episodes.py`: 16 GB2312 characters (seed 5) of `makemeahanzi` at 15 cm, 15,133 steps, one
process, and eight identical processes at once; cumulative ms per control step of the profiled functions:

| Stage | 1 process, GPU otherwise idle | 8 processes, GPU otherwise idle | 1 process, other user's jobs at 45–65 % GPU load | 8 processes, same |
|---|---:|---:|---:|---:|
| `CameraRenderer.render` (2 cameras) | 0.48 | 2.62 | 0.81 | 2.78 |
| `mj_step` (30 substeps) | 0.37 | 0.40 | 0.37 | 0.40 |
| `mj_forward` | 0.012 | 0.012 | 0.012 | 0.012 |
| `BrushInk.update` (episode and replay) | 0.57 | 0.63 | 0.57 | 0.63 |
| `CameraRenderer.upload_texture` | 0.32 | 0.38 | 0.32 | 0.37 |
| `PenIK.solve` | 0.069 | 0.094 | 0.072 | 0.095 |
| `PlanInkReplay.replay` | 0.26 | 0.28 | 0.26 | 0.28 |
| `GlyphPlanner.plan` | 0.071 | 0.076 | 0.070 | 0.076 |
| `BrushEpisodeMeasures.samples` | 0.057 | 0.062 | 0.056 | 0.063 |
| `UR3CanonicalOutput.add` | 0.35 | 0.42 | 0.36 | 0.42 |
| `EpisodeRunner.run` | 1.66 | 4.16 | 2.01 | 4.39 |
| `GlyphEpisodeFactory.make` | 2.06 | 4.59 | 2.41 | 4.82 |
| Steps/s per process | 414 | 196–205 | 362 | 187–197 |

- With eight processes, rendering takes 2.6–2.8 ms of the 4.6–4.8 ms of a step (57–58 %); alone it takes 0.48 ms on
  an otherwise idle GPU. The CPU stages grow by 7–36 % (physics 7–8 %, IK 32–36 %).
- The idle-GPU columns were measured with the same procedure before the profiler moved into `scripts/`; their raw
  files were replaced by the second pair (`runs/phase5_batch/profile/p1`, `p8_*`).
- At eight processes the physics (`mj_step`) is 8 % of a step. `BrushInk.update` (0.63 ms, of which the replay's
  updates are part of the 0.28 ms replay) and the texture upload (0.38 ms) are the next largest stages, then the
  canonical write (0.42 ms).

### Storage

Main batch, 1,191 episodes, stored bytes of every dataset (`get_storage_size`):

| Part | Bytes per character | Bytes per row | Share |
|---|---:|---:|---:|
| Images: `obs/agentview_rgb` 24.02 MB, `obs/eye_in_hand_rgb` 14.97 MB (lzf) | 38,987,223 | 41,317 | 96.4 % |
| `arrays/paper_mask` (1188 × 840 uint8, uncompressed) | 997,920 | 1,058 | 2.5 % |
| Other arrays (8 datasets) | 113,235 | 120 | 0.28 % |
| Other observations (7 datasets) | 207,597 | 220 | 0.51 % |
| `actions` | 105,686 | 112 | 0.26 % |
| File overhead (file bytes − dataset bytes) | 25,600 | 27 | 0.06 % |
| File | 40,437,261 | 42,853 | 100 % |

The paper mask in other encodings, computed from the 1,191 stored masks (HDF5 filters with one chunk per mask, gzip
level 4; bit packing with `np.packbits` along rows):

| Encoding | Bytes per mask, mean | Ratio to raw |
|---|---:|---:|
| raw (as stored) | 997,920 | 1 |
| bit-packed | 124,740 | 8.0 |
| lzf | 22,658 | 44 |
| gzip | 8,003 | 125 |
| bit-packed + gzip | 3,758 | 266 |

Bytes per character with these options: as stored 40.44 MB; images and the bit-packed gzip mask 39.45 MB; without
images 1.45 MB, of which the raw mask is 69 %; without images and with the bit-packed gzip mask 0.46 MB.

### Quality per source

Glyph overlap of `arrays/paper_mask` with the glyph raster, written episodes:

| Source | Episodes | IoU mean / p5 / p25 / p50 / p75 / p95 / min | Precision mean / p5 | Recall mean / p5 | Replay IoU mean | Clipped samples, mean / max; characters with clipping | Width error mean / mean abs (mm) | Depth error mean (mm) | Tip error mean / p95 (mm) |
|---|---:|---|---|---|---:|---|---|---:|---|
| `makemeahanzi` | 300 | 0.819 / 0.772 / 0.798 / 0.820 / 0.839 / 0.871 / 0.741 | 0.967 / 0.949 | 0.842 / 0.803 | 0.875 | 0.0003 / 0.019; 6.0 % | −0.50 / 0.84 | 0.64 | 3.06 / 5.68 |
| `ma_shan_zheng` | 299 | 0.809 / 0.758 / 0.788 / 0.810 / 0.831 / 0.860 / 0.679 | 0.965 / 0.948 | 0.834 / 0.786 | 0.846 | 0.075 / 0.396; 96.7 % | −0.85 / 1.56 | 0.81 | 3.00 / 5.67 |
| `lxgw_wenkai` | 297 | 0.838 / 0.785 / 0.818 / 0.839 / 0.859 / 0.885 / 0.745 | 0.973 / 0.955 | 0.857 / 0.805 | 0.872 | 0 / 0; 0 | −0.42 / 0.90 | 0.55 | 2.95 / 5.76 |
| `noto_serif_sc` | 295 | 0.782 / 0.716 / 0.753 / 0.787 / 0.813 / 0.841 / 0.623 | 0.967 / 0.949 | 0.803 / 0.736 | 0.819 | 0.0004 / 0.029; 2.4 % | −0.64 / 0.94 | 0.55 | 3.06 / 5.81 |
| `zhi_mang_xing` | 98 | 0.759 / 0.667 / 0.722 / 0.766 / 0.797 / 0.842 / 0.620 | 0.956 / 0.940 | 0.787 / 0.697 | 0.802 | 0.050 / 0.253; 81.6 % | −0.94 / 1.84 | 0.87 | 2.96 / 5.64 |

- Phase 4's 25 characters at 15 cm gave 0.837, 0.811, 0.856, 0.804 and 0.748 in the same order.
- IoU falls with the stroke count (Spearman −0.16 to −0.34). Mean IoU for ≤ 6 / 7–11 / ≥ 12 strokes:
  `makemeahanzi` 0.832 / 0.821 / 0.807, `ma_shan_zheng` 0.815 / 0.811 / 0.801, `lxgw_wenkai` 0.848 / 0.840 / 0.826,
  `noto_serif_sc` 0.800 / 0.783 / 0.767, `zhi_mang_xing` 0.807 / 0.754 / 0.745.
- Lowest IoU: `makemeahanzi` 慈 0.741, 纺 0.743, 磁 0.756, 窃 0.757; `ma_shan_zheng` 芯 0.679, 谤 0.721, 慈 0.721;
  `lxgw_wenkai` 慈 0.745, 嗜 0.750, 窃 0.762; `noto_serif_sc` 咳 0.623, 隐 0.638, 慈 0.669; `zhi_mang_xing` 疥 0.620,
  颈 0.630, 咏 0.637. 慈 is among the three lowest of all four main sources.
- Share of characters below an IoU floor:

| Source | < 0.65 | < 0.70 | < 0.75 | < 0.80 |
|---|---:|---:|---:|---:|
| `makemeahanzi` | 0 | 0 | 0.007 | 0.283 |
| `ma_shan_zheng` | 0 | 0.003 | 0.037 | 0.378 |
| `lxgw_wenkai` | 0 | 0 | 0.007 | 0.131 |
| `noto_serif_sc` | 0.007 | 0.034 | 0.220 | 0.651 |
| `zhi_mang_xing` | 0.031 | 0.163 | 0.398 | 0.786 |

### Failures and flags

| Source | Characters | Registration failures | `planning_clip` | `registration_flag` | `ik`, `limits`, `contact` |
|---|---:|---|---|---|---:|
| `makemeahanzi` | 300 | 0 | 18 (6.0 %): 父蛤拈白叉为五史 | — | 0 |
| `ma_shan_zheng` | 300 | 1 (0.3 %): 门 | 289 (96.3 %): 釉淤与御欲渊援园 | 63 (21.0 %): 砸噪燥闸哎笔贬醚 | 0 |
| `lxgw_wenkai` | 300 | 3 (1.0 %): 沁莹袒 | 0 | 8 (2.7 %): 嗜窝拉榴颂慈脑凳 | 0 |
| `noto_serif_sc` | 300 | 5 (1.7 %): 策袒识嗜订 | 7 (2.3 %): 降阮晰权扣隐印 | 49 (16.3 %): 摆般辫颂唾挖涪蛤 | 0 |
| `zhi_mang_xing` | 100 | 2 (2.0 %): 哎叉 | 80 (80 %): 摆辫蹭车承滁喘唇 | 65 (65 %): 摆辫蹭承滁揣喘唇 | 0 |

- Every registration failure is "stroke k: empty region or median", and each of the 11 characters failed with the
  same stroke in the Phase 2 GB2312 level-1 run (`runs/phase2_glyphs/gb2312_level1/flags_<font>.txt`).
- Flag kinds among the written registered episodes (share ratio / median inside / ink assigned / fold):
  `ma_shan_zheng` 0.197 / 0.010 / 0.010 / 0; `lxgw_wenkai` 0.024 / 0.003 / 0 / 0; `noto_serif_sc` 0.088 / 0.081 /
  0.024 / 0; `zhi_mang_xing` 0.653 / 0.102 / 0.020 / 0.031.
- Mean IoU of flagged / unflagged characters: `ma_shan_zheng` 0.804 / 0.811, `lxgw_wenkai` 0.797 / 0.839,
  `noto_serif_sc` 0.749 / 0.789, `zhi_mang_xing` 0.742 / 0.794.
- In all 1,289 episodes: 0 IK non-converged steps, 0 arm contacts, 0 joint- or tip-speed violations, 0 elbow or
  wrist-axis entries; largest commanded joint speed 0.82 rad/s (`zhi_mang_xing`), smallest elbow bend 73.0°, tip
  error p95 at most 6.06 mm.

### Contact sheet

`runs/phase5_batch/contact_sheet.png`: per source 12 random written characters (seed 0) and the 6 lowest-IoU ones,
each the simulated paper mask around the em box with the IoU; ink on the glyph dark, ink off the glyph red, glyph
pixels not inked light blue. The characters are listed in `contact_sheet.json`. Ink off the glyph is rare
(precision 0.956–0.973); the overlap is limited by the glyph pixels not inked (recall 0.787–0.857).

## Projections

Model (`report_glyph_batch.py tables` → `projection`):
- rows of a character set = the template plan's rows of its characters (`plan/size_15cm/plan_steps.csv`: GB2312
  level 1 3,361,127 rows, 895 per character; all 9,574 characters 9,916,143 rows, 1,036 per character) × the
  source's row ratio measured on the batch characters (`ma_shan_zheng` 1.048, `lxgw_wenkai` 1.160, `noto_serif_sc`
  1.148, `zhi_mang_xing` 0.992) × (1 − the source's registration failure share in the batch);
- characters = the characters the source maps (`ma_shan_zheng` and `zhi_mang_xing`: 6,763 of the 9,574);
- worker seconds = rows × the worker seconds per row without the lookup at 8 workers (main batch 0.00462–0.00470 s;
  `zhi_mang_xing` from its own run, 0.00439 s) + characters × the lookup: the measured registration time (0.31–0.36 s) for a first run, the cache read
  (1.4 ms) when every registration is cached; hours = worker seconds / 8 workers;
- bytes = rows × the main batch's bytes per row without the mask (41,769 B with images, 452 B without) + characters
  × (mask + 25,600 B file overhead), with the raw mask (997,920 B) or the bit-packed gzip mask (3,758 B).

Eight workers on this host at 15 cm:

| Set | Source | Characters | Episodes | Rows (M) | Hours, first run / cached | GB as stored | GB without images | GB without images, packed mask |
|---|---|---:|---:|---:|---|---:|---:|---:|
| GB2312 level 1 | `makemeahanzi` | 3,755 | 3,755 | 3.36 | 0.54 / 0.54 | 144.2 | 5.36 | 1.63 |
| | `ma_shan_zheng` | 3,755 | 3,742 | 3.51 | 0.61 / 0.57 | 150.5 | 5.42 | 1.70 |
| | `lxgw_wenkai` | 3,755 | 3,717 | 3.86 | 0.68 / 0.63 | 165.1 | 5.55 | 1.85 |
| | `noto_serif_sc` | 3,755 | 3,692 | 3.80 | 0.66 / 0.61 | 162.3 | 5.49 | 1.82 |
| | four together | 15,020 | 14,907 | 14.53 | 2.49 / 2.35 | 622.1 | 21.8 | 7.0 |
| | `zhi_mang_xing` | 3,755 | 3,680 | 3.27 | 0.54 / 0.50 | 140.2 | 5.24 | 1.58 |
| Make Me a Hanzi, 9,574 | `makemeahanzi` | 9,574 | 9,574 | 9.92 | 1.59 / 1.59 | 424.0 | 14.3 | 4.76 |
| | `ma_shan_zheng` | 6,763 | 6,740 | 6.76 | 1.17 / 1.09 | 289.1 | 9.95 | 3.25 |
| | `lxgw_wenkai` | 9,574 | 9,478 | 11.39 | 1.98 / 1.86 | 485.5 | 14.9 | 5.43 |
| | `noto_serif_sc` | 9,574 | 9,414 | 11.20 | 1.92 / 1.81 | 477.3 | 14.7 | 5.34 |
| | four together | 35,485 | 35,207 | 39.26 | 6.67 / 6.35 | 1,675.8 | 53.8 | 18.8 |
| | `zhi_mang_xing` | 6,763 | 6,628 | 6.28 | 1.03 / 0.96 | 269.3 | 9.62 | 3.04 |

- With images and the bit-packed gzip mask: 607.3 GB (GB2312 level 1, four sources) and 1,640.8 GB (all
  characters).
- The registration cache for every registered character of the three main fonts: 11,265 entries (0.46 GB) for
  GB2312 level 1, 25,911 entries (1.06 GB) for all characters.
- The model leaves out worker setup and the last chunks of a run, 4.8 % of the main batch's wall time.

## Bottlenecks

- **Rendering under contention.** Two cameras per row cost 0.48 ms alone and 2.6–2.8 ms per process with eight
  processes; they are 57–58 % of a step at eight workers, while the physics is 8 %. This is why eight workers give
  1.9 times the throughput of two (1,500–1,547 against 778 steps/s).
- **Image storage.** Images are 96.4 % of the stored bytes: 39.0 MB per character at 15 cm. Four sources over
  GB2312 level 1 take 622 GB with images and 21.8 GB without.
- **The paper mask** is 69 % of the bytes without images; it is stored uncompressed.
- **Rows in the air.** At 15 cm, 44 % of a GB2312 character's 895 template rows are pressed (391); the rest are
  travel, approach, plunge and rise. The rise from the paper top to the approach height at `rise_step` takes
  8 mm / 0.5 mm = 16 rows per stroke, 156 rows for the 9.8 strokes of a GB2312 character.
- **Registration** is 0.31–0.36 s per registered character, 7 % of a character's worker time at 8 workers, when it
  is not cached.

## Recommendations

- **Worker count.** Eight workers, the most the 3.5 GB cap holds (432 MiB each); the gain from four to eight is
  1.31 times, and more processes add mostly rendering contention.
- **Registration.** Fill the cache once per pinned font before a large batch, in CPU processes without GPU
  (Phase 2: 2.8–3.0 glyphs/s per process); the GPU workers then spend 1.4 ms per lookup. The cache key changes with
  the configuration or a font file, so a cache cannot be reused across them by mistake.
- **Storage.**
  - With images, GB2312 level 1 in four sources needs about 0.62 TB; all characters about 1.7 TB.
  - Without images (states, actions, arrays, the paper mask), 21.8 GB and 53.8 GB; with the bit-packed gzip mask,
    7.0 GB and 18.8 GB. Images are a function of the recorded state and the paper texture, so they can be rendered
    from it when a consumer needs them; that re-render has not been compared with the stored images.
  - Compressing the paper mask (gzip in HDF5: 8.0 KB; bit-packed + gzip: 3.8 KB) is the largest saving within the
    non-image data.
  - Chunks of 20 characters give 0.7–1.0 GB files at 15 cm.
- **QA.**
  - Registration failures produce no episode: 0.3–1.7 % of the characters of the three main fonts in the batch,
    0.19–0.83 % over GB2312 level 1 in Phase 2.
  - Keep the registration flags with every episode (`JobLog.registration.flags`): flagged characters have a lower
    mean IoU (by 0.007–0.052), and 2.7–21 % of the characters of the main fonts are flagged.
  - An IoU floor of 0.70 marks 0–3.4 % of the characters of the four main sources and 16 % of `zhi_mang_xing`;
    0.75 marks 0.7–22 % and 40 %.
  - Clipping is a source property at 15 cm: 96.7 % of the `ma_shan_zheng` characters clip (mean 7.5 % of the
    samples, p95 21 %), against 0–6 % of the characters of the other main sources; its width error is 1.56 mm mean
    abs against 0.84–0.94 mm.
  - `zhi_mang_xing` is a stress case: 65 % of its characters are flagged and 16 % fall below 0.70.
- **MuJoCo Warp (OPT-009)** batches the physics, which is 8 % of a step at eight workers; the gain depends on
  batching what is not physics. To be measured before a move:
  - batched rendering of the two cameras for N worlds, with one paper texture per world (`BrushInk` writes
    `model.tex_data` of one model);
  - IK for N worlds (`PenIK` solves on the CPU per target);
  - the drift between identical worlds (Phase 3: up to 1.1e−4 in qpos units) against the tip error budget;
  - episodes per hour and GPU memory at the 3.5 GB cap.

## Limits

- One host, one em box size (15 cm), 300 random GB2312 level-1 characters per main source and 100 for
  `zhi_mang_xing`; throughput depends on the other GPU users (single-process rendering 0.48 ms with an idle GPU and
  0.81 ms at 45–65 % load).
- Rows of other character sets are extrapolated from template plans with row ratios measured on GB2312 characters;
  registration failure shares outside GB2312 level 1 are not measured.
- The cache's effect on the wall time is within the run-to-run spread at 128 characters; it is reported as stage
  time.
- No LeRobot export of brush files was made; its size is not measured.
- IoU is measured against the font raster for the kinematic footprint model, not a physical brush.
- The profile uses cProfile, which adds overhead to every Python call; its per-process rates (187–205 steps/s at
  eight processes) agree with the batch's (191–210).
## Reproduction

From the repository root (worktree: add `PYTHONPATH=<worktree>`), in this order; check `nvidia-smi` first:

```bash
F=makemeahanzi,ma_shan_zheng,lxgw_wenkai,noto_serif_sc
C=data/generated/ur3/phase5_glyph_cache
# plan-only step counts (CPU, 12 processes, about 40 s per size)
.venv/bin/python scripts/generate_glyph_batch.py plan --charset makemeahanzi --size 0.15 --workers 12 \
    --out runs/phase5_batch/plan/size_15cm          # also 0.06 -> size_06cm, 0.10 -> size_10cm
# slices: 32 GB2312 characters (seed 1) x four sources, chunks of 4; the files were removed after measuring
MUJOCO_GL=egl .venv/bin/python scripts/generate_glyph_batch.py run --sample 32 --seed 1 --fonts $F --size 0.15 \
    --chunk 4 --workers 8 --run phase5_slice_nocache_w8 --obs-dir runs/phase5_batch/slices/nocache_w8
MUJOCO_GL=egl .venv/bin/python scripts/generate_glyph_batch.py run --sample 32 --seed 1 --fonts $F --size 0.15 \
    --chunk 4 --workers 8 --cache-dir $C --run phase5_slice_cachecold_w8 --obs-dir runs/phase5_batch/slices/cachecold_w8
#   then cachewarm_w8, cachewarm_w4 (--workers 4) and cachewarm_w2 (--workers 2) with the same cache
# main batch and the stress case
MUJOCO_GL=egl .venv/bin/python scripts/generate_glyph_batch.py run --sample 300 --seed 0 --fonts $F --size 0.15 \
    --chunk 20 --workers 8 --cache-dir $C --run phase5_batch --obs-dir runs/phase5_batch/main
MUJOCO_GL=egl .venv/bin/python scripts/generate_glyph_batch.py run --sample 100 --seed 0 --fonts zhi_mang_xing \
    --size 0.15 --chunk 13 --workers 8 --cache-dir $C --run phase5_batch --obs-dir runs/phase5_batch/zhi_mang_xing
# report and contact sheet
.venv/bin/python scripts/report_glyph_batch.py tables --runs runs/phase5_batch/slices/{nocache_w8,cachecold_w8,cachewarm_w8,cachewarm_w4,cachewarm_w2} \
    runs/phase5_batch/main runs/phase5_batch/zhi_mang_xing --storage runs/phase5_batch/main \
    --quality runs/phase5_batch/main runs/phase5_batch/zhi_mang_xing --plan runs/phase5_batch/plan/size_15cm \
    --out runs/phase5_batch/report.json
.venv/bin/python scripts/report_glyph_batch.py sheet --runs runs/phase5_batch/main runs/phase5_batch/zhi_mang_xing \
    --cache-dir $C --out runs/phase5_batch/contact_sheet.png
# profile of the episode loop: one process (p1), then eight at once (p8_0 ... p8_7)
MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/profile_glyph_episodes.py --chars 16 \
    --out runs/phase5_batch/profile/p1
```

The batch's canonical files are `data/generated/ur3/phase5_batch/<font>/chunk_<k>.canonical.h5` (51.8 GB) and the
registration cache `data/generated/ur3/phase5_glyph_cache/` (44.6 MB).
