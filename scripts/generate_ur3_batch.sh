#!/usr/bin/env bash
# UR3 batch: the 10 categories of painter-real/real_10class_100, the first EPISODES (100) episode indices of each
# category's painter-libero-single-v6 directory, drawn on UR3 by scripts/generate_ur3.py (published source). One
# canonical file per category; its language is the episodes' task ("draw a <category>").
#
# Commands:
#   project            Projected size before the batch: the rows of the first EPISODES episodes per category
#                      (meta/episodes.jsonl) times the bytes per row of the Phase 6 published-source run
#                      (runs/burger/generator/published_check/generate_summary.json: canonical bytes per row, LeRobot export bytes
#                      per frame). Writes $OBS_ROOT/projection.json; exits with status 2 when the projection (canonical
#                      + export) is not below STOP_BYTES (150 GB), the stop rule of plan.md Phase 7.
#   run [category...]  project, then for each category (default all 10, in CATEGORIES order):
#                      1. generation: generate_ur3.py published ... --run $RUN --name <category> --obs-dir
#                         $OBS_ROOT/<category>, without --export. Workers: MAX_WORKERS (9), fewer when the device's
#                         free memory minus MIN_FREE_MIB and GPU_MARGIN_MIB does not hold WORKER_MIB (426 MiB, the
#                         measured memory of one worker) per worker. generate_ur3.py stops a run that breaks the GPU
#                         budget (free memory below 12,288 MiB, or its processes above 4,096 MiB).
#                      2. in the background, after the previous category's export has finished: BURGER's LeRobot export
#                         (third_party/BURGER/.venv-lerobot-export, burger.data.exporters.export) to
#                         data/generated/ur3/$RUN/lerobot/<category>/, then `burger check --lerobot` (every numeric row
#                         against the canonical file, three frames per episode decoded). One export runs at a time, beside
#                         the next category's generation (OPT-001).
#                      Device memory is sampled every second for the whole run ($OBS_ROOT/gpu_device.csv). Each step's
#                      start and end go to $OBS_ROOT/timeline.csv. Then summary.
#   summary            Per category from the outputs ($OBS_ROOT/categories.csv, $OBS_ROOT/batch_summary.json):
#                      episodes and steps written; episodes with IK non-convergence, with rig-boundary or speed
#                      violations, in a boundary band, with arm contacts; per-episode tip error p95 and coverage
#                      (p50 / max, min); per-episode Chamfer distance from the UR3 ink to the pen-down targets in
#                      BURGER's painter frame (InkMetrics.chamfer; ink through PainterFrame.to_painter and
#                      CanvasMap.to_burger, targets arrays/burger_targets_painter with z < 0.035 m); disk bytes of the
#                      canonical file and the export; generation, export and check times; GPU peaks; burger check result.
#                      Overall: totals, wall time of the batch and the sum of its steps, device memory peak and minimum
#                      free over the batch.
#
# Usage (repository root): MUJOCO_GL=egl bash scripts/generate_ur3_batch.sh run
#   RUN (default libero_real10) and OBS_ROOT (default runs/burger/batch) override the output locations, EPISODES (default
#   100) the episodes per category.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT_DIR/.venv/bin/python"
EXPORT_PY="$ROOT_DIR/third_party/BURGER/.venv-lerobot-export/bin/python"
LIBERO_DIR="$ROOT_DIR/data/burger_hf/painter-libero-single-v6"
REAL_TASKS="$ROOT_DIR/data/burger_hf/painter-real/real_10class_100/meta/tasks.jsonl"
PHASE6_SUMMARY="$ROOT_DIR/runs/burger/generator/published_check/generate_summary.json"
RUN="${RUN:-libero_real10}"
RUN_DIR="$ROOT_DIR/data/generated/ur3/$RUN"
OBS_ROOT="${OBS_ROOT:-$ROOT_DIR/runs/burger/batch}"
CATEGORIES=(alarm_clock backpack bicycle birthday_cake butterfly elephant guitar horse police_car train)
EPISODES="${EPISODES:-100}"
MAX_WORKERS=9
WORKER_MIB=426        # GPU memory of one generate_ur3.py worker (docs/ur3_generator.md)
MIN_FREE_MIB=12288    # device memory that stays free
GPU_MARGIN_MIB=512    # headroom above MIN_FREE_MIB when sizing the workers
STOP_BYTES=150000000000
SAMPLER_PID=""

COMMAND="${1:?Usage: bash scripts/generate_ur3_batch.sh <project|run|summary> [category...]}"
shift
mkdir -p "$OBS_ROOT"

project() {
  "$PY" - "$LIBERO_DIR" "$REAL_TASKS" "$PHASE6_SUMMARY" "$OBS_ROOT/projection.json" "$EPISODES" "$STOP_BYTES" \
    "${CATEGORIES[@]}" <<'PYTHON'
import json
import sys
from pathlib import Path

libero, tasks, phase6, out = (Path(a) for a in sys.argv[1:5])
episodes, stop_bytes = int(sys.argv[5]), int(sys.argv[6])
categories = sys.argv[7:]
real = {json.loads(line)["task"].split(" ", 1)[1].replace(" ", "_") for line in tasks.read_text().splitlines()}
if real != set(categories):
    raise SystemExit(f"categories {sorted(categories)} differ from {tasks}: {sorted(real)}")
summary = json.loads(phase6.read_text())
canonical_per_row = float(summary["disk"]["bytes_per_row_pooled"])
export_per_row = summary["export"]["bytes"] / summary["export"]["total_frames"]
rows = {}
for category in categories:
    lengths = {}
    for line in (libero / category / "meta/episodes.jsonl").read_text().splitlines():
        row = json.loads(line)
        lengths[int(row["episode_index"])] = int(row["length"])
    selected = sorted(lengths)[:episodes]
    if len(selected) != episodes:
        raise SystemExit(f"{category}: {len(lengths)} episodes, {episodes} needed")
    rows[category] = dict(episodes=len(selected), rows=sum(lengths[e] for e in selected),
                          longest=max(lengths[e] for e in selected))
total_rows = sum(r["rows"] for r in rows.values())
projection = dict(
    episodes_per_category=episodes, categories=rows, total_rows=total_rows,
    canonical_bytes_per_row=canonical_per_row, export_bytes_per_row=export_per_row,
    projected_canonical_bytes=total_rows * canonical_per_row, projected_export_bytes=total_rows * export_per_row,
    projected_bytes=total_rows * (canonical_per_row + export_per_row), stop_bytes=stop_bytes,
    source=str(phase6))
projection["below_stop"] = projection["projected_bytes"] < stop_bytes
out.write_text(json.dumps(projection, indent=2) + "\n")
print(json.dumps({k: v for k, v in projection.items() if k != "categories"}, indent=2))
sys.exit(0 if projection["below_stop"] else 2)
PYTHON
}

summary() {
  "$PY" - "$RUN_DIR" "$OBS_ROOT" "$EPISODES" "${CATEGORIES[@]}" <<'PYTHON'
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from burger.pipeline.svg_trajectory import TOUCH_Z_THRESHOLD

from draw_metrics.ink_metrics import InkMetrics
from ur3_draw.config.canvas_config import CanvasMap
from ur3_draw.kinematics.painter_frame import PainterFrame

run_dir, obs_root = Path(sys.argv[1]), Path(sys.argv[2])
episodes, categories = int(sys.argv[3]), sys.argv[4:]
MM = 1e3


def tree_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def chamfer_to_targets(canonical: Path) -> np.ndarray:
    """Per episode, mm: UR3 ink in BURGER's painter frame against the pen-down targets."""
    out = []
    with h5py.File(canonical, "r") as f:
        for name in sorted(f["episodes"], key=lambda s: int(s.split("_")[1])):
            g = f["episodes"][name]
            raw = json.loads(g.attrs["canvas_map"])
            canvas_map = CanvasMap(scale=float(raw["scale"]), burger_centre_xy=tuple(raw["burger_centre_xy"]),
                                   ur3_centre_xy=tuple(raw["ur3_centre_xy"]), paper_top_z=float(raw["paper_top_z"]))
            frame = PainterFrame(origin_world=g["obs/pen_tip_world"][0] - g["obs/pen_tip_painter"][0])
            ink = canvas_map.to_burger(frame.to_painter(g["arrays/ink_dots_xyz"][:]))[:, :2]
            targets = g["arrays/burger_targets_painter"][:]
            out.append(MM * InkMetrics.chamfer(ink, targets[targets[:, 2] < TOUCH_Z_THRESHOLD, :2]))
    return np.array(out)


timeline = {}
if (obs_root / "timeline.csv").exists():
    for row in csv.DictReader(open(obs_root / "timeline.csv")):
        timeline[(row["category"], row["step"])] = (float(row["start_unix"]), float(row["end_unix"]))
rows = []
for category in categories:
    obs = obs_root / category
    canonical = run_dir / f"{category}.canonical.h5"
    export_dir = run_dir / "lerobot" / category
    if not (obs / "generate_summary.json").exists():
        continue
    gen = json.loads((obs / "generate_summary.json").read_text())
    check = json.loads((obs / "check.json").read_text()) if (obs / "check.json").exists() else {}
    info = json.loads((export_dir / "meta/info.json").read_text()) if (export_dir / "meta/info.json").exists() else {}
    ep = list(csv.DictReader(open(obs / "episodes.csv")))
    num = {k: np.array([float(e[k]) for e in ep]) for k in ep[0] if k != "category"}
    violation = (num["limits_joint_speed_violations"] + num["limits_tip_speed_violations"]
                 + num["limits_elbow_below_min"] + num["limits_wrist_axis_below_min"]) > 0
    band = (num["limits_elbow_in_band"] + num["limits_wrist_axis_in_band"]) > 0
    chamfer = chamfer_to_targets(canonical)
    span = {step: timeline.get((category, step)) for step in ("generate", "export", "check")}
    rows.append(dict(
        category=category, language=gen["language"], episodes=gen["validate_file"]["num_episodes"],
        steps=gen["validate_file"]["total_steps"], workers=gen["workers"],
        ik_nonconverged_episodes=int(np.sum(num["ik_nonconverged"] > 0)),
        violation_episodes=int(np.sum(violation)), band_episodes=int(np.sum(band)),
        contact_episodes=int(np.sum(num["contact_steps"] > 0)),
        tip_error_p95_mm_p50=float(np.percentile(num["tip_error_p95"], 50) * MM),
        tip_error_p95_mm_max=float(num["tip_error_p95"].max() * MM),
        tip_error_mean_mm_p50=float(np.percentile(num["tip_error_mean"], 50) * MM),
        tip_error_pen_down_mean_mm_p50=float(np.percentile(num["tip_error_pen_down_mean"], 50) * MM),
        coverage_min=float(num["ink_coverage"].min()), coverage_p50=float(np.percentile(num["ink_coverage"], 50)),
        chamfer_targets_mm_p50=float(np.percentile(chamfer, 50)), chamfer_targets_mm_max=float(chamfer.max()),
        min_elbow_deg=float(num["limits_min_elbow_deg"].min()), max_joint_speed=float(num["limits_max_joint_speed"].max()),
        canonical_bytes=canonical.stat().st_size, export_bytes=tree_bytes(export_dir) if export_dir.exists() else 0,
        canonical_bytes_per_row=canonical.stat().st_size / gen["validate_file"]["total_steps"],
        generate_s=gen["wall_s"]["generate"], steps_per_s=gen["steps_per_s"]["run"],
        worker_steps_per_s_min=min(gen["steps_per_s"]["per_worker_run_only"]),
        worker_steps_per_s_max=max(gen["steps_per_s"]["per_worker_run_only"]),
        worker_peak_rss_mib_max=max(w["peak_rss_mib"] for w in gen["workers_detail"]),
        gpu_peak_run_mib=gen["gpu"]["peak_run_mib"], gpu_min_free_mib=gen["gpu"]["min_free_mib"],
        export_s=(span["export"][1] - span["export"][0]) if span["export"] else float("nan"),
        check_s=(span["check"][1] - span["check"][0]) if span["check"] else float("nan"),
        check_readback=check.get("lerobot_readback", ""), check_episodes=check.get("num_episodes", 0),
        lerobot_episodes=info.get("total_episodes", 0), lerobot_frames=info.get("total_frames", 0)))
with open(obs_root / "categories.csv", "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
device = np.loadtxt(obs_root / "gpu_device.csv", delimiter=",", ndmin=2) if (obs_root / "gpu_device.csv").exists() else None
starts = [s for s, _ in timeline.values()]
ends = [e for _, e in timeline.values()]
overall = dict(
    categories=len(rows), episodes=sum(r["episodes"] for r in rows), steps=sum(r["steps"] for r in rows),
    canonical_bytes=sum(r["canonical_bytes"] for r in rows), export_bytes=sum(r["export_bytes"] for r in rows),
    lerobot_episodes=sum(r["lerobot_episodes"] for r in rows), lerobot_frames=sum(r["lerobot_frames"] for r in rows),
    checks_passed=sum(1 for r in rows if r["check_readback"] and r["check_episodes"] == r["episodes"]),
    wall_s=(max(ends) - min(starts)) if timeline else float("nan"),
    sum_of_steps_s=sum(e - s for s, e in timeline.values()),
    generate_s=sum(r["generate_s"] for r in rows), export_s=sum(r["export_s"] for r in rows),
    check_s=sum(r["check_s"] for r in rows),
    gpu_peak_run_mib=max(r["gpu_peak_run_mib"] for r in rows),
    gpu_min_free_mib_generation=min(r["gpu_min_free_mib"] for r in rows),
    device_samples=0 if device is None else len(device),
    device_peak_used_mib=None if device is None else float(device[:, 1].max()),
    device_min_free_mib=None if device is None else float((device[:, 2] - device[:, 1]).min()))
(obs_root / "batch_summary.json").write_text(json.dumps(dict(overall=overall, categories=rows), indent=2) + "\n")
print(json.dumps(overall, indent=2))
PYTHON
}

stamp() { date +%s.%N; }

workers_for_budget() {
  local used total n
  IFS=', ' read -r used total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
  n=$(( (total - used - MIN_FREE_MIB - GPU_MARGIN_MIB) / WORKER_MIB ))
  (( n > MAX_WORKERS )) && n=$MAX_WORKERS
  echo "$n"
}

export_category() {
  local category="$1" t0 t1 t2
  local obs="$OBS_ROOT/$category" canonical="$RUN_DIR/$category.canonical.h5"
  t0="$(stamp)"
  /usr/bin/time -v -o "$obs/time_export.txt" "$EXPORT_PY" -m burger.data.exporters.export --canonical "$canonical" \
    --format lerobot --out_dir "$RUN_DIR/lerobot" --lerobot_repo_name "$category" --overwrite > "$obs/export.log" 2>&1
  t1="$(stamp)"
  /usr/bin/time -v -o "$obs/time_check.txt" "$EXPORT_PY" -m burger check --canonical "$canonical" \
    --expected_episodes "$EPISODES" --lerobot "$RUN_DIR/lerobot/$category" > "$obs/check.json" 2> "$obs/check.log"
  t2="$(stamp)"
  echo "$category,export,$t0,$t1" >> "$OBS_ROOT/timeline.csv"
  echo "$category,check,$t1,$t2" >> "$OBS_ROOT/timeline.csv"
}

run() {
  local selected=("$@") category workers t0 t1 export_pid=""
  (( ${#selected[@]} )) || selected=("${CATEGORIES[@]}")
  [[ "${MUJOCO_GL:-}" == egl ]] || { echo "set MUJOCO_GL=egl" >&2; exit 1; }
  project
  [[ -f "$OBS_ROOT/timeline.csv" ]] || echo "category,step,start_unix,end_unix" > "$OBS_ROOT/timeline.csv"
  ( while :; do
      echo "$(stamp),$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ' ')"
      sleep 1
    done ) >> "$OBS_ROOT/gpu_device.csv" &
  SAMPLER_PID=$!
  trap 'kill "$SAMPLER_PID" 2>/dev/null || true' EXIT
  for category in "${selected[@]}"; do
    workers="$(workers_for_budget)"
    if (( workers < 1 )); then
      echo "$category: free device memory does not hold one worker above $MIN_FREE_MIB + $GPU_MARGIN_MIB MiB" >&2
      exit 1
    fi
    mkdir -p "$OBS_ROOT/$category"
    echo "[batch] $category: generation with $workers workers"
    t0="$(stamp)"
    /usr/bin/time -v -o "$OBS_ROOT/$category/time_generate.txt" "$PY" "$ROOT_DIR/scripts/generate_ur3.py" published \
      --dataset-dir "$LIBERO_DIR/$category" --category "$category" --episodes "$EPISODES" --run "$RUN" \
      --name "$category" --workers "$workers" --obs-dir "$OBS_ROOT/$category" > "$OBS_ROOT/$category/generate.log" 2>&1
    t1="$(stamp)"
    echo "$category,generate,$t0,$t1" >> "$OBS_ROOT/timeline.csv"
    if [[ -n "$export_pid" ]]; then
      wait "$export_pid"
    fi
    echo "[batch] $category: export and check in the background"
    export_category "$category" &
    export_pid=$!
  done
  wait "$export_pid"
  summary
}

case "$COMMAND" in
  project) project ;;
  run) run "$@" ;;
  summary) summary ;;
  *) echo "unknown command $COMMAND" >&2; exit 1 ;;
esac
