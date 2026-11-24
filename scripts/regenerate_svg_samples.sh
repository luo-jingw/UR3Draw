#!/usr/bin/env bash
# Regenerates the 132 BURGER SVG samples on one BURGER backend with `burger generate`, then checks the canonical file
# and its LeRobot export with `burger check`.
#
# 1. Links data/burger_hf/svg_samples/single/<category>/<category>_001.svg into one flat directory,
#    data/generated/burger/svg_samples_flat/ (relative links). BURGER orders the SVGs by sorted file name; the position
#    in that order is the episode's svg_index.
# 2. Runs third_party/BURGER/scripts/generate.sh with BURGER's generate defaults (trajectory, 128 x 128 cameras with the
#    wrist camera, seed 0, backend options except max_dots) and these settings: --object_name svg_samples,
#    --source_desc "draw the sketch" (one instruction for every SVG of the run), --parallel <parallel>,
#    --format canonical,lerobot, --lerobot_repo_name svg_samples-<backend>, --backend_option max_dots=2532.
#    max_dots is the size of the ink-dot pool; a backend stops with "Ink capacity exceeded" when an episode needs more
#    dots. Both backends place at most one dot per control step, and the longest SVG sample has 2,531 waypoints, so an
#    episode has at most 2,532 steps (ManiSkill records one hold row after the waypoints). Output (BURGER's layout):
#    data/generated/burger/<backend>/svg_samples/<backend>/{svg_samples.canonical.h5, svg_samples-<backend>/,
#    generation_summary.json} and, for libero, work/.
# 3. Samples GPU memory every second while generation runs: device memory in use, and the memory of the processes of
#    this run (its session) from the nvidia-smi process table, which lists compute and graphics (EGL, Vulkan)
#    contexts. The run is stopped when free device memory falls below MIN_FREE_MIB or the run's own memory exceeds
#    RUN_MAX_MIB.
# 4. `burger check --expected_episodes 132 --lerobot ...`: validate_file(require_painter=True), LeRobot readback of
#    every numeric row, and decoding of each episode's first, middle and last video frame.
# 5. Disk usage of the outputs.
# Logs and measurements go to runs/burger/regenerated/<backend>/. Numerical libraries run single-threaded in every process.
#
# Usage: bash scripts/regenerate_svg_samples.sh <maniskill|libero> <parallel>
#   MIN_FREE_MIB (default 12288) and RUN_MAX_MIB (default 4096) override the GPU guards.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="${1:?Usage: bash scripts/regenerate_svg_samples.sh <maniskill|libero> <parallel>}"
PARALLEL="${2:?Usage: bash scripts/regenerate_svg_samples.sh <maniskill|libero> <parallel>}"
MIN_FREE_MIB="${MIN_FREE_MIB:-12288}"
RUN_MAX_MIB="${RUN_MAX_MIB:-4096}"
BURGER_DIR="$ROOT_DIR/third_party/BURGER"
SVG_SOURCE="$ROOT_DIR/data/burger_hf/svg_samples/single"
SVG_FLAT="$ROOT_DIR/data/generated/burger/svg_samples_flat"
OUTPUT_ROOT="$ROOT_DIR/data/generated/burger/$BACKEND"
OBJECT_NAME=svg_samples
REPO_NAME="$OBJECT_NAME-$BACKEND"
RUN_DIR="$OUTPUT_ROOT/$OBJECT_NAME/$BACKEND"
LOG_DIR="$ROOT_DIR/runs/burger/regenerated/$BACKEND"
SVG_COUNT=132
MAX_DOTS=2532

case "$BACKEND" in maniskill|libero) ;; *) echo "backend must be maniskill or libero" >&2; exit 1;; esac
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# 1. Flat SVG directory.
mkdir -p "$SVG_FLAT" "$LOG_DIR"
for svg in "$SVG_SOURCE"/*/*_001.svg; do
  category="$(basename "$(dirname "$svg")")"
  ln -sfn "../../../burger_hf/svg_samples/single/$category/$(basename "$svg")" "$SVG_FLAT/$(basename "$svg")"
done
linked="$(find "$SVG_FLAT" -name '*.svg' -type l -readable | wc -l)"
if [[ "$linked" != "$SVG_COUNT" ]]; then
  echo "$SVG_FLAT holds $linked readable SVG links, expected $SVG_COUNT" >&2
  exit 1
fi

# gpu_sampler <session id> <csv>: one row per second while the session leader lives.
gpu_sampler() {
  local sid="$1" csv="$2"
  echo "unix_s,device_used_mib,device_total_mib,run_used_mib,run_processes" > "$csv"
  while kill -0 "$sid" 2>/dev/null; do
    local now device total run=0 procs=0 pid mem
    now="$(date +%s.%N)"
    IFS=', ' read -r device total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits)
    while read -r pid mem; do
      if [[ "$(ps -o sid= -p "$pid" 2>/dev/null | tr -d ' ')" == "$sid" ]]; then
        run=$((run + ${mem%MiB})); procs=$((procs + 1))
      fi
    done < <(nvidia-smi | awk '/Processes:/ {table = 1} table && $NF == "|" && $(NF - 1) ~ /^[0-9]+MiB$/ {print $5, $(NF - 1)}')
    echo "$now,$device,$total,$run,$procs" >> "$csv"
    if (( total - device < MIN_FREE_MIB || run > RUN_MAX_MIB )); then
      echo "GPU guard: free $((total - device)) MiB (minimum $MIN_FREE_MIB), run $run MiB (maximum $RUN_MAX_MIB); stopping the run" \
        | tee -a "$LOG_DIR/gpu_guard.txt" >&2
      kill -TERM -- "-$sid" 2>/dev/null || true
    fi
    sleep 1
  done
}

# 2-3. Generation in its own session, with the GPU sampler.
nvidia-smi > "$LOG_DIR/nvidia_smi_before.txt"
rm -f "$LOG_DIR/gpu_guard.txt"
setsid /usr/bin/time -v -o "$LOG_DIR/time_generate.txt" \
  bash "$BURGER_DIR/scripts/generate.sh" \
  --backend "$BACKEND" --svg_dir "$SVG_FLAT" --output_dir "$OUTPUT_ROOT" \
  --object_name "$OBJECT_NAME" --source_desc "draw the sketch" \
  --parallel "$PARALLEL" --format canonical,lerobot --lerobot_repo_name "$REPO_NAME" \
  --backend_option "max_dots=$MAX_DOTS" \
  --summary_json "$LOG_DIR/generation_summary.json" \
  > "$LOG_DIR/generate.log" 2>&1 &
RUN_SID=$!
gpu_sampler "$RUN_SID" "$LOG_DIR/gpu_samples.csv" &
SAMPLER_PID=$!
status=0
wait "$RUN_SID" || status=$?
wait "$SAMPLER_PID" || true
echo "generate exit status $status" | tee -a "$LOG_DIR/generate.log"
if [[ "$status" != 0 ]]; then
  exit "$status"
fi

# 4. BURGER's structural check and LeRobot readback.
PATH="$BURGER_DIR/.venv-lerobot-export/bin:$PATH" PYTHONPATH="$BURGER_DIR" \
  /usr/bin/time -v -o "$LOG_DIR/time_check.txt" \
  "$BURGER_DIR/.venv-lerobot-export/bin/python" -m burger check \
  --canonical "$RUN_DIR/$OBJECT_NAME.canonical.h5" --expected_episodes "$SVG_COUNT" --lerobot "$RUN_DIR/$REPO_NAME" \
  > "$LOG_DIR/check.json" 2> "$LOG_DIR/check.log"

# 5. Disk usage, bytes: the canonical file, the LeRobot export, then the whole run directory (separate calls; du
#    counts a path only once per call).
du -sb "$RUN_DIR/$OBJECT_NAME.canonical.h5" "$RUN_DIR/$REPO_NAME" > "$LOG_DIR/disk_usage.tsv"
du -sb "$RUN_DIR" >> "$LOG_DIR/disk_usage.tsv"
cat "$LOG_DIR/disk_usage.tsv"
