#!/usr/bin/env bash
# Installs BURGER at the pinned commit with its CPU, export, ManiSkill and LIBERO environments, installs the project
# environment (.venv), then runs BURGER's backend verification for ManiSkill and LIBERO.
# Usage: bash scripts/setup_burger.sh [verify_output_dir]
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BURGER_DIR="$ROOT_DIR/third_party/BURGER"
BURGER_URL=https://github.com/Qxjyqzw/BURGER.git
BURGER_COMMIT=dc9f782e432a4b3c2a3a319a4a57286fc8922225
VERIFY_DIR="${1:-$ROOT_DIR/runs/burger/setup}"

if [[ ! -d "$BURGER_DIR/.git" ]]; then
  git clone "$BURGER_URL" "$BURGER_DIR"
fi
git -C "$BURGER_DIR" checkout --detach -q "$BURGER_COMMIT"
if [[ "$(git -C "$BURGER_DIR" rev-parse HEAD)" != "$BURGER_COMMIT" ]] || [[ -n "$(git -C "$BURGER_DIR" status --porcelain)" ]]; then
  echo "third_party/BURGER must be a clean checkout of $BURGER_COMMIT" >&2
  exit 1
fi

# BURGER's setup scripts run from the BURGER directory, so uv does not resolve this repository's pyproject.toml.
(cd "$BURGER_DIR" && bash scripts/setup_cpu.sh)
(cd "$BURGER_DIR" && bash scripts/setup_export.sh)
(cd "$BURGER_DIR" && bash scripts/setup_maniskill.sh)
# BURGER pins torch 2.6.0+cu124, whose kernels stop at sm_90. The RTX 5090 is sm_120, which needs a CUDA 12.8 build.
MANISKILL_PY="$BURGER_DIR/.venv-maniskill/bin/python"
UV_NO_CONFIG=1 uv pip install --python "$MANISKILL_PY" 'torch==2.7.0' --index-url https://download.pytorch.org/whl/cu128
"$MANISKILL_PY" -c 'import torch; assert torch.zeros(1, device="cuda").add(1).item() == 1; print("torch", torch.__version__, "runs on", torch.cuda.get_device_name(0))'
UV_NO_CONFIG=1 uv pip freeze --python "$MANISKILL_PY" > "$BURGER_DIR/.venv-maniskill/installed-requirements.txt"
(cd "$BURGER_DIR" && bash scripts/setup_libero.sh)
(cd "$ROOT_DIR" && uv sync)

mkdir -p "$VERIFY_DIR"
bash "$BURGER_DIR/scripts/verify_backend.sh" maniskill "$VERIFY_DIR/verify_maniskill"
bash "$BURGER_DIR/scripts/verify_backend.sh" libero "$VERIFY_DIR/verify_libero"
