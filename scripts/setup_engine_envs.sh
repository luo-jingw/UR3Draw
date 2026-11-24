#!/usr/bin/env bash
# Creates one virtualenv per simulation engine for the engine comparison (experiments/engine_compare/), under
# third_party/engines/<engine>/.venv, and records the install time, the on-disk size and the installed packages in
# runs/engines/comparison/install/<engine>.{json,txt}. The engines are not dependencies of the project package.
# Usage: bash scripts/setup_engine_envs.sh <engine> [<engine> ...]   engines: genesis pybullet newton isaacsim
# Isaac Sim runs need the NVIDIA Omniverse licence agreement accepted through OMNI_KIT_ACCEPT_EULA=YES.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINES_DIR="$ROOT_DIR/third_party/engines"
RECORD_DIR="$ROOT_DIR/runs/engines/comparison/install"
mkdir -p "$ENGINES_DIR" "$RECORD_DIR"

# Pinned versions (PyPI, 2026-11-20).
GENESIS_VERSION=1.4.7
GENESIS_TORCH=2.9.1          # CUDA 12.8 build (RTX 5090 is sm_120); Genesis 1.4.7 warns on torch < 2.8
PYBULLET_VERSION=3.2.7       # wheels exist for CPython <= 3.11 only
NEWTON_VERSION=1.8.0         # extra [sim] pins mujoco~=3.17 and mujoco-warp~=3.17
ISAACSIM_VERSION=6.2.0.0     # Python 3.12 wheels on the NVIDIA index; extras [all,extscache] bundle the Kit extensions
NVIDIA_INDEX=https://pypi.nvidia.com
TORCH_INDEX=https://download.pytorch.org/whl/cu128

install_genesis() {
  local venv="$1"
  uv venv -q --python 3.12 "$venv"
  UV_NO_CONFIG=1 uv pip install -q --python "$venv/bin/python" "torch==$GENESIS_TORCH" --index-url "$TORCH_INDEX"
  UV_NO_CONFIG=1 uv pip install -q --python "$venv/bin/python" "genesis-world==$GENESIS_VERSION"
}

install_pybullet() {
  local venv="$1"
  uv venv -q --python 3.11 "$venv"
  UV_NO_CONFIG=1 uv pip install -q --python "$venv/bin/python" "pybullet==$PYBULLET_VERSION" numpy
}

install_newton() {
  local venv="$1"
  uv venv -q --python 3.12 "$venv"
  # trimesh: add_mjcf loads meshes with it; pillow: PNG output of the pipeline check
  UV_NO_CONFIG=1 uv pip install -q --python "$venv/bin/python" "newton[sim]==$NEWTON_VERSION" "trimesh==5.2.1" "pillow==13.0.0"
}

install_isaacsim() {
  local venv="$1"
  uv venv -q --python 3.12 "$venv"
  # pip semantics: a package found on both indexes resolves over all their versions (mujoco-usd-converter is on both,
  # the pinned version only on PyPI), which uv allows only with unsafe-best-match.
  UV_NO_CONFIG=1 uv pip install -q --python "$venv/bin/python" "isaacsim[all,extscache]==$ISAACSIM_VERSION" \
    --extra-index-url "$NVIDIA_INDEX" --index-strategy unsafe-best-match
}

for engine in "$@"; do
  venv="$ENGINES_DIR/$engine/.venv"
  if [[ -d "$venv" ]]; then
    echo "$venv exists; remove it to reinstall" >&2
    exit 1
  fi
  mkdir -p "$ENGINES_DIR/$engine"
  start=$(date +%s)
  case "$engine" in
    genesis) install_genesis "$venv" ;;
    pybullet) install_pybullet "$venv" ;;
    newton) install_newton "$venv" ;;
    isaacsim) install_isaacsim "$venv" ;;
    *) echo "unknown engine $engine" >&2; exit 1 ;;
  esac
  seconds=$(( $(date +%s) - start ))
  bytes=$(du -sb "$venv" | cut -f1)
  UV_NO_CONFIG=1 uv pip freeze --python "$venv/bin/python" > "$RECORD_DIR/$engine.txt"
  printf '{"engine": "%s", "install_seconds": %d, "venv_bytes": %d, "python": "%s"}\n' \
    "$engine" "$seconds" "$bytes" "$("$venv/bin/python" -c 'import platform; print(platform.python_version())')" \
    > "$RECORD_DIR/$engine.json"
  echo "$engine: ${seconds} s, ${bytes} bytes"
done
