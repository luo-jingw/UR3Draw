#!/usr/bin/env bash
# MuJoCo grid of the engine comparison: full case set per bristle-model variant, plus timestep, stiffness and
# friction sensitivity on the sensitivity case set. PYTHON overrides the interpreter (default: the project .venv).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
P="${PYTHON:-.venv/bin/python}"
B=experiments/engine_compare/mujoco_bench.py
O=runs/engines/comparison/mujoco
export PYTHONPATH=$PWD
$P $B --variant dry --cohesion 0 --cases full --out $O/full/dry
$P $B --variant wet --cohesion 3 --cases full --out $O/full/wet_c3
$P $B --variant wet --cohesion 30 --cases full --out $O/full/wet_c30
$P $B --variant flex --cases full --out $O/full/flex
$P $B --variant cable_wet --cohesion 3 --cases reduced --out $O/reduced/cable_wet_c3
for v in "dry 0" "wet 3" "flex 0"; do set -- $v
  for dt in 0.0005 0.001 0.002; do for ks in 0.33 1 3; do
    $P $B --variant $1 --cohesion $2 --cases sensitivity --timestep $dt --stiffness-scale $ks --out $O/sens/$1_c$2_dt${dt}_k${ks}
  done; done
  for mu in 0.15 0.5; do
    $P $B --variant $1 --cohesion $2 --cases sensitivity --friction $mu --out $O/sens/$1_c$2_mu$mu
  done
done
echo GRID_DONE
