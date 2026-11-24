#!/usr/bin/env bash
# Flex continuum tuft on the sensitivity case set: wave-speed (mass and timestep) convergence, mesh resolution,
# Poisson ratio; then the full case set for the quasi-static configuration used by the footprint fit.
# PYTHON overrides the interpreter (default: the project .venv).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
P="${PYTHON:-.venv/bin/python}"
B=experiments/engine_compare/mujoco_bench.py
O=runs/engines/comparison/mujoco
export PYTHONPATH=$PWD
# wave speed 0.33, 0.66, 1.32 m/s at a constant wave speed x timestep
for cfg in "0.3 0.0005" "0.075 0.00025" "0.019 0.000125"; do set -- $cfg
  $P $B --variant flex --cases sensitivity --flex-rings 3 --flex-layers 11 --flex-mass $1 --timestep $2 \
    --out $O/flex_grid/r3_l11_m$1_dt$2
done
for mesh in "2 11" "3 21" "4 11"; do set -- $mesh
  $P $B --variant flex --cases sensitivity --flex-rings $1 --flex-layers $2 --flex-mass 0.019 --timestep 0.000125 \
    --out $O/flex_grid/r$1_l$2_m0.019_dt0.000125
done
$P $B --variant flex --cases sensitivity --flex-rings 3 --flex-layers 11 --flex-mass 0.019 --timestep 0.000125 \
  --flex-poisson 0.45 --out $O/flex_grid/r3_l11_m0.019_dt0.000125_nu0.45
$P $B --variant flex --cases full --flex-rings 3 --flex-layers 11 --flex-mass 0.019 --timestep 0.000125 \
  --out $O/full/flex_qs
# mesh convergence of the quasi-static configuration over depths and headings
for mesh in "3 21" "4 11"; do set -- $mesh
  $P $B --variant flex --cases reduced --flex-rings $1 --flex-layers $2 --flex-mass 0.019 --timestep 0.000125 \
    --out $O/flex_grid/reduced_r$1_l$2_m0.019_dt0.000125
done
echo FLEX_GRID_DONE
