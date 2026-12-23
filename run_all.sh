#!/usr/bin/env bash
# Runs all experiments. Maps are stored in ./cache and scores in ./results.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python mapping_methods.py
python run_all_benchmark_experiments.py
python run_all_simulation_experiments.py
python run_all_scaled_class_experiments.py
python run_all_variant_experiments.py
python run_all_tuned_method_experiments.py
python run_all_layout_experiments.py
python run_all_scaling_experiments.py
python run_all_single_cell_experiments.py
