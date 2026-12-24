#!/bin/bash
# Analysis of the recorded potentials. Usage: bash run_all.sh DATABASE TABLES FIGURES [MODEL_TABLES]
# MODEL_TABLES: folder with triples.csv from code_models, which holds the limits. Default: ../tables_models
set -e; cd "$(dirname "$0")"; mkdir -p "$2" "$3"
M="${4:-../tables_models}"
python3 20_real_pairs.py "$1" "$2" "$M"; python3 22_real_summary.py "$2"; python3 23_figure.py "$1" "$2" "$3" "$M"
