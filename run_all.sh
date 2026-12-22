#!/bin/bash
# Exact-reasoner suite on CPU. Writes to $AGM_RESULTS (default results_repro/).
# Usage: bash run_all.sh            (AGM_WORKERS sets the number of processes, default 2)
set -e
cd "$(dirname "$0")"
python3 test_logic.py
python3 test_case_determinism.py
for e in main sweep_s emb sweep_k sweep_inert sweep_limit noise stream scale; do python3 run_suite.py $e; done
python3 diagnostic.py
python3 analyze.py
