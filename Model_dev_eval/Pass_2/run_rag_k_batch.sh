#!/bin/bash

# Navigate to repo root relative to this script's location
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_DIR"

# Python interpreter — set PYTHON env variable before running,
# or activate your conda environment first (then just use: PYTHON=python)
PYTHON="${PYTHON:-/home/EAWAG/faurejul/.conda/envs/GWF_NLP/bin/python}"

# Replace this with the exact name of your current RAG Python script
SCRIPT=Model_dev_eval/Pass_2/train_dev_test_pass2_update_w_RAG.py

OUTPUT_DIR=outputs/pass2_dev
for K in 10 20 50 100 150 200
do
    echo "========================================"
    echo "Running RAG with K=$K"
    echo "========================================"

    RAG_K=$K \
    RAG_OUTPUT_CSV="${OUTPUT_DIR}/pass2_results_afterRAG_k${K}.csv" \
    $PYTHON $SCRIPT

    echo "Finished K=$K"
    echo
done

echo "All K runs finished."