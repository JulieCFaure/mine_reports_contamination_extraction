#!/usr/bin/env bash

set -u

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR" || exit 1
PYTHON="${PYTHON:-/home/EAWAG/faurejul/.conda/envs/GWF_NLP/bin/python}"

PASS1_ROOT="$REPO_DIR/outputs/pass1_batch"
PASS2_ROOT="$REPO_DIR/outputs/pass2_batch"
INDEX_ROOT="$REPO_DIR/faiss_indexes"

RUN_NAME="pass1_gptoss6"

K=100


shopt -s nullglob

for PASS1_CSV in "$PASS1_ROOT"/*/"$RUN_NAME"/pass1_consolidated_results.csv
do
    MINE_NAME="$(
        basename "$(dirname "$(dirname "$PASS1_CSV")")"
    )"

    INDEX_DIR="$INDEX_ROOT/faiss_${MINE_NAME}_index"
    OUTPUT_DIR="$PASS2_ROOT/$MINE_NAME"

    PASS2_CSV="$OUTPUT_DIR/pass2_results.csv"
    RAG_CSV="$OUTPUT_DIR/pass2_results_afterRAG.csv"

    echo
    echo "=================================================="
    echo "Mine: $MINE_NAME"
    echo "Pass 1: $PASS1_CSV"
    echo "Index: $INDEX_DIR"
    echo "Output: $OUTPUT_DIR"
    echo "=================================================="

    if [[ ! -f "$INDEX_DIR/index.faiss" ||
          ! -f "$INDEX_DIR/index.pkl" ]]; then
        echo "SKIPPING: FAISS index files missing."
        continue
    fi

    mkdir -p "$OUTPUT_DIR"

    # Always rerun base Pass 2.
    echo "Running base Pass 2; replacing existing outputs..."

    if ! PASS2_INPUT_FILE="$PASS1_CSV" \
         PASS2_OUTPUT_DIR="$OUTPUT_DIR" \
         "$PYTHON" -u "$REPO_DIR/5a_single_run_pass2.py"
    then
        echo "ERROR: Base Pass 2 process failed for $MINE_NAME."
        continue
    fi

    # Always rerun RAG after base Pass 2 finishes.
    echo "Running RAG; replacing existing output..."

    if ! RAG_INPUT_CSV="$PASS2_CSV" \
         RAG_OUTPUT_CSV="$RAG_CSV" \
         RAG_INDEX_DIR="$INDEX_DIR" \
         RAG_K="$K" \
         "$PYTHON" -u "$REPO_DIR/5b_single_pass2_update_outputs_w_RAG.py"
    then
        echo "ERROR: RAG process failed for $MINE_NAME."
        continue
    fi

    echo "Finished both scripts for: $MINE_NAME"
done

echo
echo "Batch loop finished. Check logs for errors."