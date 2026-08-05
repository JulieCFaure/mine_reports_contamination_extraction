#!/usr/bin/env bash

set -u

REPO="/home/EAWAG/faurejul/GWF_NLP_Code"
PYTHON="/home/EAWAG/faurejul/.conda/envs/GWF_NLP/bin/python"

PASS1_ROOT="$REPO/outputs/pass1_batch"
PASS2_ROOT="$REPO/outputs/pass2_batch"
INDEX_ROOT="$REPO/faiss_indexes"

RUN_NAME="pass1_gptoss6"

cd "$REPO" || exit 1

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

    if [[ ! -f "$INDEX_DIR/index.faiss" ]]; then
        echo "SKIPPING: index.faiss not found."
        continue
    fi

    if [[ ! -f "$INDEX_DIR/index.pkl" ]]; then
        echo "SKIPPING: index.pkl not found."
        continue
    fi

    mkdir -p "$OUTPUT_DIR"

    # --------------------------------------------------
    # Base Pass 2
    # --------------------------------------------------

    if [[ -f "$PASS2_CSV" ]]; then
        echo "Pass 2 already exists. Skipping base Pass 2."
    else
        echo "Running base Pass 2..."

        PASS2_INPUT_FILE="$PASS1_CSV" \
        PASS2_OUTPUT_DIR="$OUTPUT_DIR" \
        "$PYTHON" "$REPO/5_pass2_working.py"

        if [[ ! -f "$PASS2_CSV" ]]; then
            echo "ERROR: Pass 2 output was not created."
            continue
        fi
    fi

    # --------------------------------------------------
    # RAG
    # --------------------------------------------------

    if [[ -f "$RAG_CSV" ]]; then
        echo "RAG output already exists. Skipping RAG."
    else
        echo "Running RAG..."

        RAG_INPUT_CSV="$PASS2_CSV" \
        RAG_OUTPUT_CSV="$RAG_CSV" \
        RAG_INDEX_DIR="$INDEX_DIR" \
        RAG_K="20" \
        "$PYTHON" "$REPO/5c_pass2_update_outputs_w_RAG.py"

        if [[ ! -f "$RAG_CSV" ]]; then
            echo "ERROR: RAG output was not created."
            continue
        fi
    fi

    echo "Completed: $MINE_NAME"
done

echo
echo "All available mines processed."