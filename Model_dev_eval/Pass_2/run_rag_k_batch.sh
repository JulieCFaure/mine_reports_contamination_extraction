#!/bin/bash

cd /home/EAWAG/faurejul/GWF_NLP_Code

PYTHON=/home/EAWAG/faurejul/.conda/envs/GWF_NLP/bin/python

# Replace this with the exact name of your current RAG Python script
SCRIPT=Model_dev_eval/Pass_2/train_dev_test_5c_pass2_update_outputs_w_RAG.py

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