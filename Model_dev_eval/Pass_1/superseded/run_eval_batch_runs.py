# to run, in terminal:
# cd ~/GWF_NLP_Code
# nohup /home/EAWAG/faurejul/.conda/envs/GWF_NLP/bin/python Model_dev_eval/Pass_1/run_eval_batch_runs.py > Model_dev_eval/Pass_1/run_eval_batch_runs.log 2>&1 &

import os
import pandas as pd
from dotenv import load_dotenv
import dspy

from eval_function import evaluate_signature
from DSPySignaturesOptimal_Adapted import (
    ContaminantMentions_ollama,
    ContaminantMentions_ollama2,
    ContaminantMentions_ollama3,
    ContaminantMentions_Qwen,
    ContaminantMentions_gpt_oss_1,
    ContaminantMentions_gpt_oss_2,
    ContaminantMentions_gpt_oss_3,
    ContaminantMentions_gpt_oss_4,
    ContaminantMentions_gpt_oss_5,
    ContaminantMentions_gpt_oss_6,
)

load_dotenv()

# -----------------------------
# set to evaluate on
# -----------------------------
DATA_PATH = "Model_dev_eval/Pass_1/split_sets/2026_03_16/test.json"

# -----------------------------
# output folder
# -----------------------------
OUTDIR = "Model_dev_eval/Pass_1/Performance_results/batch_runs"
os.makedirs(OUTDIR, exist_ok=True)

# -----------------------------
# signatures to test
# -----------------------------
SIGNATURES = [
    ("sgn_ollama1", ContaminantMentions_ollama),
    ("sgn_ollama2", ContaminantMentions_ollama2),
    ("sgn_ollama3", ContaminantMentions_ollama3),
    ("sgn_qwen", ContaminantMentions_Qwen),
    ("sgn_gpt_oss_1", ContaminantMentions_gpt_oss_1),
    ("sgn_gpt_oss_2", ContaminantMentions_gpt_oss_2),
    ("sgn_gpt_oss_3", ContaminantMentions_gpt_oss_3),
    ("sgn_gpt_oss_4", ContaminantMentions_gpt_oss_4),
    ("sgn_gpt_oss_5", ContaminantMentions_gpt_oss_5),
    ("sgn_gpt_oss_6", ContaminantMentions_gpt_oss_6),
]

# -----------------------------
# LM configs to test
# -----------------------------
hf_key = os.environ["HUGGINGFACE_API_KEY"]

LM_CONFIGS = [
    {
        "lm_name": "gptoss120b_together_3000t",
        "lm": dspy.LM(
            model="openai/openai/gpt-oss-120b:together",
            model_type="chat",
            temperature=0.0,
            max_tokens=3000,
            api_base="https://router.huggingface.co/v1",
            api_key=hf_key,
        ),
    },

    {
        "lm_name": "gptoss120b_together_4000t",
        "lm": dspy.LM(
            model="openai/openai/gpt-oss-120b:together",
            model_type="chat",
            temperature=0.0,
            max_tokens=4000,
            api_base="https://router.huggingface.co/v1",
            api_key=hf_key,
        ),
    },
    
    # {
    #     "lm_name": "llama_instruct",
    #     "lm": dspy.LM(
    #         model="openai/meta-llama/Llama-3.2-3B-Instruct",
    #         model_type="chat",
    #         temperature=0.0,
    #         max_tokens=10000,
    #         provider="huggingface",  # defaulted
    #         api_base="https://router.huggingface.co/v1", 
    #         api_key=hf_key,
    #     ),
    # },

    # {
    #     "lm_name": "ollama", #### run locally at the end
    #     "lm": dspy.LM(
    #         model="ollama/mistral",
    #         api_base="http://localhost:11434",
    #         api_key="ollama",   # dummy
    #     ),
    # },

    {
        "lm_name": "Qwentogether",
        "lm": dspy.LM(
            model="openai/Qwen/Qwen2.5-7B-Instruct:together",  # same as homework
            model_type="chat",
            temperature=0.0, # sets how much the model is confident (very confident - play with this hyperparameter, also in the ollama versio)
            max_tokens=2500,            # start small for stability; raise later if needed. raised to 2500 on 3/16/2026 since several outputs needed to be truncated
            api_base="https://router.huggingface.co/v1",
            api_key=hf_key,
        )
    },
    
]

# -----------------------------
# run all combinations
# -----------------------------
summary_rows = []

for lm_cfg in LM_CONFIGS:
    lm_name = lm_cfg["lm_name"]
    lm = lm_cfg["lm"]

    for sig_name, sig_cls in SIGNATURES:
        run_name = f"{lm_name}__{sig_name}"
        print(f"\n===== Running {run_name} =====")

        try:
            res = evaluate_signature(
                signature_cls=sig_cls,
                lm=lm,
                tasks_or_path=DATA_PATH,
                signature_config={
                    "signature_name": sig_name,
                    "lm_name": lm_name,
                },
                run_name=run_name,
            )

            metrics = res["metrics"]
            df = res["df"]
            df_pred = res["df_pred"]

            # save detailed outputs
            df.to_csv(os.path.join(OUTDIR, f"{run_name}_df.csv"), index=False)
            df_pred.to_csv(os.path.join(OUTDIR, f"{run_name}_df_pred.csv"), index=False)

            summary_row = {
                "run_name": run_name,
                "lm_name": lm_name,
                "signature_name": sig_name,

                "binary_precision": metrics["binary"]["precision"],
                "binary_recall": metrics["binary"]["recall"],
                "binary_f1": metrics["binary"]["f1"],

                "contam_precision": metrics["contaminant"]["contam_precision"],
                "contam_recall": metrics["contaminant"]["contam_recall"],
                "contam_f1": metrics["contaminant"]["contam_f1"],

                "concern_type_precision": metrics["concern_type"]["concern_type_precision"],
                "concern_type_recall": metrics["concern_type"]["concern_type_recall"],
                "concern_type_f1": metrics["concern_type"]["concern_type_f1"],

                "total_gold_contaminants": metrics["contaminant"]["total_gold_contaminants"],
                "total_pred_contaminants": metrics["contaminant"]["total_pred_contaminants"],
                "total_matched_contaminants": metrics["contaminant"]["total_matched_contaminants"],
                "total_matched_concern_type": metrics["contaminant"]["total_matched_concern_type"],

                "n_positive_preds": metrics["evidence"]["n_positive_preds"],
                "n_positive_with_evidence": metrics["evidence"]["n_positive_with_evidence"],
                "n_evidence_match": metrics["evidence"]["n_evidence_match"],
                "pct_evidence_match_among_positive_preds": metrics["evidence"]["pct_evidence_match_among_positive_preds"],
                "pct_evidence_match_among_positive_with_evidence": metrics["evidence"]["pct_evidence_match_among_positive_with_evidence"],
                "evidence_matches_per_positive": (
                    metrics["evidence"]["n_evidence_match"] / metrics["evidence"]["n_positive_preds"]
                    if metrics["evidence"]["n_positive_preds"] > 0 else 0.0
                ),
            }

            summary_rows.append(summary_row)

            print({
                "binary_f1": summary_row["binary_f1"],
                "contam_f1": summary_row["contam_f1"],
                "concern_type_f1": summary_row["concern_type_f1"],
            })

        except Exception as e:
            print(f"FAILED: {run_name} -> {e}")
            summary_rows.append({
                "run_name": run_name,
                "lm_name": lm_name,
                "signature_name": sig_name,
                "error": str(e),
            })

# -----------------------------
# save summary table
# -----------------------------
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUTDIR, "summary_metrics.csv"), index=False)

print("\nDone.")
print(summary_df)