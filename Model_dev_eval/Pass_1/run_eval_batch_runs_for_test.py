# to run, in terminal:
# cd ~/GWF_NLP_Code
# nohup /home/EAWAG/faurejul/.conda/envs/GWF_NLP/bin/python Model_dev_eval/Pass_1/run_eval_batch_runs_for_test.py > Model_dev_eval/Pass_1/run_eval_batch_runs.log 2>&1 &

# to check if running: ps -fu $USER | grep run_eval_batch_runs_for_test.py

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
DATA_PATH = "Model_dev_eval/Pass_1/split_sets/2026_03_25b/test.json"

# -----------------------------
# output folder
# -----------------------------
OUTDIR = "Model_dev_eval/Pass_1/Performance_results/batch_runs_test"
os.makedirs(OUTDIR, exist_ok=True)

# -----------------------------
# signature registry
# -----------------------------
SIG_MAP = {
    "sgn_ollama1": ContaminantMentions_ollama,
    "sgn_qwen": ContaminantMentions_Qwen,
    "sgn_gpt_oss_2": ContaminantMentions_gpt_oss_2,
    "sgn_gpt_oss_6": ContaminantMentions_gpt_oss_6,
}

# -----------------------------
# LM configs
# -----------------------------
hf_key = os.environ["HUGGINGFACE_API_KEY"]

LM_CONFIGS = {
    "gptoss120b_together_4000t": dspy.LM(
        model="openai/openai/gpt-oss-120b:together",
        model_type="chat",
        temperature=0.0,
        max_tokens=4000,
        api_base="https://router.huggingface.co/v1",
        api_key=hf_key,
    ),
    "Qwentogether": dspy.LM(
        model="openai/Qwen/Qwen2.5-7B-Instruct:together",
        model_type="chat",
        temperature=0.0,
        max_tokens=2500,
        api_base="https://router.huggingface.co/v1",
        api_key=hf_key,
    ),
}

# -----------------------------
# only requested combinations
# -----------------------------
RUNS = [
    {
        "lm_name": "gptoss120b_together_4000t",
        "sig_name": "sgn_ollama1",
        "use_cot": False,
    },
    {
        "lm_name": "gptoss120b_together_4000t",
        "sig_name": "sgn_gpt_oss_2",
        "use_cot": False,
    },
    {
        "lm_name": "gptoss120b_together_4000t",
        "sig_name": "sgn_gpt_oss_6",
        "use_cot": False,
    },
    {
        "lm_name": "Qwentogether",
        "sig_name": "sgn_qwen",
        "use_cot": False,
    },
]

# -----------------------------
# run all requested combinations
# -----------------------------
summary_rows = []

for run_cfg in RUNS:
    lm_name = run_cfg["lm_name"]
    sig_name = run_cfg["sig_name"]
    use_cot = run_cfg["use_cot"]

    lm = LM_CONFIGS[lm_name]
    sig_cls = SIG_MAP[sig_name]

    mode = "cot" if use_cot else "predict"
    run_name = f"{lm_name}__{sig_name}__{mode}"

    print(f"\n===== Running {run_name} =====")

    try:
        res = evaluate_signature(
            signature_cls=sig_cls,
            lm=lm,
            tasks_or_path=DATA_PATH,
            signature_config={
                "signature_name": sig_name,
                "lm_name": lm_name,
                "mode": mode,
            },
            run_name=run_name,
            use_cot=use_cot,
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
            "mode": mode,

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
            "mode": mode,
            "error": str(e),
        })

# -----------------------------
# save summary table
# -----------------------------
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUTDIR, "summary_metrics_with_cot.csv"), index=False)

print("\nDone.")
print(summary_df)