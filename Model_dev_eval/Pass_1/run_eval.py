import os
import json
from dotenv import load_dotenv
import dspy

from superseded.DSPySignatures import ContaminantMentions
from eval_helpers import load_tasks, make_final_df, expand_pred_mentions, compute_metrics

load_dotenv()

############# input path to set we want to evaluate performance on
# load set
test_tasks = load_tasks("Model_dev_eval/Pass_1/HVC_split_sets/2026_03_25b/test.json")

##############

# config model
key = os.environ["HUGGINGFACE_API_KEY"]

lm = dspy.LM(
    model="openai/openai/gpt-oss-120b:together",
    model_type="chat",
    temperature=0.0,
    max_tokens=4000,
    api_base="https://router.huggingface.co/v1",
    api_key=key,
)

dspy.configure(lm=lm, cache=False)
predictor_A = dspy.Predict(ContaminantMentions)

# run
df = make_final_df(test_tasks, predictor_A)
df_pred = expand_pred_mentions(df)

# metrics
metrics = compute_metrics(df)

print("=== Binary detection (any contaminant mention) ===")
print({
    "TP": metrics["binary"]["TP"],
    "FP": metrics["binary"]["FP"],
    "TN": metrics["binary"]["TN"],
    "FN": metrics["binary"]["FN"],
})
print({
    "precision": metrics["binary"]["precision"],
    "recall": metrics["binary"]["recall"],
    "f1": metrics["binary"]["f1"],
})

print("\n=== Contaminant matching totals ===")
print({
    "total_gold_contaminants": metrics["contaminant"]["total_gold_contaminants"],
    "total_pred_contaminants": metrics["contaminant"]["total_pred_contaminants"],
    "total_matched_contaminants": metrics["contaminant"]["total_matched_contaminants"],
    "total_matched_concern_type": metrics["contaminant"]["total_matched_concern_type"],
})
print({
    "contam_precision": metrics["contaminant"]["contam_precision"],
    "contam_recall": metrics["contaminant"]["contam_recall"],
    "contam_f1": metrics["contaminant"]["contam_f1"],
})

print("\n=== Concern-type matching metrics ===")
print({
    "total_matched_concern_type": metrics["concern_type"]["total_matched_concern_type"],
    "concern_type_precision": metrics["concern_type"]["concern_type_precision"],
    "concern_type_recall": metrics["concern_type"]["concern_type_recall"],
    "concern_type_f1": metrics["concern_type"]["concern_type_f1"],
})

print("\n=== Concern type conditional on contaminant match ===")
print({
    "total_matched_contaminants": int(df["n_matched_contaminants"].sum()),
    "total_matched_concern_type": int(df["n_matched_concern_type"].sum()),
    "pct_concern_type_match_given_matched_contaminants": (
        float(df["n_matched_concern_type"].sum()) / float(df["n_matched_contaminants"].sum())
        if df["n_matched_contaminants"].sum() > 0 else 0.0
    ),
})

print(df.head(20))
print(df_pred.head())

df.to_csv("Model_dev_eval/Pass_1/HVC_Performance_results/test_df.csv", index=False)
df_pred.to_csv("Model_dev_eval/Pass_1/HVC_Performance_results/test_df_pred.csv", index=False)

with open("Model_dev_eval/Pass_1/HVC_Performance_results/test_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print("done")