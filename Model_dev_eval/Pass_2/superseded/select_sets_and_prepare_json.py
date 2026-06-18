import pandas as pd
import json

# -------------------
# paths
# -------------------
infile = "outputs/pass1_consolidated_contam.pkl"
outfile = "Model_dev_eval/Pass_2/pass1_consolidated_contam_250.json"

# -------------------
# load
# -------------------
dic = pd.read_pickle(infile)
df = dic["results_df"].copy()

# -------------------
# sample 250 rows
# -------------------
n_sample = min(250, len(df))
df_sample = df.sample(n=n_sample, random_state=42).reset_index(drop=True)

# -------------------
# build Label Studio tasks
# -------------------
tasks = []

for i, row in df_sample.iterrows():
    task = {
        "id": i + 1,
        "data": {
            "text": row.get("text", ""),
            "pdf_name": row.get("pdf_name", ""),
            "year_pdf": row.get("year_pdf", ""),
            "chunk_id": row.get("chunk_id", ""),
            "contaminant": row.get("consolidated_contaminant", ""),
            "concern_type": row.get("concern_type", ""),
            "evidence": row.get("evidence", ""),
            "context": row.get("context", ""),
            "confidence": row.get("confidence", "")
        }
    }
    tasks.append(task)

# -------------------
# save as JSON
# -------------------
with open(outfile, "w", encoding="utf-8") as f:
    json.dump(tasks, f, ensure_ascii=False, indent=2)

print(f"Saved {len(tasks)} tasks to {outfile}")