import os
import json
import pickle
import pandas as pd
from dotenv import load_dotenv
import dspy
from DSPySignaturesOptimal_Adapted import pass2_signature2


# -----------------------------
# Settings
# -----------------------------
pkl_path = "outputs/copper_mountain/pass1_consolidated_contam.pkl"

out_dir = "outputs/copper_mountain/pass2_results"
out_csv = f"{out_dir}/pass2_results_2026_04_29.csv"
out_pkl = f"{out_dir}/pass2_results_2026_04_29.pkl"
out_errors = f"{out_dir}/pass2_errors_2026_04_29.json"

TEST_MODE = False
N_TEST = 2


# -----------------------------
# Load Pass 1 dataframe
# -----------------------------
with open(pkl_path, "rb") as f:
    obj = pickle.load(f)

df = obj["results_df"].copy()

if TEST_MODE:
    df = df.head(N_TEST)

print("Input rows:", len(df))
print("Input columns:", df.columns.tolist())


# -----------------------------
# Configure DSPy
# -----------------------------
load_dotenv()

lm = dspy.LM(
    model="openai/openai/gpt-oss-120b:together",
    model_type="chat",
    temperature=0.0,
    max_tokens=4000,
    api_base="https://router.huggingface.co/v1",
    api_key=os.environ["HUGGINGFACE_API_KEY"],
)

dspy.configure(lm=lm, cache=True)

prog = dspy.Predict(pass2_signature2)


# -----------------------------
# Run DSPy and create pred_mentions_json
# -----------------------------
pred_mentions_json = []
errors = []

for i, row in df.iterrows():
    try:
        res = prog(
            text=row["text"],
            year_chunk=int(row["year_pdf"]) if pd.notna(row["year_pdf"]) else 0,
            contaminant=row["contaminant"],
            concern_type=row["concern_type"],
        )

        pred_mentions_json.append(getattr(res, "mentions_json", ""))

    except Exception as e:
        pred_mentions_json.append("")
        errors.append({
            "row_id": int(i),
            "pdf_name": row.get("pdf_name", ""),
            "error": str(e),
        })

    if i % 50 == 0:
        print(f"Processed {i}/{len(df)}")

df["pred_mentions_json"] = pred_mentions_json


# -----------------------------
# Helpers to expand pred_mentions_json
# -----------------------------
def get_field(pred_json, keys):
    if not pred_json:
        return ""

    try:
        mentions = json.loads(pred_json)

        if isinstance(mentions, dict):
            mentions = [mentions]

        if not isinstance(mentions, list):
            return ""

        vals = []

        for m in mentions:
            if not isinstance(m, dict):
                continue

            for key in keys:
                v = m.get(key, "")

                if isinstance(v, list):
                    v = " | ".join(str(x) for x in v if str(x).strip())
                elif v is None:
                    v = ""
                else:
                    v = str(v).strip()

                if v:
                    vals.append(v)
                    break

        vals = list(dict.fromkeys(vals))
        return " || ".join(vals)

    except Exception:
        return ""


def count_mentions(pred_json):
    if not pred_json:
        return 0

    try:
        mentions = json.loads(pred_json)

        if isinstance(mentions, dict):
            return 1

        if isinstance(mentions, list):
            return len(mentions)

        return 0

    except Exception:
        return 0


# -----------------------------
# Create columns from pred_mentions_json
# -----------------------------
df["pred_n_mentions"] = df["pred_mentions_json"].apply(count_mentions)

df["pred_measurement_name"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["measurement_name", "measurement_names"])
)

df["pred_location_of_concern"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["location_of_concern"])
)

df["pred_source_context"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["source_context"])
)

df["pred_seasonality"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["seasonality"])
)

df["pred_seepage_concentration"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["seepage_concentration"])
)

df["pred_other_concentration"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["other_concentration"])
)

df["pred_site_name"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["site_name"])
)

df["pred_year_of_measurement"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["year_of_measurement"])
)

df["pred_month_of_measurement"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["month_of_measurement"])
)

df["pred_date_details"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["date_details"])
)

df["pred_notes"] = df["pred_mentions_json"].apply(
    lambda x: get_field(x, ["notes"])
)


# -----------------------------
# Save final dataframe
# -----------------------------
os.makedirs(out_dir, exist_ok=True)

df.to_csv(out_csv, index=False)

with open(out_pkl, "wb") as f:
    pickle.dump(
        {
            **obj,
            "results_df": df,
            "errors_pass2": errors,
        },
        f,
    )

with open(out_errors, "w", encoding="utf-8") as f:
    json.dump(errors, f, ensure_ascii=False, indent=2)


print("\nDone.")
print("Saved CSV:", out_csv)
print("Saved PKL:", out_pkl)
print("Saved errors:", out_errors)
print("Rows:", len(df))
print("Errors:", len(errors))
print("Final columns:")
print(df.columns.tolist())