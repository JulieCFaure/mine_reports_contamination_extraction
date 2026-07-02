import os
import json
import pickle
import random
import numpy as np
import pandas as pd
from dotenv import load_dotenv
import dspy
from DSPySignaturesOptimal_Adapted import pass2_signature2, pass2_signature3, pass2_signature4, pass2_signature5


# -----------------------------
# Load Label Studio JSON
# -----------------------------
path = "Model_dev_eval/Pass_2/split_sets/2026_04_20/train.json"

with open(path, "r", encoding="utf-8") as f:
    tasks = json.load(f)


# -----------------------------
# Build input dataframe
# -----------------------------
rows = []

for t in tasks:
    row = {
        "contaminant": t["data"].get("contaminant", ""),
        "concern_type": t["data"].get("concern_type", ""),
        "pdf_name": t["data"].get("pdf_name", ""),
        "year_chunk": t["data"].get("year_pdf", None),
        "text": t["data"].get("text", "")
    }

    if t.get("annotations"):
        for r in t["annotations"][-1]["result"]:
            name = r["from_name"]
            value = r["value"]

            if "choices" in value:
                row[name] = value["choices"][0]
            elif "text" in value:
                row[name] = " ".join(value["text"]).strip()

    rows.append(row)

df_input = pd.DataFrame(rows)

# JF - remove later
# -----------------------------
# Run only potentially problematic rows
# -----------------------------
problematic_rows = [0, 3, 61, 71]

df_problematic = df_input.loc[problematic_rows].copy()

print(
    df_problematic[
        ["contaminant", "concern_type", "pdf_name"]
    ]
)


# -----------------------------
# Helper to parse DSPy JSON
# -----------------------------
def flatten_pred_mentions(pred_json):
    out = {
        "pred_n_mentions": 0,
        "pred_measurement_name": "",
        "pred_location_of_concern": "",
        "pred_source_context": "",
        "pred_seasonality": "",
        "pred_seepage_concentration": "",
        "pred_other_concentration": "",
        "pred_site_name": "",
        "pred_year_of_measurement": "",
        "pred_month_of_measurement": "",
        "pred_date_details": "",
        "pred_notes": "",
    }

    if not pred_json:
        return out

    try:
        mentions = json.loads(pred_json)

        if isinstance(mentions, dict):
            mentions = [mentions]

        if not isinstance(mentions, list):
            return out

        out["pred_n_mentions"] = len(mentions)

        def collect(keys):
            vals = []
            for m in mentions:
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

        out["pred_measurement_name"] = collect(["measurement_name", "measurement_names"])
        out["pred_location_of_concern"] = collect(["location_of_concern"])
        out["pred_source_context"] = collect(["source_context"])
        out["pred_seasonality"] = collect(["seasonality"])
        out["pred_seepage_concentration"] = collect(["seepage_concentration"])
        out["pred_other_concentration"] = collect(["other_concentration"])
        out["pred_site_name"] = collect(["site_name"])
        out["pred_year_of_measurement"] = collect(["year_of_measurement"])
        out["pred_month_of_measurement"] = collect(["month_of_measurement"])
        out["pred_date_details"] = collect(["date_details"])
        out["pred_notes"] = collect(["notes"])

    except Exception:
        pass

    return out


# -----------------------------
# Pass 2 runner
# -----------------------------
def run_pass2_on_df(
    df_input,
    output_dir,
    signature,
    model="openai/openai/gpt-oss-120b:together",
    max_tokens=4000,
    temperature=0.0,
    seed=42,
    cache=True,
    signature_name=None,
    perf_results_dir="Pass_2/Performance_results/train_iterative_runs",
):
    np.random.seed(seed)
    random.seed(seed)

    load_dotenv()
    key = os.environ["HUGGINGFACE_API_KEY"]

    lm = dspy.LM(
        model=model,
        model_type="chat",
        temperature=temperature,
        max_tokens=max_tokens,
        api_base="https://router.huggingface.co/v1",
        api_key=key,
    )
    dspy.configure(lm=lm, cache=cache)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(perf_results_dir, exist_ok=True)

    if signature_name is None:
        signature_name = getattr(signature, "__name__", str(signature))

    results_csv = os.path.join(output_dir, "pass2_results.csv")
    results_pkl = os.path.join(output_dir, "pass2_results.pkl")
    errors_json = os.path.join(output_dir, "pass2_errors.json")

    # perf_csv = os.path.join(
    #     perf_results_dir,
    #     f"{signature_name}_results.csv"
    # )

    prog = dspy.Predict(signature)

    rows = []
    errors = []

    for i, row in df_input.iterrows():
        try:
            year_chunk = int(row["year_chunk"]) if pd.notna(row["year_chunk"]) else 0

            res = prog(
                text=row["text"],
                year_chunk=year_chunk,
                contaminant=row["contaminant"],
                concern_type=row["concern_type"],
            )

            pred_json = getattr(res, "mentions_json", "")
            pred_cols = flatten_pred_mentions(pred_json)

            rows.append({
                "row_id": i,
                "contaminant": row["contaminant"],
                "concern_type": row["concern_type"],
                "pdf_name": row["pdf_name"],
                "year_chunk": year_chunk,
                "text": row["text"],

                # gold/manual labels
                "measurement_name": row.get("measurement_name", ""),
                "location_of_concern": row.get("location_of_concern", ""),
                "source_context": row.get("source_context", ""),
                "seasonality": row.get("seasonality", ""),
                "seepage_concentration": row.get("seepage_concentration", ""),
                "other_concentration": row.get("other_concentration", ""),
                "site_name": row.get("site_name", ""),
                "year_of_measurement": row.get("year_of_measurement", ""),
                "month_of_measurement": row.get("month_of_measurement", ""),
                "date_details": row.get("date_details", ""),
                "notes": row.get("notes", ""),

                # raw DSPy output
                "pred_mentions_json": pred_json,

                # parsed DSPy output
                **pred_cols
            })

            if i % 50 == 0:
                print(f"Processed row {i}/{len(df_input)}")

        except Exception as e:
            errors.append({
                "row_id": i,
                "pdf_name": row.get("pdf_name", "unknown.pdf"),
                "error": str(e),
            })

    df_out = pd.DataFrame(rows)

    df_out.to_csv(results_csv, index=False)

    with open(results_pkl, "wb") as f:
        pickle.dump(
            {
                "results_df": df_out,
                "errors": errors,
                "model": model,
                "max_tokens": max_tokens,
                "signature": signature_name,
            },
            f,
        )

    with open(errors_json, "w", encoding="utf-8") as f:
        json.dump(errors, f, ensure_ascii=False, indent=2)

    # df_out.to_csv(perf_csv, index=False)

    print("\nDone.")
    print("Saved CSV:", results_csv)
    print("Saved PKL:", results_pkl)
    # print("Saved performance CSV:", perf_csv)
    print("Rows in results:", len(df_out))
    print("Errors:", len(errors))

    return {
        "results_df": df_out,
        "errors": errors,
    }


# -----------------------------
# Run
# -----------------------------
out = run_pass2_on_df(
    df_input=df_problematic, #df_input
    output_dir="./outputs/pass2_test",
    signature=pass2_signature5,
    signature_name="pass2_signatur5_train",
    model="openai/openai/gpt-oss-120b:together",
    max_tokens=4000,
    temperature=0.0,
    perf_results_dir="Model_dev_eval/Pass_2/Performance_results/train_iterative_runs",
)


# import os
# import json
# import pickle
# import random
# import numpy as np
# import pandas as pd
# from dotenv import load_dotenv
# import dspy
# from DSPySignaturesOptimal_Adapted import pass2_signature1



# # -----------------------------
# # Load Label Studio JSON
# # -----------------------------
# path = "Model_dev_eval/Pass_2/split_sets/2026_04_20/train.json"

# with open(path, "r", encoding="utf-8") as f:
#     tasks = json.load(f)


# # -----------------------------
# # Build input dataframe
# # -----------------------------
# df_input = pd.DataFrame([
#     {
#         "contaminant": t["data"].get("contaminant", ""),
#         "concern_type": t["data"].get("concern_type", ""),
#         "pdf_name": t["data"].get("pdf_name", ""),
#         "year_chunk": t["data"].get("year_pdf", None),
#         "text": t["data"].get("text", "")
#     }
#     for t in tasks
# ])


# # # Optional cleanup
# # df_input["contaminant"] = df_input["contaminant"].fillna("").astype(str)
# # df_input["concern_type"] = df_input["concern_type"].fillna("").astype(str)
# # df_input["pdf_name"] = df_input["pdf_name"].fillna("").astype(str)
# # df_input["text"] = df_input["text"].fillna("").astype(str)

# # # force year_chunk to int where possible
# # df_input["year_chunk"] = pd.to_numeric(df_input["year_chunk"], errors="coerce").fillna(0).astype(int)


# # -----------------------------
# # Pass 2 runner
# # -----------------------------
# def run_pass2_on_df(
#     df_input,
#     output_dir,
#     signature,
#     model="openai/openai/gpt-oss-120b:together",
#     max_tokens=4000,
#     temperature=0.0,
#     seed=42,
#     cache=True,
#     signature_name=None,
#     perf_results_dir="Pass_2/Performance_results/train_iterative_runs",
# ):
#     """
#     Run pass 2 DSPy annotation on a dataframe.

#     Required input columns:
#     - contaminant
#     - concern_type
#     - pdf_name
#     - year_chunk
#     - text
#     """

#     np.random.seed(seed)
#     random.seed(seed)

#     load_dotenv()
#     key = os.environ["HUGGINGFACE_API_KEY"]

#     lm = dspy.LM(
#         model=model,
#         model_type="chat",
#         temperature=temperature,
#         max_tokens=max_tokens,
#         api_base="https://router.huggingface.co/v1",
#         api_key=key,
#     )
#     dspy.configure(lm=lm, cache=cache)

#     os.makedirs(output_dir, exist_ok=True)
#     os.makedirs(perf_results_dir, exist_ok=True)

#     if signature_name is None:
#         signature_name = getattr(signature, "__name__", str(signature))

#     results_csv = os.path.join(output_dir, "pass2_results.csv")
#     results_pkl = os.path.join(output_dir, "pass2_results.pkl")
#     errors_json = os.path.join(output_dir, "pass2_errors.json")

#     perf_csv = os.path.join(
#         perf_results_dir,
#         f"{signature_name}_results.csv"
#     )

#     prog = dspy.Predict(signature)

#     rows = []
#     errors = []

#     for i, row in df_input.iterrows():
#         try:
#             year_chunk = int(row["year_chunk"]) if pd.notna(row["year_chunk"]) else 0

#             res = prog(
#                 text=row["text"],
#                 year_chunk=year_chunk,
#                 contaminant=row["contaminant"],
#                 concern_type=row["concern_type"],
#             )

#             rows.append({
#                 "row_id": i,
#                 "contaminant": row["contaminant"],
#                 "concern_type": row["concern_type"],
#                 "pdf_name": row["pdf_name"],
#                 "year_chunk": year_chunk,
#                 "text": row["text"],
#                 "pred_mentions_json": getattr(res, "mentions_json", "")
#             })

#             if i % 50 == 0:
#                 print(f"Processed row {i}/{len(df_input)}")

#         except Exception as e:
#             errors.append({
#                 "row_id": i,
#                 "pdf_name": row.get("pdf_name", "unknown.pdf"),
#                 "error": str(e),
#             })

#     df_out = pd.DataFrame(rows)

#     # save normal outputs
#     df_out.to_csv(results_csv, index=False)

#     with open(results_pkl, "wb") as f:
#         pickle.dump(
#             {
#                 "results_df": df_out,
#                 "errors": errors,
#                 "model": model,
#                 "max_tokens": max_tokens,
#                 "signature": signature_name,
#             },
#             f,
#         )

#     with open(errors_json, "w", encoding="utf-8") as f:
#         json.dump(errors, f, ensure_ascii=False, indent=2)

#     # extra csv copy for performance results folder
#     df_out.to_csv(perf_csv, index=False)

#     print("\nDone.")
#     print("Saved CSV:", results_csv)
#     print("Saved PKL:", results_pkl)
#     print("Saved performance CSV:", perf_csv)
#     print("Rows in results:", len(df_out))
#     print("Errors:", len(errors))

#     return {
#         "results_df": df_out,
#         "errors": errors,
#     }


# # -----------------------------
# # Run
# # -----------------------------
# out = run_pass2_on_df(
#     df_input=df_input,
#     output_dir="./outputs/pass2_test",
#     signature=pass2_signature1,
#     signature_name="pass2_signature1_train",
#     model="openai/openai/gpt-oss-120b:together",
#     max_tokens=4000,
#     temperature=0.0,
#     perf_results_dir="Model_dev_eval/Pass_2/Performance_results/train_iterative_runs",
# )
# ####################################


# # import json
# # import pandas as pd
# # import dspy
# # from DSPySignaturesOptimal_Adapted import ExtractChunkMentions2

# # path to your labeled file
# path = "Model_dev_eval/Pass_2/labeled_sets/2026_04_07_prelim_pass2_labels.json"

# with open(path, "r", encoding="utf-8") as f:
#     tasks = json.load(f)

# # import os
# import json
# # import pandas as pd
# # import dspy
# # from dotenv import load_dotenv

# # load_dotenv()
# # key = os.environ["HUGGINGFACE_API_KEY"]

# # lm = dspy.LM(
# #     model="openai/openai/gpt-oss-120b:together",
# #     model_type="chat",
# #     temperature=0.0,
# #     max_tokens=4000,
# #     api_base="https://router.huggingface.co/v1",
# #     api_key=key,
# # )

# # dspy.configure(lm=lm, cache=True)

# # prog = dspy.Predict(ExtractChunkMentions2)

# # rows = []

# # for task in tasks:
# #     anns = task.get("annotations", [])
# #     labels = {}

# #     if anns:
# #         for r in anns[0].get("result", []):
# #             name = r.get("from_name")
# #             val = r.get("value", {})
# #             if "choices" in val:
# #                 labels[name] = val["choices"][0] if len(val["choices"]) == 1 else val["choices"]
# #             elif "text" in val:
# #                 labels[name] = " | ".join(val["text"])

# #     d = task["data"]

# #     gold = [{
# #         "site_name": labels.get("site_name", ""),
# #         "measurement_names": [],
# #         "year_of_measurement": labels.get("year_of_measurement", "Unknown"),
# #         "month_of_measurement": labels.get("month_of_measurement", "Unknown"),
# #         "date_details": labels.get("date_details", ""),
# #         "location_of_concern": labels.get("location_of_concern", "unknown"),
# #         "source_context": labels.get("source_context", "unknown"),
# #         "seasonality": labels.get("seasonality", [] if "seasonality" not in labels else labels["seasonality"]),
# #         "seepage_concentration": labels.get("seepage_concentration", ""),
# #         "other_concentration": labels.get("other_concentration", ""),
# #         "notes": labels.get("notes", "")
# #     }]

# #     res = prog(
# #         contaminant=d.get("contaminant", ""),
# #         concern_type=d.get("concern_type", ""),
# #         pdf_name=d.get("pdf_name", ""),
# #         year_hint=str(d.get("year_pdf", "")),
# #         text=d.get("text", "")
# #     )

# #     rows.append({
# #         "contaminant": d.get("contaminant", ""),
# #         "concern_type": d.get("concern_type", ""),
# #         "pdf_name": d.get("pdf_name", ""),
# #         "gold_mentions_json": json.dumps(gold, ensure_ascii=False),
# #         "pred_mentions_json": getattr(res, "mentions_json", "")
# #     })

# # df_compare = pd.DataFrame(rows)
# # print(df_compare.head(3))

# # df_compare.to_csv("pass2_results.csv", index=False)

# # =========================================================
# # Function to run Pass 2 on an existing dataframe of chunks
# # One row in output = one input chunk
# # =========================================================

# df_input = pd.DataFrame([
#     {
#         "contaminant": t["data"].get("contaminant", ""),
#         "concern_type": t["data"].get("concern_type", ""),
#         "pdf_name": t["data"].get("pdf_name", ""),
#         "year_hint": str(t["data"].get("year_pdf", "")),
#         "text": t["data"].get("text", "")
#     }
#     for t in tasks
# ])

# import os
# import json
# import pickle
# import random
# import numpy as np
# import pandas as pd

# from dotenv import load_dotenv
# import dspy


# def run_pass2_on_df(
#     df_input,
#     output_dir,
#     signature,
#     model="openai/openai/gpt-oss-120b:together",
#     max_tokens=4000,
#     temperature=0.0,
#     seed=42,
#     cache=True,
#     signature_name=None,
# ):
#     """
#     Run pass 2 DSPy annotation on a dataframe.

#     Required input columns in df_input:
#     - contaminant
#     - concern_type
#     - pdf_name
#     - year_hint   (or year_pdf)
#     - text

#     Output:
#     - one row per chunk
#     - columns = original chunk info + pred_mentions_json
#     """

#     # =========================
#     # 1. Reproducibility
#     # =========================
#     np.random.seed(seed)
#     random.seed(seed)

#     # =========================
#     # 2. Configure DSPy
#     # =========================
#     load_dotenv()
#     key = os.environ["HUGGINGFACE_API_KEY"]

#     lm = dspy.LM(
#         model=model,
#         model_type="chat",
#         temperature=temperature,
#         max_tokens=max_tokens,
#         api_base="https://router.huggingface.co/v1",
#         api_key=key,
#     )
#     dspy.configure(lm=lm, cache=cache)

#     # =========================
#     # 3. Paths
#     # =========================
#     os.makedirs(output_dir, exist_ok=True)

#     if signature_name is None:
#         signature_name = getattr(signature, "__name__", str(signature))

#     results_csv = os.path.join(output_dir, "pass2_results.csv")
#     results_pkl = os.path.join(output_dir, "pass2_results.pkl")
#     errors_json = os.path.join(output_dir, "pass2_errors.json")

#     # =========================
#     # 4. Run pass 2
#     # =========================
#     prog = dspy.Predict(signature)

#     rows = []
#     errors = []

#     for i, row in df_input.iterrows():
#         try:
#             year_hint = row["year_hint"] if "year_hint" in df_input.columns else row.get("year_pdf", "")

#             res = prog(
#                 contaminant=row["contaminant"],
#                 concern_type=row["concern_type"],
#                 pdf_name=row["pdf_name"],
#                 year_hint=str(year_hint),
#                 text=row["text"],
#             )

#             rows.append({
#                 "row_id": i,
#                 "contaminant": row["contaminant"],
#                 "concern_type": row["concern_type"],
#                 "pdf_name": row["pdf_name"],
#                 "year_hint": year_hint,
#                 "text": row["text"],
#                 "pred_mentions_json": getattr(res, "mentions_json", "")
#             })

#             if i % 50 == 0:
#                 print(f"Processed row {i}/{len(df_input)}")

#         except Exception as e:
#             errors.append({
#                 "row_id": i,
#                 "pdf_name": row.get("pdf_name", "unknown.pdf"),
#                 "error": str(e),
#             })

#     # =========================
#     # 5. Save outputs
#     # =========================
#     df_out = pd.DataFrame(rows)
#     df_out.to_csv(results_csv, index=False)

#     with open(results_pkl, "wb") as f:
#         pickle.dump(
#             {
#                 "results_df": df_out,
#                 "errors": errors,
#                 "model": model,
#                 "max_tokens": max_tokens,
#                 "signature": signature_name,
#             },
#             f,
#         )

#     with open(errors_json, "w", encoding="utf-8") as f:
#         json.dump(errors, f, ensure_ascii=False, indent=2)

#     print("\nDone.")
#     print("Saved CSV:", results_csv)
#     print("Saved PKL:", results_pkl)
#     print("Rows in results:", len(df_out))
#     print("Errors:", len(errors))

#     return {
#         "results_df": df_out,
#         "errors": errors,
#     }

# # df must have: contaminant, concern_type, pdf_name, year_hint, text

# out = run_pass2_on_df(
#     df_input=df,
#     output_dir="./outputs/pass2_test",
#     signature=ExtractChunkMentions_pass2,
#     model="openai/openai/gpt-oss-120b:together",
#     max_tokens=4000,
#     temperature=0.0,
# )
