from pathlib import Path
import json
import re
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent

FINAL_GOLD = ROOT / "Model_dev_eval/Pass_2/HVC_split_sets/2026_07_13_grouped_clean/train.json"

SIG5_PRED = ROOT / "Model_dev_eval/Pass_2/Performance_results/train_iterative_runs/2026_07_03_pass2_results_signature5.csv"
SIG17_PRED = ROOT / "Model_dev_eval/Pass_2/Performance_results/train_iterative_runs/2026_07_13_pass2_results_signature17.csv"

OUTDIR = ROOT / "Manuscript" / "Tables"
OUTDIR.mkdir(parents=True, exist_ok=True)
OUT_CSV = OUTDIR / "pass2_historical_sig5_table.csv"

ALLOW_ROW_ORDER_FALLBACK = False

FIELDS = [
    "measurement_type",
    "sample_medium",
    "environment_or_facility_location",
    "source_context",
    "seasonality",
    "year_of_concern",
]

BROAD_SOURCE_MAP = {
    "downstream of tailings": "downstream of mine influence",
    "downstream of waste rock": "downstream of mine influence",
    "downstream of unspecified mine influence": "downstream of mine influence",
    "upstream of mine influence / reference site": "upstream/reference",
    "near mine influence": "near mine influence",
    "away from mine influence": "away from mine influence",
    "unknown / needs rag": "unknown",
    "unknown": "unknown",
    "not applicable": "not applicable",
}


def clean(x):
    if pd.isna(x):
        return ""
    x = str(x).strip()
    x = re.sub(r"\s+", " ", x)
    return x


def norm(s):
    return s.fillna("").astype(str).map(clean)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_labelstudio_gold(path):
    obj = read_json(path)

    if isinstance(obj, dict):
        for key in ["data", "examples", "rows", "records"]:
            if key in obj and isinstance(obj[key], list):
                obj = obj[key]
                break

    if not isinstance(obj, list):
        return pd.DataFrame()

    rows = []

    for task in obj:
        row = {}

        row["task_id"] = task.get("id", task.get("task_id", ""))

        data = task.get("data", {}) or {}
        for k, v in data.items():
            row[k] = v

        # Already-flat gold files
        for f in FIELDS:
            if f in task:
                row[f] = task[f]

        # Label Studio nested annotations
        annotations = task.get("annotations", []) or []
        if len(annotations) > 0:
            ann = annotations[0]
            results = ann.get("result", []) or []

            for res in results:
                name = res.get("from_name", "")
                value = res.get("value", {}) or {}

                if "choices" in value:
                    choices = value.get("choices", [])
                    row[name] = choices[0] if len(choices) > 0 else ""

                elif "text" in value:
                    txt = value.get("text", [])
                    row[name] = "; ".join(txt) if isinstance(txt, list) else str(txt)

        rows.append(row)

    df = pd.DataFrame(rows).fillna("")

    if "task_id" in df.columns:
        df["task_id"] = df["task_id"].astype(str).str.strip()

    return df


def read_pred(path):
    df = pd.read_csv(path, dtype=str).fillna("")
    if "task_id" in df.columns:
        df["task_id"] = df["task_id"].astype(str).str.strip()
    return df


def find_pred_col(pred, field):
    candidates = [
        field,
        f"pred_{field}",
        f"prediction_{field}",
        f"predicted_{field}",
        f"{field}_pred",
        f"{field}_prediction",
    ]

    lower_cols = {c.lower(): c for c in pred.columns}

    for c in candidates:
        if c in pred.columns:
            return c
        if c.lower() in lower_cols:
            return lower_cols[c.lower()]

    return None


def acc_f1(y_true, y_pred):
    y_true = norm(y_true)
    y_pred = norm(y_pred)

    keep = y_true != ""
    y_true = y_true[keep]
    y_pred = y_pred[keep]

    if len(y_true) == 0:
        return np.nan, np.nan

    return (
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
    )


def broad_source(x):
    x = clean(x).lower()
    return BROAD_SOURCE_MAP.get(x, x)


def task_overlap(gold, pred):
    if "task_id" not in gold.columns or "task_id" not in pred.columns:
        return 0
    return len(set(gold["task_id"]) & set(pred["task_id"]))


def find_best_gold_for_prediction(pred_path):
    pred = read_pred(pred_path)

    candidates = []
    search_root = ROOT / "Model_dev_eval/Pass_2"

    for p in search_root.rglob("*.json"):
        # Avoid huge irrelevant files when possible
        s = str(p).lower()
        if not any(x in s for x in ["train", "split", "label", "grouped", "clean"]):
            continue

        try:
            gold = flatten_labelstudio_gold(p)
        except Exception:
            continue

        if len(gold) == 0:
            continue

        missing_fields = [f for f in FIELDS if f not in gold.columns]
        if missing_fields:
            continue

        overlap = task_overlap(gold, pred)

        candidates.append({
            "path": p,
            "n_gold": len(gold),
            "overlap": overlap,
        })

    candidates = sorted(candidates, key=lambda x: x["overlap"], reverse=True)

    print("\nTop possible gold files:")
    for c in candidates[:10]:
        print(f"  overlap={c['overlap']:>4}  n_gold={c['n_gold']:>4}  {c['path']}")

    if len(candidates) == 0 or candidates[0]["overlap"] == 0:
        return None

    return candidates[0]["path"]


def evaluate(model_name, pred_path, gold_path, taxonomy_note):
    pred = read_pred(pred_path)
    gold = flatten_labelstudio_gold(gold_path)

    if "task_id" in gold.columns and "task_id" in pred.columns:
        merged = gold.merge(
            pred,
            on="task_id",
            how="inner",
            suffixes=("_gold", "_pred"),
        )
        alignment = "task_id"
    else:
        merged = pd.DataFrame()
        alignment = "none"

    if len(merged) == 0 and ALLOW_ROW_ORDER_FALLBACK:
        n = min(len(gold), len(pred))
        g = gold.iloc[:n].reset_index(drop=True).add_suffix("_gold")
        p = pred.iloc[:n].reset_index(drop=True).add_suffix("_pred")
        merged = pd.concat([g, p], axis=1)
        alignment = "row_order_fallback"

    row = {
        "model_setting": model_name,
        "taxonomy_basis": taxonomy_note,
        "gold_file": str(gold_path),
        "prediction_file": str(pred_path),
        "n_gold": len(gold),
        "n_pred": len(pred),
        "n_aligned": len(merged),
        "alignment_method": alignment,
    }

    cols = {}

    for field in FIELDS:
        gold_col = field if field in merged.columns else f"{field}_gold"
        pred_col_raw = find_pred_col(pred, field)

        if pred_col_raw is None:
            pred_col = None
        elif pred_col_raw in merged.columns:
            pred_col = pred_col_raw
        elif f"{pred_col_raw}_pred" in merged.columns:
            pred_col = f"{pred_col_raw}_pred"
        else:
            pred_col = None

        if gold_col not in merged.columns or pred_col is None:
            row[f"{field}_acc"] = np.nan
            row[f"{field}_macro_f1"] = np.nan
            continue

        acc, f1 = acc_f1(merged[gold_col], merged[pred_col])
        row[f"{field}_acc"] = acc
        row[f"{field}_macro_f1"] = f1

        if field == "environment_or_facility_location":
            cols["g_env"] = gold_col
            cols["p_env"] = pred_col

        if field == "source_context":
            cols["g_src"] = gold_col
            cols["p_src"] = pred_col

    if all(k in cols for k in ["g_env", "p_env", "g_src", "p_src"]):
        g_env = norm(merged[cols["g_env"]])
        p_env = norm(merged[cols["p_env"]])
        g_src = norm(merged[cols["g_src"]])
        p_src = norm(merged[cols["p_src"]])

        keep = (g_env != "") & (g_src != "")

        if keep.sum() > 0:
            row["exact_env_source_match"] = ((g_env == p_env) & (g_src == p_src))[keep].mean()
            row["broad_exact_env_source_match"] = (
                (g_env == p_env) &
                (g_src.map(broad_source) == p_src.map(broad_source))
            )[keep].mean()
        else:
            row["exact_env_source_match"] = np.nan
            row["broad_exact_env_source_match"] = np.nan
    else:
        row["exact_env_source_match"] = np.nan
        row["broad_exact_env_source_match"] = np.nan

    return row


def main():
    print("\nFinding best gold file for historical Signature 5...")
    sig5_gold = find_best_gold_for_prediction(SIG5_PRED)

    rows = []

    if sig5_gold is not None:
        print(f"\nUsing Signature 5 gold file:\n{sig5_gold}")
        rows.append(evaluate(
            model_name="Signature 5, no RAG",
            pred_path=SIG5_PRED,
            gold_path=sig5_gold,
            taxonomy_note="Historical development taxonomy; not directly comparable with final taxonomy",
        ))
    else:
        print("\nNo matching Signature 5 gold file found by task_id. Signature 5 will not be evaluated.")

    print(f"\nUsing final gold file for Signature 17:\n{FINAL_GOLD}")
    rows.append(evaluate(
        model_name="Signature 17, no RAG",
        pred_path=SIG17_PRED,
        gold_path=FINAL_GOLD,
        taxonomy_note="Final grouped-clean taxonomy",
    ))

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    display_cols = [
        "model_setting",
        "taxonomy_basis",
        "n_aligned",
        "measurement_type_acc",
        "sample_medium_acc",
        "environment_or_facility_location_acc",
        "environment_or_facility_location_macro_f1",
        "source_context_acc",
        "source_context_macro_f1",
        "exact_env_source_match",
        "broad_exact_env_source_match",
        "alignment_method",
    ]

    display_cols = [c for c in display_cols if c in out.columns]

    print("\nSummary table:")
    print(out[display_cols].to_string(index=False))

    print(f"\nSaved one CSV here:\n{OUT_CSV}")


if __name__ == "__main__":
    main()