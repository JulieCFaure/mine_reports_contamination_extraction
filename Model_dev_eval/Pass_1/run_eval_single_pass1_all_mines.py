import json
from pathlib import Path
import sys

import pandas as pd


# =========================================================
# Config
# =========================================================

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from Helper_functions.consolidate_contaminants_names import clean_contaminant


RUN_NAME_FOR_TABLE = "pass1_gptoss6"
LM_NAME = "gpt-oss-120b:together"
SIGNATURE_NAME = "ContaminantMentions_gpt_oss_6"

PASS1_ROOT = ROOT / "outputs" / "pass1_batch"
RUN_NAME = "pass1_gptoss6"
PRED_FILE = "pass1_consolidated_results.csv"

LABEL_DIR = ROOT / "Model_dev_eval" / "Pass_1" / "all_mines_test"  / "labeled_set"  # / "Cadia_mine_test" / "labeled_set"


EVAL_SETS = {
    "results_test": LABEL_DIR / "2026_09_10_all_mines_Pass1_Labeled.json",
    "deduped_test": LABEL_DIR / "2026_09_10_all_mines_Pass1_deduped_Labeled.json"
}

OUT_DIR = ROOT / "Model_dev_eval" / "Pass_1" / "all_mines_test" / "evaluation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_MENTIONS = 14

TEXT_COLUMNS = [
    "text",
    "chunk_text",
    "page_content",
    "content",
    "chunk",
]


# =========================================================
# Normalization
# =========================================================

def norm(x):
    if x is None:
        return ""

    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass

    return " ".join(str(x).strip().casefold().split())


def norm_chunk_id(x):
    x = norm(x)

    try:
        return str(int(float(x)))
    except Exception:
        return x


def norm_contaminant(x):
    return norm(clean_contaminant(x))


def norm_concern(x):
    # Signature already controls allowed concern labels.
    # Only normalize whitespace/case.
    return norm(x)


def prf(gold_set, pred_set):
    tp = gold_set & pred_set
    fp = pred_set - gold_set
    fn = gold_set - pred_set

    precision = len(tp) / (len(tp) + len(fp)) if len(tp) + len(fp) else 0
    recall = len(tp) / (len(tp) + len(fn)) if len(tp) + len(fn) else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    return precision, recall, f1


# =========================================================
# Label Studio parsing
# =========================================================

def latest_annotation(task):
    annotations = [
        a for a in task.get("annotations", [])
        if not a.get("was_cancelled", False)
    ]
    return annotations[-1] if annotations else None


def get_choice(results_by_name, name):
    result = results_by_name.get(name)

    if result is None:
        return ""

    choices = result.get("value", {}).get("choices", [])
    return choices[0] if choices else ""


def get_text(results_by_name, name):
    result = results_by_name.get(name)

    if result is None:
        return ""

    text = result.get("value", {}).get("text", [])
    return text[0] if text else ""


def get_task_text(data):
    for col in TEXT_COLUMNS:
        if data.get(col):
            return str(data.get(col))

    return ""


def parse_gold_task(task):
    data = task.get("data", {})

    mine_id = data.get("mine_id", "")
    chunk_id = data.get("chunk_id", "")
    sample_id = data.get("sample_id", "")
    task_text = get_task_text(data)

    annotation = latest_annotation(task)

    has_contaminant = ""
    mentions = []

    if annotation is not None:
        results_by_name = {
            result.get("from_name"): result
            for result in annotation.get("result", [])
        }

        has_contaminant = get_choice(results_by_name, "has_contaminant")

        for i in range(1, MAX_MENTIONS + 1):
            contaminant = get_text(results_by_name, f"contaminant_{i}").strip()
            concern_type = get_choice(results_by_name, f"concern_{i}").strip()
            evidence = get_text(results_by_name, f"evidence_{i}").strip()

            if contaminant and concern_type:
                mentions.append({
                    "contaminant": contaminant,
                    "concern_type": concern_type,
                    "evidence": evidence,
                })

    gold_positive = (
        norm(has_contaminant) == "yes"
        or len(mentions) > 0
    )

    return {
        "task_id": str(task.get("id", "")),
        "sample_id": sample_id,
        "mine_id": mine_id,
        "chunk_id": chunk_id,
        "text": task_text,
        "gold_positive": gold_positive,
        "gold_mentions": mentions,
    }


# =========================================================
# Prediction loading
# =========================================================

def first_existing_column(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def load_predictions():
    rows = []

    files = sorted(PASS1_ROOT.glob(f"*/{RUN_NAME}/{PRED_FILE}"))

    if not files:
        raise FileNotFoundError(
            f"No files found at:\n{PASS1_ROOT}/*/{RUN_NAME}/{PRED_FILE}"
        )

    for csv_path in files:
        mine_id = csv_path.parts[-3]

        df = pd.read_csv(csv_path, dtype=str).fillna("")

        required = ["chunk_id", "contaminant", "concern_type"]
        missing = [c for c in required if c not in df.columns]

        if missing:
            print(f"Skipping {csv_path}, missing columns: {missing}")
            continue

        text_col = first_existing_column(df, TEXT_COLUMNS)
        df["_text"] = df[text_col] if text_col else ""

        if "evidence" not in df.columns:
            df["evidence"] = ""

        df["mine_id"] = mine_id

        rows.append(df[
            [
                "mine_id",
                "chunk_id",
                "contaminant",
                "concern_type",
                "evidence",
                "_text",
            ]
        ])

    pred = pd.concat(rows, ignore_index=True)

    pred["_mine_norm"] = pred["mine_id"].apply(norm)
    pred["_chunk_norm"] = pred["chunk_id"].apply(norm_chunk_id)
    pred["_text_norm"] = pred["_text"].apply(norm)

    return pred


def build_prediction_lookups(pred):
    by_chunk = {}
    by_text = {}

    for _, row in pred.iterrows():
        mine = row["_mine_norm"]
        chunk = row["_chunk_norm"]
        text = row["_text_norm"]

        row_dict = row.to_dict()

        by_chunk.setdefault((mine, chunk), []).append(row_dict)

        if text:
            by_text.setdefault((mine, text), []).append(row_dict)

    return by_chunk, by_text


def find_predictions_for_task(task, by_chunk, by_text):
    mine = norm(task["mine_id"])

    if mine == "gibraltar":
        mine = "5fa1e4094635c865df00caab"
    chunk = norm_chunk_id(task["chunk_id"])
    text = norm(task["text"])

    if (mine, chunk) in by_chunk:
        return by_chunk[(mine, chunk)], "chunk_id"

    if text and (mine, text) in by_text:
        return by_text[(mine, text)], "text"

    return [], "none"


# =========================================================
# Helpers for output
# =========================================================

def mention_string(mentions):
    return " ; ".join(
        f"{m.get('contaminant', '')} | {m.get('concern_type', '')}"
        for m in mentions
    )


def set_string(items):
    return " ; ".join(
        " | ".join(x) if isinstance(x, tuple) else str(x)
        for x in sorted(items)
    )


def concern_match_given_contaminant(gold_by_contam, pred_by_contam):
    matched = set(gold_by_contam) & set(pred_by_contam)

    if not matched:
        return 0.0

    correct = 0

    for key in matched:
        if gold_by_contam[key] & pred_by_contam[key]:
            correct += 1

    return correct / len(matched)


# =========================================================
# Evaluate one JSON
# =========================================================

def evaluate_one(mode, gold_json, by_chunk, by_text):
    with gold_json.open("r", encoding="utf-8") as f:
        raw_tasks = json.load(f)

    tasks = [parse_gold_task(task) for task in raw_tasks]

    binary_gold = set()
    binary_pred = set()

    contaminant_gold = set()
    contaminant_pred = set()

    concern_gold = set()
    concern_pred = set()

    gold_by_contam = {}
    pred_by_contam = {}

    evidence_match_count = 0
    pred_with_evidence_count = 0
    positive_pred_count = 0

    review_rows = []

    for index, task in enumerate(tasks):
        task_key = task["sample_id"] or task["task_id"] or f"{mode}_{index}"

        pred_rows_raw, match_method = find_predictions_for_task(
            task,
            by_chunk,
            by_text,
        )

        pred_mentions = []

        for row in pred_rows_raw:
            contaminant = str(row.get("contaminant", "")).strip()
            concern_type = str(row.get("concern_type", "")).strip()
            evidence = str(row.get("evidence", "")).strip()

            if contaminant and concern_type:
                pred_mentions.append({
                    "contaminant": contaminant,
                    "concern_type": concern_type,
                    "evidence": evidence,
                })

        gold_mentions = task["gold_mentions"]

        if task["gold_positive"]:
            binary_gold.add(task_key)

        if pred_mentions:
            binary_pred.add(task_key)

        gold_contam_set = set()
        pred_contam_set = set()
        gold_concern_set = set()
        pred_concern_set = set()

        for mention in gold_mentions:
            contaminant = norm_contaminant(mention["contaminant"])
            concern = norm_concern(mention["concern_type"])

            gold_contam_set.add(contaminant)
            gold_concern_set.add((contaminant, concern))

            contaminant_gold.add((task_key, contaminant))
            concern_gold.add((task_key, contaminant, concern))

            gold_by_contam.setdefault((task_key, contaminant), set()).add(concern)

        for mention in pred_mentions:
            contaminant = norm_contaminant(mention["contaminant"])
            concern = norm_concern(mention["concern_type"])

            pred_contam_set.add(contaminant)
            pred_concern_set.add((contaminant, concern))

            contaminant_pred.add((task_key, contaminant))
            concern_pred.add((task_key, contaminant, concern))

            pred_by_contam.setdefault((task_key, contaminant), set()).add(concern)

            positive_pred_count += 1

            evidence = norm(mention.get("evidence", ""))
            task_text = norm(task["text"])

            if evidence:
                pred_with_evidence_count += 1

            if evidence and task_text and evidence in task_text:
                evidence_match_count += 1

        binary_disagreement = task["gold_positive"] != bool(pred_mentions)
        contaminant_disagreement = gold_contam_set != pred_contam_set
        concern_disagreement = gold_concern_set != pred_concern_set
        any_disagreement = (
            binary_disagreement
            or contaminant_disagreement
            or concern_disagreement
        )

        review_rows.append({
            "mode": mode,
            "sample_id": task["sample_id"],
            "task_id": task["task_id"],
            "mine_id": task["mine_id"],
            "chunk_id": task["chunk_id"],
            "match_method": match_method,

            "gold_positive": task["gold_positive"],
            "pred_positive": bool(pred_mentions),

            "binary_disagreement": binary_disagreement,
            "contaminant_disagreement": contaminant_disagreement,
            "concern_disagreement": concern_disagreement,
            "any_disagreement": any_disagreement,

            "n_gold_mentions": len(gold_mentions),
            "n_pred_mentions": len(pred_mentions),

            "n_contaminant_tp": len(gold_contam_set & pred_contam_set),
            "n_contaminant_fp": len(pred_contam_set - gold_contam_set),
            "n_contaminant_fn": len(gold_contam_set - pred_contam_set),

            "n_concern_tp": len(gold_concern_set & pred_concern_set),
            "n_concern_fp": len(pred_concern_set - gold_concern_set),
            "n_concern_fn": len(gold_concern_set - pred_concern_set),

            "gold_only_contaminants": set_string(gold_contam_set - pred_contam_set),
            "pred_only_contaminants": set_string(pred_contam_set - gold_contam_set),
            "gold_only_concerns": set_string(gold_concern_set - pred_concern_set),
            "pred_only_concerns": set_string(pred_concern_set - gold_concern_set),

            "gold_mentions": mention_string(gold_mentions),
            "pred_mentions": mention_string(pred_mentions),
            "text_start": task["text"][:300],
        })

    binary_precision, binary_recall, binary_f1 = prf(binary_gold, binary_pred)
    contaminant_precision, contaminant_recall, contaminant_f1 = prf(
        contaminant_gold,
        contaminant_pred,
    )
    concern_precision, concern_recall, concern_f1 = prf(
        concern_gold,
        concern_pred,
    )

    concern_conditional = concern_match_given_contaminant(
        gold_by_contam,
        pred_by_contam,
    )

    pct_evidence_match_among_positive_preds = (
        100 * evidence_match_count / positive_pred_count
        if positive_pred_count
        else 0
    )

    pct_evidence_match_among_positive_with_evidence = (
        100 * evidence_match_count / pred_with_evidence_count
        if pred_with_evidence_count
        else 0
    )

    evidence_matches_per_positive = (
        evidence_match_count / positive_pred_count
        if positive_pred_count
        else 0
    )

    review = pd.DataFrame(review_rows)
    match_counts = review["match_method"].value_counts().to_dict()

    summary = {
        "run_name": RUN_NAME_FOR_TABLE,
        "lm_name": LM_NAME,
        "signature_name": SIGNATURE_NAME,
        "mode": mode,

        "binary_precision": binary_precision,
        "binary_recall": binary_recall,
        "binary_f1": binary_f1,

        "contaminant_precision": contaminant_precision,
        "contaminant_recall": contaminant_recall,
        "contaminant_f1": contaminant_f1,

        "concern_precision": concern_precision,
        "concern_recall": concern_recall,
        "concern_f1": concern_f1,
        "concern_match_given_contaminant_match": concern_conditional,

        "pct_evidence_match_among_positive_preds": pct_evidence_match_among_positive_preds,
        "pct_evidence_match_among_positive_with_evidence": pct_evidence_match_among_positive_with_evidence,
        "evidence_matches_per_positive": evidence_matches_per_positive,

        "n_annotated_chunks": len(tasks),
        "n_gold_positive_chunks": len(binary_gold),
        "n_pred_positive_chunks": len(binary_pred),
        "n_gold_mentions": len(concern_gold),
        "n_pred_mentions": len(concern_pred),

        "n_binary_disagreements": int(review["binary_disagreement"].sum()),
        "n_contaminant_disagreements": int(review["contaminant_disagreement"].sum()),
        "n_concern_disagreements": int(review["concern_disagreement"].sum()),
        "n_any_disagreements": int(review["any_disagreement"].sum()),

        "n_matched_by_chunk_id": match_counts.get("chunk_id", 0),
        "n_matched_by_text": match_counts.get("text", 0),
        "n_not_matched": match_counts.get("none", 0),
    }

    review_csv = OUT_DIR / f"{mode}_eval_rows.csv"
    scores_csv = OUT_DIR / f"{mode}_scores.csv"

    review.to_csv(review_csv, index=False)
    pd.DataFrame([summary]).to_csv(scores_csv, index=False)

    summary["review_csv"] = str(review_csv)
    summary["scores_csv"] = str(scores_csv)

    return summary


# =========================================================
# Main
# =========================================================

pred_all = load_predictions()
by_chunk, by_text = build_prediction_lookups(pred_all)

summary_rows = []

for mode, gold_json in EVAL_SETS.items():
    if not gold_json.exists():
        print(f"Missing JSON, skipping: {gold_json}")
        continue

    summary_rows.append(
        evaluate_one(
            mode=mode,
            gold_json=gold_json,
            by_chunk=by_chunk,
            by_text=by_text,
        )
    )

summary = pd.DataFrame(summary_rows)

print("\n=== Pass 1 evaluation summary ===\n")

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}",
    )
)

print("\nSaved files:")

for row in summary_rows:
    print(row["review_csv"])
    print(row["scores_csv"])