import os, sys
sys.path.append(os.getcwd())

import json
import re
import numpy as np
import pandas as pd
from Helper_functions.Small_helper_functions import loads_array_robust


def load_tasks(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def task_to_gold(task):
    ann = task["annotations"][0]["result"]
    fields = {}

    for r in ann:
        name = r["from_name"]
        v = r["value"]
        if "choices" in v:
            fields[name] = v["choices"][0]
        elif "text" in v:
            fields[name] = v["text"][0].strip()

    contaminants = []
    for i in range(1, 15):
        c = fields.get(f"contaminant_{i}", "").strip()
        if c:
            contaminants.append({
                "name": c.lower(),
                "concern": fields.get(f"concern_{i}", ""),
                "limit": fields.get(f"limit_exceeded_{i}", "").strip()
            })

    return {
        "text": task["data"]["text"],
        "pdf_name": task["data"].get("pdf_name", ""),
        "has_contaminant": fields.get("has_contaminant", ""),
        "contaminants": contaminants
    }


def tasks_to_gold(tasks):
    return [task_to_gold(t) for t in tasks]


def gold_to_export(gold):
    return [{
        "text": d.get("text", ""),
        "pdf_name": d.get("pdf_name", ""),
        "label_has_contaminant": d.get("has_contaminant", "") == "Yes",
        "gold_labels": d.get("contaminants", []),
    } for d in gold]


def run_model_on_set(dataset_export, predictor):
    rows = []

    for rec in dataset_export:
        res = predictor(text=rec["text"])
        pred_mentions = loads_array_robust(res.mentions_json, default=[])

        rows.append({
            "pdf_name": rec["pdf_name"],
            "text": rec["text"],
            "label_has_contaminant": rec["label_has_contaminant"],
            "gold_labels": rec["gold_labels"],
            "pred_mentions": pred_mentions,
            "raw_mentions_json": res.mentions_json,
        })

    return pd.DataFrame(rows)


def as_list(x):
    if x is None:
        return []
    if isinstance(x, float) and np.isnan(x):
        return []
    return x if isinstance(x, list) else []


def norm_contaminant(s):
    if s is None:
        return ""

    s = str(s).strip().lower()

    # spelling harmonization
    s = s.replace("sulphate", "sulfate")
    s = s.replace("sulphur", "sulfur")
    s = s.replace("aluminium", "aluminum")

    # remove speciation like (VI), (iv), etc.
    s = re.sub(r"\(\s*[ivxlcdm]+\s*\)", " ", s, flags=re.IGNORECASE)

    # remove speciation / measurement qualifiers for matching
    for word in [
        "total", "dissolved"
    ]:
        s = re.sub(rf"\b{word}\b", " ", s)

    s = re.sub(r"[\u2010-\u2015]", "-", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()

    return s


def get_gold_items(row):
    items = as_list(row.get("gold_labels"))
    return [x for x in items if isinstance(x, dict)]


def get_pred_items(row):
    items = as_list(row.get("pred_mentions"))
    return [x for x in items if isinstance(x, dict)]


def gold_contaminants_and_concerns(row):
    contam_set = set()
    concern_map = {}

    for g in get_gold_items(row):
        name = norm_contaminant(g.get("name"))
        if not name:
            continue
        contam_set.add(name)
        ct = g.get("concern_type", g.get("concern", ""))
        ct = str(ct).strip().lower()
        concern_map.setdefault(name, set()).add(ct)

    return contam_set, concern_map


def pred_contaminants_and_concerns(row):
    contam_set = set()
    concern_map = {}

    for p in get_pred_items(row):
        name = norm_contaminant(p.get("contaminant"))
        if not name:
            continue
        contam_set.add(name)
        ct = str(p.get("concern_type", "")).strip().lower()
        concern_map.setdefault(name, set()).add(ct)

    return contam_set, concern_map


def add_match_columns(df):
    df = df.copy()

    match_rows = []
    for _, row in df.iterrows():
        gold_set, gold_ct_map = gold_contaminants_and_concerns(row)
        pred_set, pred_ct_map = pred_contaminants_and_concerns(row)

        matched = gold_set & pred_set

        matched_concern_contaminants = []
        unmatched_concern_contaminants = []

        ct_matches = 0
        for c in sorted(matched):
            gold_cts = {x for x in gold_ct_map.get(c, set()) if x}
            pred_cts = {x for x in pred_ct_map.get(c, set()) if x}

            if gold_cts and pred_cts and (gold_cts & pred_cts):
                ct_matches += 1
                matched_concern_contaminants.append(c)
            else:
                unmatched_concern_contaminants.append(c)

        n_matched_contaminants = len(matched)

        match_rows.append({
            "gold_contaminants": sorted(gold_set),
            "pred_contaminants": sorted(pred_set),
            "matched_contaminants": sorted(matched),

            "n_gold_contaminants": len(gold_set),
            "n_pred_contaminants": len(pred_set),
            "n_matched_contaminants": n_matched_contaminants,

            "matched_concern_type_contaminants": matched_concern_contaminants,
            "unmatched_concern_type_contaminants_among_matched_contaminants": unmatched_concern_contaminants,
            "n_matched_concern_type": ct_matches,

            "pct_concern_type_match_given_matched_contaminants": (
                ct_matches / n_matched_contaminants if n_matched_contaminants else np.nan
            ),
        })

    match_df = pd.DataFrame(match_rows)
    return pd.concat([df.reset_index(drop=True), match_df.reset_index(drop=True)], axis=1)


def expand_pred_mentions(df):
    rows = []

    for _, row in df.iterrows():
        mentions = row.get("pred_mentions", [])

        if not isinstance(mentions, list) or len(mentions) == 0:
            rows.append({
                "pdf_name": row["pdf_name"],
                "text": row["text"],
                "contaminant": "",
                "concern_type": "",
                "evidence": "",
                "context": "",
                "limit_exceeded": "",
                "confidence": None,
            })
            continue

        for m in mentions:
            rows.append({
                "pdf_name": row["pdf_name"],
                "text": row["text"],
                "contaminant": m.get("contaminant", ""),
                "concern_type": m.get("concern_type", ""),
                "evidence": m.get("evidence", ""),
                "context": m.get("context", ""),
                "limit_exceeded": m.get("limit_exceeded", ""),
                "confidence": m.get("confidence", None),
            })

    return pd.DataFrame(rows)


def make_final_df(tasks, predictor):
    gold = tasks_to_gold(tasks)
    dataset_export = gold_to_export(gold)
    df = run_model_on_set(dataset_export, predictor)
    df = add_match_columns(df)
    return df

def compute_metrics(df):
    df = df.copy()

    # binary detection
    df["pred_has_contaminant"] = df["pred_mentions"].apply(lambda x: len(as_list(x)) > 0)
    df["gold_has_contaminant"] = df["label_has_contaminant"].astype(bool)

    TP = int(((df["gold_has_contaminant"]) & (df["pred_has_contaminant"])).sum())
    FP = int((~df["gold_has_contaminant"] & (df["pred_has_contaminant"])).sum())
    TN = int((~df["gold_has_contaminant"] & ~df["pred_has_contaminant"]).sum())
    FN = int(((df["gold_has_contaminant"]) & (~df["pred_has_contaminant"])).sum())

    binary = {
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN,
        "precision": TP / (TP + FP) if (TP + FP) else 0.0,
        "recall": TP / (TP + FN) if (TP + FN) else 0.0,
    }
    binary["f1"] = (
        2 * binary["precision"] * binary["recall"] / (binary["precision"] + binary["recall"])
        if (binary["precision"] + binary["recall"]) else 0.0
    )

    total_gold_contams = int(df["n_gold_contaminants"].sum())
    total_pred_contams = int(df["n_pred_contaminants"].sum())
    total_matched_contams = int(df["n_matched_contaminants"].sum())
    total_matched_concern_type = int(df["n_matched_concern_type"].sum())

    contaminant = {
        "total_gold_contaminants": total_gold_contams,
        "total_pred_contaminants": total_pred_contams,
        "total_matched_contaminants": total_matched_contams,
        "total_matched_concern_type": total_matched_concern_type,
        "contam_precision": total_matched_contams / total_pred_contams if total_pred_contams else 0.0,
        "contam_recall": total_matched_contams / total_gold_contams if total_gold_contams else 0.0,
    }
    contaminant["contam_f1"] = (
        2 * contaminant["contam_precision"] * contaminant["contam_recall"] /
        (contaminant["contam_precision"] + contaminant["contam_recall"])
        if (contaminant["contam_precision"] + contaminant["contam_recall"]) else 0.0
    )

    concern_type = {
        "total_gold_contaminants": total_gold_contams,
        "total_pred_contaminants": total_pred_contams,
        "total_matched_concern_type": total_matched_concern_type,
        "concern_type_precision": (
            total_matched_concern_type / total_pred_contams if total_pred_contams else 0.0
        ),
        "concern_type_recall": (
            total_matched_concern_type / total_gold_contams if total_gold_contams else 0.0
        ),
    }
    concern_type["concern_type_f1"] = (
        2 * concern_type["concern_type_precision"] * concern_type["concern_type_recall"] /
        (concern_type["concern_type_precision"] + concern_type["concern_type_recall"])
        if (concern_type["concern_type_precision"] + concern_type["concern_type_recall"]) else 0.0
    )

    return {
        "binary": binary,
        "contaminant": contaminant,
        "concern_type": concern_type,
    }