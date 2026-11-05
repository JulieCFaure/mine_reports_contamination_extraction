from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Settings
# =========================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")

INDIR = (
    ROOT
    / "Model_dev_eval"
    / "Pass_1"
    / "HVC_Performance_results"
    / "batch_runs"
    / "train"
)

TABLE_DIR = ROOT / "Manuscript" / "Tables"
FIGURE_DIR = ROOT / "Manuscript" / "figures"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Includes only the numbered GPT-OSS signatures, with a fixed
# model, token budget, and prediction mode.
# Expanded *_df_pred.csv files are excluded.
FILE_PATTERN = re.compile(
    r"gptoss120b_together_4000t"
    r"__sgn_gpt_oss_(\d+)"
    r"__predict_df\.csv"
)

FIGURE_NAME = "SI_pass1_signature_progress"

COUNT_COLUMNS = [
    "n_gold_contaminants",
    "n_pred_contaminants",
    "n_matched_contaminants",
    "n_matched_concern_type",
]


# =========================
# Helpers
# =========================

def clean(value):
    return re.sub(r"\s+", " ", str(value)).strip()


def parse_bool(value):
    value = clean(value).lower()

    if value in {"true", "yes", "1", "1.0"}:
        return True

    if value in {"false", "no", "0", "0.0"}:
        return False

    raise ValueError(f"Unrecognized binary label: {value!r}")


def divide(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def prf(matched, predicted, gold):
    return {
        "precision": divide(matched, predicted),
        "recall": divide(matched, gold),
        "f1": divide(2 * matched, predicted + gold),
    }


def fingerprint(records):
    """Ignore row order while preserving duplicate records."""
    serialized = sorted(
        json.dumps(record, ensure_ascii=False, sort_keys=True)
        for record in records
    )

    return hashlib.sha256(
        "\n".join(serialized).encode("utf-8")
    ).hexdigest()


def format_score(value):
    return "--" if pd.isna(value) else f"{value:.3f}"


def format_change(value):
    if pd.isna(value):
        return "--"

    if abs(value) < 0.0005:
        return "0.000"

    return f"{value:+.3f}"


# =========================
# Read and evaluate one run
# =========================

def evaluate_saved_run(path, signature):
    df = pd.read_csv(
        path,
        keep_default_na=False,
    )

    required = [
        "text",
        "label_has_contaminant",
        *COUNT_COLUMNS,
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{path.name}: missing columns {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    if df.empty:
        raise ValueError(f"{path.name}: empty file")

    for column in COUNT_COLUMNS:
        values = pd.to_numeric(df[column], errors="raise")

        invalid = (
            ~np.isfinite(values)
            | (values < 0)
            | (values != np.floor(values))
        )

        if invalid.any():
            raise ValueError(
                f"{path.name}: {column} contains invalid counts"
            )

        df[column] = values.astype(int)

    invalid_matches = (
        (
            df["n_matched_contaminants"]
            > df["n_gold_contaminants"]
        )
        | (
            df["n_matched_contaminants"]
            > df["n_pred_contaminants"]
        )
        | (
            df["n_matched_concern_type"]
            > df["n_matched_contaminants"]
        )
    )

    if invalid_matches.any():
        raise ValueError(
            f"{path.name}: inconsistent matching counts. "
            "Check the evaluator's counting definitions."
        )

    # Binary detection uses the saved gold yes/no label.
    gold_positive = df["label_has_contaminant"].map(parse_bool)
    pred_positive = df["n_pred_contaminants"] > 0

    # A positive gold label with no listed contaminant can occur.
    # A negative gold label with listed contaminants needs review.
    if ((~gold_positive) & (df["n_gold_contaminants"] > 0)).any():
        raise ValueError(
            f"{path.name}: negative gold labels have "
            "nonzero gold contaminant counts."
        )

    tp = int((gold_positive & pred_positive).sum())
    fp = int((~gold_positive & pred_positive).sum())
    fn = int((gold_positive & ~pred_positive).sum())
    tn = int((~gold_positive & ~pred_positive).sum())

    gold = int(df["n_gold_contaminants"].sum())
    predicted = int(df["n_pred_contaminants"].sum())
    matched = int(df["n_matched_contaminants"].sum())
    concern_matched = int(df["n_matched_concern_type"].sum())

    binary_metrics = prf(tp, tp + fp, tp + fn)
    contaminant_metrics = prf(matched, predicted, gold)

    # Preserve the existing HVC evaluator:
    # a matched contaminant counts as a concern match when
    # at least one of its concern types matches the gold.
    # These are NOT exact contaminant–concern pair metrics.
    concern_metrics = prf(concern_matched, predicted, gold)

    result = {
        "signature": signature,
        "n_chunks": len(df),
        "n_gold_positive_chunks": int(gold_positive.sum()),
        "n_pred_positive_chunks": int(pred_positive.sum()),
        "binary_tp": tp,
        "binary_fp": fp,
        "binary_fn": fn,
        "binary_tn": tn,
        "n_gold_contaminants": gold,
        "n_pred_contaminants": predicted,
        "n_matched_contaminants": matched,
        "n_matched_concern_type": concern_matched,
        "conditional_concern_match": divide(
            concern_matched, matched
        ),
        "input_file": str(path),
    }

    for prefix, metrics in [
        ("binary", binary_metrics),
        ("contaminant", contaminant_metrics),
        ("concern", concern_metrics),
    ]:
        for metric, value in metrics.items():
            result[f"{prefix}_{metric}"] = value

    # Check whether the same chunks were evaluated across runs.
    pdf_names = (
        df["pdf_name"].map(clean)
        if "pdf_name" in df.columns
        else pd.Series("", index=df.index)
    )

    chunks = list(zip(
        pdf_names,
        df["text"].map(clean),
    ))

    result["chunk_fingerprint"] = fingerprint(chunks)

    # This is a conservative check of the saved label representation:
    # formatting differences can also produce different fingerprints.
    if "gold_labels" in df.columns:
        gold_records = [
            (
                *chunk,
                bool(label),
                clean(labels),
            )
            for chunk, label, labels in zip(
                chunks,
                gold_positive,
                df["gold_labels"],
            )
        ]

        result["gold_fingerprint"] = fingerprint(gold_records)
    else:
        result["gold_fingerprint"] = ""

    return result


# =========================
# Load training runs
# =========================

runs = []

for path in INDIR.glob("*_df.csv"):
    match = FILE_PATTERN.fullmatch(path.name)

    if match:
        runs.append((int(match.group(1)), path))

runs.sort(key=lambda item: item[0])

if len(runs) < 2:
    raise ValueError(
        "At least two matching training runs are required.\n"
        f"Folder: {INDIR}\n"
        "Expected filename example:\n"
        "gptoss120b_together_4000t"
        "__sgn_gpt_oss_6__predict_df.csv"
    )

metrics_df = pd.DataFrame([
    evaluate_saved_run(path, signature)
    for signature, path in runs
]).sort_values("signature").reset_index(drop=True)

same_chunks = (
    metrics_df["chunk_fingerprint"].nunique() == 1
)

gold_available = (
    metrics_df["gold_fingerprint"].ne("").all()
)

same_gold = (
    gold_available
    and metrics_df["gold_fingerprint"].nunique() == 1
)

print("\nTraining runs found:")
print(metrics_df[
    [
        "signature",
        "n_chunks",
        "n_gold_positive_chunks",
        "n_gold_contaminants",
        "binary_f1",
        "contaminant_f1",
        "concern_f1",
    ]
].to_string(index=False))

if not same_chunks:
    print(
        "\nWARNING: The saved runs contain different chunks. "
        "Interpret the figure as development history, "
        "not a comparison on a fixed sample."
    )

if not gold_available:
    print(
        "\nNOTE: Gold-label equality could not be checked "
        "because gold_labels is missing from at least one run."
    )
elif not same_gold:
    print(
        "\nWARNING: Saved gold labels or their formatting differ "
        "across runs. Review this before attributing changes "
        "solely to signature modifications."
    )

metrics_path = (
    TABLE_DIR / "pass1_training_signature_metrics.csv"
)

metrics_df.to_csv(metrics_path, index=False)


# =========================
# Figure: match Pass 2 style
# =========================

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(
    1,
    3,
    figsize=(15, 4.6),
    sharex=True,
    sharey=True,
)

panels = [
    ("binary", "Binary chunk classification"),
    ("contaminant", "Contaminant extraction"),
    ("concern", "Concern-type assignment"),
]

styles = [
    ("precision", "Precision", "tab:blue", "o", "-"),
    ("recall", "Recall", "tab:orange", "s", "--"),
    ("f1", "F1 score", "tab:green", "^", "-."),
]

signatures = metrics_df["signature"].to_numpy()

for ax, (prefix, title) in zip(axes, panels):
    for metric, label, color, marker, linestyle in styles:
        ax.plot(
            signatures,
            metrics_df[f"{prefix}_{metric}"],
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.8,
            markersize=6,
        )

    ax.set_title(title)
    ax.set_xticks(signatures)
    ax.set_ylim(0, 1.03)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.grid(True, alpha=0.25)
    ax.set_axisbelow(True)

axes[0].legend(loc="best")
axes[0].set_ylabel("Score")

fig.suptitle(
    "Pass 1 training performance across signature iterations",
    fontsize=16,
)

fig.supxlabel("Signature iteration")

fig.tight_layout(rect=(0, 0.04, 1, 0.94))

for extension in ["png", "pdf"]:
    fig.savefig(
        FIGURE_DIR / f"{FIGURE_NAME}.{extension}",
        dpi=300,
        bbox_inches="tight",
    )

plt.close(fig)


# =========================
# Final two signatures
# =========================

previous = metrics_df.iloc[-2]
final = metrics_df.iloc[-1]

previous_id = int(previous["signature"])
final_id = int(final["signature"])

table_metrics = [
    ("Binary precision", "binary_precision"),
    ("Binary recall", "binary_recall"),
    ("Binary F1 score", "binary_f1"),
    ("Contaminant precision", "contaminant_precision"),
    ("Contaminant recall", "contaminant_recall"),
    ("Contaminant F1 score", "contaminant_f1"),
    ("Concern-type precision", "concern_precision"),
    ("Concern-type recall", "concern_recall"),
    ("Concern-type F1 score", "concern_f1"),
    ("Conditional concern match", "conditional_concern_match"),
]

comparison = pd.DataFrame([
    {
        "Metric": label,
        f"Signature {previous_id}": previous[column],
        f"Signature {final_id}": final[column],
        "Change": final[column] - previous[column],
    }
    for label, column in table_metrics
])

comparison.to_csv(
    TABLE_DIR / "pass1_training_final_two.csv",
    index=False,
)

if previous["n_chunks"] == final["n_chunks"]:
    sample_note = (
        rf"Both runs contain $n={int(final['n_chunks'])}$ chunks."
    )
else:
    sample_note = (
        f"Signature {previous_id} contains "
        f"{int(previous['n_chunks'])} chunks; "
        f"signature {final_id} contains "
        f"{int(final['n_chunks'])} chunks."
    )

table_lines = [
    r"\begin{table}[htbp]",
    r"\centering",
    (
        r"\caption{Pass 1 training performance across the final "
        r"two available signature iterations using GPT-OSS 120B, "
        r"a 4,000-token budget, and direct prediction.}"
    ),
    r"\label{tab:pass1_training_performance}",
    r"\small",
    r"\begin{tabular}{@{}lrrr@{}}",
    r"\toprule",
    (
        rf"\textbf{{Metric}} & "
        rf"\textbf{{Signature {previous_id}}} & "
        rf"\textbf{{Signature {final_id}}} & "
        r"\textbf{Change} \\"
    ),
    r"\midrule",
]

for index, row in comparison.iterrows():
    if index in {3, 6, 9}:
        table_lines.append(r"\addlinespace")

    table_lines.append(
        f"{row['Metric']} & "
        f"{format_score(row[f'Signature {previous_id}'])} & "
        f"{format_score(row[f'Signature {final_id}'])} & "
        f"{format_change(row['Change'])}"
        + r" \\"
    )

table_lines.extend([
    r"\bottomrule",
    r"\end{tabular}",
    r"\begin{minipage}{0.95\textwidth}",
    r"\footnotesize\smallskip",
    r"\textit{Note:} " + sample_note,
    (
        r"Metrics are calculated from pooled saved counts. "
        r"For concern-type performance, a matched contaminant "
        r"is counted as correct if at least one concern type "
        r"matches its gold labels, following the HVC evaluator. "
        r"Conditional concern match uses matched contaminants "
        r"as its denominator. Changes are calculated before "
        r"rounding; dashes indicate undefined rates."
    ),
    r"\end{minipage}",
    r"\end{table}",
])

(TABLE_DIR / "pass1_training_final_two.tex").write_text(
    "\n".join(table_lines) + "\n",
    encoding="utf-8",
)


# =========================
# Figure snippet for Overleaf
# =========================

if same_chunks and same_gold:
    interpretation = (
        "The saved runs contain the same chunks and saved gold "
        "labels. The model, token budget, and prediction mode "
        "are held fixed across signature iterations. "
        "These training results describe signature development; "
        "final performance is reported separately on the test sets."
    )
else:
    interpretation = (
        "This figure illustrates signature development. "
        "Equality of the chunks and gold labels across all runs "
        "was not established by the saved-file checks; differences "
        "in performance therefore cannot be attributed solely "
        "to signature modifications. Final performance is "
        "reported separately on the test sets."
    )

figure_tex = "\n".join([
    r"\begin{figure}[htbp]",
    r"\centering",
    (
        r"\includegraphics[width=\textwidth]"
        rf"{{figures/{FIGURE_NAME}.pdf}}"
    ),
    (
        r"\caption{Training-set precision, recall, and F1 score "
        r"across Pass 1 signature iterations using GPT-OSS 120B "
        r"with a 4,000-token budget and direct prediction. "
        r"Signature identifiers retain their original numbering. "
        r"Metrics use pooled evaluation counts rather than "
        r"macro-averaging. Concern-type scores follow the saved "
        r"HVC evaluator, which counts a matched contaminant "
        r"as correct when at least one concern type matches.}"
    ),
    r"\label{fig:pass1_signature_progress}",
    r"\end{figure}",
    "",
    r"\noindent\textit{Interpretation note.} " + interpretation,
])

(TABLE_DIR / "pass1_training_progress_figure.tex").write_text(
    figure_tex + "\n",
    encoding="utf-8",
)

print("\nSaved tables and metrics to:")
print(TABLE_DIR)

print("\nSaved PNG and PDF figures to:")
print(FIGURE_DIR)

print(
    f"\nComparison table: signature {previous_id} "
    f"versus signature {final_id}."
)