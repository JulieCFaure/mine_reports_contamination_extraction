from pathlib import Path
import re
import pandas as pd

# =========================================================
# Settings
# =========================================================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")

INPUT_CSV = (
    ROOT
    / "Model_dev_eval"
    / "Pass_1"
    / "HVC_Performance_results"
    / "batch_runs"
    / "dev"
    / "summary_metrics_with_cot.csv"
)

OUTDIR = ROOT / "Manuscript" / "Tables"
OUTDIR.mkdir(parents=True, exist_ok=True)

# Model names and token budgets from your batch-run settings.
MODEL_CONFIGS = {
    "gptoss120b_together_3000t": ("GPT-OSS 120B", 3000),
    "gptoss120b_together_4000t": ("GPT-OSS 120B", 4000),
    "Qwentogether": ("Qwen2.5 7B", 2500),
}

COMPACT_SIGNATURES = [
    "sgn_gpt_oss_5",
    "sgn_gpt_oss_6",
]

# Mark the configuration selected for subsequent use.
SELECTED_CONFIG = (
    "gptoss120b_together_4000t",
    "sgn_gpt_oss_6",
    "predict",
)


# =========================================================
# Load and validate
# =========================================================

if not INPUT_CSV.exists():
    raise FileNotFoundError(f"Cannot find:\n{INPUT_CSV}")

df = pd.read_csv(INPUT_CSV)

# Support alternative metric names.
aliases = {
    "contaminant_precision": "contam_precision",
    "contaminant_recall": "contam_recall",
    "contaminant_f1": "contam_f1",
    "concern_precision": "concern_type_precision",
    "concern_recall": "concern_type_recall",
    "concern_f1": "concern_type_f1",
}

for old, new in aliases.items():
    if old in df.columns and new not in df.columns:
        df = df.rename(columns={old: new})

# Report and exclude failed runs.
if "error" in df.columns:
    failed = df["error"].fillna("").astype(str).str.strip().ne("")

    if failed.any():
        print("Excluded failed runs:")
        print(
            df.loc[failed, ["run_name", "error"]].to_string(
                index=False
            )
        )

    df = df.loc[~failed].copy()

METRIC_COLUMNS = [
    "binary_f1",
    "contam_precision",
    "contam_recall",
    "contam_f1",
    "concern_type_precision",
    "concern_type_recall",
    "concern_type_f1",
]

COUNT_COLUMNS = [
    "total_matched_contaminants",
    "total_matched_concern_type",
    "n_positive_preds",
    "n_evidence_match",
]

CONFIG_COLUMNS = [
    "lm_name",
    "signature_name",
    "mode",
]

required = CONFIG_COLUMNS + METRIC_COLUMNS + COUNT_COLUMNS
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if df.empty:
    raise ValueError("No successful configurations found.")

if df[CONFIG_COLUMNS].isna().any().any():
    raise ValueError("Some configuration identifiers are missing.")

for col in CONFIG_COLUMNS:
    df[col] = df[col].astype(str).str.strip()

if df.duplicated(CONFIG_COLUMNS).any():
    duplicates = df.loc[
        df.duplicated(CONFIG_COLUMNS, keep=False),
        CONFIG_COLUMNS,
    ]
    raise ValueError(
        "Multiple rows exist for the same configuration. "
        "Choose which runs to report first:\n"
        + duplicates.to_string(index=False)
    )

for col in METRIC_COLUMNS + COUNT_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="raise")

if df[METRIC_COLUMNS + COUNT_COLUMNS].isna().any().any():
    raise ValueError("Some successful runs have missing scores or counts.")

if (
    df[METRIC_COLUMNS].lt(0)
    | df[METRIC_COLUMNS].gt(1)
).any().any():
    raise ValueError("Precision, recall and F1 must lie between 0 and 1.")

if df[COUNT_COLUMNS].lt(0).any().any():
    raise ValueError("Counts cannot be negative.")

if (
    df["total_matched_concern_type"]
    > df["total_matched_contaminants"]
).any():
    raise ValueError(
        "Concern-match counts exceed matched-contaminant counts. "
        "Check the scoring definitions before calculating agreement."
    )

if (df["n_evidence_match"] > df["n_positive_preds"]).any():
    raise ValueError("Evidence-match counts exceed prediction counts.")

# Derive rates from counts to avoid percentage-scale ambiguity.
df["conditional_concern_match"] = (
    df["total_matched_concern_type"]
    / df["total_matched_contaminants"].replace(0, float("nan"))
)

df["evidence_match_pct"] = (
    100
    * df["n_evidence_match"]
    / df["n_positive_preds"].replace(0, float("nan"))
)


# =========================================================
# Labels and ordering
# =========================================================

def model_details(name):
    if name in MODEL_CONFIGS:
        return MODEL_CONFIGS[name]

    match = re.fullmatch(r"(.+)_(\d+)t", name)
    if match:
        return match.group(1), int(match.group(2))

    return name, None


def natural_key(value):
    return re.sub(
        r"\d+",
        lambda match: match.group().zfill(6),
        str(value),
    )


df["model"] = df["lm_name"].map(lambda x: model_details(x)[0])
df["max_tokens"] = df["lm_name"].map(lambda x: model_details(x)[1])

model_order = {
    name: index
    for index, name in enumerate(MODEL_CONFIGS)
}

df["_model_order"] = df["lm_name"].map(model_order).fillna(999)
df["_signature_order"] = df["signature_name"].map(natural_key)
df["_mode_order"] = df["mode"].map({"predict": 0, "cot": 1}).fillna(2)

df = df.sort_values([
    "_model_order",
    "lm_name",
    "_signature_order",
    "_mode_order",
]).reset_index(drop=True)

# Compact table: final two signatures, each model/budget and mode.
compact = df[
    df["lm_name"].isin(MODEL_CONFIGS)
    & df["signature_name"].isin(COMPACT_SIGNATURES)
    & df["mode"].isin(["predict", "cot"])
].copy()

expected = {
    (model, signature, mode)
    for model in MODEL_CONFIGS
    for signature in COMPACT_SIGNATURES
    for mode in ["predict", "cot"]
}

available = set(
    compact[CONFIG_COLUMNS].itertuples(index=False, name=None)
)

missing_configs = sorted(expected - available)

if missing_configs:
    print("\nMissing compact-table configurations:")
    for config in missing_configs:
        print("  ", config)
    print("Only available configurations will be included.")

if compact.empty:
    raise ValueError("No configurations found for the compact table.")


# =========================================================
# LaTeX helpers
# =========================================================

def latex_escape(value):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(
        replacements.get(char, char)
        for char in str(value)
    )


def signature_label(name):
    # Keep original GPT-OSS iteration numbers.
    match = re.fullmatch(r"sgn_gpt_oss_(\d+)", name)
    return match.group(1) if match else name


def format_number(value, decimals=3):
    return "--" if pd.isna(value) else f"{value:.{decimals}f}"


DISPLAY_METRICS = METRIC_COLUMNS + [
    "conditional_concern_match",
    "evidence_match_pct",
]

HEADER = r"""
\toprule
& & Binary
& \multicolumn{3}{c}{Contaminant extraction}
& \multicolumn{3}{c}{Concern-type performance}
& Conditional & Evidence \\
\cmidrule(lr){4-6}
\cmidrule(lr){7-9}
Signature & Mode & F1 score
& Precision & Recall & F1 score
& Precision & Recall & F1 score
& concern match & match (\%) \\
\midrule
""".strip()

NOTES = r"""
\textit{Notes:}
Numbered signatures refer to the original GPT-OSS signature
iterations; other signature identifiers are retained.
Signature names identify prompt specifications, not the model
used to execute them.
Predict denotes direct prediction and CoT denotes
chain-of-thought prompting.
An asterisk marks the selected configuration, not necessarily
the highest-scoring configuration.
Precision, recall and F1 are reproduced from the saved summaries.
Conditional concern match is the number of contaminants with a
matching concern divided by the number of matched contaminants.
Evidence percentages are calculated from the saved evidence-match
counts.
Dashes indicate undefined rates or unavailable token budgets.
""".strip()


def make_body(data):
    lines = []

    for index, (_, group) in enumerate(
        data.groupby("lm_name", sort=False)
    ):
        first = group.iloc[0]
        tokens = first["max_tokens"]

        token_label = (
            "token budget unavailable"
            if pd.isna(tokens)
            else f"{int(tokens):,}-token budget"
        )

        heading = (
            f"{first['model']}, {token_label}"
        )

        if index:
            lines.append(r"\midrule")

        lines.append(
            r"\multicolumn{11}{l}{\textbf{"
            + latex_escape(heading)
            + r"}} \\"
        )
        lines.append(r"\addlinespace[2pt]")

        for _, row in group.iterrows():
            signature = latex_escape(
                signature_label(row["signature_name"])
            )

            config = tuple(row[col] for col in CONFIG_COLUMNS)

            if config == SELECTED_CONFIG:
                signature += r"$^{*}$"

            mode = {
                "predict": "Predict",
                "cot": "CoT",
            }.get(row["mode"], row["mode"])

            cells = [
                signature,
                latex_escape(mode),
            ]

            for metric in DISPLAY_METRICS:
                decimals = 1 if metric == "evidence_match_pct" else 3
                cells.append(
                    format_number(row[metric], decimals)
                )

            lines.append(" & ".join(cells) + r" \\")

    return "\n".join(lines)


# =========================================================
# Compact comparison table
# =========================================================

compact_tex = "\n".join([
    r"\begin{table}[htbp]",
    r"\centering",
    (
        r"\caption{Pass 1 development-set comparison of the final "
        r"two signatures across models, token budgets and "
        r"prediction modes.}"
    ),
    r"\label{tab:pass1_dev_selected_configs}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{llrrrrrrrrr}",
    HEADER,
    make_body(compact),
    r"\bottomrule",
    r"\end{tabular}",
    "}",
    r"\begin{minipage}{\textwidth}",
    r"\footnotesize",
    r"\smallskip",
    NOTES,
    (
        r"This table presents a predefined subset of configurations; "
        r"all evaluated configurations are reported in "
        r"Table~\ref{tab:pass1_dev_all_configs}."
    ),
    r"\end{minipage}",
    r"\end{table}",
])


# =========================================================
# Full SI table: landscape, with automatic page breaks
# =========================================================

full_tex = "\n".join([
    r"\begin{landscape}",
    r"\begingroup",
    r"\scriptsize",
    r"\setlength{\tabcolsep}{3pt}",
    r"\renewcommand{\arraystretch}{1.12}",
    r"\begin{longtable}{llrrrrrrrrr}",
    (
        r"\caption{Pass 1 performance across all saved successful "
        r"configurations on the HVC development set.}"
    ),
    r"\label{tab:pass1_dev_all_configs}\\",
    HEADER,
    r"\endfirsthead",

    (
        r"\multicolumn{11}{l}{"
        r"\textit{Table \thetable\ continued}} \\"
    ),
    HEADER,
    r"\endhead",

    r"\midrule",
    r"\multicolumn{11}{r}{\textit{Continued on next page}} \\",
    r"\endfoot",

    r"\bottomrule",
    (
        r"\multicolumn{11}{p{0.94\linewidth}}{"
        + NOTES
        + r"} \\"
    ),
    r"\endlastfoot",

    make_body(df),
    r"\end{longtable}",
    r"\endgroup",
    r"\end{landscape}",
])


# =========================================================
# Save tables and numeric CSVs
# =========================================================

CSV_COLUMNS = [
    "run_name",
    "lm_name",
    "model",
    "max_tokens",
    "signature_name",
    "mode",
    *DISPLAY_METRICS,
    *COUNT_COLUMNS,
]

CSV_COLUMNS = [
    col for col in CSV_COLUMNS if col in df.columns
]

outputs = [
    (
        "pass1_dev_selected_configs",
        compact,
        compact_tex,
    ),
    (
        "pass1_dev_all_configs",
        df,
        full_tex,
    ),
]

for stem, data, tex in outputs:
    csv_path = OUTDIR / f"{stem}.csv"
    tex_path = OUTDIR / f"{stem}.tex"

    data[CSV_COLUMNS].to_csv(csv_path, index=False)
    tex_path.write_text(tex + "\n", encoding="utf-8")

    print(f"\nSaved {len(data)} configurations:")
    print(csv_path)
    print(tex_path)

print("\nDone. No model calls were made.")