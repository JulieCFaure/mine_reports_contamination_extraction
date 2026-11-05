from pathlib import Path
import re
import csv
import pandas as pd

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")

PASS1_ROOT = ROOT / "outputs" / "sensitivity_analysis_hvc"
RUN_NAME = "pass1_hvc_gptoss6_novita_recovered"

INPUT_NAME = "pass1_results.csv"
OUTPUT_NAME = "pass1_consolidated_results.csv"

# PASS1_ROOT = ROOT / "outputs" / "pass1_batch" / "Cadia"
# RUN_NAME = "pass1_gptoss6"

# INPUT_NAME = "pass1_results.csv"
# OUTPUT_NAME = "pass1_consolidated_results.csv"


def clean_contaminant(x):
    if pd.isna(x):
        return x

    x = str(x).lower()

    # Remove text in parentheses
    x = re.sub(r"\s*\([^)]*\)", "", x)

    # Remove analytical fraction words from contaminant name
    x = re.sub(r"\bdissolved\b", "", x)
    x = re.sub(r"\btotal\b", "", x)

    # Spelling / naming harmonization
    x = x.replace("sulfate", "sulphate")
    x = x.replace("sulfur", "sulphur")
    x = x.replace("sulfide", "sulphide")
    x = x.replace("aluminum", "aluminium")

    x = x.replace("cyano bacteria", "cyanobacteria")
    x = x.replace("e. coli", "escherichia coli")
    x = x.replace("e coli", "escherichia coli")

    # Singular forms
    x = re.sub(r"\bsulphates\b", "sulphate", x)
    x = re.sub(r"\bnitrates\b", "nitrate", x)
    x = re.sub(r"\bnitrites\b", "nitrite", x)
    x = re.sub(r"\bphosphates\b", "phosphate", x)

    # Clean punctuation/spaces
    # Normalize whitespace, then remove trailing commas/semicolons/colons.
    x = re.sub(r"\s+", " ", x).strip()
    x = re.sub(r"[,;:]+$", "", x).strip()

    return x


def main():
    files = sorted(PASS1_ROOT.glob(f"{RUN_NAME}/{INPUT_NAME}"))
    #files = sorted(PASS1_ROOT.glob(f"*/{RUN_NAME}/{INPUT_NAME}"))

    if not files:
        raise FileNotFoundError(
            f"No files found at:\n{PASS1_ROOT}/*/{RUN_NAME}/{INPUT_NAME}"
        )

    print(f"Found {len(files)} Pass 1 result files.\n")

    summary = []

    for input_path in files:
        mine_id = "5fa1e40f4635c865df00cd2a"
        output_path = input_path.parent / OUTPUT_NAME

        try:
            df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
        except Exception as e:
            print(f"SKIP {mine_id}: could not read file: {e}")
            continue

        if "contaminant" not in df.columns:
            print(f"SKIP {mine_id}: no 'contaminant' column")
            continue

        old = df["contaminant"].copy()

        # Change contaminant name in place
        df["contaminant"] = df["contaminant"].apply(clean_contaminant)

        n_rows = len(df)
        n_changed = (old != df["contaminant"]).sum()
        n_unique_before = old.nunique()
        n_unique_after = df["contaminant"].nunique()

        df.to_csv(
        output_path,
        index=False,
        quoting=csv.QUOTE_ALL,
        escapechar="\\",
    )

        print(
            f"{mine_id}: saved {OUTPUT_NAME} | "
            f"rows={n_rows:,}, changed={n_changed:,}, "
            f"unique contaminants {n_unique_before:,} -> {n_unique_after:,}"
        )

        summary.append({
            "mine_id": mine_id,
            "rows": n_rows,
            "changed_rows": int(n_changed),
            "unique_contaminants_before": int(n_unique_before),
            "unique_contaminants_after": int(n_unique_after),
            "input_file": str(input_path),
            "output_file": str(output_path),
        })

    summary_df = pd.DataFrame(summary)

    summary_path = PASS1_ROOT / "pass1_consolidation_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    print("\nDone.")
    print(f"Summary saved to:\n{summary_path}")


if __name__ == "__main__":
    main()