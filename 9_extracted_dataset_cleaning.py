from pathlib import Path
import re
import pandas as pd


# ==================================================
# Paths
# ==================================================

REPO = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
PASS2_ROOT = REPO / "outputs" / "pass2_batch"

INPUT_NAME = "pass2_results_afterRAG.csv"
OUTPUT_NAME = "pass2_results_cleaned.csv"

SUMMARY_FILE = PASS2_ROOT / "cleaning_summary_by_document.csv"


# ==================================================
# Exact classes from the signatures
# ==================================================

ALLOWED_CLASSES = {
    "concern_type": {
        "exceedance of guideline or regulatory limit",
        "elevated levels",
        "increasing trend",
        "decreasing trend",
        "parameter of interest",
        "data-quality limitation",
    },

    "measurement_type": {
        "dissolved",
        "total",
        "total and dissolved",
        "unknown",
        "not applicable",
    },

    "sample_medium": {
        "sediment",
        "animal tissue",
        "vegetation / plant tissue",
        "water",
        "soil / dust",
        "unknown",
        "not applicable",
    },

    "environment_or_facility_location": {
        "tailings pond",
        "waste rock / waste dumps",
        "creek or river or lake",
        "seepage",
        "pond inlet",
        "groundwater / monitoring well",
        "permitted discharge site",
        "pit lake",
        "broad plant site / pit site",
        "unknown / needs RAG",
        "not applicable",
    },

    "source_context": {
        "downstream of tailings",
        "downstream of waste rock",
        "downstream of unspecified mine influence",
        "upstream of mine influence / reference site",
        "near mine influence",
        "away from mine influence",
        "unknown / needs RAG",
        "not applicable",
    },

    "seasonality": {
        "linked to freshet",
        "other seasonality",
        "unknown",
        "not applicable",
    },
}

PASS2_FIELDS = [
    "measurement_type",
    "sample_medium",
    "environment_or_facility_location",
    "source_context",
    "seasonality",
]


# ==================================================
# Cleaning functions
# ==================================================

def clean_contaminant(x):
    x = str(x).lower()

    x = re.sub(r"\s*\([^)]*\)", "", x)
    x = re.sub(r"\bdissolved\b", "", x)
    x = re.sub(r"\btotal\b", "", x)

    x = x.replace("sulfate", "sulphate")
    x = x.replace("sulfur", "sulphur")
    x = x.replace("cyano bacteria", "cyanobacteria")
    x = x.replace("e. coli", "escherichia coli")
    x = x.replace("e coli", "escherichia coli")
    x = x.replace("sulfide", "sulphide")
    x = x.replace("aluminum", "aluminium")

    x = re.sub(r"\bsulphates\b", "sulphate", x)
    x = re.sub(r"\bnitrates\b", "nitrate", x)
    x = re.sub(r"\bnitrites\b", "nitrite", x)
    x = re.sub(r"\bphosphates\b", "phosphate", x)
    x = re.sub(r"\s+", " ", x).strip()

    return x


def valid_year(value):
    if value in {"several years", "unknown"}:
        return True

    if re.fullmatch(r"\d{4}", value):
        return 1950 <= int(value) <= 2026

    return False


def show_value(value):
    return value if value else "<blank>"


# ==================================================
# Clean one file
# ==================================================

def clean_file(input_file):
    df = pd.read_csv(
        input_file,
        dtype=str,
        keep_default_na=False,
    )

    mine_id = input_file.parent.name

    fields_with_raw_copy = [
        "contaminant",
        "concern_type",
        *PASS2_FIELDS,
        "year_of_concern",
    ]

    # Preserve original values.
    for field in fields_with_raw_copy:
        if field in df.columns:
            df[f"{field}_raw"] = df[field]

    cleaning_changes = []
    class_changes_per_row = []

    for i, row in df.iterrows():
        changes = []
        n_class_changes = 0

        # ----------------------------------------------
        # Contaminant-name cleaning
        # ----------------------------------------------

        if "contaminant" in df.columns:
            raw = row["contaminant"]
            cleaned = clean_contaminant(raw)

            if cleaned != raw:
                df.at[i, "contaminant"] = cleaned
                changes.append(
                    f"contaminant: {show_value(raw)} -> "
                    f"{show_value(cleaned)}"
                )

        # ----------------------------------------------
        # Pass 1 concern type
        # ----------------------------------------------

        if "concern_type" in df.columns:
            raw = row["concern_type"]

            if raw not in ALLOWED_CLASSES["concern_type"]:
                df.at[i, "concern_type"] = "NA"
                changes.append(
                    f"concern_type: {show_value(raw)} -> NA"
                )
                n_class_changes += 1

        # Do not treat missing Pass 2 values caused by an
        # extraction error as invalid class outputs.
        has_error = (
            "error" in df.columns
            and str(row["error"]).strip() != ""
        )

        if not has_error:

            # ------------------------------------------
            # Pass 2 categorical fields
            # ------------------------------------------

            for field in PASS2_FIELDS:
                if field not in df.columns:
                    continue

                raw = row[field]

                if raw not in ALLOWED_CLASSES[field]:
                    df.at[i, field] = "NA"
                    changes.append(
                        f"{field}: {show_value(raw)} -> NA"
                    )
                    n_class_changes += 1

            # ------------------------------------------
            # Year of concern
            # ------------------------------------------

            if "year_of_concern" in df.columns:
                raw = row["year_of_concern"]

                if not valid_year(raw):
                    df.at[i, "year_of_concern"] = "NA"
                    changes.append(
                        f"year_of_concern: "
                        f"{show_value(raw)} -> NA"
                    )
                    n_class_changes += 1

        cleaning_changes.append("; ".join(changes))
        class_changes_per_row.append(n_class_changes)

    # Only one audit column is added.
    df["cleaning_changes"] = cleaning_changes

    output_file = input_file.parent / OUTPUT_NAME
    df.to_csv(output_file, index=False)

    # ==================================================
    # Document-level summary
    # ==================================================

    pdf_names = (
        df["pdf_name"]
        if "pdf_name" in df.columns
        else pd.Series(
            ["<missing pdf_name>"] * len(df),
            index=df.index,
        )
    )

    summary_source = pd.DataFrame({
        "pdf_name": pdf_names,
        "n_class_changes": class_changes_per_row,
    })

    summary_source["row_with_class_change"] = (
        summary_source["n_class_changes"] > 0
    ).astype(int)

    document_summary = (
        summary_source
        .groupby("pdf_name", dropna=False)
        .agg(
            n_rows=("pdf_name", "size"),
            n_rows_with_class_changes=(
                "row_with_class_change",
                "sum",
            ),
            n_class_values_changed=(
                "n_class_changes",
                "sum",
            ),
        )
        .reset_index()
    )

    document_summary.insert(0, "mine_id", mine_id)

    print(f"  Saved: {output_file}")
    print(
        "  Rows with class changes: "
        f"{sum(x > 0 for x in class_changes_per_row)}"
        f"/{len(df)}"
    )
    print(
        "  Class values changed: "
        f"{sum(class_changes_per_row)}"
    )

    return document_summary


# ==================================================
# Run all files
# ==================================================

def main():
    input_files = sorted(
        PASS2_ROOT.rglob(INPUT_NAME)
    )

    if not input_files:
        raise FileNotFoundError(
            f"No {INPUT_NAME} files found under "
            f"{PASS2_ROOT}"
        )

    summaries = []

    for input_file in input_files:
        print(f"Cleaning: {input_file}")
        summaries.append(clean_file(input_file))

    pd.concat(
        summaries,
        ignore_index=True,
    ).to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"Files cleaned: {len(input_files)}")
    print(f"Document summary: {SUMMARY_FILE}")


if __name__ == "__main__":
    main()