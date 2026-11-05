import os
import glob
import re

import numpy as np
import pandas as pd


OUTPUT_ROOT = "/home/EAWAG/faurejul/GWF_NLP_Code/outputs"

COMBINED_DIR = os.path.join(
    OUTPUT_ROOT,
    "pass3_combined",
)

os.makedirs(COMBINED_DIR, exist_ok=True)


# ---------------------------------------------------------
# Unit conversion
# All factors convert values to metric ktonnes per year.
# ---------------------------------------------------------

UNIT_CONVERSION = {
    # Metric tonnes per year
    "t/yr": 0.001,
    "t/year": 0.001,
    "tonnes/yr": 0.001,
    "tonnes/year": 0.001,
    "tonnes per year": 0.001,
    "metric tonnes/year": 0.001,
    "tpa": 0.001,

    # Thousand metric tonnes per year
    "kt/yr": 1.0,
    "kt/year": 1.0,
    "ktonnes/yr": 1.0,
    "ktonnes/year": 1.0,
    "kilotonnes/year": 1.0,
    "thousand tonnes/year": 1.0,
    "ktpa": 1.0,

    # Million metric tonnes per year
    "mt/yr": 1000.0,
    "mt/year": 1000.0,
    "million tonnes/year": 1000.0,
    "mtpa": 1000.0,

    # Daily values converted to annual values
    "t/day": 0.365,
    "tonnes/day": 0.365,
    "tonnes per day": 0.365,
    "tpd": 0.365,

    "kt/day": 365.0,
    "ktonnes/day": 365.0,

    "mt/day": 365000.0,
    "million tonnes/day": 365000.0,

    # Units without an explicit period.
    # These are assumed to represent annual values because the
    # DSPy signatures extract annual production values.
    "t": 0.001,
    "tonnes": 0.001,
    "kt": 1.0,
    "ktonnes": 1.0,
    "kilotonnes": 1.0,
    "thousand tonnes": 1.0,
    "mt": 1000.0,
    "million tonnes": 1000.0,
}


def normalize_unit(unit):
    """Normalize unit spelling before applying the conversion table."""

    if pd.isna(unit):
        return ""

    unit = str(unit).strip().lower()

    unit = unit.replace("–", "-")
    unit = unit.replace("−", "-")
    unit = unit.replace("per annum", "per year")
    unit = unit.replace("annum", "year")
    unit = unit.replace("yrs", "yr")
    unit = unit.replace("years", "year")

    unit = re.sub(r"\s+", " ", unit)

    return unit.strip(" .,")


def get_conversion_factor(unit):
    normalized = normalize_unit(unit)
    return UNIT_CONVERSION.get(normalized, np.nan)


# ---------------------------------------------------------
# Modified z-score
# ---------------------------------------------------------

def add_global_outliers(
    df,
    group_columns,
    minimum_values=8,
):
    """
    Identify outliers relative to all mines.

    The calculation uses log10(value_ktons_yr) and a modified
    z-score based on the median absolute deviation.
    """

    df = df.copy()

    df["global_outlier_score"] = np.nan
    df["is_outlier_global"] = False

    grouped = df.groupby(
        group_columns,
        dropna=False,
    )

    for _, indexes in grouped.groups.items():

        indexes = list(indexes)

        valid_indexes = [
            i for i in indexes
            if pd.notna(df.at[i, "value_ktons_yr"])
            and df.at[i, "value_ktons_yr"] > 0
            and not str(df.at[i, "error"]).strip()
        ]

        if not valid_indexes:
            continue

        # Avoid repeated reports overweighting the distribution
        stats = df.loc[
            valid_indexes,
            [
                "mine_name",
                "year",
                "value_ktons_yr",
            ],
        ].drop_duplicates()

        if len(stats) < minimum_values:
            continue

        log_values = np.log10(stats["value_ktons_yr"])

        median = log_values.median()
        mad = np.median(np.abs(log_values - median))

        if mad == 0:
            continue

        row_log_values = np.log10(
            df.loc[valid_indexes, "value_ktons_yr"]
        )

        scores = 0.6745 * (row_log_values - median) / mad

        df.loc[
            valid_indexes,
            "global_outlier_score",
        ] = scores

        df.loc[
            valid_indexes,
            "is_outlier_global",
        ] = scores.abs() > 3.5

    return df


def add_mine_outliers(
    df,
    group_columns,
    minimum_values=5,
):
    """
    Identify unusual annual values within each mine.

    Uses:
    1. Modified z-score on log10 values.
    2. A ratio check against the mine median.
    """

    df = df.copy()

    df["mine_outlier_score"] = np.nan
    df["mine_ratio_to_median"] = np.nan
    df["is_outlier_mine"] = False

    grouped = df.groupby(
        group_columns,
        dropna=False,
    )

    for _, indexes in grouped.groups.items():

        indexes = list(indexes)

        valid_indexes = [
            i for i in indexes
            if pd.notna(df.at[i, "value_ktons_yr"])
            and df.at[i, "value_ktons_yr"] > 0
            and not str(df.at[i, "error"]).strip()
        ]

        if not valid_indexes:
            continue

        # Use one copy of each mine-year-value for the statistics
        stats = df.loc[
            valid_indexes,
            [
                "year",
                "value_ktons_yr",
            ],
        ].drop_duplicates()

        if len(stats) < minimum_values:
            continue

        values = stats["value_ktons_yr"]
        median_value = values.median()

        if median_value <= 0:
            continue

        ratios = (
            df.loc[valid_indexes, "value_ktons_yr"]
            / median_value
        )

        df.loc[
            valid_indexes,
            "mine_ratio_to_median",
        ] = ratios

        # Large difference from the normal value for that mine
        ratio_outlier = (ratios > 5) | (ratios < 0.2)

        log_values = np.log10(values)

        median_log = log_values.median()
        mad = np.median(
            np.abs(log_values - median_log)
        )

        if mad > 0:
            row_log_values = np.log10(
                df.loc[valid_indexes, "value_ktons_yr"]
            )

            scores = (
                0.6745
                * (row_log_values - median_log)
                / mad
            )

            df.loc[
                valid_indexes,
                "mine_outlier_score",
            ] = scores

            statistical_outlier = scores.abs() > 3.5

        else:
            statistical_outlier = pd.Series(
                False,
                index=valid_indexes,
            )

        df.loc[
            valid_indexes,
            "is_outlier_mine",
        ] = (
            ratio_outlier
            | statistical_outlier
        )

    return df


# ---------------------------------------------------------
# Outlier reason
# ---------------------------------------------------------

def make_outlier_reason(row):
    reasons = []

    if row["unit_unmapped"]:
        reasons.append("unit not mapped")

    if (
        pd.notna(row["value_ktons_yr"])
        and row["value_ktons_yr"] <= 0
    ):
        reasons.append("zero or negative value")

    if row["is_outlier_global"]:
        reasons.append("global statistical outlier")

    if row["is_outlier_mine"]:
        reasons.append("unusual value within mine")

    return "; ".join(reasons)


# ---------------------------------------------------------
# Combine individual mine CSV files
# ---------------------------------------------------------

def combine_results(
    input_folder,
    result_filename,
    output_filename,
    extraction_type,
):
    pattern = os.path.join(
        OUTPUT_ROOT,
        input_folder,
        "*",
        result_filename,
    )

    paths = sorted(glob.glob(pattern))

    print("\nProcessing:", extraction_type)
    print("Files found:", len(paths))

    frames = []

    for path in paths:

        mine_folder = os.path.basename(
            os.path.dirname(path)
        )

        # Clean names from older output folders
        mine_name = mine_folder.removesuffix("_index")

        try:
            df = pd.read_csv(path)

        except pd.errors.EmptyDataError:
            print("Skipping empty file:", path)
            continue

        if df.empty:
            continue

        df["mine_name"] = mine_name
        df["extraction_type"] = extraction_type
        df["source_csv"] = path

        frames.append(df)

    if not frames:
        combined = pd.DataFrame()

        output_path = os.path.join(
            COMBINED_DIR,
            output_filename,
        )

        combined.to_csv(output_path, index=False)

        print("No extracted rows found.")
        print("Saved:", output_path)

        return combined

    combined = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )

    # Ensure required columns exist
    if "error" not in combined.columns:
        combined["error"] = ""

    combined["error"] = combined["error"].fillna("")

    combined["number_only"] = pd.to_numeric(
        combined["number_only"],
        errors="coerce",
    )

    combined["year"] = pd.to_numeric(
        combined["year"],
        errors="coerce",
    )

    # Unit conversion
    combined["unit_normalized"] = (
        combined["unit_only"]
        .apply(normalize_unit)
    )

    combined["unit_conversion_factor"] = (
        combined["unit_only"]
        .apply(get_conversion_factor)
    )

    combined["value_ktons_yr"] = (
        combined["number_only"]
        * combined["unit_conversion_factor"]
    )

    combined["unit_unmapped"] = (
        combined["number_only"].notna()
        & combined["unit_conversion_factor"].isna()
    )

    # Different grouping for ore because ore has material types
    if extraction_type == "ore_throughput":

        global_groups = [
            "material",
            "planned_vs_actual",
        ]

        mine_groups = [
            "mine_name",
            "material",
            "planned_vs_actual",
        ]

    else:

        global_groups = [
            "planned_vs_actual",
        ]

        mine_groups = [
            "mine_name",
            "planned_vs_actual",
        ]

    combined = add_global_outliers(
        combined,
        group_columns=global_groups,
    )

    combined = add_mine_outliers(
        combined,
        group_columns=mine_groups,
    )

    combined["is_outlier"] = (
        combined["unit_unmapped"]
        | (
            combined["value_ktons_yr"].notna()
            & (combined["value_ktons_yr"] <= 0)
        )
        | combined["is_outlier_global"]
        | combined["is_outlier_mine"]
    )

    combined["outlier_reason"] = combined.apply(
        make_outlier_reason,
        axis=1,
    )

    output_path = os.path.join(
        COMBINED_DIR,
        output_filename,
    )

    combined.to_csv(
        output_path,
        index=False,
    )

    print("Rows combined:", len(combined))
    print("Outliers flagged:", combined["is_outlier"].sum())
    print("Unmapped units:", combined["unit_unmapped"].sum())
    print("Saved:", output_path)

    return combined


# ---------------------------------------------------------
# Run the three combinations
# ---------------------------------------------------------

ore_df = combine_results(
    input_folder="pass3a_batch",
    result_filename="ore_throughput_results.csv",
    output_filename="ore_throughput_all_mines.csv",
    extraction_type="ore_throughput",
)

waste_rock_df = combine_results(
    input_folder="pass3b_batch",
    result_filename="waste_rock_production_results.csv",
    output_filename="waste_rock_production_all_mines.csv",
    extraction_type="waste_rock_production",
)

tailings_df = combine_results(
    input_folder="pass3f_batch",
    result_filename="tailings_production_results.csv",
    output_filename="tailings_production_all_mines.csv",
    extraction_type="tailings_production",
)


# Save the correspondence table for inspection
unit_table = pd.DataFrame(
    [
        {
            "unit_normalized": unit,
            "factor_to_ktons_yr": factor,
        }
        for unit, factor in UNIT_CONVERSION.items()
    ]
)

unit_table.to_csv(
    os.path.join(
        COMBINED_DIR,
        "unit_conversion_table.csv",
    ),
    index=False,
)

print("\nCombination complete.")
print("Output folder:", COMBINED_DIR)