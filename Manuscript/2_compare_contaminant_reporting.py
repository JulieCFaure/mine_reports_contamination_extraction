from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator


# ==================================================
# Settings
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT / "outputs" / "compiled_pass2_outputs"
    / "contamination_occurrences.csv"
)

OUTPUT = (
    ROOT / "Manuscript" / "figures"
    / "contaminant_comparison"
)

CONTAMINANTS = {
    "selenium": "#2585B5",
    "sulphate": "#C07438",
}

START_YEAR = 2014
END_YEAR = 2024
MIN_REPORTS = 20

PANEL_A_LIMITS = (0, 100)
PANEL_B_LIMITS = (0, 100)

EXCEEDANCE = "exceedance of guideline or regulatory limit"


# ==================================================
# Load data
# ==================================================

df = pd.read_csv(
    INPUT,
    dtype=str,
    keep_default_na=False,
)

required = [
    "mine_id",
    "pdf_name",
    "year_pdf",
    "contaminant_clean",
    "concern_type_clean",
]

missing = [column for column in required if column not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

for column in required:
    df[column] = df[column].str.strip()

valid = (
    df["year_pdf"].str.fullmatch(r"(?:19|20)\d{2}(?:\.0)?")
    & df["mine_id"].ne("")
    & df["pdf_name"].ne("")
)

print(
    "Rows excluded for missing/invalid PDF year or report identity:",
    f"{(~valid).sum():,}",
)

df = df.loc[valid].copy()
df["year"] = pd.to_numeric(df["year_pdf"]).astype(int)

df["contaminant_clean"] = df["contaminant_clean"].str.lower()
df["concern_type_clean"] = df["concern_type_clean"].str.lower()

# Report identity: mine ID + PDF filename.
report_keys = ["mine_id", "pdf_name"]

conflicts = df.groupby(report_keys)["year"].nunique()

if conflicts.gt(1).any():
    raise ValueError(
        "Some reports have conflicting PDF years. "
        "Resolve these before plotting."
    )


# ==================================================
# Annual report coverage
# ==================================================

years = pd.Index(
    range(START_YEAR, END_YEAR + 1),
    name="year",
)

# These are reports represented in the extracted dataset,
# not necessarily all reports processed by the pipeline.
reports = df[
    report_keys + ["year"]
].drop_duplicates(report_keys)

coverage = (
    reports.groupby("year")
    .agg(
        reports=("pdf_name", "size"),
        mines=("mine_id", "nunique"),
    )
    .reindex(years, fill_value=0)
)

eligible = coverage["reports"].ge(MIN_REPORTS)

if not eligible.any():
    raise ValueError(
        "No years meet MIN_REPORTS within the selected period."
    )


# ==================================================
# Annual contaminant statistics
# ==================================================

annual_results = {}

for contaminant in CONTAMINANTS:
    selected = df.loc[
        df["contaminant_clean"].eq(contaminant)
    ].copy()

    if selected.empty:
        raise ValueError(
            f"No records found for contaminant: {contaminant}"
        )

    selected["is_exceedance"] = (
        selected["concern_type_clean"].eq(EXCEEDANCE)
    )

    # Count each report once for the selected contaminant.
    report_counts = (
        selected.drop_duplicates(report_keys)
        .groupby("year")
        .size()
        .reindex(years, fill_value=0)
    )

    # Count compiled occurrence rows without further deduplication.
    mention_counts = (
        selected.groupby("year")
        .agg(
            mentions=("contaminant_clean", "size"),
            exceedances=("is_exceedance", "sum"),
        )
        .reindex(years, fill_value=0)
    )

    annual = coverage.copy()

    annual["reports_with_contaminant"] = report_counts
    annual["mentions"] = mention_counts["mentions"]
    annual["exceedances"] = mention_counts["exceedances"]

    annual["report_frequency_pct"] = (
        100
        * annual["reports_with_contaminant"]
        / annual["reports"].where(annual["reports"].gt(0))
    )

    annual["exceedance_share_pct"] = (
        100
        * annual["exceedances"]
        / annual["mentions"].where(annual["mentions"].gt(0))
    )

    annual["meets_report_threshold"] = eligible
    annual["contaminant"] = contaminant

    annual_results[contaminant] = annual


# ==================================================
# Plot
# ==================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, axes = plt.subplots(
    3, 1,
    figsize=(8.5, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 2, 1]},
)

ax_a, ax_b, ax_c = axes

markers = ["o", "s", "^", "D"]

for index, (contaminant, color) in enumerate(CONTAMINANTS.items()):
    annual = annual_results[contaminant]

    for ax, metric, limits in [
        (ax_a, "report_frequency_pct", PANEL_A_LIMITS),
        (ax_b, "exceedance_share_pct", PANEL_B_LIMITS),
    ]:
        # Years below the coverage threshold appear as gaps.
        values = annual[metric].where(eligible)

        outside = values.dropna().loc[
            lambda x: (x < limits[0]) | (x > limits[1])
        ]

        if not outside.empty:
            raise ValueError(
                f"{contaminant}: axis limits would hide values "
                f"for {metric}:\n{outside}\n"
                "Widen PANEL_A_LIMITS or PANEL_B_LIMITS."
            )

        ax.plot(
            years,
            values,
            color=color,
            marker=markers[index % len(markers)],
            markersize=5,
            linewidth=2,
            label=contaminant.capitalize(),
        )

# Panel A
ax_a.set_title(
    "A   Reports containing contaminant concerns",
    loc="left",
    fontsize=11,
    fontweight="bold",
    pad=10,
)
ax_a.set_ylabel("Reports (%)")
ax_a.set_ylim(*PANEL_A_LIMITS)

ax_a.legend(
    frameon=False,
    ncol=2,
    loc="upper left",
)

# Panel B
ax_b.set_title(
    "B   Exceedance share of contaminant mentions",
    loc="left",
    fontsize=11,
    fontweight="bold",
    pad=10,
)
ax_b.set_ylabel("Mentions (%)")
ax_b.set_ylim(*PANEL_B_LIMITS)

for ax in [ax_a, ax_b]:
    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100, decimals=0)
    )
    ax.yaxis.set_major_locator(
        MaxNLocator(nbins=6)
    )

# Panel C
ax_c.bar(
    years,
    coverage["reports"],
    color="#A9C8DC",
    width=0.7,
    label="Reports",
)

ax_c.plot(
    years, coverage["mines"],
    color="#333333", marker="o", markersize=4, linewidth=1.5,
    label="Distinct mines",
)

ax_c.set_title(
    "C   Reports and mines represented",
    loc="left",
    fontsize=11,
    fontweight="bold",
    pad=10,
)
ax_c.set_ylabel("Count")
ax_c.legend(frameon=False, ncol=2, loc="upper left")

ax_c.set_xlabel("Report year")

ax_c.yaxis.set_major_locator(
    MaxNLocator(integer=True, nbins=4)
)
ax_c.set_ylim(bottom=0)

# Show every year.
ax_c.set_xticks(years)
ax_c.set_xticklabels(
    years.astype(str),
    rotation=45,
    ha="right",
)
ax_c.set_xlim(START_YEAR - 0.5, END_YEAR + 0.5)

# Shared formatting.
for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        color="#dddddd",
        linewidth=0.7,
    )

    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=3)

fig.tight_layout(h_pad=2)


# ==================================================
# Save
# ==================================================

OUTPUT.mkdir(parents=True, exist_ok=True)

stem = (
    "_vs_".join(name.replace(" ", "_") for name in CONTAMINANTS)
    + "_reporting"
)

for extension in ["png", "pdf"]:
    path = OUTPUT / f"{stem}.{extension}"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.15,
        facecolor="white",
    )

    print("Saved:", path)

plt.close(fig)

summary = pd.concat(
    annual_results.values(),
    ignore_index=False,
).reset_index()

csv_path = OUTPUT / f"{stem}_annual_statistics.csv"
summary.to_csv(csv_path, index=False)

print("Saved:", csv_path)

print("\nAnnual report coverage:")
print(coverage.to_string())

print(
    "\nPanel A denominator: represented reports with at least "
    "one extracted concern of any contaminant."
)

print(
    "Panel B denominator: all extracted mentions of the "
    "selected contaminant in that year."
)

print(
    "Years use year_pdf, not year of concern. "
    "The CSV includes counts for all years in the selected period."
)