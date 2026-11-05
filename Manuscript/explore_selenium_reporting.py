from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

CONTAMINANT = "selenium"  # Change to "arsenic", "copper", etc.
PANEL_A_LIMITS = (0, 100)

# =========================================================
# Paths and settings
# =========================================================

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")

INPUT = (
    ROOT / "outputs/compiled_pass2_outputs"
    / "contamination_occurrences.csv"
)

OUTPUT = ROOT / "Manuscript/figures/selenium_reporting"

# Exploratory coverage threshold, not a significance criterion.
MIN_REPORTS = 20

# =========================================================
# Read and check data
# =========================================================

df = pd.read_csv(INPUT, dtype=str, keep_default_na=False)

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
    df["year_pdf"].str.fullmatch(r"(19|20)\d{2}(?:\.0)?")
    & df["mine_id"].ne("")
    & df["pdf_name"].ne("")
)

print(
    "Rows excluded for missing/invalid PDF year or report identity:",
    int((~valid).sum()),
)

df = df.loc[valid].copy()

if df.empty:
    raise ValueError("No valid report-year records.")

# Use PDF-year metadata, not year_of_concern or year_num.
df["year"] = pd.to_numeric(df["year_pdf"]).astype(int)

df["selenium"] = (
    df["contaminant_clean"].str.lower().eq(CONTAMINANT.lower())
)

df["exceedance"] = (
    df["concern_type_clean"]
    .str.lower()
    .eq("exceedance of guideline or regulatory limit")
)

report_keys = ["mine_id", "pdf_name"]

if (df.groupby(report_keys)["year"].nunique() > 1).any():
    raise ValueError(
        "Some reports have conflicting year_pdf values. "
        "Resolve these before plotting."
    )


# =========================================================
# Calculate annual statistics
# =========================================================

# Panel A: count each report once.
reports = (
    df.groupby(report_keys, as_index=False)
    .agg(
        year=("year", "first"),
        selenium=("selenium", "max"),
    )
)

summary = reports.groupby("year").agg(
    reports=("pdf_name", "size"),
    selenium_reports=("selenium", "sum"),
    mines=("mine_id", "nunique"),
)

# Panel B: count each compiled selenium occurrence once.
selenium = (
    df.loc[df["selenium"]]
    .groupby("year")
    .agg(
        selenium_mentions=("selenium", "size"),
        selenium_exceedances=("exceedance", "sum"),
    )
)

summary = summary.join(selenium)

count_columns = ["selenium_mentions", "selenium_exceedances"]
summary[count_columns] = (
    summary[count_columns].fillna(0).astype(int)
)

summary["reports_with_selenium_pct"] = (
    100 * summary["selenium_reports"] / summary["reports"]
)

# Undefined when there are no selenium mentions.
summary["selenium_exceedance_pct"] = (
    100 * summary["selenium_exceedances"]
    / summary["selenium_mentions"].replace(0, float("nan"))
)

summary["meets_report_threshold"] = (
    summary["reports"] >= MIN_REPORTS
)

OUTPUT.mkdir(parents=True, exist_ok=True)

summary.to_csv(
    OUTPUT / "selenium_reporting_by_year.csv"
)

print("\nAnnual results:")
print(summary.round(1).to_string())

eligible = summary.index[summary["meets_report_threshold"]]

if len(eligible) == 0:
    raise ValueError("No years meet MIN_REPORTS.")

# Include intermediate years, leaving gaps where coverage is insufficient.
plot_data = summary.reindex(
    range(int(eligible.min()), int(eligible.max()) + 1)
)

enough_reports = plot_data["reports"].ge(MIN_REPORTS)

report_pct = plot_data["reports_with_selenium_pct"].where(
    enough_reports
)

exceedance_pct = plot_data["selenium_exceedance_pct"].where(
    enough_reports
)

# Prevent the restricted scale from concealing data.
outside = report_pct.dropna().loc[
    ~report_pct.dropna().between(*PANEL_A_LIMITS)
]

if not outside.empty:
    raise ValueError(
        "Panel A limits would hide values:\n"
        + outside.to_string()
        + "\nWiden PANEL_A_LIMITS at the top of this script."
    )


# =========================================================
# Plot
# =========================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, (ax1, ax2, ax3) = plt.subplots(
    3, 1,
    figsize=(9, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 2, 1]},
)

# A. Reports containing selenium concerns.
ax1.plot(
    plot_data.index,
    report_pct,
    marker="o",
    color="#2686C0",
    linewidth=2,
    markersize=5,
)

ax1.set_title(
    f"A. Reports with extracted {CONTAMINANT} concerns",
    loc="left", fontsize=11,
)

ax1.set_ylabel("Represented reports")
ax1.set_ylim(*PANEL_A_LIMITS)
ax1.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax1.yaxis.set_major_formatter(
    PercentFormatter(xmax=100, decimals=0)
)

# B. Exceedance share of selenium mentions.
ax2.plot(
    plot_data.index,
    exceedance_pct,
    marker="o",
    color="#B66A38",
    linewidth=2,
    markersize=5,
)

ax2.set_title(
    f"B. Exceedances among extracted {CONTAMINANT} mentions",
    loc="left", fontsize=11,
)

ax2.set_ylabel(f"{CONTAMINANT.capitalize()} mentions")
ax2.set_ylim(0, 100)
ax2.yaxis.set_major_formatter(
    PercentFormatter(xmax=100, decimals=0)
)

# Labels give the denominator for panel B.
for year, row in plot_data.iterrows():
    if (
        row["reports"] >= MIN_REPORTS
        and pd.notna(row["selenium_exceedance_pct"])
    ):
        value = row["selenium_exceedance_pct"]
        offset = -14 if value > 90 else 8

        ax2.annotate(
            f"n={int(row['selenium_mentions'])}",
            (year, value),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

# C. Report denominator for panel A.
ax3.bar(
    plot_data.index,
    plot_data["reports"],
    color="#A7CBE2",
    width=0.7,
)

ax3.set_title(
    "C. Report coverage",
    loc="left",
    fontsize=11,
)

ax3.set_ylabel("Number of reports")
ax3.set_xlabel("Report year")
ax3.set_xticks(plot_data.index)
ax3.set_xticklabels(
    plot_data.index.astype(int),
    rotation=45,
    ha="right",
)
ax3.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))

for ax in (ax1, ax2, ax3):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

fig.tight_layout(h_pad=1.8)

for extension in ("png", "pdf"):
    path = OUTPUT / f"selenium_reporting.{extension}"
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    print("Saved:", path)

plt.close(fig)

print(
    f"\nPercentages are plotted only for years with at least "
    f"{MIN_REPORTS} represented reports."
)
print("The CSV retains all valid years.")
print(
    "Denominator A: reports with at least one compiled concern, "
    "not all processed reports."
)
print(
    "Denominator B: all compiled selenium mentions, "
    "not environmental samples."
)
print("Panel A uses a restricted vertical scale.")