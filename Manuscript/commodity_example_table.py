from pathlib import Path
import pandas as pd

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")

INPUT = (
    ROOT / "Manuscript/figures/commodity_contaminants"
    / "commodity_contaminant_summary.csv"
)

OUTPUT = ROOT / "Manuscript/Tables/data_records"

CONTAMINANTS = [
    "polycyclic aromatic hydrocarbons",
    "silver",
    "antimony",
    "lithium",
]

COMMODITIES = ["coal", "gold", "copper"]

df = pd.read_csv(INPUT)

rows = []
tex_rows = []
group_sizes = {}

for contaminant in CONTAMINANTS:
    cells = []
    rates = []

    for commodity in COMMODITIES:
        selected = df.loc[
            (df["Contaminant"] == contaminant)
            & (df["Primary commodity"] == commodity)
        ]

        if len(selected) != 1:
            raise ValueError(
                f"Expected one row for {commodity}: {contaminant}; "
                f"found {len(selected)}."
            )

        row = selected.iloc[0]
        count = int(row["Mines with qualifying mention"])
        total = int(row["Mines in group"])

        if total <= 0 or not 0 <= count <= total:
            raise ValueError(
                f"Invalid counts for {commodity}: {contaminant}"
            )

        if commodity in group_sizes and group_sizes[commodity] != total:
            raise ValueError(
                f"Inconsistent denominator for {commodity}"
            )

        group_sizes[commodity] = total

        rate = count / total
        rates.append(rate)
        cells.append(f"{count}/{total} ({100 * rate:.0f}%)")

    label = contaminant.capitalize()

    rows.append({
        "Contaminant": label,
        **dict(zip(COMMODITIES, cells)),
    })

    formatted = []
    for cell, rate in zip(cells, rates):
        cell = cell.replace("%", r"\%")

        if rate == max(rates):
            cell = r"\textbf{" + cell + "}"

        formatted.append(cell)

    tex_rows.append(
        label + " & " + " & ".join(formatted) + r" \\"
    )

table = pd.DataFrame(rows).rename(columns={
    commodity: (
        f"{commodity.capitalize()} ({group_sizes[commodity]} mines)"
    )
    for commodity in COMMODITIES
})

headers = [
    f"{commodity.capitalize()} ($n={group_sizes[commodity]}$)"
    for commodity in COMMODITIES
]

latex = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\small",
    r"\caption{Selected contrasts in contaminant reporting "
    r"by primary commodity.}",
    r"\label{tab:commodity_contaminants}",
    r"\setlength{\tabcolsep}{5pt}",
    r"\renewcommand{\arraystretch}{1.15}",
    r"\begin{tabular}{@{}lccc@{}}",
    r"\toprule",
    "Contaminant & " + " & ".join(headers) + r" \\",
    r"\midrule",
    *tex_rows,
    r"\bottomrule",
    r"\end{tabular}",
    r"\par\smallskip",
    r"\begin{minipage}{0.95\textwidth}",
    r"\footnotesize",
    r"\textit{Notes:} Cells show mines with at least one extracted "
    r"elevated-level or guideline-exceedance mention, divided by "
    r"the number of mines in the commodity group (percentage). "
    r"Each mine counts once per contaminant. Denominators include "
    r"mines with post-RAG output files and known primary commodities, "
    r"including empty outputs. Bold indicates the highest percentage "
    r"in each row, not statistical significance. Contaminants were "
    r"selected through exploratory inspection to illustrate reporting "
    r"contrasts. Report coverage varies between mines; zero does not "
    r"establish absence of contamination.",
    r"\end{minipage}",
    r"\end{table}",
]

OUTPUT.mkdir(parents=True, exist_ok=True)

table.to_csv(
    OUTPUT / "commodity_example_table.csv",
    index=False,
)

(OUTPUT / "commodity_example_table.tex").write_text(
    "\n".join(latex) + "\n",
    encoding="utf-8",
)

print(table.to_string(index=False))
print(f"\nSaved CSV and LaTeX table in:\n{OUTPUT}")