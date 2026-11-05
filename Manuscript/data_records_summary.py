#!/usr/bin/env python3
"""Summarize compiled records; no LLM calls or changes to source CSVs.

Requires pandas. LaTeX requires booktabs and tabularx.
"""
from pathlib import Path
import pandas as pd

ROOT = Path('/home/EAWAG/faurejul/GWF_NLP_Code')
INPUT = ROOT / 'outputs' / 'compiled_pass2_outputs'
OUTPUT = ROOT / 'Manuscript' / 'Tables' / 'data_records'


def text_series(series):
    return series.fillna('').astype(str).str.strip()


def normalized(series):
    return text_series(series).str.lower().str.replace(r'\s+', ' ', regex=True)


def latex(value):
    replacements = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%',
                    '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{',
                    '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(replacements.get(c, c) for c in str(value))


def main():
    mines = pd.read_csv(INPUT / 'mine_summary_for_map.csv', dtype=str, keep_default_na=False).fillna('')
    occ = pd.read_csv(INPUT / 'contamination_occurrences.csv', dtype=str, keep_default_na=False).fillna('')
    for frame in (mines, occ):
        frame['mine_id'] = text_series(frame['mine_id'])
    if mines['mine_id'].eq('').any() or mines['mine_id'].duplicated().any():
        raise ValueError('Mine summary must contain one nonblank ID per mine.')
    if not set(occ['mine_id']).issubset(set(mines['mine_id'])):
        raise ValueError('Some occurrence mine IDs are absent from the mine summary.')
    if occ.empty:
        raise ValueError('No compiled occurrences to summarize.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    n = len(occ)
    rows = []

    def add(section, label, value):
        rows.append({'Section': section, 'Characteristic': label, 'Value': str(value)})

    def count_pct(count, total=n):
        return f'{int(count):,} ({100 * count / total:.1f}%)' if total else 'Not available'

    def spread(series):
        median = f"{series.median():,.1f}".removesuffix(".0")
        return f"{int(series.min()):,} / {median} / {int(series.max()):,}"

    ids = mines['mine_id']
    per_mine = occ.groupby('mine_id').size().reindex(ids, fill_value=0)
    contaminants = normalized(occ['contaminant_clean'])
    invalid = {'', 'unknown', 'unknown / needs rag', 'unknown/needs rag',
               'not applicable', 'unknown_or_not_applicable',
               'unknown / not applicable', 'unknown / not applicable / uncoded',
               'uncoded', 'no code', 'none', 'nan', 'null', 'n/a', 'na', '#n/a'}
    informative_contaminant = ~contaminants.isin(invalid)
    per_mine_contaminants = (
        occ.loc[informative_contaminant].assign(
            label=contaminants.loc[informative_contaminant])
        .groupby('mine_id')['label'].nunique().reindex(ids, fill_value=0)
    )
    add('Dataset coverage', 'Mines in the inventory', f'{len(mines):,}')
    add('Dataset coverage', 'Mines with extracted mentions', count_pct((per_mine > 0).sum(), len(mines)))
    add('Dataset coverage', 'Extracted mentions', f'{n:,}')
    if 'pdf_name' in occ:
        pdf = text_series(occ['pdf_name'])
        reports = occ.loc[pdf.ne(''), ['mine_id']].assign(pdf=pdf[pdf.ne('')]).drop_duplicates()
        add('Dataset coverage', 'Source reports represented in extracted mentions', f'{len(reports):,}')
    add('Dataset coverage', 'Distinct contaminant labels', f'{contaminants[informative_contaminant].nunique():,}')
    add('Distribution across mines', 'Mentions per mine, median (range)', spread(per_mine))
    add('Distribution across mines', 'Distinct contaminant labels per mine, median (range)', spread(per_mine_contaminants))

    concern = normalized(occ['concern_type_clean'])
    for label, count in concern.value_counts().items():
        add('Concern types', label.capitalize() if label else 'Blank concern label', count_pct(count))

    fields = {
        'Measurement type': ['measurement_type'],
        'Sample medium': ['sample_medium'],
        'Location': ['environment_clean', 'environment_or_facility_location'],
        'Source context': ['source_context_clean', 'source_context'],
        'Seasonality': ['seasonality_clean', 'seasonality'],
        'Year of concern': ['year_clean', 'year_of_concern'],
    }
    completeness = []
    frequencies = []
    for label, candidates in fields.items():
        col = next((c for c in candidates if c in occ.columns), None)
        if col is None:
            add('Field availability', label + ': specified values', 'Column absent')
            print(f'WARNING: no column for {label}.')
            continue
        values = normalized(occ[col])
        informative = ~values.isin(invalid)
        add('Field availability', label + ': specified values', count_pct(informative.sum()))
        completeness.append({'Field': label, 'Total': n,
                             'Specified': int(informative.sum()),
                             'Blank': int(values.eq('').sum()),
                             'Unknown_or_not_applicable_or_uncoded': int((values.isin(invalid) & values.ne('')).sum())})
        for value, count in values.value_counts().items():
            frequencies.append({'Field': label, 'Value': value or '[blank]',
                                'N': int(count), 'Percentage': round(100 * count / n, 2)})

    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / 'data_records_summary.csv', index=False)
    pd.DataFrame(completeness).to_csv(OUTPUT / 'field_completeness.csv', index=False)
    pd.DataFrame(frequencies).to_csv(OUTPUT / 'field_value_counts.csv', index=False)

    lines = [r'\begin{table}[htbp]', r'\centering', r'\small',
             r'\caption{Coverage, composition and field availability of the compiled contamination-mention dataset.}',
             r'\label{tab:data_records_summary}', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabularx}{\textwidth}{@{}>{\raggedright\arraybackslash}X r@{}}',
             r'\toprule', r'Characteristic & Value \\', r'\midrule']
    last = None
    for row in rows:
        if row['Section'] != last:
            if last is not None:
                lines.append(r'\addlinespace[4pt]')
            lines.append(r'\multicolumn{2}{l}{\textbf{' + latex(row['Section']) + r'}}\\*')
            last = row['Section']
        lines.append(latex(row['Characteristic']) + ' & ' + latex(row['Value']) + r' \\')
    lines += [r'\bottomrule', r'\end{tabularx}', r'\par\smallskip',
              r'\begin{minipage}{\textwidth}', r'\footnotesize',
              r'\textit{Notes:} A mention is one compiled occurrence row, not necessarily a unique environmental event. '
              r'Per-mine statistics include all inventory mines, assigning zero compiled mentions to mines with no records; '
              r'this does not establish absence of contamination. Reports are distinct mine-ID/PDF-name combinations '
              r'in the occurrence table, not the entire indexed corpus. Contaminant counts use the compiled contaminant\_clean field. '
              r'Specified values exclude blank, unknown, not-applicable and uncoded labels; availability does not imply correctness. '
              r'Percentages use all compiled mentions, except mine-level percentages, which use all inventory mines.',
              r'\end{minipage}', r'\end{table}']
    (OUTPUT / 'data_records_summary.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(summary.to_string(index=False))
    print(f'\nSaved table and supporting CSVs in: {OUTPUT}')
    print('No source files were modified. Processing-status counts are excluded from this table.')


if __name__ == '__main__':
    main()
