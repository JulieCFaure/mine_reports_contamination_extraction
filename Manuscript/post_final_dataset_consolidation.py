"""Apply final-dataset contaminant-name consolidation to the recovered HVC file.

Uses the aliases and review list supplied in the final Pass 2 compilation script.
This applies name cleaning only; it does not run Pass 2, merge rows or compile maps.
Fixes the pasted parenthesis regex and applies metal/TSS replacements to whole words.
Reads pass1_consolidated_results.csv and writes a separate CSV and name audit.
"""

from pathlib import Path
import argparse
import re
import unicodedata
import pandas as pd

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
RUN_DIR = ROOT / "outputs/sensitivity_analysis_hvc/pass1_hvc_gptoss6_novita_recovered"
INPUT_FILE = RUN_DIR / "pass1_consolidated_results.csv"
OUTPUT_NAME = "pass1_post_final_dataset_consolidation.csv"
AUDIT_NAME = "post_final_dataset_consolidation_name_audit.csv"
PREVIOUS_NAME = "contaminant_before_final_consolidation"
REVIEW_FLAG = "contaminant_review_needed"

CONTAMINANT_ALIASES = {'cyanides': 'cyanide',
 'sulphates': 'sulphate',
 'sulphides': 'sulphide',
 'nitrates': 'nitrate',
 'nitrites': 'nitrite',
 'phosphates': 'phosphate',
 'born': 'boron',
 'mercry': 'mercury',
 'zink': 'zinc',
 'phosphorous': 'phosphorus',
 'selenium)': 'selenium',
 'selenium -': 'selenium',
 'biological oxygen demand': 'biochemical oxygen demand',
 'bod': 'biochemical oxygen demand',
 'chlorophyll-a': 'chlorophyll a',
 'conductivity': 'specific conductivity',
 'electrical conductivity': 'specific conductivity',
 'ec': 'specific conductivity',
 'chromium hexavalent': 'hexavalent chromium',
 'chromium vi': 'hexavalent chromium',
 'methyl mercury': 'methylmercury',
 'methyl-mercury': 'methylmercury',
 'methymercury': 'methylmercury',
 'water hardness': 'hardness',
 'ammonia nitrogen': 'ammonia as nitrogen',
 'ammonia-n': 'ammonia as nitrogen',
 'nitrate as n': 'nitrate as nitrogen',
 'nitrate nitrogen': 'nitrate as nitrogen',
 'nitrate- n': 'nitrate as nitrogen',
 'nitrate-n': 'nitrate as nitrogen',
 'nitrate-nitrogen': 'nitrate as nitrogen',
 'nitrite nitrogen': 'nitrite as nitrogen',
 'nitrite-n': 'nitrite as nitrogen',
 'nitrate + nitrite': 'nitrate plus nitrite',
 'nitrate+nitrite': 'nitrate plus nitrite',
 'nitrate and nitrite': 'nitrate plus nitrite',
 'nitrite and nitrate': 'nitrate plus nitrite',
 'nitrite plus nitrate': 'nitrate plus nitrite',
 'nitrite/nitrate': 'nitrate plus nitrite',
 'nitrate/nitrite': 'nitrate plus nitrite',
 'no2+no3': 'nitrate plus nitrite',
 'no3+no2': 'nitrate plus nitrite',
 'nitrogen-species': 'nitrogen species',
 'ortho phosphate': 'orthophosphate',
 'ortho-phosphate': 'orthophosphate',
 'cn-wad': 'weak acid dissociable cyanide',
 'cnwad': 'weak acid dissociable cyanide',
 'cyanide-wad': 'weak acid dissociable cyanide',
 'wad cyanide': 'weak acid dissociable cyanide',
 'wad-cyanide': 'weak acid dissociable cyanide',
 'weak acid-dissociable cyanide': 'weak acid dissociable cyanide',
 'weak-acid-dissociable cyanide': 'weak acid dissociable cyanide',
 'sulphide sulphur': 'sulphide as sulphur',
 'sulphide-sulphur': 'sulphide as sulphur',
 'un-ionized sulphide': 'unionized sulphide',
 'petroleum hydrocarbon': 'petroleum hydrocarbons',
 'extractable petroleum hydrocarbon': 'extractable petroleum hydrocarbons',
 'extractable hydrocarbons': 'extractable petroleum hydrocarbons',
 'light extractable hydrocarbons': 'light extractable petroleum hydrocarbons',
 'light extractable petroleum hydrocarbon': 'light extractable petroleum hydrocarbons',
 'heavy extractable hydrocarbons': 'heavy extractable petroleum hydrocarbons',
 'pah': 'polycyclic aromatic hydrocarbons',
 'pahs': 'polycyclic aromatic hydrocarbons',
 'polyaromatic hydrocarbons': 'polycyclic aromatic hydrocarbons',
 'vocs': 'volatile organic compounds',
 'particulate matter 10': 'pm10',
 'particulate matter 10 micrometers': 'pm10',
 'particulate matter pm10': 'pm10',
 'particulate matter 2.5': 'pm2.5',
 'particulate matter pm2.5': 'pm2.5',
 'particulate matter less than 2.5 μm diameter': 'pm2.5',
 'particulate matter less than 2.5 um diameter': 'pm2.5',
 'chrysotile fibres': 'chrysotile fibre',
 'chrysotile fibers': 'chrysotile fibre',
 'dusts': 'dust',
 'dust fall': 'dustfall',
 'fixed dust fall': 'fixed dustfall',
 'suspended solid': 'suspended solids',
 'suspended particulates': 'suspended particulate',
 'acid-soluble sulphate sulphur': 'acid-soluble sulphate-sulphur',
 'dust fallout': 'dustfall',
 'dustfall deposition': 'dustfall',
 'fine particulate': 'fine particulate matter',
 'inorganic dustfall particulate matter': 'dustfall inorganic particulate',
 'inorganic particulate dustfall': 'dustfall inorganic particulate'}

REVIEW_CONTAMINANTS = {'bottles',
 'ci',
 'coi',
 'conifer needles',
 'copc',
 'd-al',
 'distilled deionized water',
 'edc-d',
 'filters',
 'ht2',
 'insects',
 'light evaporated petroleum hydrocarbons',
 'lithium manganese',
 'low-extraction petroleum hydrocarbons',
 'mc-tp',
 'milestone',
 'mo-d',
 'msp-d',
 'mw3',
 'organic carbon',
 'orthophosphorus',
 'oxeye daisy',
 'oxygen',
 'partisol',
 'poc',
 'pocs',
 'pollen',
 'popc',
 'popcs',
 'preservative',
 'quinolone',
 'sh',
 'sk',
 'solids',
 'specific conductance',
 'spo',
 't-ai',
 'teh',
 'tp4',
 'vhw',
 'wad',
 'water-available cyanide'}


def clean(x):
    if pd.isna(x):
        return ""
    x = str(x).strip()
    if x.lower() in ["nan", "none", "null"] or x in ["#N/A", "N/A", "n/a"]:
        return ""
    return x


def clean_contaminant(x):
    x = unicodedata.normalize("NFKC", clean(x)).lower()
    x = re.sub(r"[‐‑‒–—−]", "-", x)
    x = re.sub(r"\s*\([^)]*\)", "", x)
    x = re.sub(r"\b(?:dissolved|total)\b", "", x)

    for old, new in [
        ("sulfate", "sulphate"), ("sulfide", "sulphide"),
        ("sulfur", "sulphur"), ("aluminum", "aluminium"),
        ("cyano bacteria", "cyanobacteria"),
        ("e. coli", "escherichia coli"), ("e coli", "escherichia coli"),
        ("naphtalene", "naphthalene"), ("napthalene", "naphthalene"),
        ("methl", "methyl"),
    ]:
        x = x.replace(old, new)

    # Whole-word matching prevents metals -> metalss and metalloids -> metalsloids.
    x = re.sub(r"\bmetal\b", "metals", x)
    x = re.sub(r"\btss\b", "suspended solids", x)
    x = re.sub(r"\s+", " ", x).strip()
    x = re.sub(r"[\s,;:]+$", "", x).strip()

    seen = set()
    while x in CONTAMINANT_ALIASES:
        target = CONTAMINANT_ALIASES[x]
        if target == x:
            break
        if x in seen:
            raise ValueError(f"Alias cycle involving {x!r}")
        seen.add(x)
        x = target
    return x


def consolidate(input_file):
    input_file = Path(input_file).resolve()
    output_file = input_file.parent / OUTPUT_NAME
    audit_file = input_file.parent / AUDIT_NAME
    if input_file in {output_file, audit_file}:
        raise ValueError("Use the pre-final-consolidation CSV as input")

    df = pd.read_csv(input_file, dtype=str, keep_default_na=False)
    if "contaminant" not in df.columns:
        raise ValueError("Input file has no contaminant column")
    if PREVIOUS_NAME in df.columns or REVIEW_FLAG in df.columns:
        raise ValueError("Input already contains final-consolidation fields; use the original input CSV")

    original = df["contaminant"].copy()
    df[PREVIOUS_NAME] = original
    df["contaminant"] = original.map(clean_contaminant)
    # Retain flagged labels and blanks; the flag calls for source-text review.
    df[REVIEW_FLAG] = df["contaminant"].isin(REVIEW_CONTAMINANTS) | df["contaminant"].eq("")

    audit = pd.DataFrame({
        "name_before": original,
        "name_after": df["contaminant"],
        "review_needed": df[REVIEW_FLAG],
    })
    audit = audit.groupby(["name_before", "name_after", "review_needed"], dropna=False).size().reset_index(name="n_rows")
    audit["changed"] = audit["name_before"] != audit["name_after"]
    audit = audit.sort_values(["review_needed", "n_rows"], ascending=[False, False])

    df.to_csv(output_file, index=False)
    audit.to_csv(audit_file, index=False)

    before_count = original[original.str.strip().ne("")].nunique()
    after_count = df.loc[df["contaminant"].ne(""), "contaminant"].nunique()
    print("Input:", input_file)
    print("Rows retained:", len(df))
    print("Rows with changed contaminant names:", int(original.ne(df["contaminant"]).sum()))
    print(f"Distinct nonblank names: {before_count} -> {after_count}")
    print("Rows flagged for review:", int(df[REVIEW_FLAG].sum()))

    if "concern_type" in df.columns:
        mask = df["concern_type"].str.strip().str.lower().eq("exceedance of guideline or regulatory limit")
        n_before = original[mask & original.str.strip().ne("")].nunique()
        n_after = df.loc[mask & df["contaminant"].ne(""), "contaminant"].nunique()
        print(f"Distinct exceedance names: {n_before} -> {n_after}")

    print("Saved:", output_file)
    print("Saved name audit:", audit_file)
    return output_file, audit_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_FILE)
    args = parser.parse_args()
    consolidate(args.input)


if __name__ == "__main__":
    main()
