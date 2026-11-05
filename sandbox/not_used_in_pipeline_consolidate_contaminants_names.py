import re
import unicodedata

import pandas as pd


# ============================================================
# Controlled aliases
# ============================================================

CONTAMINANT_ALIASES = {
    # --------------------------------------------------------
    # Typos and spelling variants
    # --------------------------------------------------------
    "1-methylnaphtalene": "1-methylnaphthalene",
    "1-methylnapthalene": "1-methylnaphthalene",
    "2-methylnaphtalene": "2-methylnaphthalene",
    "2-methylnapthalene": "2-methylnaphthalene",
    "born": "boron",

    # --------------------------------------------------------
    # Oxygen demand and carbon
    # --------------------------------------------------------
    "bod": "biochemical oxygen demand",
    "biological oxygen demand": "biochemical oxygen demand",
    "cod": "chemical oxygen demand",
    "doc": "dissolved organic carbon",
    "toc": "total organic carbon",

    # --------------------------------------------------------
    # Solids
    # --------------------------------------------------------
    "tss": "total suspended solids",
    "suspended solid": "total suspended solids",
    "suspended solids": "total suspended solids",

    "tds": "total dissolved solids",
    "dissolved solids": "total dissolved solids",

    "tsp": "total suspended particulate",
    "suspended particulate": "total suspended particulate",

    # --------------------------------------------------------
    # Particulate matter
    # --------------------------------------------------------
    "particulate matter 10": "pm10",
    "particulate matter 10 micrometers": "pm10",
    "particulate matter pm10": "pm10",

    "particulate matter 2.5": "pm2.5",
    "particulate matter less than 2.5 µm diameter": "pm2.5",
    "particulate matter less than 2.5 um diameter": "pm2.5",
    "particulate matter pm2.5": "pm2.5",

    # --------------------------------------------------------
    # Petroleum hydrocarbons
    # --------------------------------------------------------
    "petroleum hydrocarbon": "petroleum hydrocarbons",

    "extractable hydrocarbon": "extractable petroleum hydrocarbons",
    "extractable hydrocarbons": "extractable petroleum hydrocarbons",
    "extractable petroleum hydrocarbon":
        "extractable petroleum hydrocarbons",

    "light extractable hydrocarbon":
        "light extractable petroleum hydrocarbons",
    "light extractable hydrocarbons":
        "light extractable petroleum hydrocarbons",
    "light extractable petroleum hydrocarbon":
        "light extractable petroleum hydrocarbons",

    "heavy extractable hydrocarbon":
        "heavy extractable petroleum hydrocarbons",
    "heavy extractable hydrocarbons":
        "heavy extractable petroleum hydrocarbons",
    "heavy extractable petroleum hydrocarbon":
        "heavy extractable petroleum hydrocarbons",

    "leph": "light extractable petroleum hydrocarbons",
    "lephs": "light extractable petroleum hydrocarbons",
    "lephw": "light extractable petroleum hydrocarbons",

    "heph": "heavy extractable petroleum hydrocarbons",

    "vph": "volatile petroleum hydrocarbons",
    "vphs": "volatile petroleum hydrocarbons",

    # --------------------------------------------------------
    # PAHs and VOCs
    # --------------------------------------------------------
    "pah": "polycyclic aromatic hydrocarbons",
    "pahs": "polycyclic aromatic hydrocarbons",
    "polyaromatic hydrocarbons":
        "polycyclic aromatic hydrocarbons",
    "polycyclic aromatic hydrocarbon":
        "polycyclic aromatic hydrocarbons",

    "volatile organic compound":
        "volatile organic compounds",

    # --------------------------------------------------------
    # Cyanide
    # --------------------------------------------------------
    "cyanides": "cyanide",

    "wad": "weak acid dissociable cyanide",
    "wad cyanide": "weak acid dissociable cyanide",
    "cn-wad": "weak acid dissociable cyanide",
    "cnwad": "weak acid dissociable cyanide",
    "water-available cyanide":
        "weak acid dissociable cyanide",

    # --------------------------------------------------------
    # Nitrogen
    # --------------------------------------------------------
    "ammonia nitrogen": "ammonia as nitrogen",
    "ammonia-nitrogen": "ammonia as nitrogen",

    "nitrate-n": "nitrate as nitrogen",
    "nitrate nitrogen": "nitrate as nitrogen",
    "nitrate-nitrogen": "nitrate as nitrogen",

    "nitrite-n": "nitrite as nitrogen",
    "nitrite nitrogen": "nitrite as nitrogen",
    "nitrite-nitrogen": "nitrite as nitrogen",

    "nitrate + nitrite": "nitrate plus nitrite",
    "nitrate and nitrite": "nitrate plus nitrite",
    "nitrate+nitrite": "nitrate plus nitrite",
    "nitrite plus nitrate": "nitrate plus nitrite",
    "nitrite and nitrate": "nitrate plus nitrite",
    "nitrite/nitrate": "nitrate plus nitrite",
    "no2+no3": "nitrate plus nitrite",
    "no3+no2": "nitrate plus nitrite",

    "nitrogen-species": "nitrogen species",

    # --------------------------------------------------------
    # Phosphorus
    # --------------------------------------------------------
    "ortho phosphate": "orthophosphate",
    "ortho-phosphate": "orthophosphate",
    "orthophosphorus": "orthophosphate",

    # --------------------------------------------------------
    # Conductivity and biological indicators
    # --------------------------------------------------------
    "conductivity": "specific conductivity",
    "electrical conductivity": "specific conductivity",
    "ec": "specific conductivity",

    "chlorophyll-a": "chlorophyll a",

    "e coli": "escherichia coli",
    "e. coli": "escherichia coli",

    # --------------------------------------------------------
    # Sulphide
    # --------------------------------------------------------
    "sulphides": "sulphide",
    "sulphide sulphur": "sulphide as sulphur",
    "sulphide-sulphur": "sulphide as sulphur",
    "un-ionized sulphide": "unionized sulphide",

    # --------------------------------------------------------
    # Other singular/plural variants
    # --------------------------------------------------------
    "chrysotile fibres": "chrysotile fibre",
    "chrysotile fibers": "chrysotile fibre",
    "dusts": "dust",
}


# Standard parameters where "total" or "dissolved" should remain.
PRESERVE_ANALYTICAL_PREFIX = {
    "dissolved organic carbon",
    "dissolved oxygen",
    "total organic carbon",
    "total suspended solids",
    "total dissolved solids",
    "total suspended particulate",
    "total nitrogen",
    "total phosphorus",
}


def apply_contaminant_alias(x):
    """Apply an exact controlled alias."""
    return CONTAMINANT_ALIASES.get(x, x)


def clean_contaminant(x):
    if x is None:
        return ""

    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass

    x = str(x).lower().strip()

    # Normalize Unicode characters.
    x = unicodedata.normalize("NFKC", x)

    # Normalize Unicode hyphens and minus signs.
    x = re.sub(r"[‐-‒–—−]", "-", x)

    # Remove complete parenthetical details.
    x = re.sub(r"\s*\([^)]*\)", "", x)

    # Remove unmatched or leftover parentheses.
    x = re.sub(r"[()]", "", x)

    # Standard spelling.
    x = x.replace("aluminum", "aluminium")
    x = x.replace("sulfate", "sulphate")
    x = x.replace("sulfide", "sulphide")
    x = x.replace("sulfur", "sulphur")
    x = x.replace("phosphorous", "phosphorus")
    x = x.replace("fluride", "fluoride")
    x = x.replace("cyano bacteria", "cyanobacteria")

    # Canadian/British spelling for colour.
    x = re.sub(r"\bcolor\b", "colour", x)

    # Normalize PM notation.
    x = re.sub(r"\bpm\s*10\b", "pm10", x)
    x = re.sub(r"\bpm\s*2[.,]5\b", "pm2.5", x)

    # Normalize nitrate/nitrite formulas.
    x = re.sub(
        r"\bno2\s*\+\s*no3\b",
        "no2+no3",
        x,
    )
    x = re.sub(
        r"\bno3\s*\+\s*no2\b",
        "no3+no2",
        x,
    )

    # Normalize weak-acid-dissociable spelling.
    x = re.sub(
        r"\bweak[- ]acid[- ]dissociable cyanide\b",
        "weak acid dissociable cyanide",
        x,
    )

    # Normalize spacing around separators.
    x = re.sub(r"\s*\+\s*", "+", x)
    x = re.sub(r"\s*/\s*", "/", x)

    # Controlled singularization.
    x = re.sub(r"\bsulphates\b", "sulphate", x)
    x = re.sub(r"\bsulphides\b", "sulphide", x)
    x = re.sub(r"\bnitrates\b", "nitrate", x)
    x = re.sub(r"\bnitrites\b", "nitrite", x)
    x = re.sub(r"\bphosphates\b", "phosphate", x)
    x = re.sub(r"\bcyanides\b", "cyanide", x)

    # Remove punctuation at the end.
    x = re.sub(r"[,;:.()\[\]]+$", "", x)

    # Remove isolated commas, semicolons, and colons.
    x = re.sub(r"\s+[,;:]\s*", " ", x)

    # Normalize whitespace.
    x = re.sub(r"\s+", " ", x).strip()

    # Apply aliases before removing analytical prefixes.
    x = apply_contaminant_alias(x)

    # Merge analytical fractions such as "dissolved arsenic"
    # and "total arsenic", while preserving standard parameters.
    if x not in PRESERVE_ANALYTICAL_PREFIX:
        x = re.sub(r"^(dissolved|total)\s+", "", x)

    # Apply aliases again after prefix removal.
    x = apply_contaminant_alias(x)

    return x