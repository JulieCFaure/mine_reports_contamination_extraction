import re
import pandas as pd


def clean_contaminant(x):
    if x is None:
        return ""

    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass

    x = str(x).lower()

    # remove bracketed detail
    x = re.sub(r"\s*\([^)]*\)", "", x)

    # remove analytical fraction words
    x = re.sub(r"\bdissolved\b", "", x)
    x = re.sub(r"\btotal\b", "", x)

    # spelling variants
    x = x.replace("sulfate", "sulphate")
    x = x.replace("sulfur", "sulphur")
    x = x.replace("sulfide", "sulphide")
    x = x.replace("aluminum", "aluminium")
    x = x.replace("phosphorous", "phosphorus")
    x = x.replace("fluride", "fluoride")
    x = x.replace("cyano bacteria", "cyanobacteria")
    x = x.replace("e. coli", "escherichia coli")
    x = x.replace("e coli", "escherichia coli")

    # TSS / suspended solids
    x = re.sub(r"\btss\b", "total suspended solids", x)
    x = re.sub(r"\bsuspended solids\b", "total suspended solids", x)
    x = re.sub(r"\btotal total suspended solids\b", "total suspended solids", x)

    # plural cleanup
    x = re.sub(r"\bsulphates\b", "sulphate", x)
    x = re.sub(r"\bnitrates\b", "nitrate", x)
    x = re.sub(r"\bnitrites\b", "nitrite", x)
    x = re.sub(r"\bphosphates\b", "phosphate", x)

    # nitrogen variants
    x = re.sub(r"\bno2\s*\+\s*no3\b", "nitrite plus nitrate", x)
    x = re.sub(r"\bno3\b", "nitrate", x)
    x = re.sub(r"\bno2\b", "nitrite", x)

    # particulate matter variants
    x = re.sub(r"\bpm\s*10\b", "pm10", x)
    x = re.sub(r"\bpm\s*2\.5\b", "pm2.5", x)
    x = re.sub(r"\bparticulate matter pm10\b", "pm10", x)
    x = re.sub(r"\bparticulate matter pm2\.5\b", "pm2.5", x)

    # punctuation / whitespace cleanup
    x = x.strip(" ,.;:()[]")
    x = re.sub(r"\s+", " ", x).strip()

    return x