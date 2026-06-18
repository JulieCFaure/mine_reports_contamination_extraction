import re
import pandas as pd

dic = pd.read_pickle("outputs/copper_mountain/pass1_hvcc_gptoss6/pass1_results.pkl")
df = dic["results_df"]

def clean_contaminant(x):
    if pd.isna(x):
        return x
    
    # list of modifications below obtained after assessing OpenRefine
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

df["consolidated_contaminant"] = df["contaminant"].apply(clean_contaminant)

dic["results_df"] = df

pd.to_pickle(dic, "outputs/copper_mountain/pass1_consolidated_contam.pkl")

# check the saved file
x = pd.read_pickle("outputs/copper_mountain/pass1_consolidated_contam.pkl")
print(type(x))
print(x.keys())
print(x["results_df"].columns)
print(x["results_df"]["consolidated_contaminant"].unique())

