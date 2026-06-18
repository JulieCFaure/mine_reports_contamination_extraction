# save_pkl_to_csvs.py
import os
import pickle

P3C_PKL = "./outputs/pass_3c_dfs.pkl"
P3E_PKL = "./outputs/pass_3e_dfs.pkl"

OUT_P3C = "./outputs/pass3c_update"
OUT_P3E = "./outputs/pass3e_update"

os.makedirs(OUT_P3C, exist_ok=True)
os.makedirs(OUT_P3E, exist_ok=True)

# ---- pass 3c ----
with open(P3C_PKL, "rb") as f:
    pass_3c_dfs = pickle.load(f)

for contaminant, df in pass_3c_dfs.items():
    out_path = os.path.join(OUT_P3C, f"{contaminant}.csv")
    df.to_csv(out_path, index=False)
    print(f"[pass3c] saved {contaminant}: {out_path} (rows={len(df)})")

# ---- pass 3e ----
with open(P3E_PKL, "rb") as f:
    pass_3e_dfs = pickle.load(f)

for contaminant, df in pass_3e_dfs.items():
    out_path = os.path.join(OUT_P3E, f"{contaminant}.csv")
    df.to_csv(out_path, index=False)
    print(f"[pass3e] saved {contaminant}: {out_path} (rows={len(df)})")
