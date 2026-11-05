import pickle
from pathlib import Path

p = Path("outputs/pass_3c_dfs.pkl")  # change to pass_3e_dfs.pkl if needed

with p.open("rb") as f:
    obj = pickle.load(f)

print("Type:", type(obj))
print("Keys:", list(obj.keys())[:20] if hasattr(obj, "keys") else "no keys")

# If it's dict of dataframes:
if hasattr(obj, "items"):
    for k, v in obj.items():
        print("\n===", k, "===")
        try:
            print("shape:", v.shape)
            print(v.head(5))
        except Exception as e:
            print("Not a dataframe?", type(v), e)

