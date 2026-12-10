import json
from pathlib import Path
import random

def load_tasks(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

######## inputs
out_dir = Path("Model_dev_eval/Pass_2/HVC_split_sets/2026_04_20")
new_full = load_tasks("Model_dev_eval/Pass_2/HVC_labeled_sets/2026_04_20_HVC_Pass2_Labeled.json")
#############

random.seed(42)
random.shuffle(new_full)
#n = 250
train = new_full[:100]
dev = new_full[100:170]
test = new_full[170:]

with open(out_dir / "train.json", "w", encoding="utf-8") as f:
    json.dump(train, f, ensure_ascii=False, indent=2)

with open(out_dir / "dev.json", "w", encoding="utf-8") as f:
    json.dump(dev, f, ensure_ascii=False, indent=2)

with open(out_dir / "test.json", "w", encoding="utf-8") as f:
    json.dump(test, f, ensure_ascii=False, indent=2)