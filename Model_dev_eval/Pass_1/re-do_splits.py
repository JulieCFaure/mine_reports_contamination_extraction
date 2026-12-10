import json
from pathlib import Path

def load_tasks(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

######## inputs
out_dir = Path("Model_dev_eval/Pass_1/HVC_split_sets/2026_03_25b")
new_full = load_tasks("Model_dev_eval/Pass_1/HVC_labeled_sets/2026_03_25b_HVC_Pass1_Labeled.json")

#############

old_train = load_tasks("Model_dev_eval/Pass_1/HVC_split_sets/2026_03_12/train.json")
old_dev   = load_tasks("Model_dev_eval/Pass_1/HVC_split_sets/2026_03_12/dev.json")
old_test  = load_tasks("Model_dev_eval/Pass_1/HVC_split_sets/2026_03_12/test.json")

out_dir.mkdir(parents=True, exist_ok=True)

train_ids = {t["id"] for t in old_train}
dev_ids   = {t["id"] for t in old_dev}
test_ids  = {t["id"] for t in old_test}
old_ids   = train_ids | dev_ids | test_ids

# new chunks not in old splits -> put them in train
new_ids = {t["id"] for t in new_full if t["id"] not in old_ids}
train_ids = train_ids | new_ids

train = [t for t in new_full if t["id"] in train_ids]
dev   = [t for t in new_full if t["id"] in dev_ids]
test  = [t for t in new_full if t["id"] in test_ids]

with open(out_dir / "train.json", "w", encoding="utf-8") as f:
    json.dump(train, f, ensure_ascii=False, indent=2)

with open(out_dir / "dev.json", "w", encoding="utf-8") as f:
    json.dump(dev, f, ensure_ascii=False, indent=2)

with open(out_dir / "test.json", "w", encoding="utf-8") as f:
    json.dump(test, f, ensure_ascii=False, indent=2)

print(len(train), len(dev), len(test))