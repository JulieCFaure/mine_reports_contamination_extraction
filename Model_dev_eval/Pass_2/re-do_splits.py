import json
from pathlib import Path


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

# Keep EXACTLY the same split membership as 2026_08_21
OLD_SPLIT_DIR = BASE_DIR / "HVC_split_sets" / "2026_08_21"

# Latest corrected Label Studio export
UPDATED_JSON = (
    BASE_DIR
    / "HVC_labeled_sets"
    / "2026_08_25_HVC_Pass2_Labeled.json"
)

# Save updated versions here
NEW_SPLIT_DIR = BASE_DIR / "HVC_split_sets" / "2026_08_25"


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def normalize(value):
    return " ".join(str(value or "").split()).casefold()


def task_key(task):
    """
    Identifies the same Pass 2 task across Label Studio exports.
    """
    data = task.get("data", {})

    key = (
        normalize(data.get("chunk_id")),
        normalize(data.get("contaminant")),
        normalize(data.get("concern_type")),
    )

    if not all(key):
        raise ValueError(
            f"Task {task.get('id')} is missing chunk_id, "
            "contaminant, or concern_type."
        )

    return key


# ---------------------------------------------------------------------
# Load latest corrected Label Studio export
# ---------------------------------------------------------------------

updated_tasks = load_json(UPDATED_JSON)

updated_by_key = {}

for task in updated_tasks:
    key = task_key(task)

    if key in updated_by_key:
        raise ValueError(
            f"Duplicate task key in corrected export: {key}"
        )

    updated_by_key[key] = task

print(f"Latest corrected export: {len(updated_tasks)} tasks")


# ---------------------------------------------------------------------
# Recreate EXACT 2026_08_21 splits using latest annotations
# ---------------------------------------------------------------------

new_splits = {}

for split_name in ("train", "dev", "test"):

    old_path = OLD_SPLIT_DIR / f"{split_name}.json"
    old_tasks = load_json(old_path)

    new_tasks = []

    for old_task in old_tasks:

        key = task_key(old_task)

        if key not in updated_by_key:
            raise ValueError(
                "\nTask from 2026_08_21 split not found "
                "in updated export:\n"
                f"Split: {split_name}\n"
                f"Key: {key}"
            )

        # Preserve membership/order, replace with newest annotation
        new_tasks.append(updated_by_key[key])

    new_splits[split_name] = new_tasks

    save_json(
        new_tasks,
        NEW_SPLIT_DIR / f"{split_name}.json"
    )

    print(
        f"{split_name}: {len(new_tasks)} tasks "
        f"(same membership as 2026_08_21)"
    )


# ---------------------------------------------------------------------
# Verify membership and order are IDENTICAL to 2026_08_21
# ---------------------------------------------------------------------

for split_name in ("train", "dev", "test"):

    old_tasks = load_json(
        OLD_SPLIT_DIR / f"{split_name}.json"
    )

    old_keys = [task_key(task) for task in old_tasks]
    new_keys = [task_key(task) for task in new_splits[split_name]]

    assert old_keys == new_keys, (
        f"{split_name} membership/order changed!"
    )


# ---------------------------------------------------------------------
# Verify no task overlap
# ---------------------------------------------------------------------

train_keys = set(task_key(t) for t in new_splits["train"])
dev_keys = set(task_key(t) for t in new_splits["dev"])
test_keys = set(task_key(t) for t in new_splits["test"])

assert not train_keys & dev_keys, "Train/dev task overlap!"
assert not train_keys & test_keys, "Train/test task overlap!"
assert not dev_keys & test_keys, "Dev/test task overlap!"


# ---------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------

print("\nNew Pass 2 splits")
print(f"Train: {len(new_splits['train'])}")
print(f"Dev:   {len(new_splits['dev'])}")
print(f"Test:  {len(new_splits['test'])}")

print(
    "\nExact train/dev/test membership and order from "
    "2026_08_21 preserved."
)

print(
    "Only annotations/task contents were updated "
    "from the 2026_08_25 Label Studio export."
)

print(f"\nFiles saved in:\n{NEW_SPLIT_DIR}")
print("\nSuccess.")