import json
import random
from collections import Counter, defaultdict
from pathlib import Path


# ---------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

OLD_SPLIT_DIR = BASE_DIR / "split_sets" / "2026_04_20"

UPDATED_JSON = (
    BASE_DIR
    / "labeled_sets"
    / "2026_07_13_HVC_Pass2_Labeled.json"
)

NEW_SPLIT_DIR = (
    BASE_DIR
    / "split_sets"
    / "2026_07_13_grouped_clean"
)

DEV_TARGET = 48
RANDOM_SEED = 7280
N_TRIALS = 20_000


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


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


def passage_key(task):
    """
    Identifies the source passage.

    All contaminants extracted from the same passage will remain
    in the same split.
    """
    data = task.get("data", {})
    text = normalize(data.get("text"))

    if text:
        return text

    return (
        f"{normalize(data.get('pdf_name'))}::"
        f"{normalize(data.get('chunk_id'))}"
    )


def latest_annotation(task):
    annotations = [
        annotation
        for annotation in task.get("annotations", [])
        if not annotation.get("was_cancelled", False)
    ]

    if not annotations:
        return {}

    return max(
        annotations,
        key=lambda annotation: (
            annotation.get("updated_at")
            or annotation.get("created_at")
            or ""
        ),
    )


def get_choice(task, field_name):
    annotation = latest_annotation(task)

    for result in annotation.get("result", []):
        if result.get("from_name") != field_name:
            continue

        choices = result.get("value", {}).get("choices", [])

        if choices:
            return normalize(choices[0])

    return "<missing>"


def task_features(task):
    """
    Features used to keep dev and test reasonably balanced.
    """
    data = task.get("data", {})

    return [
        f"concern::{normalize(data.get('concern_type'))}",
        f"measurement::{get_choice(task, 'measurement_type')}",
        f"medium::{get_choice(task, 'sample_medium')}",
        (
            "environment::"
            f"{get_choice(task, 'environment_or_facility_location')}"
        ),
        f"source::{get_choice(task, 'source_context')}",
    ]


# ---------------------------------------------------------------------
# Load the corrected full Label Studio export
# ---------------------------------------------------------------------

updated_tasks = load_json(UPDATED_JSON)

updated_by_key = {}

for task in updated_tasks:
    key = task_key(task)

    if key in updated_by_key:
        raise ValueError(
            "Duplicate task key in corrected export:\n"
            f"{key}"
        )

    updated_by_key[key] = task

print(f"Corrected full export: {len(updated_tasks)} tasks")


# ---------------------------------------------------------------------
# Recreate the old memberships with the corrected annotations
# ---------------------------------------------------------------------

old_splits = {}

for split_name in ("train", "dev", "test"):
    old_path = OLD_SPLIT_DIR / f"{split_name}.json"
    old_tasks = load_json(old_path)

    corrected_tasks = []

    for old_task in old_tasks:
        key = task_key(old_task)

        if key not in updated_by_key:
            raise ValueError(
                "Task from old split was not found in corrected export:\n"
                f"split: {split_name}\n"
                f"key: {key}"
            )

        corrected_tasks.append(updated_by_key[key])

    old_splits[split_name] = corrected_tasks

    print(
        f"{split_name}: "
        f"{len(corrected_tasks)} corrected tasks loaded"
    )


# ---------------------------------------------------------------------
# Keep the existing train set fixed
# ---------------------------------------------------------------------

train_tasks = old_splits["train"]

old_dev_test_tasks = (
    old_splits["dev"]
    + old_splits["test"]
)

train_passages = {
    passage_key(task)
    for task in train_tasks
}


# ---------------------------------------------------------------------
# Separate examples that share a passage with train
# ---------------------------------------------------------------------

diagnostic_tasks = []
clean_candidates = []

for task in old_dev_test_tasks:
    if passage_key(task) in train_passages:
        diagnostic_tasks.append(task)
    else:
        clean_candidates.append(task)

print("\nCandidate audit")
print(f"Fixed train tasks: {len(train_tasks)}")
print(f"Seen-context diagnostic tasks: {len(diagnostic_tasks)}")
print(f"Clean dev/test candidates: {len(clean_candidates)}")


# ---------------------------------------------------------------------
# Group clean candidates by source passage
# ---------------------------------------------------------------------

groups_by_passage = defaultdict(list)

for task in clean_candidates:
    groups_by_passage[passage_key(task)].append(task)

passage_groups = list(groups_by_passage.values())

print(
    f"Unique clean source passages: "
    f"{len(passage_groups)}"
)


# ---------------------------------------------------------------------
# Find a reasonably balanced grouped dev/test split
# ---------------------------------------------------------------------

all_feature_counts = Counter()

for task in clean_candidates:
    all_feature_counts.update(task_features(task))

target_ratio = DEV_TARGET / len(clean_candidates)

random_generator = random.Random(RANDOM_SEED)

best_dev_passages = None
best_score = float("inf")

for _ in range(N_TRIALS):

    selected_groups = [
        group
        for group in passage_groups
        if random_generator.random() < target_ratio
    ]

    dev_size = sum(
        len(group)
        for group in selected_groups
    )

    # Accept approximately 48 examples because passage groups
    # cannot always be divided exactly.
    if not DEV_TARGET - 3 <= dev_size <= DEV_TARGET + 3:
        continue

    dev_feature_counts = Counter()

    for group in selected_groups:
        for task in group:
            dev_feature_counts.update(task_features(task))

    # Prefer a dev size close to the target.
    score = 20 * abs(dev_size - DEV_TARGET)

    # Prefer similar label proportions in dev and test.
    for feature, total_count in all_feature_counts.items():
        expected_dev_count = total_count * target_ratio
        observed_dev_count = dev_feature_counts[feature]

        score += (
            abs(observed_dev_count - expected_dev_count)
            / max(1, total_count ** 0.5)
        )

    if score < best_score:
        best_score = score

        best_dev_passages = {
            passage_key(group[0])
            for group in selected_groups
        }

if best_dev_passages is None:
    raise RuntimeError(
        "No acceptable split was found. "
        "Increase N_TRIALS."
    )


# ---------------------------------------------------------------------
# Create the new dev and test sets
# ---------------------------------------------------------------------

dev_tasks = [
    task
    for task in clean_candidates
    if passage_key(task) in best_dev_passages
]

test_tasks = [
    task
    for task in clean_candidates
    if passage_key(task) not in best_dev_passages
]


# ---------------------------------------------------------------------
# Check that there is no passage leakage
# ---------------------------------------------------------------------

def check_no_overlap(name_a, tasks_a, name_b, tasks_b):
    passages_a = {
        passage_key(task)
        for task in tasks_a
    }

    passages_b = {
        passage_key(task)
        for task in tasks_b
    }

    overlap = passages_a & passages_b

    if overlap:
        raise AssertionError(
            f"Passage overlap between {name_a} and {name_b}: "
            f"{len(overlap)}"
        )


check_no_overlap(
    "train",
    train_tasks,
    "dev",
    dev_tasks,
)

check_no_overlap(
    "train",
    train_tasks,
    "test",
    test_tasks,
)

check_no_overlap(
    "dev",
    dev_tasks,
    "test",
    test_tasks,
)


# ---------------------------------------------------------------------
# Save the new files
# ---------------------------------------------------------------------

save_json(
    train_tasks,
    NEW_SPLIT_DIR / "train.json",
)

save_json(
    dev_tasks,
    NEW_SPLIT_DIR / "dev.json",
)

save_json(
    test_tasks,
    NEW_SPLIT_DIR / "test.json",
)

save_json(
    diagnostic_tasks,
    NEW_SPLIT_DIR / "seen_context_diagnostic.json",
)


# ---------------------------------------------------------------------
# Final report
# ---------------------------------------------------------------------

print("\nNew Pass 2 splits")
print(f"Train: {len(train_tasks)}")
print(f"Dev: {len(dev_tasks)}")
print(f"Test: {len(test_tasks)}")
print(f"Diagnostic: {len(diagnostic_tasks)}")

print("\nPassage overlap")
print("Train/dev: 0")
print("Train/test: 0")
print("Dev/test: 0")

print(f"\nFiles saved in:\n{NEW_SPLIT_DIR}")
print("\nSuccess.")