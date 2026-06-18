import os
import json
import pandas as pd
from dotenv import load_dotenv
import dspy
from dspy.teleprompt import MIPROv2

from eval_helpers import load_tasks
from DSPySignaturesOptimal_Adapted import ContaminantMentions_gpt_oss_6

load_dotenv()

# -----------------------------
# paths
# -----------------------------
TRAIN_PATH = "Model_dev_eval/Pass_1/split_sets/2026_03_12/train.json"
DEV_PATH = "Model_dev_eval/Pass_1/split_sets/2026_03_12/dev.json"
OUTDIR = "Model_dev_eval/Pass_1/Performance_results/optimized_runs"
os.makedirs(OUTDIR, exist_ok=True)

# -----------------------------
# LM
# -----------------------------
hf_key = os.environ["HUGGINGFACE_API_KEY"]

lm = dspy.LM(
    model="openai/openai/gpt-oss-120b:together",
    model_type="chat",
    temperature=0.0,
    max_tokens=4000,
    api_base="https://router.huggingface.co/v1",
    api_key=hf_key,
)

dspy.configure(lm=lm, cache=False)

# -----------------------------
# small DSPy program with CoT
# -----------------------------
class ContaminantProgram(dspy.Module):
    def __init__(self):
        super().__init__()
        self.extract = dspy.ChainOfThought(ContaminantMentions_gpt_oss_6)

    def forward(self, text):
        return self.extract(text=text)

# -----------------------------
# helpers
# -----------------------------
def normalize_name(name: str) -> str:
    name = str(name).strip().lower()
    for prefix in ["total ", "dissolved "]:
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name

def safe_load_json(x):
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return []
    return []

def get_text_from_task(t):
    return t["data"]["text"]

def get_pdf_name_from_task(t):
    return t["data"].get("pdf_name", "")

def get_gold_labels_from_task(t):
    """
    Convert your Label Studio annotation format into:
    [
      {"name": "...", "concern": "...", "limit": "..."},
      ...
    ]

    This assumes contaminant annotations are in annotation result entries
    with from_name values like:
      - contaminant
      - concern
      - limit
    OR that you already have a richer export format.

    For now, this function safely returns [] for negative chunks and tries
    to read a precomputed gold_labels field if present.
    """

    # easiest case: if you later add gold_labels directly somewhere
    if "gold_labels" in t:
        return t["gold_labels"]
    if "meta" in t and isinstance(t["meta"], dict) and "gold_labels" in t["meta"]:
        return t["meta"]["gold_labels"]

    # current sample only shows yes/no annotation, so for now:
    # return [] for No chunks
    annotations = t.get("annotations", [])
    if not annotations:
        return []

    ann = annotations[0]
    results = ann.get("result", [])

    has_contaminant = None
    for r in results:
        if r.get("from_name") == "has_contaminant":
            choices = r.get("value", {}).get("choices", [])
            if choices:
                has_contaminant = choices[0]

    if has_contaminant == "No":
        return []

    # If chunk is positive but detailed labels are not in this export,
    # this will still return [].
    # You should replace this part if your positive training export contains
    # detailed mention-level annotations elsewhere.
    return []

def gold_pairs_from_task(task):
    gold = safe_load_json(get_gold_labels_from_task(task))
    pairs = set()
    for row in gold:
        name = normalize_name(row.get("name", ""))
        concern = str(row.get("concern", "")).strip().lower()
        if name and concern:
            pairs.add((name, concern))
    return pairs

def pred_pairs_from_prediction(pred):
    arr = safe_load_json(getattr(pred, "mentions_json", "[]"))
    pairs = set()
    for row in arr:
        name = normalize_name(row.get("contaminant", ""))
        concern = str(row.get("concern_type", "")).strip().lower()
        if name and concern:
            pairs.add((name, concern))
    return pairs

# -----------------------------
# metric for optimizer
# -----------------------------
def metric(example, pred, trace=None):
    gold_pairs = example.gold_pairs
    pred_pairs = pred_pairs_from_prediction(pred)

    if not gold_pairs and not pred_pairs:
        return 1.0
    if not pred_pairs:
        return 0.0

    tp = len(gold_pairs & pred_pairs)
    fp = len(pred_pairs - gold_pairs)
    fn = len(gold_pairs - pred_pairs)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return f1

# -----------------------------
# load train/dev
# -----------------------------
train_tasks = load_tasks(TRAIN_PATH)
dev_tasks = load_tasks(DEV_PATH)

# quick sanity check
print(type(train_tasks[0]))
print(train_tasks[0].keys())
print(train_tasks[0]["data"].keys())

trainset = []
for t in train_tasks:
    ex = dspy.Example(
        text=get_text_from_task(t),
        gold_pairs=gold_pairs_from_task(t),
    ).with_inputs("text")
    trainset.append(ex)

print(f"Built trainset with {len(trainset)} examples")

# -----------------------------
# compile with optimizer
# -----------------------------
student = ContaminantProgram()

teleprompter = MIPROv2(
    metric=metric,
    auto="light",
)

compiled = teleprompter.compile(
    student=student,
    trainset=trainset,
)

compiled.save(os.path.join(OUTDIR, "gptoss120b_4000t__sgn_gpt_oss_6__cot_miprov2.json"))

# -----------------------------
# run on dev and save outputs
# -----------------------------
rows = []
pred_rows = []

for t in dev_tasks:
    text = get_text_from_task(t)
    pred = compiled(text=text)
    raw_mentions_json = getattr(pred, "mentions_json", "[]")

    rows.append({
        "pdf_name": get_pdf_name_from_task(t),
        "text": text,
        "gold_labels": json.dumps(get_gold_labels_from_task(t), ensure_ascii=False),
        "raw_mentions_json": raw_mentions_json,
    })

    pred_rows.append({
        "pdf_name": get_pdf_name_from_task(t),
        "raw_mentions_json": raw_mentions_json,
    })

df = pd.DataFrame(rows)
df_pred = pd.DataFrame(pred_rows)

run_name = "gptoss120b_together_4000t__sgn_gpt_oss_6__cot_miprov2"

df.to_csv(os.path.join(OUTDIR, f"{run_name}_df.csv"), index=False)
df_pred.to_csv(os.path.join(OUTDIR, f"{run_name}_df_pred.csv"), index=False)

print("Done.")
print(f"Saved program to: {os.path.join(OUTDIR, 'gptoss120b_4000t__sgn_gpt_oss_6__cot_miprov2.json')}")
print(f"Saved df to: {os.path.join(OUTDIR, f'{run_name}_df.csv')}")
print(f"Saved df_pred to: {os.path.join(OUTDIR, f'{run_name}_df_pred.csv')}")