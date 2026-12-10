import os, sys
sys.path.append(os.getcwd())

from dotenv import load_dotenv
from eval_helpers import load_tasks, make_final_df, expand_pred_mentions, compute_metrics
from Helper_functions.Small_helper_functions import _add_evidence_match

load_dotenv()


def evaluate_signature(
    signature_cls,
    lm,
    tasks_or_path,
    signature_config=None,
    run_name=None,
    use_cot=False,
):
    """
    Evaluate one DSPy signature on one dataset with one LM.
    """
    import dspy

    signature_name = getattr(signature_cls, "__name__", "UnknownSignature")

    if run_name is None:
        run_name = signature_name

    # load tasks
    if isinstance(tasks_or_path, str):
        tasks = load_tasks(tasks_or_path)
    else:
        tasks = tasks_or_path

    # configure lm + predictor
    dspy.configure(lm=lm, cache=False)
    predictor = dspy.ChainOfThought(signature_cls) if use_cot else dspy.Predict(signature_cls)

    # run evaluation
    df = make_final_df(tasks, predictor)
    df_pred = expand_pred_mentions(df)

    # add chunk text so evidence can be checked against it
    df_pred["chunk_text"] = df_pred["text"]

    # check whether evidence is in the chunk
    df_pred = _add_evidence_match(df_pred)

    # standard metrics
    metrics = compute_metrics(df)

    # add evidence-match metrics for predicted positives
    pos_mask = df_pred["contaminant"].astype(str).str.strip().ne("")

    evidence_present_mask = (
        pos_mask
        & df_pred["evidence"].notna()
        & df_pred["evidence"].astype(str).str.strip().ne("")
        & df_pred["evidence"].astype(str).str.lower().ne("nan")
    )

    evidence_match_mask = pos_mask & df_pred["evidence_match"]

    n_positive_preds = int(pos_mask.sum())
    n_positive_with_evidence = int(evidence_present_mask.sum())
    n_evidence_match = int(evidence_match_mask.sum())

    metrics["evidence"] = {
        "n_positive_preds": n_positive_preds,
        "n_positive_with_evidence": n_positive_with_evidence,
        "n_evidence_match": n_evidence_match,
        "pct_evidence_match_among_positive_preds": (
            n_evidence_match / n_positive_preds if n_positive_preds > 0 else 0.0
        ),
        "pct_evidence_match_among_positive_with_evidence": (
            n_evidence_match / n_positive_with_evidence if n_positive_with_evidence > 0 else 0.0
        ),
    }

    result = {
        "df": df,
        "df_pred": df_pred,
        "metrics": metrics,
        "signature_name": signature_name,
        "signature_config": signature_config,
    }

    return result