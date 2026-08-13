import os
import sys

sys.path.append(os.getcwd())

from dotenv import load_dotenv

from eval_helpers import (
    load_tasks,
    make_final_df,
    expand_pred_mentions,
    compute_metrics,
)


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
    Evaluate one Pass 2 DSPy signature on one dataset
    using one language model.
    """

    import dspy

    signature_name = getattr(
        signature_cls,
        "__name__",
        "UnknownSignature",
    )

    if run_name is None:
        run_name = signature_name

    # -----------------------------------------------------
    # Load tasks
    # -----------------------------------------------------
    if isinstance(
        tasks_or_path,
        (str, os.PathLike),
    ):
        tasks = load_tasks(
            tasks_or_path
        )
    else:
        tasks = tasks_or_path

    # -----------------------------------------------------
    # Configure DSPy
    # -----------------------------------------------------
    dspy.configure(
        lm=lm,
        cache=False,
    )

    predictor = (
        dspy.ChainOfThought(signature_cls)
        if use_cot
        else dspy.Predict(signature_cls)
    )

    # -----------------------------------------------------
    # Run evaluation
    # -----------------------------------------------------
    df = make_final_df(
        tasks,
        predictor,
    )

    df_pred = expand_pred_mentions(
        df
    )

    metrics = compute_metrics(
        df
    )

    return {
        "df": df,
        "df_pred": df_pred,
        "metrics": metrics,
        "signature_name": signature_name,
        "signature_config": signature_config,
    }