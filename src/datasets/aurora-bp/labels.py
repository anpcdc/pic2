"""Hypertension labels for the Aurora-BP demographic baseline."""

import pandas as pd

LABEL_A_THRESHOLDS = {
    "overall_sbp": 130,
    "overall_dbp": 80,
    "day_sbp": 135,
    "day_dbp": 85,
    "night_sbp": 120,
    "night_dbp": 70,
}


def generate_hypertension_labels(data):
    """Generate the three agreed Aurora-BP hypertension labels."""

    result = data.copy()

    # --------------------------------------------------
    # Label A — ABPM (measured ambulatory BP)
    # --------------------------------------------------

    high_overall = (result["mean_sbp_all"] >= 130) | (result["mean_dbp_all"] >= 80)

    high_day = (result["mean_sbp_day"] >= 135) | (result["mean_dbp_day"] >= 85)

    high_night = (result["mean_sbp_night"] >= 120) | (result["mean_dbp_night"] >= 70)

    means_available = (
        result[
            [
                "mean_sbp_all",
                "mean_dbp_all",
                "mean_sbp_day",
                "mean_dbp_day",
                "mean_sbp_night",
                "mean_dbp_night",
            ]
        ]
        .notna()
        .all(axis=1)
    )

    result["label_A"] = pd.Series(
        pd.NA,
        index=result.index,
        dtype="Int64",
    )

    result.loc[means_available, "label_A"] = (
        (high_overall | high_day | high_night).loc[means_available].astype(int)
    )

    # --------------------------------------------------
    # Label B — History (high_blood_pressure)
    # --------------------------------------------------

    history = result["high_blood_pressure"].astype("string").str.strip().str.lower()

    history_mapping = {
        "true": 1,
        "1": 1,
        "yes": 1,
        "y": 1,
        "false": 0,
        "0": 0,
        "no": 0,
        "n": 0,
    }

    result["label_B"] = history.map(history_mapping).astype("Int64")

    # --------------------------------------------------
    # Label C — Self-reported hypertension status
    # --------------------------------------------------

    status = result["self_report_htn"].astype("string").str.strip().str.lower()

    status_mapping = {
        "norm": 0,
        "unmanaged": 1,
        "managed": 2,
    }

    result["label_C"] = status.map(status_mapping).astype("Int64")

    return result
