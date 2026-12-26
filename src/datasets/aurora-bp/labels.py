import pandas as pd


def generate_hypertension_labels(
    cohort,
    min_night_readings=7,
    min_day_readings=1,
):
    """
    Generate three hypertension label configurations.

    Label A:
        ABPM-based:
        24-hour mean >= 130/80 or
        OR daytime mean >= 135/85 or
        OR nighttime mean >= 120/70

    Label B:
        norm       -> 0
        unmanaged  -> 1
        managed    -> 1

    Label C:
        norm       -> 0
        unmanaged  -> 1
        managed    -> 2

    For Label A:
        A positive result can be assigned if any available period
        crosses its threshold.

        A negative result requires all three period means to be
        available, with at least min_night_readings nighttime
        and min_day_readings daytime readings.
    """

    data = cohort.copy()

    required_columns = [
        "mean_sbp_24h",
        "mean_dbp_24h",
        "mean_sbp_day",
        "mean_dbp_day",
        "mean_sbp_night",
        "mean_dbp_night",
        "n_day_readings",
        "n_night_readings",
        "self_report_htn",
    ]

    missing = [col for col in required_columns if col not in data.columns]

    if missing:
        raise ValueError(f"Missing columns for label generation: {missing}")

    # Check each ABPM threshold.
    high_24h = (data["mean_sbp_24h"] >= 130) | (data["mean_dbp_24h"] >= 80)

    high_day = (data["mean_sbp_day"] >= 135) | (data["mean_dbp_day"] >= 85)

    high_night = (data["mean_sbp_night"] >= 120) | (data["mean_dbp_night"] >= 70)

    # Check whether all three periods have sufficient data.
    complete_abpm = (
        data[
            [
                "mean_sbp_24h",
                "mean_dbp_24h",
                "mean_sbp_day",
                "mean_dbp_day",
                "mean_sbp_night",
                "mean_dbp_night",
            ]
        ]
        .notna()
        .all(axis=1)
        & (data["n_day_readings"] >= min_day_readings)
        & (data["n_night_readings"] >= min_night_readings)
    )

    # If any available period crosses its threshold, classify as positive.
    any_high = (
        high_24h.fillna(False) | high_day.fillna(False) | high_night.fillna(False)
    )

    data["label_A"] = pd.Series(
        pd.NA,
        index=data.index,
        dtype="Int64",
    )

    data.loc[any_high, "label_A"] = 1

    # Only assign a negative label if all periods are adequately represented.
    data.loc[
        complete_abpm & ~any_high,
        "label_A",
    ] = 0

    # Labels based on self-reported hypertension status.
    label_B_mapping = {
        "norm": 0,
        "managed": 1,
        "unmanaged": 1,
    }

    label_C_mapping = {
        "norm": 0,
        "unmanaged": 1,
        "managed": 2,
    }

    data["label_B"] = data["self_report_htn"].map(label_B_mapping).astype("Int64")

    data["label_C"] = data["self_report_htn"].map(label_C_mapping).astype("Int64")

    return data
