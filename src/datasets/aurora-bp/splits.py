"""Participant-level train/validation/test splitting for Aurora-BP."""

import numpy as np
import pandas as pd


def _allocate_group(n, fractions):
    """Allocate one label stratum while handling very small classes."""
    if n == 0:
        return (0, 0, 0)

    # With at least three participants, put at least one in every split.
    if n >= 3:
        remaining = n - 3
        quotas = np.asarray(fractions, dtype=float) * remaining
        counts = np.floor(quotas).astype(int)
        left = remaining - counts.sum()
        order = np.argsort(-(quotas - counts), kind="stable")
        counts[order[:left]] += 1
        counts += 1
        return tuple(int(value) for value in counts)

    if n == 2:
        return (1, 1, 0)

    # A singleton stays in training; no splitter can place it in all splits.
    return (1, 0, 0)


def create_participant_splits(
    cohort,
    stratify_col="label_A",
    train_fraction=0.70,
    validation_fraction=0.15,
    random_state=42,
):
    """Assign every eligible participant exactly once.

    The default stratification target is Label A, the primary ABPM-derived
    hypertension outcome. Missing values in the stratification column are
    retained as a separate group, although the pipeline should provide a
    non-missing Label A for every participant passed to this function.
    """
    required = {"pid"}
    if stratify_col is not None:
        required.add(stratify_col)

    missing_columns = required.difference(cohort.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if cohort["pid"].isna().any():
        raise ValueError("Participant IDs contain missing values.")
    if cohort["pid"].duplicated().any():
        raise ValueError("The cohort contains duplicate participant IDs.")

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    test_fraction = 1 - train_fraction - validation_fraction
    if test_fraction <= 0:
        raise ValueError(
            "train_fraction + validation_fraction must be less than 1."
        )

    fractions = (train_fraction, validation_fraction, test_fraction)
    rng = np.random.default_rng(random_state)
    assignments = []

    if stratify_col is None:
        groups = [cohort]
    else:
        groups = [
            group
            for _, group in cohort.groupby(
                stratify_col,
                dropna=False,
                sort=False,
            )
        ]

    for group in groups:
        participant_ids = group["pid"].to_numpy(copy=True)
        rng.shuffle(participant_ids)
        n_train, n_val, n_test = _allocate_group(len(participant_ids), fractions)

        assignments.extend((pid, "train") for pid in participant_ids[:n_train])
        assignments.extend(
            (pid, "val") for pid in participant_ids[n_train:n_train + n_val]
        )
        assignments.extend(
            (pid, "test") for pid in participant_ids[n_train + n_val:]
        )

    splits = pd.DataFrame(assignments, columns=["pid", "split"])

    if len(splits) != len(cohort):
        raise AssertionError("Not every participant received a split.")
    if splits["pid"].duplicated().any():
        raise AssertionError("A participant was assigned more than once.")
    if set(splits["pid"]) != set(cohort["pid"]):
        raise AssertionError("Split assignments do not match the cohort IDs.")

    return splits
