import pandas as pd

from sklearn.model_selection import train_test_split


def create_participant_splits(
    cohort,
    stratify_col="label_B",
    train_fraction=0.70,
    validation_fraction=0.15,
    random_state=42,
):
    """
    Create reproducible participant-level train/validation/test splits.

    The same participant IDs can be reused across different
    hypertension label configurations.

    By default, stratification uses label_B.
    """

    if "pid" not in cohort.columns:
        raise ValueError("The cohort must contain a 'pid' column.")

    if stratify_col not in cohort.columns:
        raise ValueError(f"Stratification column '{stratify_col}' not found.")

    if cohort["pid"].duplicated().any():
        raise ValueError("The cohort contains duplicate participant IDs.")

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    if train_fraction + validation_fraction >= 1:
        raise ValueError("The train and validation fractions must sum to less than 1.")

    if cohort[stratify_col].isna().any():
        raise ValueError(
            f"'{stratify_col}' contains missing labels. "
            "Resolve or exclude these participants before splitting."
        )

    participant_ids = cohort["pid"]
    labels = cohort[stratify_col]

    test_fraction = 1 - train_fraction - validation_fraction

    # First, separate the training set from the remaining participants.
    train_ids, remaining_ids, train_labels, remaining_labels = train_test_split(
        participant_ids,
        labels,
        train_size=train_fraction,
        random_state=random_state,
        stratify=labels,
    )

    # Then divide the remaining participants into validation and test.
    relative_test_fraction = test_fraction / (validation_fraction + test_fraction)

    val_ids, test_ids = train_test_split(
        remaining_ids,
        test_size=relative_test_fraction,
        random_state=random_state,
        stratify=remaining_labels,
    )

    splits = pd.concat(
        [
            pd.DataFrame(
                {
                    "pid": train_ids,
                    "split": "train",
                }
            ),
            pd.DataFrame(
                {
                    "pid": val_ids,
                    "split": "validation",
                }
            ),
            pd.DataFrame(
                {
                    "pid": test_ids,
                    "split": "test",
                }
            ),
        ],
        ignore_index=True,
    )

    return splits
