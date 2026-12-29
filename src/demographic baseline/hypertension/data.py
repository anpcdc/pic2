from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["age", "gender", "height", "weight"]

TARGET_COLUMNS = ["label_A", "label_B", "label_C"]

SPLIT_NAMES = ["train", "val", "test"]


def load_data(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    """
    Load the train, validation and test CSV files.

    Also checks that:
    - All expected columns are present.
    - Participant IDs are present and unique within each split.
    - There are no missing demographic features.
    - Labels A and B have no missing values.
    - Participant IDs do not overlap between splits.

    Missing Label C values are allowed.
    """

    data_dir = Path(data_dir)
    splits = {}

    required_columns = ["pid"] + FEATURE_COLUMNS + TARGET_COLUMNS

    for split in SPLIT_NAMES:
        file_path = data_dir / f"{split}.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Could not find: {file_path}")

        # Read the comma-separated CSV file.
        df = pd.read_csv(file_path)

        # Check that all expected columns are present.
        missing_columns = set(required_columns) - set(df.columns)

        if missing_columns:
            raise ValueError(f"{split}.csv is missing columns: {missing_columns}")

        # Check participant IDs.
        if df["pid"].isna().any():
            raise ValueError(f"{split}.csv contains missing participant IDs.")

        if df["pid"].duplicated().any():
            raise ValueError(f"{split}.csv contains duplicate participant IDs.")

        # Ensure demographic features are numeric.
        for column in FEATURE_COLUMNS:
            df[column] = pd.to_numeric(df[column], errors="raise")

        if df[FEATURE_COLUMNS].isna().any().any():
            raise ValueError(f"{split}.csv contains missing demographic features.")

        # Ensure labels are numeric.
        for column in TARGET_COLUMNS:
            df[column] = pd.to_numeric(df[column], errors="raise")

        # Labels A and B should be available for every participant.
        # Label A must have no missing values.
        if df["label_A"].isna().any():
            raise ValueError(f"{split}.csv contains missing values in label_A.")

        # Labels B and C can have missing values,
        # since both are derived from self_report_htn.
        if not df["label_B"].isna().equals(df["label_C"].isna()):
            raise ValueError(
                f"{split}.csv has inconsistent missing values between label_B and label_C."
            )

        # Check that label values match the expected classes.
        allowed_values = {
            "label_A": {0, 1},
            "label_B": {0, 1},
            "label_C": {0, 1, 2},
        }

        for label, allowed in allowed_values.items():
            observed = set(df[label].dropna().unique())
            invalid = observed - allowed

            if invalid:
                raise ValueError(
                    f"{split}.csv contains invalid values in " f"{label}: {invalid}"
                )

        splits[split] = df

    # Check that participants do not appear in multiple splits.
    for i, first_split in enumerate(SPLIT_NAMES):
        for second_split in SPLIT_NAMES[i + 1 :]:
            first_ids = set(splits[first_split]["pid"])
            second_ids = set(splits[second_split]["pid"])

            if not first_ids.isdisjoint(second_ids):
                raise ValueError(
                    f"Participant IDs overlap between "
                    f"{first_split} and {second_split}."
                )

    return splits


def prepare_data(splits, combine_train_val=False):
    """
    Prepare features and labels for all three classification tasks.

    If combine_train_val is False:
        - Keep train, validation and test separate.
        - Fit preprocessing using training data only.

    If combine_train_val is True:
        - Combine training and validation data.
        - Keep test data separate.
        - Fit preprocessing using combined training and validation data.

    Gender remains unchanged.

    Returns:
        prepared_data: Features and labels for each split and task.
        preprocessor: Fitted preprocessing transformer.
    """

    # Determine which datasets to prepare.
    if combine_train_val:
        data = {
            "train_val": pd.concat([splits["train"], splits["val"]], ignore_index=True),
            "test": splits["test"].reset_index(drop=True),
        }
        fit_split = "train_val"

    else:
        data = {name: df.reset_index(drop=True) for name, df in splits.items()}
        fit_split = "train"

    # Extract demographic features.
    features = {name: df[FEATURE_COLUMNS].copy() for name, df in data.items()}

    # Define preprocessing.
    preprocessor = ColumnTransformer(
        transformers=[
            ("age", StandardScaler(), ["age"]),
            ("gender", "passthrough", ["gender"]),
            ("height", StandardScaler(), ["height"]),
            ("weight", StandardScaler(), ["weight"]),
        ]
    )

    # Fit preprocessing using the designated training dataset.
    preprocessor.fit(features[fit_split])

    # Transform all datasets using the fitted preprocessor.
    X_scaled = {name: preprocessor.transform(X) for name, X in features.items()}

    # Prepare the three classification tasks.
    prepared_data = {}

    for split_name, df in data.items():

        prepared_data[split_name] = {}

        for label in TARGET_COLUMNS:

            # Exclude participants with missing values for this label.
            valid = df[label].notna().to_numpy()

            X = X_scaled[split_name][valid]
            y = df.loc[valid, label].to_numpy(dtype=int)

            prepared_data[split_name][label] = (X, y)

    return prepared_data, preprocessor
