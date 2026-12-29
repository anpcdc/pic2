from pathlib import Path
from itertools import product
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

from data import load_data, prepare_data

# ---------------------------------------------------------------------
# Configuration search
# ---------------------------------------------------------------------

C_VALUES = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
CLASS_WEIGHTS = [None, "balanced"]


def main():

    # Project paths
    project_root = Path(__file__).resolve().parents[3]
    data_dir = project_root / "data" / "processed" / "aurora-bp"

    results_dir = (
        project_root
        / "results"
        / "demographic_baseline"
        / "hypertension"
        / "hyperparameter_sweep"
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load and prepare data
    splits = load_data(data_dir)
    prepared_data, _ = prepare_data(splits)

    results = []

    # -----------------------------------------------------------------
    # Test configurations independently for each label
    # -----------------------------------------------------------------

    for label in prepared_data["train"]:

        X_train, y_train = prepared_data["train"][label]
        X_val, y_val = prepared_data["val"][label]

        print(f"\nTuning {label}")
        print("-" * 40)

        # Generate all combinations of hyperparameters
        configurations = product(C_VALUES, CLASS_WEIGHTS)

        for C, class_weight in configurations:

            # Initialise and train model
            model = LogisticRegression(
                alpha=1 / C,
                class_weight=class_weight,
                max_iter=1000,
            )

            model.fit(X_train, y_train)

            # Validation predictions
            y_val_pred = model.predict(X_val)

            # Calculate validation metrics
            accuracy = accuracy_score(y_val, y_val_pred)

            balanced_acc = balanced_accuracy_score(
                y_val,
                y_val_pred,
            )

            macro_f1 = f1_score(
                y_val,
                y_val_pred,
                average="macro",
                zero_division=0,
            )

            # Store results
            results.append(
                {
                    "label": label,
                    "C": C,
                    "class_weight": class_weight,
                    "accuracy": accuracy,
                    "balanced_accuracy": balanced_acc,
                    "macro_f1": macro_f1,
                }
            )

    # -----------------------------------------------------------------
    # Organise and rank results
    # -----------------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=[
            "label",
            "macro_f1",
            "balanced_accuracy",
            "accuracy",
        ],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)

    # Display all configurations, ranked within each label
    print("\nValidation results")
    print("=" * 70)
    print(results_df.to_string(index=False, float_format="%.3f"))

    # -----------------------------------------------------------------
    # Select the best configuration for each label
    # -----------------------------------------------------------------

    best_configs = {}

    for label in results_df["label"].unique():

        best = results_df[results_df["label"] == label].iloc[0]

        best_configs[label] = {
            "C": float(best["C"]),
            "class_weight": best["class_weight"],
            "macro_f1": float(best["macro_f1"]),
            "balanced_accuracy": float(best["balanced_accuracy"]),
            "accuracy": float(best["accuracy"]),
        }

    print("\nBest configuration per label")
    print("=" * 70)

    for label, config in best_configs.items():
        print(f"\n{label}")
        for parameter, value in config.items():
            print(f"  {parameter}: {value}")

    # -----------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------

    results_df.to_csv(
        results_dir / "tuning_results.csv",
        index=False,
    )

    with open(results_dir / "best_configs.json", "w") as file:
        json.dump(best_configs, file, indent=4)

    print("\nResults saved to:")
    print(results_dir)


if __name__ == "__main__":
    main()
