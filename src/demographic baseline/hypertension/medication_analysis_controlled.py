from pathlib import Path

import pandas as pd

from demographic_baseline import DemographicBaseline
from data import load_data, prepare_data

# -------------------------------------------------------------
# Paths
# -------------------------------------------------------------

data_dir = Path(__file__).resolve().parents[3] / "data" / "processed" / "aurora-bp"

results_dir = (
    Path(__file__).resolve().parents[3]
    / "results"
    / "demographic_baseline"
    / "hypertension"
)

results_dir.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------------
# Load data
# -------------------------------------------------------------

splits = load_data(data_dir)


# -------------------------------------------------------------
# Combine original training and validation cohorts
# -------------------------------------------------------------

train = splits["train"].copy()
val = splits["val"].copy()

train["_source_split"] = "train"
val["_source_split"] = "val"

train_val = pd.concat(
    [train, val],
    ignore_index=True,
)


# -------------------------------------------------------------
# Separate training participants by hypertension status
# -------------------------------------------------------------

norm = train_val[train_val["label_C"] == 0].copy()

unmanaged = train_val[train_val["label_C"] == 1].copy()

managed_pool = train_val[train_val["label_C"] == 2].copy()


# -------------------------------------------------------------
# Common managed test group
# -------------------------------------------------------------

managed_test = splits["test"][splits["test"]["label_C"] == 2].copy()


# -------------------------------------------------------------
# Experiment A — 211 norm + 59 unmanaged
# -------------------------------------------------------------

cohort_A = pd.concat(
    [norm, unmanaged],
    ignore_index=True,
)


# -------------------------------------------------------------
# Experiment B — 211 norm + 30 unmanaged + 29 managed
# -------------------------------------------------------------

N_REPEATS = 30

controlled_cohorts = []

for seed in range(N_REPEATS):

    unmanaged_sample = unmanaged.sample(
        n=30,
        random_state=seed,
    )

    managed_sample = managed_pool.sample(
        n=29,
        random_state=seed + 1000,
    )

    cohort_B = pd.concat(
        [norm, unmanaged_sample, managed_sample],
        ignore_index=True,
    )

    controlled_cohorts.append(cohort_B)


# -------------------------------------------------------------
# Convert cohorts to the format expected by prepare_data()
# -------------------------------------------------------------


def make_splits(cohort):

    return {
        "train": cohort[cohort["_source_split"] == "train"]
        .drop(columns="_source_split")
        .copy(),
        "val": cohort[cohort["_source_split"] == "val"]
        .drop(columns="_source_split")
        .copy(),
        "test": managed_test.copy(),
    }


experiment_A_splits = make_splits(cohort_A)

experiment_B_splits = [make_splits(cohort) for cohort in controlled_cohorts]


# -------------------------------------------------------------
# Train Experiment A — Without managed participants
# -------------------------------------------------------------

prepared_A, _ = prepare_data(
    experiment_A_splits,
    combine_train_val=True,
)

X_train_A, y_train_A = prepared_A["train_val"]["label_B"]
X_test_A, y_test_A = prepared_A["test"]["label_B"]

model_A = DemographicBaseline()
model_A.fit(X_train_A, y_train_A)

predictions_A = model_A.predict(X_test_A)
probabilities_A = model_A.predict_proba(X_test_A)[:, 1]


# -------------------------------------------------------------
# Train Experiment B — Controlled managed participants
# -------------------------------------------------------------

results = []
predictions_results = []

for seed, experiment_splits in enumerate(experiment_B_splits):

    prepared_B, _ = prepare_data(
        experiment_splits,
        combine_train_val=True,
    )

    X_train_B, y_train_B = prepared_B["train_val"]["label_B"]
    X_test_B, y_test_B = prepared_B["test"]["label_B"]

    model_B = DemographicBaseline()
    model_B.fit(X_train_B, y_train_B)

    predictions_B = model_B.predict(X_test_B)
    probabilities_B = model_B.predict_proba(X_test_B)[:, 1]

    # Experiment A metrics
    recognition_A = (predictions_A == 1).mean()

    # Experiment B metrics
    recognition_B = (predictions_B == 1).mean()

    # Compare predictions on the same participants
    predictions_changed = predictions_A != predictions_B

    results.append(
        {
            "repeat": seed,
            "recognition_rate_A": recognition_A,
            "recognition_rate_B": recognition_B,
            "mean_probability_A": probabilities_A.mean(),
            "mean_probability_B": probabilities_B.mean(),
            "predicted_hypertensive_A": (predictions_A == 1).sum(),
            "predicted_hypertensive_B": (predictions_B == 1).sum(),
            "predictions_changed": predictions_changed.sum(),
        }
    )

    # Save individual predictions
    for i, pid in enumerate(managed_test["pid"].to_numpy()):

        predictions_results.append(
            {
                "repeat": seed,
                "pid": pid,
                "true_label_B": y_test_B[i],
                "prediction_A": predictions_A[i],
                "probability_A": probabilities_A[i],
                "prediction_B": predictions_B[i],
                "probability_B": probabilities_B[i],
                "prediction_changed": predictions_changed[i],
                "probability_difference": (probabilities_B[i] - probabilities_A[i]),
            }
        )


# -------------------------------------------------------------
# Save results
# -------------------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    results_dir / "medication_analysis_controlled_results.csv",
    index=False,
)

predictions_df = pd.DataFrame(predictions_results)

predictions_df.to_csv(
    results_dir / "medication_analysis_controlled_predictions.csv",
    index=False,
)


# -------------------------------------------------------------
# Summary across repetitions
# -------------------------------------------------------------

summary = results_df.drop(columns="repeat").agg(["mean", "std"]).T

summary.to_csv(
    results_dir / "medication_analysis_controlled_summary.csv",
)
