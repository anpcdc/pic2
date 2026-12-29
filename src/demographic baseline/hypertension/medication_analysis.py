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
# Experiment A — Training without managed participants
# -------------------------------------------------------------

experiment_A_splits = {
    "train": splits["train"][splits["train"]["label_C"].isin([0, 1])].copy(),
    "val": splits["val"][splits["val"]["label_C"].isin([0, 1])].copy(),
    "test": splits["test"][splits["test"]["label_C"] == 2].copy(),
}


# -------------------------------------------------------------
# Experiment B — Training including managed participants
# -------------------------------------------------------------

experiment_B_splits = {
    "train": splits["train"][splits["train"]["label_C"].isin([0, 1, 2])].copy(),
    "val": splits["val"][splits["val"]["label_C"].isin([0, 1, 2])].copy(),
    "test": splits["test"][splits["test"]["label_C"] == 2].copy(),
}


# -------------------------------------------------------------
# Prepare data — Label B (Hypertension classification)
# -------------------------------------------------------------

prepared_A, _ = prepare_data(
    experiment_A_splits,
    combine_train_val=True,
)

prepared_B, _ = prepare_data(
    experiment_B_splits,
    combine_train_val=True,
)


# -------------------------------------------------------------
# Extract features and labels
# -------------------------------------------------------------

# Experiment A
X_train_A, y_train_A = prepared_A["train_val"]["label_B"]
X_test_A, y_test_A = prepared_A["test"]["label_B"]

# Experiment B
X_train_B, y_train_B = prepared_B["train_val"]["label_B"]
X_test_B, y_test_B = prepared_B["test"]["label_B"]


# -------------------------------------------------------------
# Train models
# -------------------------------------------------------------

# Experiment A — Without managed participants
model_A = DemographicBaseline()
model_A.fit(X_train_A, y_train_A)

# Experiment B — Including managed participants
model_B = DemographicBaseline()
model_B.fit(X_train_B, y_train_B)


# -------------------------------------------------------------
# Predictions
# -------------------------------------------------------------

predictions_A = model_A.predict(X_test_A)
predictions_B = model_B.predict(X_test_B)

# Probability of hypertension (class 1)
probabilities_A = model_A.predict_proba(X_test_A)[:, 1]
probabilities_B = model_B.predict_proba(X_test_B)[:, 1]


# -------------------------------------------------------------
# Evaluation — Label B
# -------------------------------------------------------------

results = []

for experiment_name, y_true, y_pred, y_prob in [
    (
        "Without managed participants",
        y_test_A,
        predictions_A,
        probabilities_A,
    ),
    (
        "Including managed participants",
        y_test_B,
        predictions_B,
        probabilities_B,
    ),
]:

    n_test = len(y_true)
    n_true_hypertensive = int((y_true == 1).sum())

    n_predicted_hypertensive = int((y_pred == 1).sum())
    n_predicted_norm = int((y_pred == 0).sum())

    n_correctly_recognised = int(((y_true == 1) & (y_pred == 1)).sum())

    recognition_rate = (
        n_correctly_recognised / n_true_hypertensive
        if n_true_hypertensive > 0
        else float("nan")
    )

    results.append(
        {
            "experiment": experiment_name,
            "n_test": n_test,
            "n_true_hypertensive": n_true_hypertensive,
            "n_predicted_hypertensive": n_predicted_hypertensive,
            "n_predicted_norm": n_predicted_norm,
            "recognition_rate": recognition_rate,
            "mean_probability_hypertension": float(y_prob.mean()),
        }
    )


results_df = pd.DataFrame(results)

results_df.to_csv(
    results_dir / "medication_analysis_label_B_results.csv",
    index=False,
)


# -------------------------------------------------------------
# Save individual predictions
# -------------------------------------------------------------

predictions_df = pd.DataFrame(
    {
        "pid": experiment_A_splits["test"]["pid"].to_numpy(),
        "true_label_B": y_test_A,
        "prediction_without_managed": predictions_A,
        "probability_hypertension_without_managed": probabilities_A,
        "prediction_with_managed": predictions_B,
        "probability_hypertension_with_managed": probabilities_B,
    }
)

predictions_df["prediction_changed"] = (
    predictions_df["prediction_without_managed"]
    != predictions_df["prediction_with_managed"]
)

predictions_df["probability_difference_with_minus_without"] = (
    predictions_df["probability_hypertension_with_managed"]
    - predictions_df["probability_hypertension_without_managed"]
)

predictions_df.to_csv(
    results_dir / "medication_analysis_label_B_predictions.csv",
    index=False,
)
