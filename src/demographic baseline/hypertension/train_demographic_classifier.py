from pathlib import Path
from demographic_baseline import DemographicBaseline
from data import load_data, prepare_data
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.dummy import DummyClassifier
import pandas as pd

# Data directory
data_dir = Path(__file__).resolve().parents[3] / "data" / "processed" / "aurora-bp"

results_dir = (
    Path(__file__).resolve().parents[3]
    / "results"
    / "demographic_baseline"
    / "hypertension"
)

# Load data
splits = load_data(data_dir)

models = {}
validation_predictions = {}

# Prepare and normalise data
prepared_data, preprocessor = prepare_data(splits)

for label in prepared_data["train"]:

    X_train, y_train = prepared_data["train"][label]
    X_val, y_val = prepared_data["val"][label]
    X_test, y_test = prepared_data["test"][label]

    # Initialise the model
    model = DemographicBaseline()

    # Train the model
    model.fit(X_train, y_train)

    # Predict validation labels
    y_val_pred = model.predict(X_val)

    # Store the trained model and predictions
    models[label] = model
    validation_predictions[label] = y_val_pred

    # Evaluate validation predictions
    accuracy = accuracy_score(y_val, y_val_pred)
    balanced_accuracy = balanced_accuracy_score(y_val, y_val_pred)

    print(f"Validation results for {label}:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")

    # Majority-class baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)

    y_dummy_pred = dummy.predict(X_val)

    print("\nMajority-class baseline:")
    print(f"Accuracy: {accuracy_score(y_val, y_dummy_pred):.4f}")
    print(f"Balanced accuracy: " f"{balanced_accuracy_score(y_val, y_dummy_pred):.4f}")

CLASS_NAMES = {
    "label_A": ["No ABPM hypertension", "ABPM hypertension"],
    "label_B": ["No self-reported hypertension", "Self-reported hypertension"],
    "label_C": ["Normal/unknown", "Unmanaged", "Managed"],
}

for label, model in models.items():

    X_val, y_val = prepared_data["val"][label]

    y_pred = model.predict(X_val)

    print(f"\n{'=' * 50}")
    print(f"Results for {label}")
    print(f"{'=' * 50}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_val, y_pred))

    print("\nClassification report:")
    print(
        classification_report(
            y_val, y_pred, target_names=CLASS_NAMES[label], zero_division=0
        )
    )


################### TEST

# Prepare data by combining training and validation sets.
final_data, final_preprocessor = prepare_data(splits, combine_train_val=True)

final_models = {}
test_predictions = {}
test_results = []
dummy_test_results = []

for label in final_data["train_val"]:

    X_train_val, y_train_val = final_data["train_val"][label]
    X_test, y_test = final_data["test"][label]

    # Initialise the model
    model = DemographicBaseline()

    # Train using training + validation data
    model.fit(X_train_val, y_train_val)

    # Predict test labels
    y_test_pred = model.predict(X_test)

    # Store trained model and predictions
    final_models[label] = model
    test_predictions[label] = y_test_pred

    # Evaluate test predictions
    accuracy = accuracy_score(y_test, y_test_pred)
    balanced_accuracy = balanced_accuracy_score(y_test, y_test_pred)

    # Define class labels
    class_labels = list(range(len(CLASS_NAMES[label])))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_test_pred, labels=class_labels)

    # Classification report
    report = classification_report(
        y_test,
        y_test_pred,
        labels=class_labels,
        target_names=CLASS_NAMES[label],
        output_dict=True,
        zero_division=0,
    )

    print(f"\n{'=' * 50}")
    print(f"Test results for {label}")
    print(f"{'=' * 50}")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.4f}")

    print("\nConfusion matrix:")
    print(cm)

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_test_pred,
            labels=class_labels,
            target_names=CLASS_NAMES[label],
            zero_division=0,
        )
    )

    # Store overall metrics
    result = {
        "model": "LogisticRegression",
        "label": label,
        "n_test": len(y_test),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_precision": report["weighted avg"]["precision"],
        "weighted_recall": report["weighted avg"]["recall"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }

    # Store per-class metrics
    for i, class_name in enumerate(CLASS_NAMES[label]):

        result[f"class_{i}_name"] = class_name
        result[f"class_{i}_precision"] = report[class_name]["precision"]
        result[f"class_{i}_recall"] = report[class_name]["recall"]
        result[f"class_{i}_f1"] = report[class_name]["f1-score"]
        result[f"class_{i}_support"] = report[class_name]["support"]

    # Store confusion matrix values
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            result[f"cm_{i}_{j}"] = cm[i, j]

    test_results.append(result)
    # -------------------------------------------------------------
    # DummyClassifier
    # -------------------------------------------------------------

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train_val, y_train_val)

    y_dummy_pred = dummy.predict(X_test)

    dummy_accuracy = accuracy_score(y_test, y_dummy_pred)
    dummy_balanced_accuracy = balanced_accuracy_score(y_test, y_dummy_pred)

    dummy_cm = confusion_matrix(y_test, y_dummy_pred, labels=class_labels)

    dummy_report = classification_report(
        y_test,
        y_dummy_pred,
        labels=class_labels,
        target_names=CLASS_NAMES[label],
        output_dict=True,
        zero_division=0,
    )

    print("\nMajority-class baseline:")
    print(f"Accuracy: {dummy_accuracy:.4f}")
    print(f"Balanced Accuracy: {dummy_balanced_accuracy:.4f}")
    print("\nConfusion matrix:")
    print(dummy_cm)

    # Store DummyClassifier results
    dummy_result = {
        "model": "DummyClassifier",
        "label": label,
        "n_test": len(y_test),
        "accuracy": dummy_accuracy,
        "balanced_accuracy": dummy_balanced_accuracy,
        "macro_precision": dummy_report["macro avg"]["precision"],
        "macro_recall": dummy_report["macro avg"]["recall"],
        "macro_f1": dummy_report["macro avg"]["f1-score"],
        "weighted_precision": dummy_report["weighted avg"]["precision"],
        "weighted_recall": dummy_report["weighted avg"]["recall"],
        "weighted_f1": dummy_report["weighted avg"]["f1-score"],
    }

    for i, class_name in enumerate(CLASS_NAMES[label]):
        dummy_result[f"class_{i}_name"] = class_name
        dummy_result[f"class_{i}_precision"] = dummy_report[class_name]["precision"]
        dummy_result[f"class_{i}_recall"] = dummy_report[class_name]["recall"]
        dummy_result[f"class_{i}_f1"] = dummy_report[class_name]["f1-score"]
        dummy_result[f"class_{i}_support"] = dummy_report[class_name]["support"]

    for i in range(dummy_cm.shape[0]):
        for j in range(dummy_cm.shape[1]):
            dummy_result[f"cm_{i}_{j}"] = dummy_cm[i, j]

    test_results.append(dummy_result)


# Save test results to CSV
results_dir.mkdir(parents=True, exist_ok=True)

results_path = results_dir / "test_results.csv"

pd.DataFrame(test_results).to_csv(results_path, index=False)

print(f"\nTest results saved to: {results_path}")
