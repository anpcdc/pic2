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

# Data directory
data_dir = Path(__file__).resolve().parents[3] / "data" / "processed" / "aurora-bp"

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
    "label_B": ["No reported history", "Reported history"],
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
