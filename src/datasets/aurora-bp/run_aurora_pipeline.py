"""Run the Aurora-BP cohort preparation pipeline.

Run with the project's virtual environment active:
    python src/datasets/aurora-bp/run_aurora_pipeline.py

The processing logic lives in cohort.py, labels.py and splits.py in this
same directory. This script loads the source TSV files, calls those
functions, and saves their outputs. Project paths are located automatically.
"""

from pathlib import Path
import sys

import pandas as pd

# ---------------------------------------------------------------------
# Project paths and pipeline settings
# ---------------------------------------------------------------------


def find_project_root(script_path):
    """Find the project root without depending on the script's location."""
    script_dir = Path(script_path).resolve().parent

    for directory in (script_dir, *script_dir.parents):
        data_dir = directory / "data" / "aurora-bp"
        source_dir = directory / "src" / "datasets" / "aurora-bp"

        if data_dir.is_dir() and source_dir.is_dir():
            return directory

    raise FileNotFoundError(
        "Could not identify the project root. Expected to find both "
        "'data/aurora-bp/' and 'src/datasets/aurora-bp/' in a parent directory."
    )


PROJECT_ROOT = find_project_root(__file__)
DATA_DIR = PROJECT_ROOT / "data" / "aurora-bp"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "aurora-bp"
SOURCE_DIR = PROJECT_ROOT / "src" / "datasets" / "aurora-bp"

PARTICIPANTS_FILE = DATA_DIR / "participants.tsv"
MEASUREMENTS_FILE = DATA_DIR / "measurements_oscillometric.tsv"

MIN_VALID_BP_FRACTION = 0.70
DAYTIME_START = "08:00"
NIGHTTIME_START = "20:00"
MIN_NIGHT_READINGS = 7
RANDOM_STATE = 42


def main():
    # Check that the expected project files and source modules exist.
    required_paths = [
        PARTICIPANTS_FILE,
        MEASUREMENTS_FILE,
        SOURCE_DIR / "cohort.py",
        SOURCE_DIR / "labels.py",
        SOURCE_DIR / "splits.py",
    ]

    missing_paths = [path for path in required_paths if not path.exists()]
    if missing_paths:
        missing_text = "\n".join(f"- {path}" for path in missing_paths)
        raise FileNotFoundError(
            "The following required files were not found:\n" + missing_text
        )

    # The source directory contains a hyphen, so import its modules directly
    # after adding the directory to Python's module search path.
    sys.path.insert(0, str(SOURCE_DIR))

    from cohort import (
        prepare_ambulatory_measurements,
        calculate_abpm_statistics,
        build_eligible_cohort,
    )
    from labels import generate_hypertension_labels
    from splits import create_participant_splits

    print("Loading Aurora-BP source files...")
    participants = pd.read_csv(PARTICIPANTS_FILE, sep="\t")
    measurements = pd.read_csv(MEASUREMENTS_FILE, sep="\t")

    print(f"Participants in metadata: {participants['pid'].nunique():,}")
    print(f"Measurement rows: {len(measurements):,}")

    # 1. Prepare ambulatory measurements.
    print("\nPreparing ambulatory measurements...")
    ambulatory = prepare_ambulatory_measurements(measurements)

    if ambulatory.empty:
        raise ValueError("No ambulatory measurements were found.")

    print(f"Ambulatory rows: {len(ambulatory):,}")
    print(f"Participants with ambulatory rows: {ambulatory['pid'].nunique():,}")

    # 2. Calculate BP averages using the Aurora-BP protocol time windows.
    print("\nCalculating ABPM statistics...")
    abpm_statistics = calculate_abpm_statistics(
        ambulatory,
        daytime_start=DAYTIME_START,
        nighttime_start=NIGHTTIME_START,
    )

    # 3. Build the cohort. Demographic completeness is not used as an
    # eligibility criterion here; demographic variables remain in the table.
    print("Building the eligible cohort...")
    eligible_cohort = build_eligible_cohort(
        participants,
        abpm_statistics,
        min_valid_fraction=MIN_VALID_BP_FRACTION,
        require_demographics=False,
    )

    # 4. Generate the hypertension label configurations.
    print("Generating hypertension labels...")
    labeled_cohort = generate_hypertension_labels(
        eligible_cohort,
        min_night_readings=MIN_NIGHT_READINGS,
    )

    # 5. Create a common participant-level split using Label B.
    # Participants without a valid self-reported label cannot be used for
    # stratification, so they are retained in the cohort table but omitted
    # from this split file.
    print("Creating participant-level splits...")
    split_cohort = labeled_cohort.dropna(subset=["label_B"]).copy()

    if split_cohort.empty:
        raise ValueError("No participants have a usable Label B. Cannot create splits.")

    participant_splits = create_participant_splits(
        split_cohort,
        stratify_col="label_B",
        train_fraction=0.70,
        validation_fraction=0.15,
        random_state=RANDOM_STATE,
    )

    cohort_with_splits = split_cohort.merge(
        participant_splits,
        on="pid",
        how="inner",
        validate="one_to_one",
    )

    # Check that every participant is assigned to exactly one split.
    if participant_splits["pid"].duplicated().any():
        raise AssertionError("A participant was assigned to more than one split.")

    if len(cohort_with_splits) != len(split_cohort):
        raise AssertionError("Some participants were lost when attaching splits.")

    # 6. Save all generated tables under data/processed/aurora-bp/.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "ambulatory_measurements.csv": ambulatory,
        "abpm_statistics.csv": abpm_statistics,
        "eligible_cohort_with_labels.csv": labeled_cohort,
        "participant_splits.csv": participant_splits,
        "cohort_with_splits.csv": cohort_with_splits,
    }

    for filename, dataframe in outputs.items():
        dataframe.to_csv(PROCESSED_DIR / filename, index=False)
        print(f"Saved {filename} ({len(dataframe):,} rows)")

    print("\nPipeline completed successfully.")
    print(f"Eligible participants: {len(labeled_cohort):,}")
    print(f"Participants included in splits: {len(cohort_with_splits):,}")
    print("\nLabel distributions:")
    for label in ("label_A", "label_B", "label_C"):
        print(f"\n{label}:")
        print(labeled_cohort[label].value_counts(dropna=False).sort_index())

    print("\nSplit sizes:")
    print(participant_splits["split"].value_counts())
    print(f"\nOutput directory: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
