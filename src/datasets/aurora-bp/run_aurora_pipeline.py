"""Run the Aurora-BP demographic-baseline data preparation pipeline.

Run from the project root (with the project's virtual environment active):
    python src/datasets/aurora-bp/run_aurora_pipeline.py

This script expects cohort.py, labels.py and splits.py in the same directory.
It writes only the ABPM statistics and the three final participant-level
split tables to data/processed/aurora-bp/.
"""

from pathlib import Path
import sys

import pandas as pd


def find_project_root(script_path):
    """Find the project root using the expected data and source directories."""
    script_dir = Path(script_path).resolve().parent

    for directory in (script_dir, *script_dir.parents):
        if (directory / "data" / "aurora-bp").is_dir() and (
            directory / "src" / "datasets" / "aurora-bp"
        ).is_dir():
            return directory

    raise FileNotFoundError(
        "Could not identify the project root. Expected data/aurora-bp/ and "
        "src/datasets/aurora-bp/ in the same project."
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

MIN_DAY_READINGS = 8
MIN_NIGHT_READINGS = 4

RANDOM_STATE = 42

# pid is retained only as an identifier, not as a model predictor.
# Gender is encoded in cohort.py as True = M and False = F.
FINAL_COLUMNS = [
    "pid",
    "age",
    "gender",
    "height",
    "weight",
    "label_A",
    "label_B",
    "label_C",
]


def main():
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

    # The directory name contains a hyphen, so import its modules directly.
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

    if "high_blood_pressure" not in participants.columns:
        raise ValueError(
            "participants.tsv must contain 'high_blood_pressure' for Label B."
        )
    if "self_report_htn" not in participants.columns:
        raise ValueError("participants.tsv must contain 'self_report_htn' for Label C.")

    print(f"Participants in metadata: {participants['pid'].nunique():,}")
    print(f"Measurement rows: {len(measurements):,}")

    # Measurement-level data remain in memory; no intermediate CSV is written.
    ambulatory = prepare_ambulatory_measurements(measurements)
    if ambulatory.empty:
        raise ValueError("No ambulatory measurements were found.")

    print(f"Ambulatory measurement rows: {len(ambulatory):,}")
    print(f"Participants with ambulatory rows: {ambulatory['pid'].nunique():,}")

    print("\nCalculating ABPM statistics across all ambulatory measurements...")

    abpm_statistics = calculate_abpm_statistics(
        ambulatory,
        daytime_start=DAYTIME_START,
        nighttime_start=NIGHTTIME_START,
    )

    # Participant-level 70% BP completeness requirement.
    abpm_statistics["valid_bp"] = (
        abpm_statistics["valid_bp_fraction"] >= MIN_VALID_BP_FRACTION
    )

    # Keep the validity flag as the final column.
    abpm_statistics = abpm_statistics[
        [column for column in abpm_statistics.columns if column != "valid_bp"]
        + ["valid_bp"]
    ]

    print("\nBuilding the participant cohort...")

    cohort = participants.merge(
        abpm_statistics,
        on="pid",
        how="inner",
        validate="one_to_one",
    )

    print(f"Participants with ambulatory measurements: {len(cohort):,}")

    # --------------------------------------------------
    # Apply shared eligibility requirements
    # --------------------------------------------------

    cohort["eligible_valid_fraction"] = (
        cohort["valid_bp_fraction"] >= MIN_VALID_BP_FRACTION
    )

    cohort["eligible_day_readings"] = cohort["n_day_readings"] >= MIN_DAY_READINGS

    cohort["eligible_night_readings"] = cohort["n_night_readings"] >= MIN_NIGHT_READINGS

    cohort["eligible_common"] = (
        cohort["eligible_valid_fraction"]
        & cohort["eligible_day_readings"]
        & cohort["eligible_night_readings"]
    )

    print("\nEligibility results:")
    print(
        f"Passing 70% BP completeness: " f"{cohort['eligible_valid_fraction'].sum():,}"
    )
    print(f"Passing daytime requirement: " f"{cohort['eligible_day_readings'].sum():,}")
    print(
        f"Passing nighttime requirement: "
        f"{cohort['eligible_night_readings'].sum():,}"
    )
    print(f"Passing ALL requirements: " f"{cohort['eligible_common'].sum():,}")

    # Exclude participants failing either requirement.
    eligible_cohort = cohort.loc[cohort["eligible_common"]].copy()

    print(f"\nFinal shared eligible cohort: " f"{len(eligible_cohort):,}")

    # --------------------------------------------------
    # Generate all three labels
    # --------------------------------------------------

    labeled_cohort = generate_hypertension_labels(eligible_cohort)

    # Label A must be available for everyone in the shared cohort.
    if labeled_cohort["label_A"].isna().any():
        missing = labeled_cohort["label_A"].isna().sum()
        raise ValueError(
            f"{missing} eligible participants have no Label A. "
            "Check the BP statistics and day/night averages."
        )

    # Missing Label B/C values are allowed.
    for label in ["label_A", "label_B", "label_C"]:
        print(f"\n{label} distribution:")
        print(labeled_cohort[label].value_counts(dropna=False).sort_index())

    # --------------------------------------------------
    # Participant-level splits
    # --------------------------------------------------

    print("\nCreating participant-level splits...")

    participant_splits = create_participant_splits(
        labeled_cohort,
        stratify_col="label_A",
        train_fraction=0.70,
        validation_fraction=0.15,
        random_state=RANDOM_STATE,
    )

    if set(participant_splits["pid"]) != set(labeled_cohort["pid"]):
        raise AssertionError("Some eligible participants were not assigned to a split.")

    cohort_with_splits = labeled_cohort.merge(
        participant_splits,
        on="pid",
        how="inner",
        validate="one_to_one",
    )

    if cohort_with_splits["split"].isna().any():
        raise AssertionError("Some participants have no split assignment.")

    # --------------------------------------------------
    # Final split tables
    # --------------------------------------------------

    gender = cohort_with_splits["gender"].astype("string").str.strip().str.upper()

    cohort_with_splits["gender"] = gender.map({"M": True, "F": False}).astype("boolean")

    for split_name, output_name in [
        ("train", "train.csv"),
        ("val", "val.csv"),
        ("test", "test.csv"),
    ]:
        split_table = cohort_with_splits.loc[
            cohort_with_splits["split"] == split_name,
            FINAL_COLUMNS,
        ].copy()

        split_table = split_table.sort_values("pid").reset_index(drop=True)

        split_table.to_csv(
            PROCESSED_DIR / output_name,
            index=False,
        )

        print(f"Saved {output_name}: " f"{len(split_table):,} participants")

    # Save the ABPM statistics for auditing.
    abpm_statistics.to_csv(
        PROCESSED_DIR / "abpm_statistics.csv",
        index=False,
    )

    print("\nPipeline completed successfully.")
    print(
        f"Participants assigned: "
        f"{len(participant_splits):,} / "
        f"{len(labeled_cohort):,}"
    )

    if set(participant_splits["pid"]) != set(labeled_cohort["pid"]):
        raise AssertionError("Some Label A-eligible participants were not assigned.")

    cohort_with_splits = labeled_cohort.merge(
        participant_splits,
        on="pid",
        how="left",
        validate="one_to_one",
    )
    if cohort_with_splits["split"].isna().any():
        raise AssertionError("At least one eligible participant has no split.")

    missing_final_columns = [
        column for column in FINAL_COLUMNS if column not in cohort_with_splits.columns
    ]
    if missing_final_columns:
        raise ValueError(
            "The participant table is missing required output columns: "
            + ", ".join(missing_final_columns)
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, output_name in [
        ("train", "train.csv"),
        ("val", "val.csv"),
        ("test", "test.csv"),
    ]:
        split_table = cohort_with_splits.loc[
            cohort_with_splits["split"].eq(split_name), FINAL_COLUMNS
        ].copy()
        split_table = split_table.sort_values("pid").reset_index(drop=True)
        split_table.to_csv(PROCESSED_DIR / output_name, index=False)
        print(f"Saved {output_name}: {len(split_table):,} participants")

    # One participant-level ABPM audit table; no separate eligible-cohort or
    # ambulatory-measurement CSVs are generated.
    abpm_statistics.to_csv(
        PROCESSED_DIR / "abpm_statistics.csv",
        index=False,
    )

    print("\nLabel distributions in the split cohort:")
    for label in ("label_A", "label_B", "label_C"):
        print(f"\n{label}:")
        print(labeled_cohort[label].value_counts(dropna=False).sort_index())

    print("\nPipeline completed successfully.")
    print(
        "Participants assigned: "
        f"{len(participant_splits):,} / {len(labeled_cohort):,}"
    )
    print(f"Output directory: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
