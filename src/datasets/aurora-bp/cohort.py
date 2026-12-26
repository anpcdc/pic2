"""Cohort construction and ABPM summaries for Aurora-BP."""

import pandas as pd

REQUIRED_MEASUREMENT_COLUMNS = {"pid", "phase", "date_time", "sbp", "dbp"}


def prepare_ambulatory_measurements(measurements):
    """Return the ambulatory oscillometric measurements with standardised fields.

    A valid BP reading requires both SBP and DBP. Rows with missing timestamps
    are retained for the BP-completeness denominator, but cannot contribute to
    daytime or nighttime averages.
    """
    missing = REQUIRED_MEASUREMENT_COLUMNS.difference(measurements.columns)
    if missing:
        raise ValueError(
            "The measurement table is missing required columns: "
            + ", ".join(sorted(missing))
        )

    data = measurements.copy()
    data["pid"] = data["pid"].astype("string").str.strip()
    phase = data["phase"].astype("string").str.strip().str.lower()
    data = data.loc[phase.eq("ambulatory")].copy()

    data["date_time"] = pd.to_datetime(data["date_time"], errors="coerce")
    data["sbp"] = pd.to_numeric(data["sbp"], errors="coerce")
    data["dbp"] = pd.to_numeric(data["dbp"], errors="coerce")
    data["valid_bp"] = data["sbp"].notna() & data["dbp"].notna()

    return data


def calculate_abpm_statistics(
    ambulatory,
    daytime_start="08:00",
    nighttime_start="20:00",
):
    """Calculate BP statistics across the complete ambulatory recording."""

    data = ambulatory.copy()

    data["date_time"] = pd.to_datetime(data["date_time"], errors="coerce")

    # A valid reading requires both SBP and DBP.
    data["valid_bp"] = data["sbp"].notna() & data["dbp"].notna()

    # Denominator includes ALL ambulatory measurement rows,
    # including rows with missing BP values or timestamps.
    row_stats = data.groupby("pid").agg(
        n_ambulatory_rows=("pid", "size"),
        n_valid_bp=("valid_bp", "sum"),
    )

    row_stats["valid_bp_fraction"] = (
        row_stats["n_valid_bp"] / row_stats["n_ambulatory_rows"]
    )

    # Valid readings with a usable timestamp contribute to BP means/counts.
    valid = data.loc[data["valid_bp"] & data["date_time"].notna()].copy()

    valid["clock_minutes"] = (
        valid["date_time"].dt.hour * 60 + valid["date_time"].dt.minute
    )

    day_start = int(daytime_start[:2]) * 60 + int(daytime_start[3:])
    night_start = int(nighttime_start[:2]) * 60 + int(nighttime_start[3:])

    if day_start < night_start:
        is_day = (valid["clock_minutes"] >= day_start) & (
            valid["clock_minutes"] < night_start
        )
    else:
        is_day = (valid["clock_minutes"] >= day_start) | (
            valid["clock_minutes"] < night_start
        )

    day = valid.loc[is_day]
    night = valid.loc[~is_day]

    # Overall averages: all valid measurements, without a 24-hour cutoff.
    overall_stats = valid.groupby("pid").agg(
        mean_sbp_all=("sbp", "mean"),
        mean_dbp_all=("dbp", "mean"),
    )

    day_stats = day.groupby("pid").agg(
        n_day_readings=("sbp", "size"),
        mean_sbp_day=("sbp", "mean"),
        mean_dbp_day=("dbp", "mean"),
    )

    night_stats = night.groupby("pid").agg(
        n_night_readings=("sbp", "size"),
        mean_sbp_night=("sbp", "mean"),
        mean_dbp_night=("dbp", "mean"),
    )

    statistics = pd.concat(
        [
            row_stats,
            overall_stats,
            day_stats,
            night_stats,
        ],
        axis=1,
    ).reset_index()

    return statistics


def build_eligible_cohort(
    participants,
    abpm_statistics,
    min_valid_fraction=0.70,
    require_demographics=False,
):
    """Join participant data to ABPM statistics and apply BP completeness.

    The day/night reading requirements are applied when Label A is generated,
    so they can be reported separately from the 70% BP-completeness criterion.
    """
    if "pid" not in participants.columns or "pid" not in abpm_statistics.columns:
        raise ValueError("Both input tables must contain a 'pid' column.")

    participant_data = participants.copy()
    statistics = abpm_statistics.copy()
    participant_data["pid"] = participant_data["pid"].astype("string").str.strip()
    statistics["pid"] = statistics["pid"].astype("string").str.strip()

    if participant_data["pid"].duplicated().any():
        raise ValueError("participants.tsv contains duplicate participant IDs.")
    if statistics["pid"].duplicated().any():
        raise ValueError("ABPM statistics contain duplicate participant IDs.")

    cohort = participant_data.merge(
        statistics,
        on="pid",
        how="inner",
        validate="one_to_one",
    )

    if "valid_bp_fraction" not in cohort.columns:
        if not {"n_valid_bp", "n_ambulatory_rows"}.issubset(cohort.columns):
            raise ValueError(
                "ABPM statistics must contain valid_bp_fraction or both "
                "n_valid_bp and n_ambulatory_rows."
            )
        cohort["valid_bp_fraction"] = cohort["n_valid_bp"] / cohort["n_ambulatory_rows"]

    cohort["valid_bp"] = (
        pd.to_numeric(cohort["valid_bp_fraction"], errors="coerce")
        >= min_valid_fraction
    ).fillna(False)
    cohort = cohort.loc[cohort["valid_bp"]].copy()

    for column in ("age", "height", "weight"):
        if column in cohort.columns:
            cohort[column] = pd.to_numeric(cohort[column], errors="coerce")

    if "gender" in cohort.columns:
        gender = cohort["gender"].astype("string").str.strip().str.upper()
        cohort["gender"] = gender.map({"M": True, "F": False}).astype("boolean")

    if require_demographics:
        demographic_columns = [
            column
            for column in ("age", "gender", "height", "weight")
            if column in cohort.columns
        ]
        cohort = cohort.dropna(subset=demographic_columns)

    return cohort.reset_index(drop=True)


def _clock_minutes(value):
    """Convert an HH:MM string to minutes after midnight."""
    try:
        hour, minute = (int(part) for part in value.split(":"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid clock time {value!r}; expected HH:MM.") from exc

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid clock time {value!r}; expected HH:MM.")

    return hour * 60 + minute
