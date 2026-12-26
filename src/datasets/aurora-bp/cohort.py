import pandas as pd

REQUIRED_MEASUREMENT_COLUMNS = [
    "pid",
    "phase",
    "sbp",
    "dbp",
    "date_time",
]

REQUIRED_PARTICIPANT_COLUMNS = [
    "pid",
    "age",
    "gender",
    "height",
    "weight",
]


def prepare_ambulatory_measurements(measurements):
    """
    Select ambulatory measurements and prepare the BP and timestamp columns.

    A valid BP measurement requires both SBP and DBP to be present.
    The denominator for the completeness calculation is the number of
    ambulatory rows present in the measurements table.
    """

    missing = [
        col for col in REQUIRED_MEASUREMENT_COLUMNS if col not in measurements.columns
    ]

    if missing:
        raise ValueError(f"Missing measurement columns: {missing}")

    ambulatory = measurements.loc[measurements["phase"].eq("ambulatory")].copy()

    ambulatory["date_time"] = pd.to_datetime(
        ambulatory["date_time"],
        errors="coerce",
    )

    ambulatory["sbp"] = pd.to_numeric(
        ambulatory["sbp"],
        errors="coerce",
    )

    ambulatory["dbp"] = pd.to_numeric(
        ambulatory["dbp"],
        errors="coerce",
    )

    ambulatory["valid_bp"] = ambulatory["sbp"].notna() & ambulatory["dbp"].notna()

    return ambulatory


def calculate_abpm_statistics(
    ambulatory,
    daytime_start="08:00",
    nighttime_start="20:00",
):
    """
    Calculate 24-hour, daytime and nighttime BP statistics per participant.

    Daytime:   daytime_start <= time < nighttime_start
    Nighttime: all remaining times

    The time windows are fixed clock-time approximations.
    """

    data = ambulatory.copy()

    # Count all ambulatory rows, including rows without valid BP values.
    total_rows = data.groupby("pid").size().rename("n_ambulatory_rows")

    valid = data.loc[data["valid_bp"]].copy()

    # Overall 24-hour statistics.
    overall = valid.groupby("pid").agg(
        n_valid_bp=("sbp", "size"),
        mean_sbp_24h=("sbp", "mean"),
        mean_dbp_24h=("dbp", "mean"),
    )

    # Daytime and nighttime statistics require a valid timestamp.
    timed = valid.loc[valid["date_time"].notna()].copy()

    day_start = pd.to_datetime(daytime_start).time()
    night_start = pd.to_datetime(nighttime_start).time()

    times = timed["date_time"].dt.time

    if day_start < night_start:
        is_day = (times >= day_start) & (times < night_start)
    else:
        # Handles windows that cross midnight.
        is_day = (times >= day_start) | (times < night_start)

    daytime = timed.loc[is_day]
    nighttime = timed.loc[~is_day]

    day_stats = daytime.groupby("pid").agg(
        n_day_readings=("sbp", "size"),
        mean_sbp_day=("sbp", "mean"),
        mean_dbp_day=("dbp", "mean"),
    )

    night_stats = nighttime.groupby("pid").agg(
        n_night_readings=("sbp", "size"),
        mean_sbp_night=("sbp", "mean"),
        mean_dbp_night=("dbp", "mean"),
    )

    stats = pd.concat(
        [total_rows, overall, day_stats, night_stats],
        axis=1,
    ).reset_index()

    stats["valid_bp_fraction"] = stats["n_valid_bp"] / stats["n_ambulatory_rows"]

    return stats


def build_eligible_cohort(
    participants,
    abpm_statistics,
    min_valid_fraction=0.70,
    require_demographics=True,
):
    """
    Merge participant information and ABPM statistics.

    Eligibility requires the specified proportion of ambulatory rows
    to contain both SBP and DBP.

    If require_demographics is True, participants must also have
    complete age, gender, height and weight information.
    """

    missing = [
        col for col in REQUIRED_PARTICIPANT_COLUMNS if col not in participants.columns
    ]

    if missing:
        raise ValueError(f"Missing participant columns: {missing}")

    cohort = participants.merge(
        abpm_statistics,
        on="pid",
        how="inner",
        validate="one_to_one",
    )

    eligible = cohort.loc[cohort["valid_bp_fraction"] >= min_valid_fraction].copy()

    if require_demographics:
        eligible = eligible.dropna(subset=["age", "gender", "height", "weight"])

    eligible = eligible.reset_index(drop=True)

    return eligible
