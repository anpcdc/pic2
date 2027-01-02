"""Aurora-BP: estatísticas ambulatórias, elegibilidade e labels de hipertensão."""

import pandas as pd

# Regras de elegibilidade: alterar apenas aqui
MIN_VALID_BP_FRACTION = 0.70
MIN_DAY_READINGS = 8
MIN_NIGHT_READINGS = 4
DAY_START_HOUR, NIGHT_START_HOUR = 8, 20

# Limiares (SBP, DBP) em mmHg para a label A
LABEL_A_THRESHOLDS = {"all": (130, 80), "day": (135, 85), "night": (120, 70)}

# As labels B e C vêm ambas de self_report_htn
LABEL_B_MAP = {"norm": 0, "unmanaged": 1, "managed": 1}
LABEL_C_MAP = {"norm": 0, "unmanaged": 1, "managed": 2}


def calculate_abpm_statistics(measurements):
    """Devolve uma linha por participante a partir das medições ambulatórias."""
    # Mantém apenas as medições ambulatórias
    phase = measurements["phase"].str.strip().str.lower()
    data = measurements[phase == "ambulatory"].copy()
    data["pid"] = data["pid"].astype("string").str.strip()
    # Medições falhadas ficam NaN; uma medição é válida se tiver SBP e DBP
    data[["sbp", "dbp"]] = data[["sbp", "dbp"]].apply(pd.to_numeric, errors="coerce")
    data["valid_bp"] = data["sbp"].notna() & data["dbp"].notna()

    # Completude: o denominador são as linhas ambulatórias presentes no ficheiro
    stats = data.groupby("pid").agg(
        n_ambulatory_rows=("valid_bp", "size"), n_valid_bp=("valid_bp", "sum")
    )
    stats["valid_bp_fraction"] = stats["n_valid_bp"] / stats["n_ambulatory_rows"]

    # Separa as medições válidas em dia (08:00-19:59) e noite pela hora
    time = pd.to_datetime(data["date_time"], errors="coerce")
    valid = data[data["valid_bp"] & time.notna()]
    is_day = time[valid.index].dt.hour.between(DAY_START_HOUR, NIGHT_START_HOUR - 1)

    # Média de SBP/DBP por participante: total, só dia e só noite
    windows = {"all": valid, "day": valid[is_day], "night": valid[~is_day]}
    for window, rows in windows.items():
        grouped = rows.groupby("pid")
        stats[f"mean_sbp_{window}"] = grouped["sbp"].mean()
        stats[f"mean_dbp_{window}"] = grouped["dbp"].mean()
        if window != "all":
            stats[f"n_{window}_readings"] = grouped.size()

    return stats.reset_index()


def build_eligible_cohort(participants, abpm_statistics):
    """Junta os participantes às estatísticas e aplica as regras de elegibilidade."""
    participants = participants.copy()
    participants["pid"] = participants["pid"].astype("string").str.strip()
    # 'inner' mantém apenas quem tem dados ambulatórios
    cohort = participants.merge(
        abpm_statistics, on="pid", how="inner", validate="one_to_one"
    )

    # Dois filtros: medições válidas suficientes no total, e de dia e de noite
    complete = cohort["valid_bp_fraction"] >= MIN_VALID_BP_FRACTION
    enough = (cohort["n_day_readings"] >= MIN_DAY_READINGS) & (
        cohort["n_night_readings"] >= MIN_NIGHT_READINGS
    )
    print(f"With ambulatory rows: {len(cohort)}")
    print(f"Passing BP completeness: {complete.sum()}")
    print(f"Also passing day/night minimum: {(complete & enough).sum()}")

    cohort = cohort[complete & enough].reset_index(drop=True)
    gender = cohort["gender"].astype("string").str.strip().str.upper()
    cohort["gender"] = gender.map({"M": 1, "F": 0}).astype("Int64")
    return cohort


def generate_hypertension_labels(cohort):
    """Acrescenta label_A (BP ambulatória), label_B e label_C (autorreporte)."""
    cohort = cohort.copy()
    high = pd.Series(False, index=cohort.index)

    # A label A é positiva se QUALQUER das seis médias atingir o limiar
    for window, (sbp_limit, dbp_limit) in LABEL_A_THRESHOLDS.items():
        sbp, dbp = cohort[f"mean_sbp_{window}"], cohort[f"mean_dbp_{window}"]
        if sbp.isna().any() or dbp.isna().any():
            raise ValueError(f"Missing {window} BP mean in the eligible cohort.")
        high |= (sbp >= sbp_limit) | (dbp >= dbp_limit)

    cohort["label_A"] = high.astype("Int64")
    # Labels B (duas classes) e C (três classes) a partir do autorreporte
    status = cohort["self_report_htn"].astype("string").str.strip().str.lower()
    cohort["label_B"] = status.map(LABEL_B_MAP).astype("Int64")
    cohort["label_C"] = status.map(LABEL_C_MAP).astype("Int64")
    return cohort
