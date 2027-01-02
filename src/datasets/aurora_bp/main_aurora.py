"""Cria os conjuntos de participantes do Aurora-BP."""

import sys
from pathlib import Path

import pandas as pd

# Permite correr este ficheiro com o botão Run do VS Code
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.datasets.aurora_bp.cohort import (
    build_eligible_cohort,
    calculate_abpm_statistics,
    generate_hypertension_labels,
)
from src.datasets.aurora_bp.splits import create_participant_splits

# parents[3] sobe deste ficheiro até à raiz do repositório
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "aurora-bp"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "aurora-bp"

COLUMNS = ["pid", "age", "gender", "height", "weight", "label_A", "label_B", "label_C"]


def main():
    participants = pd.read_csv(DATA_DIR / "participants.tsv", sep="\t")
    measurements = pd.read_csv(DATA_DIR / "measurements_oscillometric.tsv", sep="\t")

    if "self_report_htn" not in participants.columns:
        raise ValueError(
            "participants.tsv must contain 'self_report_htn' for Labels B and C."
        )

    # Passos: estatísticas -> elegibilidade -> labels -> divisão
    statistics = calculate_abpm_statistics(measurements)
    cohort = build_eligible_cohort(participants, statistics)
    cohort = generate_hypertension_labels(cohort)
    cohort["split"] = create_participant_splits(cohort)

    # Guarda os ficheiros que os scripts do modelo leem
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    statistics.to_csv(PROCESSED_DIR / "abpm_statistics.csv", index=False)

    for name in ("train", "val", "test"):
        table = cohort.loc[cohort["split"] == name, COLUMNS].sort_values("pid")
        table.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)

    for label in ("label_A", "label_B", "label_C"):
        print(f"\n{label}")
        print(
            pd.crosstab(
                cohort["split"], cohort[label].astype("string").fillna("missing")
            )
        )


if __name__ == "__main__":
    main()
