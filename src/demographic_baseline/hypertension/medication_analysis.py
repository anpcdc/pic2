"""Incluir participantes "managed" no treino altera as previsões para eles?"""

import math
import sys
from pathlib import Path

import pandas as pd

# Permite correr este ficheiro com o botão Run do VS Code
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.demographic_baseline.hypertension.data import FEATURES, load_data
from src.demographic_baseline.hypertension.demographic_baseline import make_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "aurora-bp"
RESULTS_DIR = PROJECT_ROOT / "results" / "demographic_baseline" / "hypertension"

N_REPEATS = 30


def main():
    # Treina com a label B; testa só nos participantes "managed" do teste
    train_val, test = load_data(DATA_DIR)
    norm, unmanaged, managed = (train_val[train_val["label_C"] == c] for c in (0, 1, 2))
    managed_test = test[test["label_C"] == 2]

    # Coortes emparelhadas: tantos positivos como a referência, metade de cada tipo
    n_unmanaged = math.ceil(len(unmanaged) / 2)
    n_managed = len(unmanaged) - n_unmanaged

    # Conjuntos de treino a comparar: (nome, seed, grupos incluídos)
    cohorts = [
        ("reference_without_managed", None, [norm, unmanaged]),
        ("all_managed_added", None, [norm, unmanaged, managed]),
    ]
    # 30 misturas aleatórias com o mesmo tamanho e número de positivos da referência
    cohorts += [
        (
            "matched",
            seed,
            [
                norm,
                unmanaged.sample(n_unmanaged, random_state=seed),
                managed.sample(n_managed, random_state=seed + 1000),
            ],
        )
        for seed in range(N_REPEATS)
    ]

    rows = []
    # Treina com cada conjunto e compara as previsões com a referência
    for experiment, seed, parts in cohorts:
        cohort = pd.concat(parts)
        model = make_model().fit(cohort[FEATURES], cohort["label_B"].astype(int))
        predicted = model.predict(managed_test[FEATURES])
        probability = model.predict_proba(managed_test[FEATURES])[:, 1]

        if experiment == "reference_without_managed":
            ref_predicted, ref_probability = predicted, probability

        rows.append(
            {
                "experiment": experiment,
                "repeat": seed,
                "n_train": len(cohort),
                "n_positive": int(cohort["label_B"].sum()),
                "n_test": len(managed_test),
                "recognition_rate": predicted.mean(),
                "mean_probability": probability.mean(),
                "n_changed_to_positive": int(
                    ((ref_predicted == 0) & (predicted == 1)).sum()
                ),
                "n_changed_to_negative": int(
                    ((ref_predicted == 1) & (predicted == 0)).sum()
                ),
                "n_probability_up": int((probability > ref_probability).sum()),
            }
        )

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_DIR / "medication_analysis.csv", index=False)

    columns = ["recognition_rate", "mean_probability"]
    print(results.groupby("experiment", sort=False)[columns].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
