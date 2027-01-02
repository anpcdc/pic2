"""Divisão estratificada por participante em treino, validação e teste."""

import numpy as np
import pandas as pd

TRAIN_FRACTION, VAL_FRACTION = 0.70, 0.15


def create_participant_splits(cohort, stratify_col="label_A", random_state=42):
    """Devolve uma Series ('train', 'val' ou 'test') alinhada com as linhas da coorte.

    A coorte tem de ter uma linha por participante.
    """
    if cohort["pid"].isna().any() or cohort["pid"].duplicated().any():
        raise ValueError("Participant IDs must be present and unique.")

    # Proporções 70 / 15 / 15. A seed fixa dá sempre a mesma divisão
    fractions = np.array(
        [TRAIN_FRACTION, VAL_FRACTION, 1 - TRAIN_FRACTION - VAL_FRACTION]
    )
    rng = np.random.default_rng(random_state)
    split = pd.Series(index=cohort.index, dtype="object")

    # Divide cada classe da label A à parte, para equilibrar os três conjuntos
    for _, group in cohort.groupby(stratify_col, sort=False):
        rows = group.index.to_numpy(copy=True)
        if len(rows) < 3:
            raise ValueError("Each class needs at least three participants.")
        rng.shuffle(rows)

        # Garante um participante em cada conjunto antes de distribuir os restantes
        # Converte frações em participantes inteiros; sobras vão para os maiores restos
        quotas = fractions * (len(rows) - 3)
        counts = np.floor(quotas).astype(int)
        left = len(rows) - 3 - counts.sum()
        counts[np.argsort(-(quotas - counts), kind="stable")[:left]] += 1
        n_train, n_val, _ = counts + 1

        # Depois de baralhar: primeiros para treino, seguintes para validação, resto para teste
        split.loc[rows[:n_train]] = "train"
        split.loc[rows[n_train : n_train + n_val]] = "val"
        split.loc[rows[n_train + n_val :]] = "test"

    return split
