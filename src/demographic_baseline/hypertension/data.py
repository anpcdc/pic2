"""Carrega e verifica os ficheiros de treino, validação e teste."""

from pathlib import Path

import pandas as pd

# Entradas do modelo e valores permitidos em cada label
FEATURES = ["age", "gender", "height", "weight"]
LABELS = {"label_A": {0, 1}, "label_B": {0, 1}, "label_C": {0, 1, 2}}


def load_data(data_dir):
    """Devolve (train_val, test). A label A é obrigatória; B e C podem faltar."""
    # Junta os três ficheiros e guarda de que conjunto vem cada linha
    data = pd.concat(
        [
            pd.read_csv(Path(data_dir) / f"{split}.csv").assign(split=split)
            for split in ("train", "val", "test")
        ],
        ignore_index=True,
    )

    # Verificações: pára com uma mensagem clara se algo estiver errado
    missing = {"pid", *FEATURES, *LABELS} - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if data["pid"].isna().any() or data["pid"].duplicated().any():
        raise ValueError("Missing or repeated participant IDs, within or across splits.")
    if data[FEATURES + ["label_A"]].isna().any().any():
        raise ValueError("Missing values in the features or in label_A.")
    if not data["label_B"].isna().equals(data["label_C"].isna()):
        raise ValueError("label_B and label_C must be missing for the same participants.")
    for label, allowed in LABELS.items():
        if not set(data[label].dropna()) <= allowed:
            raise ValueError(f"Unexpected values in {label}.")

    # Treino e validação juntam-se, porque o sweep substitui a validação única
    is_test = data["split"] == "test"
    return data[~is_test].reset_index(drop=True), data[is_test].reset_index(drop=True)
