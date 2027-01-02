"""Modelo demográfico: normalização e classificador num só pipeline."""

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_model(estimator=None):
    """Normaliza idade, altura e peso (o género passa direto) e classifica.

    Dentro do pipeline, o scaler é ajustado apenas em cada fold de treino.
    """
    # Média 0 e desvio-padrão 1; o género já é 0/1
    scaler = ColumnTransformer(
        [("numeric", StandardScaler(), ["age", "height", "weight"])],
        remainder="passthrough",
    )
    # Por omissão usa regressão logística; o dummy é passado como argumento
    if estimator is None:
        estimator = LogisticRegression(max_iter=1000)
    return Pipeline([("scale", scaler), ("model", estimator)])
