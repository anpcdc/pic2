"""Baseline demográfico: sweep de hiperparâmetros (treino+validação) e métricas no teste."""

import sys
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold

# Permite correr este ficheiro com o botão Run do VS Code
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.datasets.evaluation import evaluate, evaluate_by_group

from src.demographic_baseline.hypertension.data import FEATURES, LABELS, load_data
from src.demographic_baseline.hypertension.demographic_baseline import make_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "aurora-bp"
RESULTS_DIR = PROJECT_ROOT / "results" / "demographic_baseline" / "hypertension"

# alpha é a força da regularização (1 / C)
GRID = {
    "model__alpha": [0.01, 0.1, 1, 10, 100, 1000, 10000],
    "model__class_weight": [None, "balanced"],
}
# Códigos de label_C e nomes dos grupos nos resultados
GROUPS = {0: "norm", 1: "unmanaged", 2: "managed"}
# Configuração final: alpha = 1 em todas as labels; pesos balanceados só na label C
FINAL_ALPHA = 1
FINAL_CLASS_WEIGHT = {"label_A": None, "label_B": None, "label_C": "balanced"}


def run_sweep(X, y):
    """Testa cada configuração com 5 folds estratificados, repetidos 20 vezes."""
    # "cv" é o nome do parâmetro do scikit-learn e não pode ser mudado
    sweep = GridSearchCV(
        make_model(),
        GRID,
        cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42),
        scoring=["f1_macro", "balanced_accuracy"],
        refit=False,  # o sweep só compara; o modelo final é treinado à parte
    )
    return sweep.fit(X, y)


def main():
    train_val, test = load_data(DATA_DIR)
    metrics, sweep_tables = [], []

    # Tudo o que está no ciclo corre uma vez para as labels A, B e C
    for label in LABELS:
        # Ignora os participantes sem esta label
        fit = train_val.dropna(subset=[label])
        hold = test.dropna(subset=[label])
        X_fit, y_fit = fit[FEATURES], fit[label].astype(int)
        X_test, y_test = hold[FEATURES], hold[label].astype(int)

        # O sweep usa apenas treino+validação, nunca o teste
        sweep = run_sweep(X_fit, y_fit)
        # "cv_results_" é o nome que o scikit-learn dá à tabela de resultados
        table = pd.DataFrame(sweep.cv_results_)[
            [
                "param_model__alpha",
                "param_model__class_weight",
                "mean_test_f1_macro",
                "std_test_f1_macro",
                "mean_test_balanced_accuracy",
                "std_test_balanced_accuracy",
            ]
        ]
        # Marca a linha correspondente à configuração usada no modelo final
        weight = FINAL_CLASS_WEIGHT[label]
        is_final = [
            p["model__alpha"] == FINAL_ALPHA and p["model__class_weight"] == weight
            for p in sweep.cv_results_["params"]
        ]
        sweep_tables.append(table.assign(label=label, final=is_final))

        # final = modelo a reportar; dummy = prevê sempre a classe maioritária
        logistic = LogisticRegression(
            alpha=FINAL_ALPHA, class_weight=weight, max_iter=1000
        )
        models = {
            "logistic_final": make_model(logistic).fit(X_fit, y_fit),
            "dummy": make_model(DummyClassifier(strategy="most_frequent")).fit(
                X_fit, y_fit
            ),
        }

        for name, model in models.items():
            # Classe prevista e probabilidades no conjunto de teste
            y_pred, y_prob = model.predict(X_test), model.predict_proba(X_test)
            print(f"\n{label} | {name}\n{confusion_matrix(y_test, y_pred)}")

            metrics += evaluate(name, label, y_test, y_pred, y_prob)
            # Resultados por grupo só em A e B (em C cada grupo já é uma classe)
            if label != "label_C":
                metrics += evaluate_by_group(
                    name, label, y_test, y_pred, y_prob, hold["label_C"], GROUPS
                )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    pd.concat(sweep_tables).to_csv(RESULTS_DIR / "sweep_results.csv", index=False)
    print(f"\nSaved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
