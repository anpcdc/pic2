"""Métricas de classificação com intervalos de confiança por bootstrap."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

# Número de reamostragens; a seed torna os intervalos reprodutíveis
N_BOOTSTRAP = 1000
SEED = 42


def _metrics(y_true, y_pred, y_prob):
    """Estimativas pontuais. Uma métrica não definida para estes dados fica NaN."""
    n_classes = y_prob.shape[1]
    all_present = len(np.unique(y_true)) == n_classes
    # Binário: só a classe positiva. Multiclasse: um-contra-todos por classe
    classes = [1] if n_classes == 2 else range(n_classes)

    per_class = {}
    # truth/pred são True quando o participante é (ou é previsto como) classe c
    for c in classes:
        truth, pred = y_true == c, y_pred == c
        both = truth.any() and not truth.all()
        suffix = "" if n_classes == 2 else f"_class{c}"
        per_class[f"sensitivity{suffix}"] = pred[truth].mean() if truth.any() else np.nan
        per_class[f"specificity{suffix}"] = (~pred[~truth]).mean() if (~truth).any() else np.nan
        per_class[f"auroc{suffix}"] = roc_auc_score(truth, y_prob[:, c]) if both else np.nan
        per_class[f"auprc{suffix}"] = average_precision_score(truth, y_prob[:, c]) if both else np.nan

    # Começam a NaN as métricas que precisam de todas as classes presentes
    metrics = {
        "accuracy": (y_true == y_pred).mean(),
        "balanced_accuracy": np.nan,
        "macro_f1": np.nan,
        **per_class,
    }
    if all_present:
        metrics["balanced_accuracy"] = np.mean(
            [(y_pred[y_true == c] == c).mean() for c in range(n_classes)]
        )
        metrics["macro_f1"] = f1_score(
            y_true, y_pred, labels=range(n_classes), average="macro", zero_division=0
        )
        if n_classes > 2:
            for name in ("auroc", "auprc"):
                metrics[f"{name}_macro"] = np.mean(
                    [per_class[f"{name}_class{c}"] for c in range(n_classes)]
                )
    if n_classes == 2:
        metrics["mean_probability"] = y_prob[:, 1].mean()
    return metrics


def evaluate(model_name, label, y_true, y_pred, y_prob, group="all"):
    """Devolve uma linha por métrica, com intervalo de 95% por bootstrap (percentis).

    y_prob é a matriz completa do predict_proba (participantes x classes).
    Reamostram-se participantes, por isso é preciso uma linha por participante.
    """
    y_true, y_pred, y_prob = map(np.asarray, (y_true, y_pred, y_prob))
    # Valor nos dados reais
    point = _metrics(y_true, y_pred, y_prob)

    rng = np.random.default_rng(SEED)
    # Sorteia participantes com reposição e recalcula; os 95% centrais são o IC
    samples = rng.integers(0, len(y_true), size=(N_BOOTSTRAP, len(y_true)))
    boot = pd.DataFrame(
        [_metrics(y_true[i], y_pred[i], y_prob[i]) for i in samples]
    )
    low, high = boot.quantile(0.025), boot.quantile(0.975)

    # Uma linha por métrica; métricas não definidas (NaN) ficam de fora
    return [
        {
            "model": model_name, "label": label, "group": group, "n": len(y_true),
            "n_positive": int((y_true == 1).sum()) if y_prob.shape[1] == 2 else None,
           
            "metric": name, "value": value, "ci_low": low[name], "ci_high": high[name],
        }
        for name, value in point.items()
        if not np.isnan(value)
    ]


def evaluate_by_group(model_name, label, y_true, y_pred, y_prob, groups, group_names):
    """Corre evaluate() em separado dentro de cada grupo de participantes."""
    groups = np.asarray(groups)
    rows = []
    # As mesmas previsões, avaliadas só nos participantes de cada grupo
    for code, group_name in group_names.items():
        mask = groups == code
        rows += evaluate(
            model_name, label, np.asarray(y_true)[mask], np.asarray(y_pred)[mask],
            np.asarray(y_prob)[mask], group=group_name,
        )
    return rows
