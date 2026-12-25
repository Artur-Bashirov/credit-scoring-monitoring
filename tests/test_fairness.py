import pandas as pd

from credit_monitoring_v2.fairness import FairnessAuditor, fairness_verdict


def test_perfect_prediction_has_zero_gaps() -> None:
    # Сбалансированные данные: у мужчин и женщин одинаковое распределение целевой переменной
    y_true = pd.Series([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = y_true.copy()
    sensitive = pd.Series(["male", "female", "male", "female", "male", "female", "male", "female"])
    report = FairnessAuditor().audit(y_true, y_pred, sensitive)
    assert report.demographic_parity_difference == 0.0
    assert report.equalized_odds_difference == 0.0
    assert set(report.f1_by_group) == {"male", "female"}


def test_biased_prediction_raises_verdict() -> None:
    y_true = pd.Series([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = pd.Series([1, 1, 0, 0, 1, 1, 0, 0])
    sensitive = pd.Series(["male"] * 4 + ["female"] * 4)
    # Делаем модель предвзятой: всем женщинам предсказываем 0, хотя половина должна быть 1
    y_pred.loc[4:] = 0
    report = FairnessAuditor().audit(y_true, y_pred, sensitive)
    assert report.demographic_parity_difference > 0
    assert fairness_verdict(report) != "OK"
