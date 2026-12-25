"""Метрики качества бинарного классификатора."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


@dataclass(slots=True)
class QualityMetrics:
    f1: float
    precision: float
    recall: float
    accuracy: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def binary_f1(y_true, y_pred) -> float:
    """F1 именно по положительному классу — так же, как в мониторинге."""
    return float(f1_score(y_true, y_pred, average="binary", zero_division=0))


def evaluate(y_true, y_pred) -> QualityMetrics:
    return QualityMetrics(
        f1=binary_f1(y_true, y_pred),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        accuracy=float(accuracy_score(y_true, y_pred)),
    )
