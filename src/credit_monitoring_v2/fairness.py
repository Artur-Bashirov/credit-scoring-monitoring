"""Fairness: demographic parity difference и equalized odds difference."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd
from fairlearn.metrics import MetricFrame, demographic_parity_difference, equalized_odds_difference
from sklearn.metrics import f1_score


@dataclass(slots=True)
class FairnessReport:
    demographic_parity_difference: float
    equalized_odds_difference: float
    f1_by_group: dict[str, float]

    @property
    def max_gap(self) -> float:
        if len(self.f1_by_group) < 2:
            return 0.0
        values = list(self.f1_by_group.values())
        return max(values) - min(values)

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["f1_gap"] = round(self.max_gap, 4)
        return data


class FairnessAuditor:
    """Считает разрывы между группами по признаку sex."""

    def __init__(self, sensitive_feature: str = "sex") -> None:
        self.sensitive_feature = sensitive_feature

    def audit(self, y_true, y_pred, sensitive: pd.Series) -> FairnessReport:
        frame = MetricFrame(
            metrics={"f1": lambda a, b: f1_score(a, b, average="binary", zero_division=0)},
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive,
        )
        per_group = frame.by_group["f1"].to_dict()
        return FairnessReport(
            demographic_parity_difference=float(
                demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)
            ),
            equalized_odds_difference=float(
                equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)
            ),
            f1_by_group={str(group): float(value) for group, value in per_group.items()},
        )


def fairness_verdict(report: FairnessReport, dp_limit: float = 0.10, eo_limit: float = 0.15) -> str:
    """Короткий вывод для консоли и презентации."""
    problems = []
    if report.demographic_parity_difference >= dp_limit:
        problems.append("DPD выше порога")
    if report.equalized_odds_difference >= eo_limit:
        problems.append("EOD выше порога")
    return "OK" if not problems else "; ".join(problems)
