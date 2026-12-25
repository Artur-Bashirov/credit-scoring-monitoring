"""Имитация продакшн-дрейфа и его детекция."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from credit_monitoring_v2.settings import DRIFT_FEATURE, NUMERIC_FEATURES

DRIFT_P_VALUE = 0.05


@dataclass(slots=True)
class DriftSimulator:
    """Сдвигает age на age_shift и инвертирует часть целевых меток.

    seed фиксирован: прогон воспроизводим, отчёт и метрики не «пляшут»
    от запуска к запуску.
    """

    age_shift: float = 5.0
    flip_prob: float = 0.15
    seed: int = 42
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def simulate(self, X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
        """Симулирует production-данные.

        Args:
            X: DataFrame с признаками.
            y: Series с целевыми метками (опционально). Если передан,
               инвертирует часть меток для симуляции concept drift.

        Returns:
            DataFrame с production-данными. Если y передан, изменённые
            метки сохраняются в колонке '_drifted_target'.
        """
        prod = X.copy().reset_index(drop=True)

        # Сценарий 1: Data Drift — сдвиг признака age
        prod[DRIFT_FEATURE] = prod[DRIFT_FEATURE] + self.age_shift

        # Сценарий 2: Concept Drift — инверсия части целевых меток
        if y is not None:
            mask = self.rng.random(len(prod)) < self.flip_prob
            y_drifted = y.copy()
            y_drifted[mask] = 1 - y_drifted[mask]
            prod["_drifted_target"] = y_drifted

        return prod


@dataclass(slots=True)
class ColumnDrift:
    column: str
    statistic: float
    p_value: float

    @property
    def detected(self) -> bool:
        return self.p_value < DRIFT_P_VALUE


@dataclass(slots=True)
class DriftSummary:
    columns: list[ColumnDrift]

    @property
    def drifted_columns(self) -> list[ColumnDrift]:
        return [item for item in self.columns if item.detected]

    @property
    def share(self) -> float:
        return len(self.drifted_columns) / len(self.columns) if self.columns else 0.0

    def as_dict(self) -> dict[str, float | int | str]:
        worst = min(self.columns, key=lambda item: item.p_value)
        return {
            "drifted_columns": len(self.drifted_columns),
            "columns_total": len(self.columns),
            "share": round(self.share, 4),
            "worst_column": worst.column,
            "worst_p_value": float(f"{worst.p_value:.6g}"),
        }


class DriftDetector:
    """K-S по каждому числовому признаку + HTML-отчёт Evidently для зала."""

    def __init__(self, features: tuple[str, ...] = NUMERIC_FEATURES) -> None:
        self.features = features

    def ks_check(self, reference: pd.DataFrame, current: pd.DataFrame) -> DriftSummary:
        columns: list[ColumnDrift] = []
        for column in self.features:
            result = ks_2samp(reference[column], current[column])
            columns.append(
                ColumnDrift(
                    column=column,
                    statistic=float(result.statistic),
                    p_value=float(result.pvalue),
                )
            )
        return DriftSummary(columns=columns)

    def save_report(
        self, reference: pd.DataFrame, current: pd.DataFrame, path: Path
    ) -> Path | None:
        """Полный отчёт Evidently. Если версия библиотеки не подошла — не роняем пайплайн."""
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset

            report = Report(metrics=[DataDriftPreset()])
            snapshot = report.run(reference_data=reference, current_data=current)
            snapshot.save_html(str(path))
        except Exception as error:  # noqa: BLE001 - отчёт вспомогательный
            print(f"[warn] HTML-отчёт Evidently не собран: {error}")
            return None
        return path
