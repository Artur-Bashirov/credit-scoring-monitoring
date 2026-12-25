"""Загрузка и подготовка датасета credit-g (OpenML)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

from credit_monitoring_v2.settings import CATEGORICAL_FEATURES, NUMERIC_FEATURES

DATASET_NAME = "credit-g"
DATASET_VERSION = 1


@dataclass(slots=True)
class CreditDataset:
    """Готовая выборка: обучающая и тестовая части плюс имена признаков."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    @property
    def feature_names(self) -> list[str]:
        return list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)

    @property
    def sensitive(self) -> pd.Series:
        """Чувствительный признак на тестовой части — для расчёта fairness."""
        return self.X_test["sex"]


def _sex_from_personal_status(series: pd.Series) -> pd.Series:
    """В датасете нет отдельного пола: восстанавливаем его из personal_status."""
    starts_with_male = series.astype(str).str.startswith("male")
    return starts_with_male.map({True: "male", False: "female"})


class CreditDataLoader:
    """Загружает credit-g, собирает матрицу признаков и делит её на train/test."""

    def __init__(self, seed: int = 42, test_size: float = 0.2) -> None:
        self.seed = seed
        self.test_size = test_size

    def fetch_frame(self) -> pd.DataFrame:
        bunch = fetch_openml(
            name=DATASET_NAME, version=DATASET_VERSION, as_frame=True, parser="auto"
        )
        frame = bunch.frame.copy()
        frame["sex"] = _sex_from_personal_status(frame["personal_status"])
        return frame

    def load(self) -> CreditDataset:
        frame = self.fetch_frame()
        target = (frame["class"] == "good").astype(int)
        features = frame[list(NUMERIC_FEATURES) + list(CATEGORICAL_FEATURES)].copy()

        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=self.test_size,
            random_state=self.seed,
            stratify=target,
        )
        return CreditDataset(
            X_train=X_train.reset_index(drop=True),
            X_test=X_test.reset_index(drop=True),
            y_train=y_train.reset_index(drop=True),
            y_test=y_test.reset_index(drop=True),
        )
