"""Модель кредитного скоринга: тонкая обёртка над CatBoost."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from credit_monitoring_v2.settings import CATEGORICAL_FEATURES


class CreditModel:
    """Бинарная модель: 1 — кредит возвращён, 0 — дефолт."""

    def __init__(
        self,
        iterations: int = 200,
        learning_rate: float = 0.1,
        depth: int = 6,
        random_seed: int = 42,
    ) -> None:
        self.estimator = CatBoostClassifier(
            iterations=iterations,
            learning_rate=learning_rate,
            depth=depth,
            random_seed=random_seed,
            loss_function="Logloss",
            verbose=False,
            allow_writing_files=False,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "CreditModel":
        self.estimator.fit(X, y, cat_features=list(CATEGORICAL_FEATURES))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(X).ravel().astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]
