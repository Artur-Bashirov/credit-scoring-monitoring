"""Единая конфигурация прогона: всё, что раньше было разбросано по константам."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

NUMERIC_FEATURES: tuple[str, ...] = (
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "existing_credits",
    "num_dependents",
    "age",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("sex",)
SENSITIVE_FEATURE = "sex"
DRIFT_FEATURE = "age"


@dataclass(slots=True)
class PipelineConfig:
    """Параметры пайплайна, симулятора дрейфа и экспортёра метрик."""

    # данные
    seed: int = 42
    test_size: float = 0.2
    # модель
    iterations: int = 200
    learning_rate: float = 0.1
    depth: int = 6
    # симулятор дрейфа
    age_shift: float = 5.0
    flip_prob: float = 0.15
    # мониторинг
    metric_name: str = "credit_scoring_f1"
    f1_threshold: float = 0.78
    metrics_port: int = 8000
    start_metrics_server: bool = True
    # вывод
    output_dir: Path = field(default_factory=lambda: Path("outputs"))

    @property
    def metrics_path(self) -> Path:
        return self.output_dir / "metrics.json"

    @property
    def drift_report_path(self) -> Path:
        return self.output_dir / "drift_report.html"
