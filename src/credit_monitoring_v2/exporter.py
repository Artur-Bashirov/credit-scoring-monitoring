"""Экспорт метрики качества в Prometheus."""

from __future__ import annotations

from prometheus_client import Gauge, start_http_server

from credit_monitoring_v2.metrics import binary_f1

DEFAULT_METRIC = "credit_scoring_f1"
DEFAULT_DESCRIPTION = "Binary F1 Score of credit scoring model"


class PrometheusExporter:
    """Держит Gauge с F1 и поднимает HTTP-эндпоинт /metrics."""

    def __init__(
        self,
        metric_name: str = DEFAULT_METRIC,
        description: str = DEFAULT_DESCRIPTION,
        port: int = 8000,
    ) -> None:
        self.metric_name = metric_name
        self.port = port
        self.f1_gauge = Gauge(metric_name, description)

    def export_f1(self, y_true, y_pred) -> float:
        """Считает F1 по положительному классу и публикует его в Gauge."""
        value = binary_f1(y_true, y_pred)
        self.f1_gauge.set(value)
        return value

    def start_server(self, port: int | None = None) -> None:
        start_http_server(port or self.port)
