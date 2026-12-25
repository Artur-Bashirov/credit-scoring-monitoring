import pandas as pd

from credit_monitoring_v2.exporter import PrometheusExporter
from credit_monitoring_v2.metrics import binary_f1


def test_export_f1_publishes_computed_value() -> None:
    y_true = pd.Series([1, 1, 0, 0])
    y_pred = pd.Series([1, 0, 0, 1])
    exporter = PrometheusExporter(metric_name="credit_scoring_f1_test")
    published = exporter.export_f1(y_true, y_pred)
    assert published == binary_f1(y_true, y_pred)
    assert exporter.f1_gauge._value.get() == published
