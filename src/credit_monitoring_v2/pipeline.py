"""Сквозной прогон: данные → модель → дрейф → fairness → метрики."""

from __future__ import annotations

import json
from dataclasses import dataclass

from credit_monitoring_v2.dataset import CreditDataLoader, CreditDataset
from credit_monitoring_v2.drift import DriftDetector, DriftSimulator
from credit_monitoring_v2.exporter import PrometheusExporter
from credit_monitoring_v2.fairness import FairnessAuditor, FairnessReport, fairness_verdict
from credit_monitoring_v2.metrics import QualityMetrics, evaluate
from credit_monitoring_v2.model import CreditModel
from credit_monitoring_v2.settings import PipelineConfig


@dataclass(slots=True)
class PipelineResult:
    initial: QualityMetrics
    drifted: QualityMetrics
    fairness: FairnessReport
    drift: dict[str, object]

    def as_dict(self) -> dict[str, object]:
        return {
            "initial": self.initial.as_dict(),
            "drifted": self.drifted.as_dict(),
            "fairness": self.fairness.as_dict(),
            "drift": self.drift,
        }


def run_pipeline(config: PipelineConfig | None = None) -> PipelineResult:
    cfg = config or PipelineConfig()
    dataset: CreditDataset = CreditDataLoader(seed=cfg.seed, test_size=cfg.test_size).load()

    model = CreditModel(
        iterations=cfg.iterations,
        learning_rate=cfg.learning_rate,
        depth=cfg.depth,
        random_seed=cfg.seed,
    ).fit(dataset.X_train, dataset.y_train)

    baseline_pred = model.predict(dataset.X_test)
    initial = evaluate(dataset.y_test, baseline_pred)

    simulator = DriftSimulator(age_shift=cfg.age_shift, flip_prob=cfg.flip_prob, seed=cfg.seed)
    production = simulator.simulate(dataset.X_test, dataset.y_test)
    y_test_for_eval = production.pop("_drifted_target") if "_drifted_target" in production.columns else dataset.y_test
    drifted_pred = model.predict(production)
    drifted = evaluate(y_test_for_eval, drifted_pred)

    detector = DriftDetector()
    drift_summary = detector.ks_check(dataset.X_test, production)

    report_path = None
    if cfg.output_dir is not None:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        report_path = detector.save_report(dataset.X_test, production, cfg.drift_report_path)

    fairness = FairnessAuditor().audit(y_test_for_eval, drifted_pred, production["sex"])

    exporter = PrometheusExporter(metric_name=cfg.metric_name, port=cfg.metrics_port)
    published = exporter.export_f1(y_test_for_eval, drifted_pred)

    if cfg.start_metrics_server:
        exporter.start_server()

    result = PipelineResult(
        initial=initial,
        drifted=drifted,
        fairness=fairness,
        drift=drift_summary.as_dict(),
    )

    if cfg.output_dir is not None:
        payload = result.as_dict()
        payload["published_metric"] = published
        payload["metric_name"] = cfg.metric_name
        payload["f1_threshold"] = cfg.f1_threshold
        payload["threshold_breached"] = published < cfg.f1_threshold
        payload["drift_report"] = str(report_path) if report_path else None

        cfg.metrics_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print("=" * 62)
    print(
        f"Initial F1 : {initial.f1:.4f}   "
        f"(precision {initial.precision:.4f}, recall {initial.recall:.4f})"
    )
    print(f"Drifted F1 : {drifted.f1:.4f}   (просадка {initial.f1 - drifted.f1:+.4f})")
    print(f"Метрика    : {cfg.metric_name} = {published}")

    status = "ПРОБИТ" if published < cfg.f1_threshold else "в норме"
    print(f"Порог      : {cfg.f1_threshold} → {status}")

    print(f"Дрейф      : {drift_summary.as_dict()}")

    verdict = fairness_verdict(fairness)
    print(
        f"Fairness   : DPD {fairness.demographic_parity_difference:.4f}, "
        f"EOD {fairness.equalized_odds_difference:.4f} — {verdict}"
    )
    print("=" * 62)

    return result
