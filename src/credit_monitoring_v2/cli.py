"""Командная строка: `poetry run run-pipeline`."""

from __future__ import annotations

import argparse
from pathlib import Path

from credit_monitoring_v2.pipeline import run_pipeline
from credit_monitoring_v2.settings import PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Прогон пайплайна мониторинга кредитной модели")
    parser.add_argument("--seed", type=int, default=42, help="seed модели и симулятора дрейфа")
    parser.add_argument("--age-shift", type=float, default=5.0, help="сдвиг признака age")
    parser.add_argument("--flip-prob", type=float, default=0.15, help="доля перемешанного пола")
    parser.add_argument("--port", type=int, default=8000, help="порт /metrics")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="куда писать артефакты"
    )
    parser.add_argument("--no-server", action="store_true", help="не поднимать HTTP-сервер метрик")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = PipelineConfig(
        seed=args.seed,
        age_shift=args.age_shift,
        flip_prob=args.flip_prob,
        metrics_port=args.port,
        output_dir=args.output_dir,
        start_metrics_server=not args.no_server,
    )
    run_pipeline(config)
    if config.start_metrics_server:
        input("Сервер метрик работает на :%d. Enter — остановить." % config.metrics_port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
