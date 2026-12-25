import numpy as np
import pandas as pd

from credit_monitoring_v2.drift import DriftDetector, DriftSimulator


def make_frame(rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "age": rng.integers(20, 60, rows).astype(float),
            "duration": rng.integers(6, 60, rows).astype(float),
            "sex": rng.choice(["male", "female"], rows),
        }
    )


def test_age_shift_is_applied() -> None:
    frame = make_frame()
    drifted = DriftSimulator(age_shift=5.0, seed=42).simulate(frame)
    assert np.allclose(drifted["age"], frame["age"] + 5.0)


def test_other_columns_are_untouched() -> None:
    frame = make_frame()
    drifted = DriftSimulator(seed=42).simulate(frame)
    assert drifted["duration"].tolist() == frame["duration"].tolist()


def test_simulation_is_reproducible() -> None:
    frame = make_frame()
    first = DriftSimulator(seed=42).simulate(frame)
    second = DriftSimulator(seed=42).simulate(frame)
    assert first.equals(second)


def test_share_of_flipped_target_is_close_to_probability() -> None:
    """Сценарий 2: инверсия 15% целевых меток (concept drift)."""
    frame = make_frame(2000)
    y = pd.Series(np.random.randint(0, 2, 2000))
    simulator = DriftSimulator(flip_prob=0.15, seed=42)
    drifted = simulator.simulate(frame, y=y)
    # Инвертированные метки сохраняются в колонке _drifted_target
    flipped_share = (drifted["_drifted_target"] != y).mean()
    assert 0.11 < flipped_share < 0.19


def test_simulate_without_y_does_not_add_target_column() -> None:
    """Если y не передан, колонка _drifted_target не создаётся."""
    frame = make_frame()
    drifted = DriftSimulator(seed=42).simulate(frame)
    assert "_drifted_target" not in drifted.columns


def test_detector_flags_shifted_column_only() -> None:
    frame = make_frame(400)
    drifted = DriftSimulator(seed=42).simulate(frame)
    summary = DriftDetector(features=("age", "duration")).ks_check(frame, drifted)
    flagged = [item.column for item in summary.drifted_columns]
    assert "age" in flagged
    assert "duration" not in flagged
    assert 0.0 < summary.share <= 1.0
