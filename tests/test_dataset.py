import pandas as pd

from credit_monitoring_v2.dataset import _sex_from_personal_status


def test_sex_is_derived_from_personal_status() -> None:
    status = pd.Series(["male single", "female div/dep/mar", "male mar/wid", "female single"])
    result = _sex_from_personal_status(status)
    assert result.tolist() == ["male", "female", "male", "female"]


def test_unknown_status_falls_back_to_female() -> None:
    result = _sex_from_personal_status(pd.Series(["n/a"]))
    assert result.tolist() == ["female"]
