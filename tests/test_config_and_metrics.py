import numpy as np
import pytest

from src.common.config import deep_merge, load_config
from src.training.metrics import forecast_metrics


def test_profiles_load_and_merge():
    c = load_config("tiny")
    assert c["dataset"]["n_stores"] == 4 and c["dataset"]["n_products"] == 20
    assert c["training"]["horizon"] == 7                      # inherited from base
    assert sum(b["days"] for b in c["dataset"]["batches"]) >= 180
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 9}}) == {"a": {"b": 9, "c": 2}}


def test_unknown_profile():
    with pytest.raises(FileNotFoundError):
        load_config("does_not_exist")


def test_cloud_profiles_use_unity_catalog_and_no_credentials():
    for p in ("dev", "prod"):
        c = load_config(p)
        assert c["storage"]["mode"] == "unity_catalog"
        assert "token" not in str(c).lower()


def test_forecast_metrics_exact():
    y = np.array([0, 2, 4, 6.0])
    p = np.array([1, 2, 2, 9.0])
    m = forecast_metrics(y, p)
    assert m["mae"] == pytest.approx((1 + 0 + 2 + 3) / 4)
    assert m["rmse"] == pytest.approx(np.sqrt((1 + 0 + 4 + 9) / 4))
    assert m["wape"] == pytest.approx(6 / 12)
    assert m["bias"] == pytest.approx((1 + 0 - 2 + 3) / 4)          # signed: over-forecast positive
    assert m["rel_bias"] == pytest.approx(2 / 12)


def test_wape_nan_when_no_demand():
    assert np.isnan(forecast_metrics([0, 0], [1, 1])["wape"])
