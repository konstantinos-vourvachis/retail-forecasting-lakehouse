import numpy as np
import pandas as pd

from src.common.config import load_config
from src.monitoring.drift import apply_shift, compute_drift, psi, summarize
from src.training.dataset import chronological_split


def test_psi_identical_small_shifted_large():
    rng = np.random.default_rng(0)
    a = rng.normal(10, 2, 5000)
    assert psi(a, rng.normal(10, 2, 5000)) < 0.05
    assert psi(a, rng.normal(14, 2, 5000)) > 0.2
    assert np.isnan(psi(np.array([]), a))


def test_constant_feature_does_not_crash():
    assert psi(np.zeros(100), np.zeros(100)) == 0.0


def test_apply_shift_scales_only_affected_series_and_scenario_none_is_identity():
    cfg = load_config("tiny")
    df = pd.DataFrame({"store_id": ["S"] * 10, "product_id": [f"P{i}" for i in range(10)], "units_lag_0": 10.0, "units_lag_1": 10.0,
                       **{c: 1.0 for c in ["units_lag_2", "units_lag_3", "units_lag_4", "units_lag_5", "units_lag_6", "units_lag_7", "units_lag_8",
                                           "units_lag_9", "units_lag_10", "units_lag_11", "units_lag_12", "units_lag_13", "units_lag_21", "units_lag_28",
                                           "roll_mean_7", "roll_mean_14", "roll_mean_28", "roll_std_7", "roll_std_14", "roll_std_28",
                                           "sales_freq_7", "sales_freq_14", "sales_freq_28", "price_t", "price_mean_28", "avg_net_price_28"]}})
    none = apply_shift(df, {"demand_multiplier": 1.0, "affected_share": 0.0})
    pd.testing.assert_frame_equal(none, df)
    s = apply_shift(df, {"demand_multiplier": 2.0, "affected_share": 0.3})
    assert (s.units_lag_0 == 20).sum() == 3 and (s.units_lag_0 == 10).sum() == 7
    assert cfg["monitoring"]["psi_alert"] == 0.2


def test_drift_detects_shift_and_stays_quiet_without_one():
    cfg = load_config("tiny")
    rng = np.random.default_rng(1)
    mk = lambda mu: pd.DataFrame({f"units_lag_{k}": rng.poisson(mu, 3000).astype(float) for k in range(4)})  # noqa: E731
    quiet = compute_drift(mk(5), mk(5), cfg, [f"units_lag_{k}" for k in range(4)])
    loud = compute_drift(mk(5), mk(9), cfg, [f"units_lag_{k}" for k in range(4)])
    assert not summarize(quiet, cfg)["drift_detected"] and summarize(loud, cfg)["drift_detected"]


def test_chronological_split_has_no_overlap_and_respects_dates():
    d = pd.date_range("2025-01-01", periods=100)
    frame = pd.DataFrame({"target_date": d, "y": 1.0})
    sp = chronological_split(frame, d[-1], val_days=14, test_days=14)
    assert sp["train"].target_date.max() < sp["val"].target_date.min() <= sp["val"].target_date.max() < sp["test"].target_date.min()
    assert len(sp["val"]) == 14 and len(sp["test"]) == 14 and len(sp["train"]) == 72
    assert len(set(sp["train"].target_date) & set(sp["test"].target_date)) == 0
