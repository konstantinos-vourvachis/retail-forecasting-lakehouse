"""Feature SQL: point-in-time correctness (no leakage), SQL file freshness, label semantics."""
import copy
import re
from datetime import date, timedelta

import pandas as pd
import pytest

from src.common.config import ROOT
from src.common.lakehouse import Lakehouse
from src.features.sql_builder import build_features_sql, build_labels_sql, feature_columns
from src.training.dataset import FEATURES, build_model_frame


def test_rendered_sql_files_are_current():
    assert (ROOT / "sql/features/features_daily.sql").read_text() == build_features_sql()
    assert (ROOT / "sql/features/training_labels.sql").read_text() == build_labels_sql()


def test_feature_sql_has_no_forward_looking_window():
    sql = build_features_sql().upper()
    assert "FOLLOWING" not in sql and "LEAD(" not in sql, "features must only look backwards"
    for frame in re.findall(r"ROWS BETWEEN [^)]*\)", sql):
        assert frame.rstrip(")").endswith("CURRENT ROW"), frame
    assert "ANNOUNCED_DATE <= PB.SALE_DATE" in sql           # known-ahead promos only if announced by the origin
    assert "LEAD(" in build_labels_sql().upper()              # labels (and only labels) look forward


def test_no_label_column_in_feature_list():
    assert not [c for c in feature_columns() + FEATURES if c.startswith("y_h") or c == "y"]


def _mk(spark, lh, daily_rows, promos):
    d0 = date(2025, 1, 1)
    days = 70
    lh.write(spark.createDataFrame(daily_rows, "store_id string, product_id string, sale_date date, units long, revenue double, txn_count long"), "gold", "daily_sales")
    grid = [("S1", "P1", d0 + timedelta(days=i)) for i in range(days)]
    lh.write(spark.createDataFrame([(s, p, d, 5) for s, p, d in grid], "store_id string, product_id string, sale_date date, on_hand long"), "gold", "inventory_daily")
    lh.write(spark.createDataFrame([(s, p, d, 2.0) for s, p, d in grid], "store_id string, product_id string, sale_date date, shelf_price double"), "gold", "price_daily")
    pdaily = [("P1", d0 + timedelta(days=i), 0.1) for i in range(40, 43)]
    lh.write(spark.createDataFrame(pdaily, "product_id string, sale_date date, discount_pct double"), "gold", "promo_daily")
    lh.write(spark.createDataFrame(promos, "promo_id string, product_id string, start_date date, end_date date, discount_pct double, announced_date date"), "silver", "promotions")
    cal = [(d0 + timedelta(days=i), (d0 + timedelta(days=i)).isoweekday(), 0, 1, None) for i in range(days + 14)]
    lh.write(spark.createDataFrame(cal, "date date, dow int, is_weekend int, month int, event_name string"), "silver", "calendar")
    lh.write(spark.createDataFrame([("P1", "FOODS_1", "FOODS", 2.0)], "product_id string, dept_id string, category_id string, base_price double"), "silver", "products")
    lh.write(spark.createDataFrame([("S1", "CA", "WEST", 1000, "urban")], "store_id string, state_id string, region string, store_size_sqm int, store_format string"), "silver", "stores")
    return d0


def _features(spark, lh, d0):
    ids = {k: lh.ident(lyr, k) for lyr, k in [("gold", "daily_sales"), ("gold", "inventory_daily"), ("gold", "price_daily"), ("gold", "promo_daily"),
                                           ("silver", "promotions"), ("silver", "calendar"), ("silver", "products"), ("silver", "stores")]}
    sql = build_features_sql().format(lookback_from=d0, refresh_from=d0, series_start=d0, min_origin_offset=28, **ids)
    return spark.sql(sql).toPandas().sort_values("origin_date").reset_index(drop=True)


def test_features_do_not_change_when_the_future_changes(spark_session, unit_cfg, lh):
    """Leakage test: perturb everything AFTER the origin (sales, and promotions announced after it) -> features at/before it are identical."""
    spark = spark_session
    d0 = date(2025, 1, 1)
    rows = [("S1", "P1", d0 + timedelta(days=i), (i * 7) % 5, float((i * 7) % 5) * 2, 1 if (i * 7) % 5 else 0) for i in range(70)]
    promos = [("A", "P1", d0 + timedelta(days=45), d0 + timedelta(days=48), 0.2, d0 + timedelta(days=31))]
    _mk(spark, lh, rows, promos)
    base = _features(spark, lh, d0)
    origin = d0 + timedelta(days=40)
    # perturbed world: wild sales after the origin + a promo announced AFTER the origin that starts inside the horizon
    rows2 = [r if r[2] <= origin else (r[0], r[1], r[2], 999, 1998.0, 9) for r in rows]
    promos2 = promos + [("B", "P1", d0 + timedelta(days=42), d0 + timedelta(days=44), 0.3, d0 + timedelta(days=41))]
    cfg2 = copy.deepcopy(unit_cfg)
    cfg2["paths"]["lakehouse_dir"] = unit_cfg["paths"]["lakehouse_dir"] + "_b"
    lh2 = Lakehouse(spark, cfg2)
    _mk(spark, lh2, rows2, promos2)
    pert = _features(spark, lh2, d0)
    a = base[base.origin_date <= origin].drop(columns=[])
    b = pert[pert.origin_date <= origin]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=False, rtol=1e-9)
    # ... while a feature at an origin AFTER the perturbation does change (the test can actually fail)
    later = d0 + timedelta(days=50)
    assert base[base.origin_date == later].units_lag_0.iloc[0] != pert[pert.origin_date == later].units_lag_0.iloc[0]
    # promo B was announced on day 41 (> origin day 40): not visible at origin 40, visible at origin 41
    o40 = pert[pert.origin_date == origin].iloc[0]
    o41 = pert[pert.origin_date == d0 + timedelta(days=41)].iloc[0]
    assert o40.promo_known_h2 == 0 and o41.promo_known_h1 == 1


def test_lags_rolling_and_labels_are_correct(spark_session, unit_cfg, lh):
    spark = spark_session
    d0 = date(2025, 1, 1)
    units = [(i * 3) % 7 for i in range(70)]
    rows = [("S1", "P1", d0 + timedelta(days=i), u, float(u), 1 if u else 0) for i, u in enumerate(units)]
    _mk(spark, lh, rows, [("A", "P1", d0 + timedelta(days=45), d0 + timedelta(days=48), 0.2, d0 + timedelta(days=31))])
    f = _features(spark, lh, d0).set_index("origin_date")
    t = 35
    r = f.loc[d0 + timedelta(days=t)]
    assert r.units_lag_0 == units[t] and r.units_lag_3 == units[t - 3] and r.units_lag_28 == units[t - 28]
    assert r.roll_mean_7 == pytest.approx(sum(units[t - 6:t + 1]) / 7)
    assert r.sales_freq_7 == pytest.approx(sum(1 for u in units[t - 6:t + 1] if u > 0) / 7)
    # labels: y_h3 at origin t is the demand at t+3 (strictly future)
    ids = lh.ident("gold", "daily_sales")
    lab = spark.sql(build_labels_sql().format(labels_from=d0, daily_sales=ids)).toPandas().set_index("origin_date")
    assert lab.loc[d0 + timedelta(days=t)].y_h3 == units[t + 3] and lab.loc[d0 + timedelta(days=t)].y_h7 == units[t + 7]
    assert pd.isna(lab.loc[d0 + timedelta(days=69)].y_h1)


def test_snaive_uses_only_observed_days():
    """seasonal-naive for horizon h is the demand at target-7, which is <= origin for every h in 1..7."""
    row = {f"units_lag_{k}": float(100 + k) for k in list(range(14)) + [21, 28]}
    row.update({f"promo_known_h{h}": 0.0 for h in range(1, 8)})
    row.update({f"promo_disc_h{h}": 0.0 for h in range(1, 8)})
    feat = pd.DataFrame([{"store_id": "S", "product_id": "P", "origin_date": pd.Timestamp("2025-03-01"), **row,
                          **{c: 1.0 for c in FEATURES if c not in row and c not in ("dept_id", "category_id", "state_id", "region", "store_format")
                             and not c.startswith(("tgt_", "snaive", "horizon", "promo_known_h", "promo_disc_h"))},
                          "dept_id": "a", "category_id": "b", "state_id": "c", "region": "d", "store_format": "e"}])
    cal = pd.DataFrame({"date": pd.date_range("2025-03-01", periods=20), "dow": 1, "is_weekend": 0, "month": 3, "event_name": None})
    m = build_model_frame(feat, cal)
    for h in range(1, 8):
        assert m[m.horizon == h].snaive.iloc[0] == 100 + (7 - h)            # lag_{7-h}
        assert m[m.horizon == h].target_date.iloc[0] == pd.Timestamp("2025-03-01") + pd.Timedelta(days=h)
