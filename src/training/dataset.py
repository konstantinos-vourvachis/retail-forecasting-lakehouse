"""Model-frame construction: (series, origin) feature rows x horizons 1..7, joined with target-day calendar.

Point-in-time contract: every feature column originates from gold.features_daily (computed from data <= origin),
the target-day calendar is deterministic/known in advance, and promotion flags per horizon only include promotions
announced on or before the origin date. Labels (y) are NEVER part of the feature columns.
"""
from __future__ import annotations

import pandas as pd

from src.features.sql_builder import HORIZON, LAGS, ROLL

CATEGORICAL = ["dept_id", "category_id", "state_id", "region", "store_format"]
KEYS = ["store_id", "product_id", "origin_date", "target_date", "horizon"]
BASE_NUMERIC = (
    [f"units_lag_{k}" for k in LAGS]
    + [f"{p}_{n}" for n in ROLL for p in ("roll_mean", "roll_std", "sales_freq")]
    + ["days_since_last_sale", "avg_net_price_28", "price_t", "price_mean_28", "price_ratio_28", "price_pct_change_7",
       "promo_active_t", "promo_discount_t", "promo_days_last_28", "on_hand_t", "stockout_t", "stockout_days_7",
       "avg_on_hand_7", "days_of_cover", "cal_dow", "cal_is_weekend", "cal_month", "cal_event_today", "base_price",
       "store_size_sqm"])
HORIZON_NUMERIC = ["horizon", "tgt_dow", "tgt_is_weekend", "tgt_month", "tgt_event", "snaive", "snaive_2w",
                   "promo_known", "promo_disc", "promo_known_next7"]
NUMERIC = BASE_NUMERIC + HORIZON_NUMERIC
FEATURES = NUMERIC + CATEGORICAL


def to_pandas_features(df_spark) -> pd.DataFrame:
    pdf = df_spark.toPandas()
    pdf["origin_date"] = pd.to_datetime(pdf["origin_date"])
    for c in pdf.columns:  # Spark DECIMAL columns arrive as python Decimal objects
        if pdf[c].dtype == object and c not in CATEGORICAL and c not in ("store_id", "product_id", "_run_id"):
            pdf[c] = pd.to_numeric(pdf[c], errors="coerce")
    return pdf


def build_model_frame(feat: pd.DataFrame, calendar: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    cal = calendar.copy()
    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal.rename(columns={"date": "target_date", "dow": "tgt_dow", "is_weekend": "tgt_is_weekend", "month": "tgt_month"})
    cal["tgt_event"] = cal["event_name"].notna().astype(float)
    cal = cal[["target_date", "tgt_dow", "tgt_is_weekend", "tgt_month", "tgt_event"]]
    known_next7 = sum(feat[f"promo_known_h{h}"] for h in range(1, HORIZON + 1))
    parts = []
    for h in range(1, HORIZON + 1):
        d = feat[["store_id", "product_id", "origin_date"] + BASE_NUMERIC + CATEGORICAL].copy()
        d["horizon"] = h
        d["target_date"] = d["origin_date"] + pd.Timedelta(days=h)
        d["snaive"] = feat[f"units_lag_{7 - h}"].to_numpy()          # same weekday last week: y(t+h-7), observed by origin
        d["snaive_2w"] = feat[f"units_lag_{14 - h}"].to_numpy()
        d["promo_known"] = feat[f"promo_known_h{h}"].to_numpy()
        d["promo_disc"] = feat[f"promo_disc_h{h}"].to_numpy()
        d["promo_known_next7"] = known_next7.to_numpy()
        if labels is not None:
            d["y"] = labels[f"y_h{h}"].to_numpy()
        parts.append(d)
    out = pd.concat(parts, ignore_index=True).merge(cal, on="target_date", how="left")
    for c in NUMERIC:
        out[c] = out[c].astype("float64")
    return out


def attach_labels(feat: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    lab = labels.copy()
    lab["origin_date"] = pd.to_datetime(lab["origin_date"])
    m = feat.merge(lab, on=["store_id", "product_id", "origin_date"], how="inner", validate="one_to_one")
    return m


def chronological_split(frame: pd.DataFrame, max_date: pd.Timestamp, val_days: int, test_days: int) -> dict[str, pd.DataFrame]:
    """Split by TARGET date: train < val < test, strictly chronological, no overlap."""
    t_end = max_date
    test_start = t_end - pd.Timedelta(days=test_days - 1)
    val_end = test_start - pd.Timedelta(days=1)
    val_start = val_end - pd.Timedelta(days=val_days - 1)
    train_end = val_start - pd.Timedelta(days=1)
    f = frame[frame["y"].notna()]
    return {"train": f[f.target_date <= train_end], "val": f[(f.target_date >= val_start) & (f.target_date <= val_end)],
            "test": f[(f.target_date >= test_start) & (f.target_date <= t_end)],
            "bounds": {"train_end": str(train_end.date()), "val_start": str(val_start.date()), "val_end": str(val_end.date()),
                       "test_start": str(test_start.date()), "test_end": str(t_end.date())}}
