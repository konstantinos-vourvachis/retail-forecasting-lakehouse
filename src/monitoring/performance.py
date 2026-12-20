"""Forecast accuracy/bias, missing predictions, freshness and pipeline failure monitoring."""
from __future__ import annotations

import pandas as pd
from pyspark.sql import functions as F

from src.common.lakehouse import Lakehouse
from src.training.metrics import forecast_metrics


def realised_accuracy(spark, lh: Lakehouse, cfg, val_wape: float | None = None) -> pd.DataFrame:
    """Join stored predictions with actuals that have arrived since (by target date)."""
    if not lh.exists("gold", "predictions"):
        return pd.DataFrame()
    pr = lh.read("gold", "predictions")
    ds = lh.read("gold", "daily_sales").select("store_id", "product_id", F.col("sale_date").alias("target_date"), "units")
    j = pr.join(ds, ["store_id", "product_id", "target_date"], "inner").toPandas()
    m = cfg["monitoring"]
    rows = []
    for (origin, ver), g in j.groupby(["origin_date", "model_version"]):
        met = forecast_metrics(g["units"], g["prediction"])
        alerts = []
        if abs(met["rel_bias"]) > m["bias_alert"]:
            alerts.append("BIAS")
        if val_wape and met["wape"] > val_wape * (1 + m["wape_degradation_alert"]):
            alerts.append("ACCURACY")
        rows.append({"origin_date": origin, "model_version": int(ver), "rows_with_actuals": met["n"], "wape": met["wape"], "mae": met["mae"],
                     "rmse": met["rmse"], "rel_bias": met["rel_bias"], "val_wape_reference": val_wape, "alerts": ",".join(alerts) or "NONE"})
    return pd.DataFrame(rows).sort_values("origin_date") if rows else pd.DataFrame()


def operational_checks(spark, lh: Lakehouse, cfg, pred_res: dict | None) -> pd.DataFrame:
    rows = []
    log = lh.read_ops("batch_log").toPandas()
    failed = log[log.status == "FAILED"]
    rows.append({"check": "pipeline_failures", "observed": len(failed), "threshold": "== 0 unexpected",
                 "status": "ALERT" if len(failed) else "OK", "detail": "; ".join(f"{r.layer}:{r.batch_id}" for r in failed.itertuples()) or "none"})
    done = log[(log.layer == "bronze") & (log.status == "INGESTED")]
    bdate = pd.to_datetime(done.batch_date).max()
    mx = pd.Timestamp(lh.read("silver", "sales_transactions").agg(F.max("txn_date")).first()[0])
    lag = (bdate - mx).days
    rows.append({"check": "data_freshness_days", "observed": lag, "threshold": f"<= {cfg['monitoring']['freshness_max_lag_days']}",
                 "status": "OK" if lag <= cfg["monitoring"]["freshness_max_lag_days"] else "ALERT", "detail": f"latest batch date {bdate.date()}, latest event {mx.date()}"})
    if pred_res:
        rows.append({"check": "missing_predictions", "observed": pred_res["missing_predictions"], "threshold": "== 0",
                     "status": "OK" if pred_res["missing_predictions"] <= cfg["monitoring"]["missing_prediction_alert"] else "ALERT",
                     "detail": f"scored {pred_res['rows_scored']} of {pred_res['expected_rows']} expected for origin {pred_res['origin_date']}"})
    if lh.exists("gold", "predictions"):
        p = lh.read("gold", "predictions")
        dup = p.count() - p.select("store_id", "product_id", "origin_date", "target_date").distinct().count()
        rows.append({"check": "prediction_key_uniqueness", "observed": dup, "threshold": "== 0", "status": "OK" if dup == 0 else "ALERT", "detail": ""})
    return pd.DataFrame(rows)
