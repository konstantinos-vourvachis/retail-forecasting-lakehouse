"""Daily batch inference: load the champion model from the registry, score every series for 7 horizons, MERGE into gold.predictions."""
from __future__ import annotations

import time

import mlflow
import pandas as pd
from pyspark.sql import functions as F

from src.common.lakehouse import Lakehouse, log_lineage, utcnow
from src.inference.registry import _predict_frame
from src.training.dataset import build_model_frame, to_pandas_features
from src.training.train import mlflow_setup

PRED_KEY = ["store_id", "product_id", "origin_date", "target_date"]


def predict_batch(spark, lh: Lakehouse, cfg, run_id: str, origin_date: str | None = None, model_ref: str | None = None) -> dict:
    client = mlflow_setup(cfg)
    name = cfg["mlflow"]["model_name"]
    ref = model_ref or f"@{cfg['mlflow']['champion_alias']}"
    t0 = time.perf_counter()
    model = mlflow.pyfunc.load_model(f"models:/{name}{ref}")
    version = int(client.get_model_version_by_alias(name, ref[1:]).version) if ref.startswith("@") else int(ref.strip("/"))
    t_load = time.perf_counter() - t0
    feats_all = lh.read("gold", "features_daily")
    if origin_date is None:
        origin_date = str(feats_all.agg(F.max("origin_date")).first()[0])
    feats = to_pandas_features(feats_all.filter(F.col("origin_date") == F.lit(origin_date).cast("date")).drop("_silver_version", "_run_id", "_built_at"))
    cal = lh.read("silver", "calendar").toPandas()
    frame = build_model_frame(feats, cal)
    t1 = time.perf_counter()
    frame["prediction"] = _predict_frame(model, frame).round(4)
    t_inf = time.perf_counter() - t1
    out = frame[PRED_KEY + ["horizon", "prediction"]].copy()
    out["model_name"] = name
    out["model_version"] = version
    out["predicted_at"] = pd.Timestamp(utcnow())
    out["origin_date"] = pd.to_datetime(out["origin_date"]).dt.date
    out["target_date"] = pd.to_datetime(out["target_date"]).dt.date
    dup = int(out.duplicated(PRED_KEY).sum())
    if dup:
        raise ValueError(f"{dup} duplicate prediction keys in output")
    sdf = spark.createDataFrame(out).withColumn("horizon", F.col("horizon").cast("int")) \
        .withColumn("model_version", F.col("model_version").cast("int"))
    n_series = lh.read("gold", "daily_sales").select("store_id", "product_id").distinct().count()
    expected = n_series * cfg["training"]["horizon"]
    if not lh.exists("gold", "predictions"):
        lh.write(sdf, "gold", "predictions", "overwrite")
        inserted = len(out)
    else:
        cond = " AND ".join(f"t.{k} = s.{k}" for k in PRED_KEY)
        changed_cond = "t.prediction <> s.prediction OR t.model_version <> s.model_version"
        before = lh.count("gold", "predictions")
        (lh.delta("gold", "predictions").alias("t").merge(sdf.alias("s"), cond)
         .whenMatchedUpdateAll(condition=changed_cond).whenNotMatchedInsertAll().execute())
        inserted = lh.count("gold", "predictions") - before
    log_lineage(lh, run_id, "gold", "gold.predictions", {"gold.features_daily": lh.version("gold", "features_daily"),
                                                         f"mlflow:{name}@v{version}": version}, lh.version("gold", "predictions"), len(out))
    return {"origin_date": origin_date, "model_version": version, "rows_scored": len(out), "expected_rows": expected,
            "missing_predictions": expected - len(out), "rows_inserted": inserted, "model_load_seconds": t_load,
            "inference_seconds": t_inf, "predictions_total_rows": lh.count("gold", "predictions")}
