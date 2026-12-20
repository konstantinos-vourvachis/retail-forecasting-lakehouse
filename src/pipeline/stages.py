"""Individually runnable pipeline stages (used by the CLI/Makefile and by the full experiment)."""
from __future__ import annotations

import shutil

from src.bronze.ingest import ingest_batch, list_batches
from src.common.lakehouse import Lakehouse, new_run_id
from src.common.spark import get_spark
from src.gold.build import build_gold
from src.silver.quality import run_gold_checks, run_silver_checks
from src.silver.transform import process_batch, silver_processed


def session(cfg):
    spark = get_spark(cfg)
    return spark, Lakehouse(spark, cfg)


def reset_state(cfg) -> None:
    for k in ("lakehouse_dir", "mlflow_dir"):
        shutil.rmtree(cfg["paths"][k], ignore_errors=True)


def stage_ingest(spark, lh, cfg, batches=None, force=False, run_id=None):
    run_id = run_id or new_run_id("ingest")
    out = []
    for b in batches or list_batches(cfg["paths"]["raw_dir"]):
        out.append(ingest_batch(spark, lh, cfg, b, run_id, force=force))
    return out


def stage_transform(spark, lh, cfg, batches=None, gold_mode="incremental", run_id=None):
    """Silver for every ingested-but-unprocessed batch, then gold (incremental by default)."""
    run_id = run_id or new_run_id("transform")
    res = {"silver": [], "dq": []}
    bronze_log = lh.read_ops("batch_log")
    from pyspark.sql import functions as F
    ingested = [r[0] for r in bronze_log.filter((F.col("layer") == "bronze") & (F.col("status") == "INGESTED")).select("batch_id").distinct().orderBy("batch_id").collect()]
    for b in batches or ingested:
        if b in ingested and not silver_processed(lh, b):
            s = process_batch(spark, lh, cfg, b, run_id, "INITIAL")
            res["silver"].append(s)
            res["dq"] += run_silver_checks(spark, lh, cfg, run_id, b, "INITIAL", s["sales"], None)
    res["gold"] = build_gold(spark, lh, cfg, run_id, gold_mode)
    if not res["gold"].get("noop"):
        res["dq"] += run_gold_checks(spark, lh, cfg, run_id)
    return res
