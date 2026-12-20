"""SparkSession factory (local Delta, or the ambient Databricks session)."""
from __future__ import annotations

import os

from pyspark.sql import SparkSession


def on_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def get_spark(cfg, app: str = "retail-lakehouse") -> SparkSession:
    if on_databricks():  # cloud path - not exercised in this repo's local verification
        return SparkSession.builder.getOrCreate()
    import sys

    from delta import configure_spark_with_delta_pip

    # Workers must use the same interpreter as the driver, even when the venv is not "activated" (e.g. `make`, CI, cron).
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    sp = cfg["spark"]
    wh = os.path.join(cfg["paths"]["lakehouse_dir"], "_spark_warehouse")
    os.makedirs(wh, exist_ok=True)
    builder = (
        SparkSession.builder.master(sp["master"])
        .appName(app)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.shuffle.partitions", str(sp["shuffle_partitions"]))
        .config("spark.driver.memory", sp["driver_memory"])
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.warehouse.dir", wh)
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.databricks.delta.snapshotPartitions", "4")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
