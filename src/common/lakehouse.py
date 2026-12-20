"""Storage abstraction over Delta tables.

mode=path           -> Delta tables at <lakehouse_dir>/<layer>/<name>  (verified locally)
mode=unity_catalog  -> <catalog>.<layer>.<name>                         (NOT verified; no workspace available)
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

OPS_LAYER = "ops"


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:6]}"


class Lakehouse:
    def __init__(self, spark: SparkSession, cfg):
        self.spark = spark
        self.cfg = cfg
        self.mode = cfg["storage"]["mode"]
        self.root = cfg["paths"]["lakehouse_dir"]

    # ---- naming -------------------------------------------------------
    def path(self, layer: str, name: str) -> str:
        return os.path.join(self.root, layer, name)

    def ident(self, layer: str, name: str) -> str:
        """SQL identifier usable in Spark SQL."""
        if self.mode == "unity_catalog":
            return f"{self.cfg['storage']['catalog']}.{layer}.{name}"
        return f"delta.`{self.path(layer, name)}`"

    def exists(self, layer: str, name: str) -> bool:
        if self.mode == "unity_catalog":
            return self.spark.catalog.tableExists(self.ident(layer, name))
        return DeltaTable.isDeltaTable(self.spark, self.path(layer, name))

    # ---- read/write ---------------------------------------------------
    def read(self, layer: str, name: str, version: int | None = None) -> DataFrame:
        if version is None:
            if self.mode == "unity_catalog":
                return self.spark.table(self.ident(layer, name))
            return self.spark.read.format("delta").load(self.path(layer, name))
        if self.mode == "unity_catalog":
            return self.spark.sql(f"SELECT * FROM {self.ident(layer, name)} VERSION AS OF {int(version)}")
        return self.spark.read.format("delta").option("versionAsOf", int(version)).load(self.path(layer, name))

    def write(self, df: DataFrame, layer: str, name: str, mode: str = "overwrite",
              replace_where: str | None = None, partition_by: list[str] | None = None) -> None:
        w = df.write.format("delta").mode(mode)
        if replace_where:
            w = w.option("replaceWhere", replace_where)
        if partition_by:
            w = w.partitionBy(*partition_by)
        if self.mode == "unity_catalog":
            w.saveAsTable(self.ident(layer, name))
        else:
            w.save(self.path(layer, name))

    def delta(self, layer: str, name: str) -> DeltaTable:
        if self.mode == "unity_catalog":
            return DeltaTable.forName(self.spark, self.ident(layer, name))
        return DeltaTable.forPath(self.spark, self.path(layer, name))

    def version(self, layer: str, name: str) -> int | None:
        if not self.exists(layer, name):
            return None
        return int(self.delta(layer, name).history(1).select("version").first()[0])

    def history(self, layer: str, name: str, limit: int | None = None) -> DataFrame:
        h = self.delta(layer, name).history(limit) if limit else self.delta(layer, name).history()
        return h.select("version", "timestamp", "operation", "operationParameters", "operationMetrics")

    def count(self, layer: str, name: str) -> int:
        return self.read(layer, name).count() if self.exists(layer, name) else 0

    def merge_insert_only(self, df: DataFrame, layer: str, name: str, keys: list[str]) -> int:
        """Insert rows whose key is absent. Returns #rows inserted (0 on a pure replay)."""
        if not self.exists(layer, name):
            self.write(df, layer, name, "overwrite")
            return df.count()
        before = self.count(layer, name)
        cond = " AND ".join(f"t.{k} <=> s.{k}" for k in keys)
        self.delta(layer, name).alias("t").merge(df.alias("s"), cond).whenNotMatchedInsertAll().execute()
        return self.count(layer, name) - before

    # ---- ops tables (append-only audit) -------------------------------
    def append_ops(self, name: str, rows: list[dict], schema: T.StructType) -> None:
        df = self.spark.createDataFrame([tuple(r.get(f.name) for f in schema.fields) for r in rows], schema)
        self.write(df, OPS_LAYER, name, "append")

    def read_ops(self, name: str) -> DataFrame | None:
        return self.read(OPS_LAYER, name) if self.exists(OPS_LAYER, name) else None


S = T.StringType()
L = T.LongType()
TS = T.TimestampType()
D = T.DateType()

BATCH_LOG = T.StructType([
    T.StructField("batch_id", S), T.StructField("layer", S), T.StructField("run_id", S),
    T.StructField("status", S), T.StructField("detail", S), T.StructField("batch_date", D),
    T.StructField("rows_in", L), T.StructField("rows_out", L), T.StructField("started_at", TS),
    T.StructField("finished_at", TS),
])
CHANGE_LOG = T.StructType([
    T.StructField("change_id", S), T.StructField("run_id", S), T.StructField("batch_id", S),
    T.StructField("source_table", S), T.StructField("min_date", D), T.StructField("max_date", D),
    T.StructField("rows_changed", L), T.StructField("source_version", L), T.StructField("logged_at", TS),
])
LINEAGE = T.StructType([
    T.StructField("run_id", S), T.StructField("layer", S), T.StructField("target", S),
    T.StructField("sources", S), T.StructField("source_versions", S), T.StructField("target_version", L),
    T.StructField("rows_written", L), T.StructField("logged_at", TS),
])
RECON = T.StructType([
    T.StructField("run_id", S), T.StructField("batch_id", S), T.StructField("run_type", S),
    T.StructField("table_name", S), T.StructField("category", S), T.StructField("row_count", L), T.StructField("logged_at", TS),
])
INGESTION_LOG = T.StructType([
    T.StructField("run_id", S), T.StructField("batch_id", S), T.StructField("table_name", S),
    T.StructField("source_file", S), T.StructField("file_sha256", S), T.StructField("rows_read", L),
    T.StructField("rows_inserted", L), T.StructField("status", S), T.StructField("detail", S),
    T.StructField("logged_at", TS),
])
DQ_RESULTS = T.StructType([
    T.StructField("run_id", S), T.StructField("batch_id", S), T.StructField("run_type", S),
    T.StructField("check_name", S), T.StructField("scope", S), T.StructField("status", S),
    T.StructField("observed", T.DoubleType()), T.StructField("threshold", S), T.StructField("detail", S),
    T.StructField("logged_at", TS),
])
GOLD_CONSUMED = T.StructType([
    T.StructField("run_id", S), T.StructField("change_id", S), T.StructField("consumed_at", TS),
])


def log_batch(lh: Lakehouse, **kw) -> None:
    lh.append_ops("batch_log", [kw], BATCH_LOG)


def log_lineage(lh: Lakehouse, run_id: str, layer: str, target: str, sources: dict[str, int | None],
                target_version: int | None, rows_written: int) -> None:
    lh.append_ops("lineage", [dict(
        run_id=run_id, layer=layer, target=target, sources=",".join(sources),
        source_versions=json.dumps(sources), target_version=target_version,
        rows_written=int(rows_written), logged_at=utcnow())], LINEAGE)


def business_fingerprint(df: DataFrame, cols: list[str] | None = None) -> tuple[int, int]:
    """Order-independent (row_count, checksum) over business columns (audit columns excluded)."""
    cols = cols or [c for c in df.columns if not c.startswith("_")]
    exprs = []
    for f in df.select(*cols).schema.fields:
        c = F.col(f.name)
        exprs.append(F.round(c, 6) if isinstance(f.dataType, T.DoubleType) else c)
    r = df.agg(F.count(F.lit(1)).alias("n"), F.sum(F.xxhash64(*exprs)).alias("h")).first()
    return int(r["n"]), int(r["h"] or 0)
