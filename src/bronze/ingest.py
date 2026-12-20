"""BRONZE: raw, append-only Delta ingestion with full provenance.

Every bronze row keeps the ORIGINAL source columns (as strings, no casting) plus
  _batch_id, _source_file, _ingested_at, _source_record_hash, _dup_ordinal, _row_key.
Replay safety: rows are inserted with MERGE ... WHEN NOT MATCHED on _row_key, so ingesting the same
batch again can never create duplicate bronze rows, while genuine duplicate source rows (identical content,
different line) are preserved through _dup_ordinal.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common.lakehouse import INGESTION_LOG, Lakehouse, log_batch, log_lineage, utcnow

SOURCE_TABLES: dict[str, list[str]] = {
    "sales_transactions": ["txn_id", "store_id", "product_id", "txn_ts", "quantity", "unit_price", "revision"],
    "products": ["product_id", "dept_id", "category_id", "base_price"],
    "stores": ["store_id", "state_id", "region", "store_size_sqm", "store_format"],
    "calendar": ["date", "weekday", "dow", "month", "day_of_month", "is_weekend", "event_name", "event_type"],
    "prices": ["store_id", "product_id", "effective_date", "price"],
    "promotions": ["promo_id", "product_id", "start_date", "end_date", "discount_pct", "announced_date"],
    "inventory_snapshots": ["snapshot_date", "store_id", "product_id", "on_hand"],
}
META_COLS = ["_batch_id", "_source_file", "_ingested_at", "_source_record_hash", "_dup_ordinal", "_row_key"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def list_batches(raw_dir: str) -> list[str]:
    root = Path(raw_dir)
    return sorted(d.name for d in root.iterdir() if d.is_dir() and (d / "_manifest.json").exists()) if root.exists() else []


def _already_ingested(lh: Lakehouse, batch_id: str) -> dict | None:
    log = lh.read_ops("batch_log")
    if log is None:
        return None
    r = (log.filter((F.col("layer") == "bronze") & (F.col("batch_id") == batch_id) & (F.col("status") == "INGESTED"))
         .orderBy(F.col("finished_at").desc()).limit(1).collect())
    return json.loads(r[0]["detail"]) if r else None


def ingest_batch(spark, lh: Lakehouse, cfg, batch_id: str, run_id: str, force: bool = False) -> dict:
    t0 = utcnow()
    bdir = Path(cfg["paths"]["raw_dir"]) / batch_id
    manifest = json.loads((bdir / "_manifest.json").read_text())
    manifest_sha = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()
    prior = _already_ingested(lh, batch_id)
    result = {"batch_id": batch_id, "status": None, "tables": {}, "schema_warnings": []}
    batch_date = manifest["batch_date"]

    def _bl(status, detail, rows_in=0, rows_out=0):
        log_batch(lh, batch_id=batch_id, layer="bronze", run_id=run_id, status=status, detail=detail,
                  batch_date=__import__("datetime").date.fromisoformat(batch_date), rows_in=rows_in,
                  rows_out=rows_out, started_at=t0, finished_at=utcnow())

    if prior is not None:
        if prior.get("manifest_sha") != manifest_sha:
            _bl("FAILED", json.dumps({"reason": "BATCH_CONTENT_CHANGED", "manifest_sha": manifest_sha}))
            raise RuntimeError(f"{batch_id}: batch content changed since first ingestion (immutable batches)")
        if not force:
            _bl("SKIPPED_ALREADY_INGESTED", json.dumps({"manifest_sha": manifest_sha}))
            lh.append_ops("ingestion_log", [dict(run_id=run_id, batch_id=batch_id, table_name="*", source_file="*",
                                                 file_sha256=manifest_sha, rows_read=0, rows_inserted=0,
                                                 status="SKIPPED_ALREADY_INGESTED", detail="", logged_at=utcnow())],
                          INGESTION_LOG)
            result["status"] = "SKIPPED_ALREADY_INGESTED"
            return result

    total_read = total_ins = 0
    try:
        for tname, cols in SOURCE_TABLES.items():
            fname = f"{tname}.csv"
            fpath = bdir / fname
            if not fpath.exists():
                if fname in manifest["files"]:   # declared but absent = incomplete delivery, never a silent skip
                    raise RuntimeError(f"{batch_id}/{fname}: MISSING_FILE declared in manifest but not delivered")
                continue
            fsha = sha256_file(fpath)
            if manifest["files"][fname]["sha256"] != fsha:
                raise RuntimeError(f"{batch_id}/{fname}: checksum mismatch vs manifest (corrupt or modified file)")
            df = spark.read.option("header", True).option("inferSchema", False).option("mode", "PERMISSIVE").csv(str(fpath))
            missing = [c for c in cols if c not in df.columns]
            extra = [c for c in df.columns if c not in cols]
            if missing:
                raise RuntimeError(f"{batch_id}/{fname}: SCHEMA_MISMATCH missing columns {missing}")
            if extra:
                result["schema_warnings"].append({"file": fname, "extra_columns": extra})
            df = df.select(*cols)
            src = f"{batch_id}/{fname}"
            rec_hash = F.sha2(F.concat_ws("\u241f", *[F.coalesce(F.col(c), F.lit("\u2205")) for c in cols]), 256)
            df = (df.withColumn("_batch_id", F.lit(batch_id)).withColumn("_source_file", F.lit(src))
                  .withColumn("_ingested_at", F.lit(t0).cast("timestamp")).withColumn("_source_record_hash", rec_hash))
            w = Window.partitionBy("_source_file", "_source_record_hash").orderBy(F.lit(1))
            df = df.withColumn("_dup_ordinal", F.row_number().over(w).cast("int"))
            df = df.withColumn("_row_key", F.sha2(F.concat_ws("|", "_batch_id", "_source_file", "_source_record_hash",
                                                              F.col("_dup_ordinal").cast("string")), 256))
            df = df.select(*cols, *META_COLS)
            n_read = df.count()
            ins = lh.merge_insert_only(df, "bronze", tname, ["_row_key"])
            status = "INSERTED" if ins else "NOOP_REPLAY"
            lh.append_ops("ingestion_log", [dict(run_id=run_id, batch_id=batch_id, table_name=tname, source_file=src,
                                                 file_sha256=fsha, rows_read=n_read, rows_inserted=ins, status=status,
                                                 detail=json.dumps(result["schema_warnings"]) if extra else "",
                                                 logged_at=utcnow())], INGESTION_LOG)
            log_lineage(lh, run_id, "bronze", f"bronze.{tname}", {src: None}, lh.version("bronze", tname), ins)
            result["tables"][tname] = {"rows_read": n_read, "rows_inserted": ins, "status": status}
            total_read += n_read
            total_ins += ins
    except Exception as e:  # pipeline failure is recorded, never swallowed
        _bl("FAILED", json.dumps({"reason": str(e)[:500], "manifest_sha": manifest_sha}), total_read, total_ins)
        raise
    status = "INGESTED" if prior is None else "REPLAY_NOOP" if total_ins == 0 else "REPLAY_INSERTED"
    detail = json.dumps({"manifest_sha": manifest_sha, "schema_warnings": result["schema_warnings"]})
    if prior is None:
        _bl("INGESTED", detail, total_read, total_ins)
    else:  # forced replay: keep the original INGESTED marker, add an audit row
        _bl(status, detail, total_read, total_ins)
    result.update(status=status, rows_read=total_read, rows_inserted=total_ins)
    return result
