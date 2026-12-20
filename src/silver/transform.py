"""SILVER: schema enforcement, validation, quarantine, dedup, late/corrected record handling via Delta MERGE.

Every bronze input row of a batch lands in EXACTLY ONE reconciliation category (see CATEGORIES), which is
verified (sum of categories == bronze rows of the batch) and persisted in ops.reconciliation.
"""
from __future__ import annotations

import json
from datetime import date

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from src.bronze.ingest import SOURCE_TABLES
from src.common.lakehouse import (
    CHANGE_LOG,
    RECON,
    Lakehouse,
    business_fingerprint,
    log_batch,
    log_lineage,
    utcnow,
)

SALES_BUSINESS_COLS = ["txn_id", "store_id", "product_id", "txn_ts", "quantity", "unit_price", "price_imputed", "revision"]
CATEGORIES = ["ACCEPTED_NEW", "ACCEPTED_CORRECTION", "DUPLICATE_IN_BATCH", "SUPERSEDED_IN_BATCH", "DUPLICATE_REPLAY",
              "STALE_REVISION", "QUARANTINED_MISSING_REQUIRED_FIELD", "QUARANTINED_MISSING_TIMESTAMP",
              "QUARANTINED_INVALID_TIMESTAMP_RANGE", "QUARANTINED_INVALID_STORE", "QUARANTINED_INVALID_PRODUCT",
              "QUARANTINED_NEGATIVE_QUANTITY", "QUARANTINED_OUTLIER_QUANTITY", "QUARANTINED_UNRESOLVABLE_PRICE",
              "QUARANTINED_TOO_LATE"]


def _blank_null(c: str):
    return F.expr(f"nullif(trim(`{c}`), '')")


def _try(c: str, typ: str):
    return F.expr(f"try_cast(nullif(trim(`{c}`), '') as {typ})")


def _bronze_batch(lh: Lakehouse, table: str, batch_id: str) -> DataFrame:
    return lh.read("bronze", table).filter(F.col("_batch_id") == batch_id)


# ---------------------------------------------------------------------------------------------
# dimension-like tables
# ---------------------------------------------------------------------------------------------
DIM_SPECS = {
    "stores": dict(key=["store_id"], casts={"store_id": "string", "state_id": "string", "region": "string",
                                            "store_size_sqm": "int", "store_format": "string"},
                   required=["store_id", "state_id"], rules=[], refs={}),
    "products": dict(key=["product_id"], casts={"product_id": "string", "dept_id": "string", "category_id": "string",
                                                "base_price": "double"},
                     required=["product_id", "dept_id", "category_id", "base_price"],
                     rules=[("INVALID_VALUE", "base_price <= 0")], refs={}),
    "calendar": dict(key=["date"], casts={"date": "date", "weekday": "string", "dow": "int", "month": "int",
                                          "day_of_month": "int", "is_weekend": "int", "event_name": "string",
                                          "event_type": "string"},
                     required=["date", "dow"], rules=[("INVALID_VALUE", "dow < 1 or dow > 7")], refs={}),
    "prices": dict(key=["store_id", "product_id", "effective_date"],
                   casts={"store_id": "string", "product_id": "string", "effective_date": "date", "price": "double"},
                   required=["store_id", "product_id", "effective_date", "price"],
                   rules=[("INVALID_VALUE", "price <= 0")], refs={"store_id": "stores", "product_id": "products"}),
    "promotions": dict(key=["promo_id"], casts={"promo_id": "string", "product_id": "string", "start_date": "date",
                                                "end_date": "date", "discount_pct": "double", "announced_date": "date"},
                       required=["promo_id", "product_id", "start_date", "end_date", "discount_pct", "announced_date"],
                       rules=[("INVALID_VALUE", "discount_pct <= 0 or discount_pct >= 1 or end_date < start_date "
                                                "or announced_date > start_date")],
                       refs={"product_id": "products"}),
    "inventory_snapshots": dict(key=["snapshot_date", "store_id", "product_id"],
                                casts={"snapshot_date": "date", "store_id": "string", "product_id": "string",
                                       "on_hand": "int"},
                                required=["snapshot_date", "store_id", "product_id", "on_hand"],
                                rules=[("INVALID_VALUE", "on_hand < 0")],
                                refs={"store_id": "stores", "product_id": "products"}),
}


def _create_empty_silver(spark, lh: Lakehouse, table: str) -> None:
    from pyspark.sql import types as T

    tmap = {"string": T.StringType(), "int": T.IntegerType(), "double": T.DoubleType(), "date": T.DateType()}
    schema = T.StructType([T.StructField(c, tmap[t], True) for c, t in DIM_SPECS[table]["casts"].items()])
    lh.write(spark.createDataFrame([], schema), "silver", table, "overwrite")


def process_dimension(spark, lh: Lakehouse, cfg, table: str, batch_id: str, run_id: str, run_type: str) -> dict:
    spec = DIM_SPECS[table]
    b = _bronze_batch(lh, table, batch_id)
    n_in = b.count()
    cols = list(spec["casts"])
    typed = b.select(*[(_blank_null(c) if t == "string" else _try(c, t)).alias(c) for c, t in spec["casts"].items()],
                     F.to_json(F.struct(*[F.col(c).alias(c) for c in SOURCE_TABLES[table]])).alias("_payload"),
                     "_row_key", "_ingested_at", "_batch_id")
    # raw-blank-but-required handled by null test; unparseable value also becomes null -> same reason
    reason = F.lit(None).cast("string")
    for ref_col, ref_tbl in spec["refs"].items():
        ref_keys = lh.read("silver", ref_tbl).select(F.col(ref_col).alias("_rk")).distinct()
        typed = typed.join(F.broadcast(ref_keys), typed[ref_col] == F.col("_rk"), "left") \
            .withColumn(f"_ref_{ref_col}", F.col("_rk").isNotNull()).drop("_rk")
    req_null = " or ".join(f"{c} is null" for c in spec["required"])
    chain = F.when(F.expr(req_null), "MISSING_REQUIRED_FIELD")
    for r, cond in spec["rules"]:
        chain = chain.when(F.expr(cond), r)
    for ref_col, _ref_tbl in spec["refs"].items():
        chain = chain.when(~F.col(f"_ref_{ref_col}"), "INVALID_REFERENCE_" + ref_col.upper())
    typed = typed.withColumn("_reason", chain.otherwise(reason))
    valid = typed.filter(F.col("_reason").isNull())
    w = Window.partitionBy(*spec["key"]).orderBy(F.col("_ingested_at").desc(), F.col("_row_key"))
    valid = valid.withColumn("_rn", F.row_number().over(w))
    src = valid.filter("_rn = 1").select(*cols)
    dup_n = valid.filter("_rn > 1").count()
    quarantined = typed.filter(F.col("_reason").isNotNull())
    q_counts = {r["_reason"]: r["n"] for r in quarantined.groupBy("_reason").agg(F.count("*").alias("n")).collect()}

    existed = lh.exists("silver", table)
    cat = {"ACCEPTED_NEW": 0, "ACCEPTED_UPDATE": 0, "UNCHANGED_REPLAY": 0, "DUPLICATE_IN_BATCH": dup_n}
    for k, v in q_counts.items():
        cat[f"QUARANTINED_{k}"] = v
    if not existed:
        cat["ACCEPTED_NEW"] = src.count()
        lh.write(src, "silver", table, "overwrite")
        changed_rows = cat["ACCEPTED_NEW"]
    else:
        tgt = lh.read("silver", table)
        key_cond = " AND ".join(f"t.{k} <=> s.{k}" for k in spec["key"])
        j = src.alias("s").join(tgt.alias("t"), [F.col(f"s.{k}") == F.col(f"t.{k}") for k in spec["key"]], "left")
        non_key = [c for c in cols if c not in spec["key"]]
        diff = " OR ".join(f"NOT (t.{c} <=> s.{c})" for c in non_key) if non_key else "false"
        cls = j.select(F.when(F.col(f"t.{spec['key'][0]}").isNull(), "ACCEPTED_NEW")
                       .when(F.expr(diff), "ACCEPTED_UPDATE").otherwise("UNCHANGED_REPLAY").alias("c"))
        for r in cls.groupBy("c").agg(F.count("*").alias("n")).collect():
            cat[r["c"]] = r["n"]
        changed_rows = cat["ACCEPTED_NEW"] + cat["ACCEPTED_UPDATE"]
        if changed_rows:
            (lh.delta("silver", table).alias("t").merge(src.alias("s"), key_cond)
             .whenMatchedUpdateAll(condition=diff).whenNotMatchedInsertAll().execute())
    if q_counts:
        q = quarantined.select(F.lit(table).alias("table_name"), "_reason", "_batch_id", "_payload", "_row_key",
                               F.lit(utcnow()).cast("timestamp").alias("quarantined_at"))
        lh.merge_insert_only(q, "silver", "quarantine_dimensions", ["_row_key"])
    assert sum(cat.values()) == n_in, (table, cat, n_in)
    v = lh.version("silver", table)
    log_lineage(lh, run_id, "silver", f"silver.{table}", {f"bronze.{table}": lh.version("bronze", table)}, v, changed_rows)
    _log_recon(lh, run_id, batch_id, run_type, table, cat)
    if changed_rows and table in ("prices", "promotions", "inventory_snapshots"):
        dcol = {"prices": "effective_date", "promotions": "start_date", "inventory_snapshots": "snapshot_date"}[table]
        # conservative: any change to these tables may alter gold from the earliest date in the batch
        mm = src.agg(F.min(dcol).alias("a"), F.max(dcol).alias("b")).first()
        mind = mm["a"]
        if table == "promotions":  # known-ahead promo features look back from announced_date
            mind = src.agg(F.min("announced_date")).first()[0]
        lh.append_ops("change_log", [dict(change_id=f"{run_id}:{batch_id}:{table}", run_id=run_id, batch_id=batch_id,
                                          source_table=table, min_date=mind, max_date=mm["b"],
                                          rows_changed=changed_rows, source_version=v, logged_at=utcnow())], CHANGE_LOG)
    if cat.get("ACCEPTED_UPDATE", 0) and table in ("stores", "products", "calendar"):
        # attributes of existing keys changed: they are joined into every historical feature/report row, and there is
        # no narrower effective-date range, so invalidate full history (gold clamps this to the series start)
        lh.append_ops("change_log", [dict(change_id=f"{run_id}:{batch_id}:{table}", run_id=run_id, batch_id=batch_id,
                                          source_table=table, min_date=date(1900, 1, 1), max_date=date(1900, 1, 1),
                                          rows_changed=cat["ACCEPTED_UPDATE"], source_version=v, logged_at=utcnow())], CHANGE_LOG)
    return {"table": table, "input_rows": n_in, "categories": cat}


def _log_recon(lh, run_id, batch_id, run_type, table, cat: dict) -> None:
    lh.append_ops("reconciliation", [dict(run_id=run_id, batch_id=batch_id, run_type=run_type, table_name=table,
                                          category=k, row_count=int(v), logged_at=utcnow()) for k, v in cat.items()], RECON)


# ---------------------------------------------------------------------------------------------
# sales transactions
# ---------------------------------------------------------------------------------------------
def _batch_date(lh: Lakehouse, batch_id: str) -> date:
    r = (lh.read_ops("batch_log").filter((F.col("layer") == "bronze") & (F.col("batch_id") == batch_id)
                                          & (F.col("status") == "INGESTED")).select("batch_date").first())
    return r[0]


def classify_sales(spark, lh: Lakehouse, cfg, batch_id: str) -> DataFrame:
    sc = cfg["silver"]
    b = _bronze_batch(lh, "sales_transactions", batch_id)
    bdate = _batch_date(lh, batch_id)
    t = b.select(
        _blank_null("txn_id").alias("txn_id"), _blank_null("store_id").alias("store_id"),
        _blank_null("product_id").alias("product_id"), _blank_null("txn_ts").alias("ts_raw"),
        _try("txn_ts", "timestamp").alias("txn_ts"), _try("quantity", "int").alias("quantity"),
        _try("unit_price", "double").alias("unit_price"), _try("revision", "int").alias("revision"),
        "_row_key", "_source_record_hash", "_ingested_at", "_batch_id")
    t = t.withColumn("txn_date", F.to_date("txn_ts"))
    stores = lh.read("silver", "stores").select(F.col("store_id").alias("_s"), F.lit(True).alias("_s_ok"))
    prods = lh.read("silver", "products").select(F.col("product_id").alias("_p"), F.lit(True).alias("_p_ok"))
    t = (t.join(F.broadcast(stores), t.store_id == F.col("_s"), "left").join(F.broadcast(prods), t.product_id == F.col("_p"), "left"))
    # price as-of lookup for rows with missing price
    prices = lh.read("silver", "prices").select(F.col("store_id").alias("_ps"), F.col("product_id").alias("_pp"),
                                                 F.col("effective_date").alias("_pe"), F.col("price").alias("_pv"))
    need = t.filter(F.col("unit_price").isNull() & F.col("txn_date").isNotNull()).select("_row_key", "store_id", "product_id", "txn_date")
    lk = (need.join(prices, (need.store_id == F.col("_ps")) & (need.product_id == F.col("_pp")) & (F.col("_pe") <= need.txn_date))
          .withColumn("_rn", F.row_number().over(Window.partitionBy("_row_key").orderBy(F.col("_pe").desc())))
          .filter("_rn = 1").select(F.col("_row_key").alias("_lk"), F.col("_pv").alias("_shelf")))
    t = t.join(lk, t._row_key == F.col("_lk"), "left")
    t = t.withColumn("price_imputed", F.col("unit_price").isNull() & F.col("_shelf").isNotNull())
    t = t.withColumn("unit_price", F.coalesce("unit_price", "_shelf"))
    reason = (F.when(F.col("txn_id").isNull() | F.col("store_id").isNull() | F.col("product_id").isNull()
                     | F.col("quantity").isNull() | F.col("revision").isNull(), "MISSING_REQUIRED_FIELD")
              .when(F.col("ts_raw").isNull(), "MISSING_TIMESTAMP")
              .when(F.col("txn_ts").isNull() | (F.col("txn_date") < F.lit(sc["valid_date_min"]).cast("date"))
                    | (F.col("txn_date") > F.lit(bdate).cast("date")), "INVALID_TIMESTAMP_RANGE")
              .when(F.col("_s_ok").isNull(), "INVALID_STORE")
              .when(F.col("_p_ok").isNull(), "INVALID_PRODUCT")
              .when(F.col("quantity") < 0, "NEGATIVE_QUANTITY")
              .when(F.col("quantity") > int(sc["max_quantity"]), "OUTLIER_QUANTITY")
              .when(F.col("unit_price").isNull(), "UNRESOLVABLE_PRICE"))
    t = t.withColumn("_reason", reason)
    valid = t.filter(F.col("_reason").isNull())
    w = Window.partitionBy("txn_id").orderBy(F.col("revision").desc(), F.col("_source_record_hash"), F.col("_row_key"))
    valid = (valid.withColumn("_rn", F.row_number().over(w))
             .withColumn("_top_rev", F.max("revision").over(Window.partitionBy("txn_id"))))
    top = valid.filter("_rn = 1")
    non_top = (valid.filter("_rn > 1").withColumn(
        "_category", F.when(F.col("revision") == F.col("_top_rev"), "DUPLICATE_IN_BATCH").otherwise("SUPERSEDED_IN_BATCH")))
    silver = (lh.read("silver", "sales_transactions") if lh.exists("silver", "sales_transactions") else None)
    wm = silver.agg(F.max("txn_date")).first()[0] if silver is not None else None
    if silver is not None:
        s = silver.select(F.col("txn_id").alias("_sid"), F.col("revision").alias("old_revision"),
                          F.col("quantity").alias("old_quantity"), F.col("unit_price").alias("old_unit_price"),
                          F.col("txn_date").alias("old_txn_date"))
        top = top.join(s, top.txn_id == F.col("_sid"), "left")
    else:
        top = (top.withColumn("_sid", F.lit(None).cast("string")).withColumn("old_revision", F.lit(None).cast("int"))
               .withColumn("old_quantity", F.lit(None).cast("int")).withColumn("old_unit_price", F.lit(None).cast("double"))
               .withColumn("old_txn_date", F.lit(None).cast("date")))
    lateness = F.lit(0) if wm is None else F.greatest(F.datediff(F.lit(wm).cast("date"), F.col("txn_date")), F.lit(0))
    top = top.withColumn("lateness_days", lateness.cast("int"))
    top = top.withColumn("_category",
                         F.when(F.col("_sid").isNull() & (F.col("lateness_days") > int(sc["max_lateness_days"])), "QUARANTINED_TOO_LATE")
                         .when(F.col("_sid").isNull(), "ACCEPTED_NEW")
                         .when(F.col("old_revision") == F.col("revision"), "DUPLICATE_REPLAY")
                         .when(F.col("old_revision") < F.col("revision"), "ACCEPTED_CORRECTION")
                         .otherwise("STALE_REVISION"))
    top = top.withColumn("is_late", F.col("lateness_days") > 0)
    cols = ["_row_key", "_source_record_hash", "_ingested_at", "_batch_id", "txn_id", "store_id", "product_id", "txn_ts", "txn_date",
            "quantity", "unit_price", "price_imputed", "revision", "ts_raw", "_reason"]
    q = t.filter(F.col("_reason").isNotNull()).select(*cols).withColumn("_category", F.concat(F.lit("QUARANTINED_"), F.col("_reason")))
    q = q.withColumn("old_revision", F.lit(None).cast("int")).withColumn("old_quantity", F.lit(None).cast("int")) \
        .withColumn("old_unit_price", F.lit(None).cast("double")).withColumn("lateness_days", F.lit(None).cast("int")) \
        .withColumn("is_late", F.lit(None).cast("boolean")).withColumn("old_txn_date", F.lit(None).cast("date"))
    final_cols = cols + ["_category", "old_revision", "old_quantity", "old_unit_price", "old_txn_date", "lateness_days", "is_late"]
    nt = non_top.select(*cols, "_category").withColumn("old_revision", F.lit(None).cast("int")) \
        .withColumn("old_quantity", F.lit(None).cast("int")).withColumn("old_unit_price", F.lit(None).cast("double")) \
        .withColumn("old_txn_date", F.lit(None).cast("date")) \
        .withColumn("lateness_days", F.lit(None).cast("int")).withColumn("is_late", F.lit(None).cast("boolean"))
    out = q.select(*final_cols).unionByName(nt.select(*final_cols)).unionByName(top.select(*final_cols))
    return out.withColumn("_prior_watermark", F.lit(wm).cast("date"))


def process_sales(spark, lh: Lakehouse, cfg, batch_id: str, run_id: str, run_type: str) -> dict:
    t0 = utcnow()
    n_in = _bronze_batch(lh, "sales_transactions", batch_id).count()
    cls = classify_sales(spark, lh, cfg, batch_id)
    stg = "stg_sales_classified"
    lh.write(cls, "ops", stg, "overwrite")          # materialise classification BEFORE touching silver
    st = lh.read("ops", stg)
    cat = {r["_category"]: r["n"] for r in st.groupBy("_category").agg(F.count("*").alias("n")).collect()}
    cat = {k: int(cat.get(k, 0)) for k in CATEGORIES} | {k: int(v) for k, v in cat.items() if k not in CATEGORIES}
    assert sum(cat.values()) == n_in, f"reconciliation imbalance {sum(cat.values())} != {n_in}: {cat}"
    prior_wm = st.select("_prior_watermark").first()[0]
    pre_version = lh.version("silver", "sales_transactions")
    moves = st.filter(F.col("_category").isin("ACCEPTED_NEW", "ACCEPTED_CORRECTION"))
    now = utcnow()
    src = moves.select("txn_id", "store_id", "product_id", "txn_ts", "txn_date", "quantity", "unit_price", "price_imputed",
                       "revision", "is_late", "lateness_days", F.col("_batch_id").alias("first_batch_id"),
                       F.col("_batch_id").alias("last_batch_id"), F.col("_ingested_at").alias("first_ingested_at"),
                       F.lit(now).cast("timestamp").alias("last_updated_at"))
    changed = cat["ACCEPTED_NEW"] + cat["ACCEPTED_CORRECTION"]
    if changed:
        if not lh.exists("silver", "sales_transactions"):
            lh.write(src, "silver", "sales_transactions", "overwrite")
        else:
            upd = {c: f"s.{c}" for c in ["store_id", "product_id", "txn_ts", "txn_date", "quantity", "unit_price",
                                         "price_imputed", "revision", "lateness_days", "last_batch_id", "last_updated_at"]}
            (lh.delta("silver", "sales_transactions").alias("t").merge(src.alias("s"), "t.txn_id = s.txn_id")
             .whenMatchedUpdate(condition="s.revision > t.revision", set=upd)
             .whenNotMatchedInsertAll().execute())
    # quarantine (idempotent on _row_key) + corrections audit
    qdf = st.filter(F.col("_category").startswith("QUARANTINED_")).select(
        "_row_key", F.col("_batch_id").alias("batch_id"), F.col("_category").alias("reason"), "txn_id", "store_id",
        "product_id", F.col("ts_raw").alias("txn_ts_raw"), "quantity", "unit_price", "revision", "txn_date",
        F.lit(now).cast("timestamp").alias("quarantined_at"))
    q_ins = lh.merge_insert_only(qdf, "silver", "quarantine_sales", ["_row_key"]) if qdf.take(1) else 0
    corr = st.filter(F.col("_category") == "ACCEPTED_CORRECTION").select(
        "txn_id", F.col("old_revision"), F.col("revision").alias("new_revision"), "old_quantity",
        F.col("quantity").alias("new_quantity"), "old_unit_price", F.col("unit_price").alias("new_unit_price"),
        F.col("_batch_id").alias("batch_id"), F.lit(run_id).alias("run_id"), F.lit(now).cast("timestamp").alias("corrected_at"))
    if cat["ACCEPTED_CORRECTION"]:
        lh.write(corr, "silver", "sales_corrections_audit", "append")
    v = lh.version("silver", "sales_transactions")
    if changed:
        mm = src.agg(F.min("txn_date"), F.max("txn_date")).first()
        # a correction can MOVE a transaction to another day: the day it left is affected too
        od = moves.filter(F.col("_category") == "ACCEPTED_CORRECTION").agg(F.min("old_txn_date"), F.max("old_txn_date")).first()
        lo = min(d for d in (mm[0], od[0]) if d is not None)
        hi = max(d for d in (mm[1], od[1]) if d is not None)
        lh.append_ops("change_log", [dict(change_id=f"{run_id}:{batch_id}:sales_transactions", run_id=run_id, batch_id=batch_id,
                                          source_table="sales_transactions", min_date=lo, max_date=hi,
                                          rows_changed=changed, source_version=v, logged_at=utcnow())], CHANGE_LOG)
    _log_recon(lh, run_id, batch_id, run_type, "sales_transactions", cat)
    log_lineage(lh, run_id, "silver", "silver.sales_transactions", {"bronze.sales_transactions": lh.version("bronze", "sales_transactions"),
                                                                    "silver.stores": lh.version("silver", "stores"),
                                                                    "silver.products": lh.version("silver", "products"),
                                                                    "silver.prices": lh.version("silver", "prices")}, v, changed)
    return {"batch_id": batch_id, "run_type": run_type, "input_rows": n_in, "categories": cat, "silver_version_before": pre_version,
            "silver_version_after": v, "prior_watermark": str(prior_wm), "quarantine_rows_inserted": q_ins,
            "started_at": t0, "finished_at": utcnow()}


# ---------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------
DIM_ORDER = ["stores", "products", "calendar", "prices", "promotions", "inventory_snapshots"]


def silver_processed(lh: Lakehouse, batch_id: str) -> bool:
    log = lh.read_ops("batch_log")
    if log is None:
        return False
    return log.filter((F.col("layer") == "silver") & (F.col("batch_id") == batch_id) & (F.col("status") == "PROCESSED")).count() > 0


def process_batch(spark, lh: Lakehouse, cfg, batch_id: str, run_id: str, run_type: str = "INITIAL") -> dict:
    t0 = utcnow()
    bd = _batch_date(lh, batch_id)
    res = {"batch_id": batch_id, "run_type": run_type, "dimensions": {}}
    try:
        for t in DIM_ORDER:
            if lh.exists("bronze", t) and _bronze_batch(lh, t, batch_id).take(1):
                res["dimensions"][t] = process_dimension(spark, lh, cfg, t, batch_id, run_id, run_type)
            elif not lh.exists("silver", t):
                # the source legitimately delivered an empty table (e.g. M5 has no promotions/inventory): keep downstream
                # joins well-typed by materialising an empty silver table with the declared schema
                _create_empty_silver(spark, lh, t)
                res["dimensions"][t] = {"table": t, "input_rows": 0, "categories": {}, "note": "empty source"}
        res["sales"] = process_sales(spark, lh, cfg, batch_id, run_id, run_type)
    except Exception as e:
        log_batch(lh, batch_id=batch_id, layer="silver", run_id=run_id, status="FAILED", detail=str(e)[:500],
                  batch_date=bd, rows_in=0, rows_out=0, started_at=t0, finished_at=utcnow())
        raise
    s = res["sales"]
    log_batch(lh, batch_id=batch_id, layer="silver", run_id=run_id, status="PROCESSED" if run_type == "INITIAL" else "REPLAYED",
              detail=json.dumps(s["categories"]), batch_date=bd, rows_in=s["input_rows"],
              rows_out=s["categories"]["ACCEPTED_NEW"] + s["categories"]["ACCEPTED_CORRECTION"], started_at=t0, finished_at=utcnow())
    return res


def run_silver(spark, lh: Lakehouse, cfg, batches: list[str], run_id: str, reprocess: bool = False) -> list[dict]:
    out = []
    for b in batches:
        if silver_processed(lh, b) and not reprocess:
            out.append({"batch_id": b, "skipped": True})
            continue
        out.append(process_batch(spark, lh, cfg, b, run_id, "REPLAY" if reprocess else "INITIAL"))
    return out


def silver_sales_fingerprint(lh: Lakehouse, version: int | None = None):
    return business_fingerprint(lh.read("silver", "sales_transactions", version), SALES_BUSINESS_COLS)
