"""GOLD: dense daily demand, price/promo/inventory dailies, point-in-time feature table, labels, BI reports.

Incremental logic: silver writes ops.change_log entries (min affected event date); gold consumes the unconsumed ones
and recomputes ONLY event dates >= the earliest affected date (replaceWhere), including the look-back context
needed by lag / rolling windows. build_gold(mode="full") recomputes everything and must produce the same business
output (verified by tests and by the experiment).
"""
from __future__ import annotations

import time
from datetime import timedelta

from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common.lakehouse import GOLD_CONSUMED, Lakehouse, business_fingerprint, log_lineage, utcnow
from src.features.sql_builder import build_features_sql, build_labels_sql

GOLD_TABLES = ["daily_sales", "inventory_daily", "price_daily", "promo_daily", "features_daily", "training_labels"]


def _pending_changes(lh: Lakehouse):
    cl = lh.read_ops("change_log")
    if cl is None:
        return None
    done = lh.read_ops("gold_consumed")
    if done is not None:
        cl = cl.join(done.select("change_id"), "change_id", "left_anti")
    return cl


def _write_window(lh: Lakehouse, df, name: str, datecol: str, refresh_from, exists: bool) -> None:
    if exists:
        lh.write(df, "gold", name, "overwrite", replace_where=f"{datecol} >= '{refresh_from}'")
    else:
        lh.write(df, "gold", name, "overwrite")


def build_gold(spark, lh: Lakehouse, cfg, run_id: str, mode: str = "incremental") -> dict:
    stages: dict[str, float] = {}
    fc = cfg["features"]
    sales = lh.read("silver", "sales_transactions")
    mm = sales.agg(F.min("txn_date"), F.max("txn_date")).first()
    series_start, max_date = mm[0], mm[1]
    have_all = all(lh.exists("gold", t) for t in GOLD_TABLES)
    pend = _pending_changes(lh)
    pend_rows = pend.collect() if pend is not None else []
    if mode == "incremental" and have_all and not pend_rows:
        return {"mode": mode, "noop": True, "refresh_from": None, "stages": stages}
    if mode == "full" or not have_all:
        refresh_from = series_start
        exists = False
        eff_mode = "full"
    else:
        refresh_from = min(r["min_date"] for r in pend_rows)
        prev_max = lh.read("gold", "daily_sales").agg(F.max("sale_date")).first()[0]
        if prev_max is not None:
            refresh_from = min(refresh_from, prev_max + timedelta(days=1))
        refresh_from = max(refresh_from, series_start)
        exists = True
        eff_mode = "incremental"
    lookback_from = max(series_start, refresh_from - timedelta(days=int(fc["lookback_days"])))
    labels_from = max(series_start, refresh_from - timedelta(days=int(fc["horizon"])))
    versions = {"silver.sales_transactions": lh.version("silver", "sales_transactions"),
                "silver.inventory_snapshots": lh.version("silver", "inventory_snapshots"),
                "silver.prices": lh.version("silver", "prices"), "silver.promotions": lh.version("silver", "promotions")}

    def stage(name):
        class _S:
            def __enter__(s_):
                s_.t = time.perf_counter()
            def __exit__(s_, *a):
                stages[name] = time.perf_counter() - s_.t
        return _S()

    stores = lh.read("silver", "stores").select("store_id")
    products = lh.read("silver", "products").select("product_id")
    dates = spark.range(1).select(F.explode(F.sequence(F.lit(refresh_from), F.lit(max_date))).alias("sale_date"))
    grid = stores.crossJoin(products).crossJoin(dates)

    with stage("gold_daily_sales"):
        agg = (sales.filter(F.col("txn_date") >= F.lit(refresh_from)).groupBy("store_id", "product_id", F.col("txn_date").alias("sale_date"))
               .agg(F.sum("quantity").alias("units"), F.sum(F.col("quantity") * F.col("unit_price")).alias("revenue"),
                    F.count("*").alias("txn_count")))
        ds = (grid.join(agg, ["store_id", "product_id", "sale_date"], "left")
              .select("store_id", "product_id", "sale_date", F.coalesce("units", F.lit(0)).cast("long").alias("units"),
                      F.round(F.coalesce("revenue", F.lit(0.0)), 4).alias("revenue"),
                      F.coalesce("txn_count", F.lit(0)).cast("long").alias("txn_count")))
        _write_window(lh, ds, "daily_sales", "sale_date", refresh_from, exists)

    with stage("gold_inventory_price_promo"):
        inv = lh.read("silver", "inventory_snapshots").filter(F.col("snapshot_date") >= F.lit(refresh_from)) \
            .select("store_id", "product_id", F.col("snapshot_date").alias("sale_date"), F.col("on_hand").cast("long").alias("on_hand"))
        _write_window(lh, inv, "inventory_daily", "sale_date", refresh_from, exists)
        pr = lh.read("silver", "prices").select("store_id", "product_id", F.col("effective_date").alias("d"), F.col("price"),
                                                 F.lit(0).alias("o")).filter(F.col("d") <= F.lit(max_date))
        gr = grid.select("store_id", "product_id", F.col("sale_date").alias("d"), F.lit(None).cast("double").alias("price"), F.lit(1).alias("o"))
        w = Window.partitionBy("store_id", "product_id").orderBy("d", "o").rowsBetween(Window.unboundedPreceding, 0)
        pdaily = (pr.unionByName(gr).withColumn("shelf_price", F.last("price", True).over(w)).filter("o = 1")
                  .select("store_id", "product_id", F.col("d").alias("sale_date"), "shelf_price"))
        _write_window(lh, pdaily, "price_daily", "sale_date", refresh_from, exists)
        promos = lh.read("silver", "promotions")
        pdays = (promos.select("product_id", F.explode(F.sequence("start_date", "end_date")).alias("sale_date"), "discount_pct")
                 .groupBy("product_id", "sale_date").agg(F.max("discount_pct").alias("discount_pct")))
        lh.write(pdays, "gold", "promo_daily", "overwrite")

    idents = dict(daily_sales=lh.ident("gold", "daily_sales"), inventory_daily=lh.ident("gold", "inventory_daily"),
                  price_daily=lh.ident("gold", "price_daily"), promo_daily=lh.ident("gold", "promo_daily"),
                  promotions=lh.ident("silver", "promotions"), calendar=lh.ident("silver", "calendar"),
                  products=lh.ident("silver", "products"), stores=lh.ident("silver", "stores"))
    with stage("gold_features"):
        sql = build_features_sql().format(lookback_from=lookback_from, refresh_from=refresh_from, series_start=series_start,
                                          min_origin_offset=int(fc["min_history_days"]), **idents)
        feats = (spark.sql(sql).withColumn("_silver_version", F.lit(versions["silver.sales_transactions"]).cast("long"))
                 .withColumn("_run_id", F.lit(run_id)).withColumn("_built_at", F.lit(utcnow()).cast("timestamp")))
        _write_window(lh, feats, "features_daily", "origin_date", refresh_from, exists)
    with stage("gold_labels"):
        lsql = build_labels_sql().format(labels_from=labels_from, daily_sales=idents["daily_sales"])
        labels = spark.sql(lsql)
        _write_window(lh, labels, "training_labels", "origin_date", labels_from, exists)

    with stage("gold_reports"):
        build_reports(spark, lh)

    consumed = [dict(run_id=run_id, change_id=r["change_id"], consumed_at=utcnow()) for r in pend_rows] if pend_rows else []
    if consumed:
        lh.append_ops("gold_consumed", consumed, GOLD_CONSUMED)
    n_ds = lh.count("gold", "daily_sales")
    for t in GOLD_TABLES:
        log_lineage(lh, run_id, "gold", f"gold.{t}", versions, lh.version("gold", t), 0)
    return {"mode": eff_mode, "noop": False, "refresh_from": str(refresh_from), "labels_from": str(labels_from),
            "max_date": str(max_date), "series_start": str(series_start), "daily_sales_rows": n_ds, "stages": stages,
            "source_versions": versions}


def build_reports(spark, lh: Lakehouse) -> None:
    ds = lh.read("gold", "daily_sales")
    st = lh.read("silver", "stores")
    pd_ = lh.read("silver", "products")
    daily = ds.groupBy("store_id", "sale_date").agg(F.sum("units").alias("units"), F.round(F.sum("revenue"), 2).alias("revenue"),
                                                       F.sum("txn_count").alias("txn_count"))
    lh.write(daily, "gold", "rpt_daily_store_sales", "overwrite")
    weekly = (ds.join(st.select("store_id", "state_id"), "store_id").join(pd_.select("product_id", "category_id"), "product_id")
              .withColumn("week_start", F.date_trunc("week", F.col("sale_date")).cast("date"))
              .groupBy("week_start", "state_id", "category_id").agg(F.sum("units").alias("units"), F.round(F.sum("revenue"), 2).alias("revenue")))
    lh.write(weekly, "gold", "rpt_weekly_category_sales", "overwrite")
    mx = ds.agg(F.max("sale_date")).first()[0]
    inv = lh.read("gold", "inventory_daily").filter(F.col("sale_date") > F.date_sub(F.lit(mx), 28))
    health = (inv.join(pd_.select("product_id", "dept_id"), "product_id")
              .groupBy("store_id", "dept_id").agg(F.round(F.avg(F.when(F.col("on_hand") == 0, 1.0).otherwise(0.0)), 4).alias("stockout_rate_28d"),
                                                  F.round(F.avg("on_hand"), 3).alias("avg_on_hand_28d")))
    lh.write(health, "gold", "rpt_inventory_health", "overwrite")


def gold_fingerprints(lh: Lakehouse) -> dict:
    out = {}
    for t in ["daily_sales", "inventory_daily", "price_daily", "promo_daily", "features_daily", "training_labels"]:
        n, h = business_fingerprint(lh.read("gold", t))
        out[t] = {"rows": n, "hash": h}
    return out
