"""Automated data-quality checks + reports (results persisted in ops.dq_results / exported to CSV)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

from src.common.lakehouse import DQ_RESULTS, Lakehouse, utcnow
from src.silver.transform import DIM_SPECS


def _row(run_id, batch_id, run_type, name, scope, status, observed, threshold, detail=""):
    return dict(run_id=run_id, batch_id=batch_id, run_type=run_type, check_name=name, scope=scope, status=status,
                observed=float(observed) if observed is not None else None, threshold=str(threshold), detail=detail,
                logged_at=utcnow())


def _le(v, thr):
    return "PASS" if v <= thr else "FAIL"


def run_silver_checks(spark, lh: Lakehouse, cfg, run_id: str, batch_id: str, run_type: str, sales_res: dict,
                      bronze_res: dict | None) -> list[dict]:
    q = cfg["quality"]
    cats = sales_res["categories"]
    n_in = sales_res["input_rows"]
    R = lambda *a, **k: _row(run_id, batch_id, run_type, *a, **k)  # noqa: E731
    out = []
    silver = lh.read("silver", "sales_transactions")
    bdate = lh.read_ops("batch_log").filter((F.col("layer") == "bronze") & (F.col("batch_id") == batch_id)
                                             & (F.col("status") == "INGESTED")).select("batch_date").first()[0]
    out.append(R("reconciliation_balanced", "sales_transactions", "PASS" if sum(cats.values()) == n_in else "FAIL",
                 sum(cats.values()) - n_in, "== 0", f"sum(categories)={sum(cats.values())} input={n_in}"))
    dups = silver.count() - silver.select("txn_id").distinct().count()
    out.append(R("primary_key_unique", "silver.sales_transactions", _le(dups, 0), dups, "== 0"))
    key_nulls = silver.filter(" or ".join(f"{c} is null" for c in ["txn_id", "store_id", "product_id", "txn_ts", "quantity", "unit_price", "revision"])).count()
    out.append(R("required_fields_present", "silver.sales_transactions", _le(key_nulls, 0), key_nulls, "== 0"))
    bad_dates = silver.filter((F.col("txn_date") < F.lit(cfg["silver"]["valid_date_min"]).cast("date")) | (F.col("txn_date") > F.lit(bdate))).count()
    out.append(R("valid_date_range", "silver.sales_transactions", _le(bad_dates, 0), bad_dates, "== 0", f"range [{cfg['silver']['valid_date_min']}, {bdate}]"))
    neg = silver.filter((F.col("quantity") < 0) | (F.col("quantity") > int(cfg["silver"]["max_quantity"]))).count()
    out.append(R("quantity_within_bounds", "silver.sales_transactions", _le(neg, 0), neg, "== 0"))
    for ref, tbl in (("product_id", "products"), ("store_id", "stores")):
        orphans = silver.join(lh.read("silver", tbl).select(ref).distinct(), ref, "left_anti").count()
        out.append(R(f"referential_integrity_{ref}", "silver.sales_transactions", _le(orphans, 0), orphans, "== 0"))
    if run_type == "INITIAL":
        dup_rate = cats["DUPLICATE_IN_BATCH"] / max(n_in, 1)
        out.append(R("duplicate_transaction_rate", "batch", _le(dup_rate, q["max_duplicate_rate"]), dup_rate, f"<= {q['max_duplicate_rate']}"))
        quar = sum(v for k, v in cats.items() if k.startswith("QUARANTINED_"))
        out.append(R("quarantine_rate", "batch", _le(quar / max(n_in, 1), q["max_quarantine_rate"]), quar / max(n_in, 1), f"<= {q['max_quarantine_rate']}"))
        st = lh.read("ops", "stg_sales_classified")
        n_imp = st.filter("price_imputed = true and _category = 'ACCEPTED_NEW'").count()
        out.append(R("missing_price_rate", "batch", _le(n_imp / max(n_in, 1), q["max_missing_price_rate"]), n_imp / max(n_in, 1), f"<= {q['max_missing_price_rate']}", "imputed from as-of shelf price"))
        orate = cats["QUARANTINED_OUTLIER_QUANTITY"] / max(n_in, 1)
        out.append(R("outlier_rate", "batch", _le(orate, q["max_outlier_rate"]), orate, f"<= {q['max_outlier_rate']}", f"quantity > {cfg['silver']['max_quantity']}"))
    else:
        for n in ("duplicate_transaction_rate", "quarantine_rate", "missing_price_rate", "outlier_rate"):
            out.append(R(n, "batch", "SKIPPED", None, "n/a", "replay run: all rows are expected duplicates"))
    warn = (bronze_res or {}).get("schema_warnings", [])
    out.append(R("schema_changes", "bronze", "PASS" if not warn else "WARN", len(warn), "== 0", json.dumps(warn)))
    mx = silver.agg(F.max("txn_date")).first()[0]
    lag = (bdate - mx).days
    out.append(R("data_freshness_days", "silver.sales_transactions", _le(lag, cfg["monitoring"]["freshness_max_lag_days"]), lag,
                 f"<= {cfg['monitoring']['freshness_max_lag_days']}", f"max event date {mx}, batch date {bdate}"))
    for t, spec in DIM_SPECS.items():
        if lh.exists("silver", t):
            d = lh.read("silver", t)
            nd = d.count() - d.select(*spec["key"]).distinct().count()
            out.append(R("primary_key_unique", f"silver.{t}", _le(nd, 0), nd, "== 0"))
    lh.append_ops("dq_results", out, DQ_RESULTS)
    return out


def run_gold_checks(spark, lh: Lakehouse, cfg, run_id: str) -> list[dict]:
    R = lambda *a, **k: _row(run_id, f"gold@{run_id}", "GOLD", *a, **k)  # noqa: E731
    out = []
    for t, key in [("daily_sales", ["store_id", "product_id", "sale_date"]), ("features_daily", ["store_id", "product_id", "origin_date"]),
                   ("training_labels", ["store_id", "product_id", "origin_date"]), ("inventory_daily", ["store_id", "product_id", "sale_date"]),
                   ("price_daily", ["store_id", "product_id", "sale_date"])]:
        df = lh.read("gold", t)
        nd = df.count() - df.select(*key).distinct().count()
        out.append(R("primary_key_unique", f"gold.{t}", _le(nd, 0), nd, "== 0"))
    neg = lh.read("gold", "daily_sales").filter("units < 0").count()
    out.append(R("nonnegative_units", "gold.daily_sales", _le(neg, 0), neg, "== 0"))
    ds = lh.read("gold", "daily_sales")
    n_series = ds.select("store_id", "product_id").distinct().count()
    n_days = ds.select("sale_date").distinct().count()
    out.append(R("dense_grid_complete", "gold.daily_sales", "PASS" if ds.count() == n_series * n_days else "FAIL", ds.count() - n_series * n_days, "== 0"))
    lh.append_ops("dq_results", out, DQ_RESULTS)
    return out


def export_reports(spark, lh: Lakehouse, cfg, out_dir: Path) -> dict:
    """Write reports/data_quality_report.csv and reports/reconciliation_results.csv from the ops tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dq = lh.read_ops("dq_results").toPandas().sort_values("logged_at")
    recon = lh.read_ops("reconciliation").toPandas().sort_values(["logged_at", "table_name", "category"])
    bronze = lh.read("bronze", "sales_transactions")
    miss = {}
    for bid in recon[recon.table_name == "sales_transactions"].batch_id.unique():
        b = bronze.filter(F.col("_batch_id") == bid)
        miss[bid] = {
            "missing_price": b.filter(F.expr("nullif(trim(unit_price),'') is null")).count(),
            "missing_timestamp": b.filter(F.expr("nullif(trim(txn_ts),'') is null")).count(),
            "missing_other_required": b.filter(F.expr(
                "nullif(trim(txn_id),'') is null or nullif(trim(store_id),'') is null or "
                "nullif(trim(product_id),'') is null or nullif(trim(quantity),'') is null")).count()}
    return _finish_export(dq, recon, out_dir, cfg, lh, miss, bronze)


def _finish_export(dq, recon, out_dir, cfg, lh, miss, bronze) -> dict:
    sales = recon[recon.table_name == "sales_transactions"]
    summ = []
    for (rid, bid, rt), g in sales.groupby(["run_id", "batch_id", "run_type"], sort=False):
        c = dict(zip(g.category, g.row_count, strict=True))
        m = miss[bid]
        checks = dq[(dq.run_id == rid) & (dq.batch_id == bid) & (dq.run_type == rt)]
        scored = checks[checks.status.isin(["PASS", "FAIL", "WARN"])]
        vals = [("total_input_rows", int(g.row_count.sum())),
                ("accepted_rows", c.get("ACCEPTED_NEW", 0) + c.get("ACCEPTED_CORRECTION", 0)),
                ("rejected_rows_quarantined", sum(v for k, v in c.items() if k.startswith("QUARANTINED_"))),
                ("duplicate_rows", c.get("DUPLICATE_IN_BATCH", 0) + c.get("DUPLICATE_REPLAY", 0)),
                ("superseded_or_stale_rows", c.get("SUPERSEDED_IN_BATCH", 0) + c.get("STALE_REVISION", 0)),
                ("missing_values_price", m["missing_price"]), ("missing_values_timestamp", m["missing_timestamp"]),
                ("missing_values_other_required", m["missing_other_required"]),
                ("corrected_rows", c.get("ACCEPTED_CORRECTION", 0)),
                ("quality_check_pass_rate", round(float((scored.status == "PASS").mean()), 4) if len(scored) else None)]
        for k, v in vals:
            summ.append(dict(run_id=rid, batch_id=bid, run_type=rt, section="summary", check_name=k, scope="sales_transactions",
                             status="INFO", observed=v, threshold="", detail=""))
    chk = dq.assign(section="check")[["run_id", "batch_id", "run_type", "section", "check_name", "scope", "status", "observed", "threshold", "detail"]]
    rep = pd.concat([pd.DataFrame(summ), chk], ignore_index=True)
    rep.to_csv(out_dir / "data_quality_report.csv", index=False)

    gm = Path(cfg["paths"]["raw_dir"]) / "_generation_manifest.json"
    expected = json.loads(gm.read_text())["batches"] if gm.exists() else {}
    r2 = recon.copy()
    r2["expected_count"] = None
    r2["matches_expected"] = None
    for i, r in r2.iterrows():
        if r.table_name == "sales_transactions" and r.run_type == "INITIAL" and r.batch_id in expected:
            e = expected[r.batch_id]["expected_categories"].get(r.category)
            if e is None and r.row_count == 0:
                e = 0
            r2.at[i, "expected_count"] = e
            r2.at[i, "matches_expected"] = (e == r.row_count) if e is not None else None
    r2.drop(columns=["logged_at"]).to_csv(out_dir / "reconciliation_results.csv", index=False)
    return {"dq_rows": len(rep), "recon_rows": len(r2)}
