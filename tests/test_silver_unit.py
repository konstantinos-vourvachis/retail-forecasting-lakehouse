"""Bronze + Silver on hand-made batches with exactly known expected outcomes (real code, real Delta, real MERGE)."""
import pytest
from pyspark.sql import functions as F

from src.bronze.ingest import ingest_batch
from src.common.lakehouse import Lakehouse, new_run_id
from src.silver.transform import SALES_BUSINESS_COLS, process_batch, silver_sales_fingerprint
from tests.helpers import sale, write_batch


@pytest.fixture(scope="module")
def world(spark_session, tiny_cfg, tmp_path_factory):
    import copy

    root = tmp_path_factory.mktemp("silver_unit")
    cfg = copy.deepcopy(tiny_cfg)
    cfg["paths"]["raw_dir"] = str(root / "raw")
    cfg["paths"]["lakehouse_dir"] = str(root / "lh")
    lh = Lakehouse(spark_session, cfg)
    rid = new_run_id("t")
    b1 = [
        sale("T1"),                                               # valid
        sale("T2"), sale("T2"),                                   # exact duplicate -> 1 new + 1 DUPLICATE_IN_BATCH
        sale("T3", prod="P_BAD"),                                 # invalid product
        sale("T4", store="S_BAD"),                                # invalid store
        sale("T5", qty="-1"),                                     # negative quantity
        sale("T6", ts=""),                                        # missing timestamp
        sale("T7", ts="2025-03-20 10:00:00"),                     # after batch_date -> invalid range
        sale("T8", qty="5000"),                                   # outlier quantity
        sale("T9", price=""),                                     # missing price -> imputed from price history (2.5)
        sale("T10", qty=""),                                      # missing required field
        sale("T11", ts="not-a-date"),                             # unparseable timestamp
        sale("T12", qty="1", rev="1"), sale("T12", qty="9", rev="2"),   # two revisions in one batch -> keep rev 2
    ]
    write_batch(cfg["paths"]["raw_dir"], "b1", "2025-03-10", b1, dims=True)
    ingest_batch(spark_session, lh, cfg, "b1", rid)
    r1 = process_batch(spark_session, lh, cfg, "b1", rid, "INITIAL")
    fp1 = silver_sales_fingerprint(lh)
    v1 = lh.version("silver", "sales_transactions")
    b2 = [
        sale("T1", qty="7", price="2.40", rev="2"),                           # correction
        sale("T12", qty="1", rev="1"),                                        # stale (silver already has rev 2)
        sale("T2"),                                                           # replay of an already-accepted row
        sale("T20", ts="2025-03-05 09:00:00"),                                # late (watermark = 2025-03-10)
        sale("T21", ts="2025-01-20 09:00:00"),                                # too late (> 30 days behind watermark)
        sale("T22", ts="2025-03-12 09:00:00"),                                # on-time new
    ]
    write_batch(cfg["paths"]["raw_dir"], "b2", "2025-03-12", b2)
    ingest_batch(spark_session, lh, cfg, "b2", rid)
    r2 = process_batch(spark_session, lh, cfg, "b2", rid, "INITIAL")
    return dict(cfg=cfg, lh=lh, rid=rid, r1=r1, r2=r2, fp1=fp1, v1=v1, spark=spark_session)


def test_first_batch_every_row_in_exactly_one_category(world):
    c = world["r1"]["sales"]["categories"]
    exp = {"ACCEPTED_NEW": 4, "DUPLICATE_IN_BATCH": 1, "SUPERSEDED_IN_BATCH": 1, "QUARANTINED_INVALID_PRODUCT": 1, "QUARANTINED_INVALID_STORE": 1,
           "QUARANTINED_NEGATIVE_QUANTITY": 1, "QUARANTINED_MISSING_TIMESTAMP": 1, "QUARANTINED_INVALID_TIMESTAMP_RANGE": 2,
           "QUARANTINED_OUTLIER_QUANTITY": 1, "QUARANTINED_MISSING_REQUIRED_FIELD": 1}
    for k, v in exp.items():
        assert c[k] == v, (k, c)
    assert sum(c.values()) == world["r1"]["sales"]["input_rows"] == 14


def test_quarantine_table_keeps_rejected_rows_with_reasons(world):
    lh = world["lh"]
    q = {r["txn_id"]: r["reason"] for r in lh.read("silver", "quarantine_sales").collect()}
    assert q["T3"] == "QUARANTINED_INVALID_PRODUCT" and q["T4"] == "QUARANTINED_INVALID_STORE"
    assert q["T5"] == "QUARANTINED_NEGATIVE_QUANTITY" and q["T8"] == "QUARANTINED_OUTLIER_QUANTITY"
    assert q["T21"] == "QUARANTINED_TOO_LATE"
    assert not {"T1", "T2", "T9"} & set(q)


def test_silver_content_types_dedupe_and_imputation(world):
    s = {r["txn_id"]: r for r in world["lh"].read("silver", "sales_transactions").collect()}
    assert s["T2"]["quantity"] == 2                                   # duplicate collapsed to one row
    assert s["T12"]["revision"] == 2 and s["T12"]["quantity"] == 9    # highest revision of the batch wins
    assert s["T9"]["price_imputed"] is True and s["T9"]["unit_price"] == pytest.approx(2.5)
    assert s["T1"]["price_imputed"] is False
    assert dict(world["lh"].read("silver", "sales_transactions").dtypes)["txn_ts"] == "timestamp"


def test_second_batch_categories(world):
    c = world["r2"]["sales"]["categories"]
    assert c["ACCEPTED_CORRECTION"] == 1 and c["STALE_REVISION"] == 1 and c["DUPLICATE_REPLAY"] == 1
    assert c["ACCEPTED_NEW"] == 2 and c["QUARANTINED_TOO_LATE"] == 1
    assert sum(c.values()) == 6


def test_merge_updates_only_the_corrected_row(world):
    lh = world["lh"]
    s = {r["txn_id"]: r for r in lh.read("silver", "sales_transactions").collect()}
    assert s["T1"]["quantity"] == 7 and s["T1"]["revision"] == 2 and s["T1"]["unit_price"] == pytest.approx(2.40)
    assert s["T12"]["quantity"] == 9, "stale revision must not overwrite"
    old = lh.read("silver", "sales_transactions", world["v1"]).filter("txn_id <> 'T1'")
    from src.common.lakehouse import business_fingerprint
    now = lh.read("silver", "sales_transactions").filter("txn_id not in ('T1','T20','T22')")
    assert business_fingerprint(old, SALES_BUSINESS_COLS) == business_fingerprint(now, SALES_BUSINESS_COLS)
    a = lh.read("silver", "sales_corrections_audit").collect()
    assert len(a) == 1 and a[0]["old_quantity"] == 2 and a[0]["new_quantity"] == 7


def test_late_arrival_is_flagged_but_ontime_is_not(world):
    s = {r["txn_id"]: r for r in world["lh"].read("silver", "sales_transactions").collect()}
    assert s["T20"]["is_late"] is True and s["T20"]["lateness_days"] == 5
    assert s["T22"]["is_late"] is False
    assert str(world["r2"]["sales"]["prior_watermark"]) == "2025-03-10"


def test_replay_of_first_batch_changes_nothing(world):
    spark, lh, cfg, rid = world["spark"], world["lh"], world["cfg"], world["rid"]
    before, v = silver_sales_fingerprint(lh), lh.version("silver", "sales_transactions")
    skip = ingest_batch(spark, lh, cfg, "b1", rid)
    assert skip["status"] == "SKIPPED_ALREADY_INGESTED"
    forced = ingest_batch(spark, lh, cfg, "b1", rid, force=True)
    assert forced["rows_inserted"] == 0 and forced["rows_read"] > 0
    assert lh.count("bronze", "sales_transactions") == 14 + 6
    r = process_batch(spark, lh, cfg, "b1", rid, "REPLAY")["sales"]["categories"]
    assert r["ACCEPTED_NEW"] == 0 and r["ACCEPTED_CORRECTION"] == 0
    assert silver_sales_fingerprint(lh) == before and lh.version("silver", "sales_transactions") == v


def test_bronze_preserves_provenance_and_source_duplicates(world):
    b = world["lh"].read("bronze", "sales_transactions").filter("_batch_id = 'b1' and txn_id = 'T2'").collect()
    assert len(b) == 2 and len({r["_row_key"] for r in b}) == 2           # genuine duplicates preserved, distinct keys
    assert len({r["_source_record_hash"] for r in b}) == 1
    assert b[0]["_source_file"] == "b1/sales_transactions.csv" and b[0]["_ingested_at"] is not None
    assert world["lh"].read("bronze", "sales_transactions").filter("txn_id = 'T6'").first()["txn_ts"] in (None, "")   # blank stays blank/null: no value invented


def test_schema_break_fails_loudly_and_is_logged(world):
    spark, lh, cfg, rid = world["spark"], world["lh"], world["cfg"], world["rid"]
    write_batch(cfg["paths"]["raw_dir"], "b_bad", "2025-03-13", [sale("T30")], drop_cols=["quantity"])
    with pytest.raises(RuntimeError, match="SCHEMA_MISMATCH"):
        ingest_batch(spark, lh, cfg, "b_bad", rid)
    log = lh.read_ops("batch_log").filter((F.col("batch_id") == "b_bad") & (F.col("status") == "FAILED")).count()
    assert log == 1


def test_modified_batch_is_rejected(world):
    spark, lh, cfg, rid = world["spark"], world["lh"], world["cfg"], world["rid"]
    import json
    from pathlib import Path
    mp = Path(cfg["paths"]["raw_dir"]) / "b2" / "_manifest.json"
    m = json.loads(mp.read_text())
    m["files"]["sales_transactions.csv"]["sha256"] = "0" * 64
    mp.write_text(json.dumps(m))
    with pytest.raises(RuntimeError, match="batch content changed"):
        ingest_batch(spark, lh, cfg, "b2", rid)


# ---- regressions for review findings -------------------------------------------------------------------------
def _fresh(spark_session, tiny_cfg, tmp_path_factory, name):
    import copy

    root = tmp_path_factory.mktemp(name)
    cfg = copy.deepcopy(tiny_cfg)
    cfg["paths"]["raw_dir"], cfg["paths"]["lakehouse_dir"] = str(root / "raw"), str(root / "lh")
    return cfg, Lakehouse(spark_session, cfg), new_run_id("t")


def test_declared_but_missing_file_fails_the_batch(spark_session, tiny_cfg, tmp_path_factory):
    cfg, lh, rid = _fresh(spark_session, tiny_cfg, tmp_path_factory, "missing_file")
    write_batch(cfg["paths"]["raw_dir"], "b1", "2025-03-10", [sale("T1")], dims=True)
    (__import__("pathlib").Path(cfg["paths"]["raw_dir"]) / "b1" / "inventory_snapshots.csv").unlink()
    with pytest.raises(RuntimeError, match="MISSING_FILE"):
        ingest_batch(spark_session, lh, cfg, "b1", rid)
    assert not lh.exists("silver", "sales_transactions")


def test_correction_that_moves_the_date_invalidates_the_old_day_too(spark_session, tiny_cfg, tmp_path_factory):
    import datetime as dt

    cfg, lh, rid = _fresh(spark_session, tiny_cfg, tmp_path_factory, "moved_date")
    write_batch(cfg["paths"]["raw_dir"], "b1", "2025-03-12", [sale("T1", ts="2025-03-05 10:00:00"), sale("T2", ts="2025-03-12 10:00:00")], dims=True)
    ingest_batch(spark_session, lh, cfg, "b1", rid)
    process_batch(spark_session, lh, cfg, "b1", rid, "INITIAL")
    write_batch(cfg["paths"]["raw_dir"], "b2", "2025-03-13", [sale("T1", ts="2025-03-11 10:00:00", qty="3", rev="2")])
    ingest_batch(spark_session, lh, cfg, "b2", rid)
    process_batch(spark_session, lh, cfg, "b2", rid, "INITIAL")
    cl = {r["change_id"].split(":")[1]: r for r in lh.read_ops("change_log").filter("source_table = 'sales_transactions'").collect()}
    assert cl["b2"]["min_date"] == dt.date(2025, 3, 5)      # the day T1 LEFT (not only the day it arrived on)
    assert cl["b2"]["max_date"] == dt.date(2025, 3, 11)


def test_dimension_update_invalidates_full_history(spark_session, tiny_cfg, tmp_path_factory):
    import datetime as dt

    cfg, lh, rid = _fresh(spark_session, tiny_cfg, tmp_path_factory, "dim_update")
    write_batch(cfg["paths"]["raw_dir"], "b1", "2025-03-10", [sale("T1")], dims=True)
    ingest_batch(spark_session, lh, cfg, "b1", rid)
    process_batch(spark_session, lh, cfg, "b1", rid, "INITIAL")
    write_batch(cfg["paths"]["raw_dir"], "b2", "2025-03-11", [sale("T2", ts="2025-03-11 09:00:00")], dims=True)
    import pandas as pd
    p = __import__("pathlib").Path(cfg["paths"]["raw_dir"]) / "b2" / "products.csv"
    df = pd.read_csv(p)
    df.loc[df.product_id == "P1", "category_id"] = "HOBBIES"
    df.to_csv(p, index=False)
    import hashlib  # noqa: E401
    import json
    mp = p.parent / "_manifest.json"
    m = json.loads(mp.read_text())
    m["files"]["products.csv"]["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    mp.write_text(json.dumps(m))
    ingest_batch(spark_session, lh, cfg, "b2", rid)
    r = process_batch(spark_session, lh, cfg, "b2", rid, "INITIAL")
    assert r["dimensions"]["products"]["categories"]["ACCEPTED_UPDATE"] == 1
    rows = lh.read_ops("change_log").filter("source_table = 'products'").collect()
    assert len(rows) == 1 and rows[0]["min_date"] == dt.date(1900, 1, 1)
