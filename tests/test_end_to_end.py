"""End-to-end: the whole experiment (generate -> 3 batches -> replay -> train/register/rollback -> predict -> monitor -> reports)."""
import json
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from pyspark.sql import functions as F

pytestmark = pytest.mark.slow


def test_every_evidence_check_passed(exp):
    bad = [e for e in exp["evidence"] if not e["passed"]]
    assert not bad, "\n".join(f"{e['step']} | {e['check']} | expected {e['expected']} observed {e['observed']}" for e in bad)
    assert len(exp["evidence"]) >= 40


def test_reconciliation_matches_injected_defects_for_every_batch(exp, tiny_cfg):
    rec = pd.read_csv(Path(tiny_cfg["paths"]["reports_dir"]) / "reconciliation_results.csv")
    s = rec[(rec.table_name == "sales_transactions") & (rec.run_type == "INITIAL") & rec.expected_count.notna()]
    assert len(s) > 30 and s.matches_expected.all()
    for (b, r), g in rec[(rec.table_name == "sales_transactions")].groupby(["batch_id", "run_type"]):
        n_in = exp["manifest"]["batches"][b]["sales_rows"] if r == "INITIAL" else g.row_count.sum()
        assert g.row_count.sum() == n_in


def test_idempotent_replay_and_unchanged_business_records(exp):
    rows = {e["check"]: e for e in exp["evidence"] if e["step"].startswith("3-4")}
    for name in ("silver business fingerprint (rows, hash) unchanged", "gold fingerprints unchanged",
                 "bronze row counts unchanged after replay", "forced bronze replay inserts 0 rows"):
        assert rows[name]["passed"], name


def test_late_arrivals_and_corrections_change_what_they_should(exp):
    steps = {e["check"]: e for e in exp["evidence"]}
    assert steps["every correction visible in silver with new quantity/price/revision"]["passed"]
    assert steps["silver txn_id set == ground truth after all batches"]["passed"]
    assert steps["gold daily units == ground-truth daily units (every store/product/day)"]["passed"]
    assert exp["s3"]["sales"]["categories"]["QUARANTINED_TOO_LATE"] > 0 and exp["s3"]["sales"]["categories"]["STALE_REVISION"] > 0


def test_incremental_gold_equals_full_refresh(exp):
    e = [x for x in exp["evidence"] if x["check"].startswith("incremental gold == full-refresh")][0]
    assert e["passed"]


def test_prediction_keys_unique_and_complete(exp, spark_session, tiny_cfg):
    from src.common.lakehouse import Lakehouse
    lh = Lakehouse(spark_session, tiny_cfg)
    p = lh.read("gold", "predictions")
    key = ["store_id", "product_id", "origin_date", "target_date"]
    assert p.count() == p.select(*key).distinct().count() == 3 * exp["series"] * 7
    assert p.filter("prediction < 0 or prediction is null").count() == 0
    assert exp["p3"]["missing_predictions"] == 0


def test_mlflow_registry_load_alias_signature_and_rollback(exp, tiny_cfg):
    from src.training.train import mlflow_setup
    client = mlflow_setup(tiny_cfg)
    name = tiny_cfg["mlflow"]["model_name"]
    versions = client.search_model_versions(f"name='{name}'")
    assert len(versions) == 2
    champ = client.get_model_version_by_alias(name, "champion")
    m = mlflow.pyfunc.load_model(f"models:/{name}@champion")
    assert m.metadata.signature is not None and m.metadata.saved_input_example_info is not None
    cols = [c.name for c in m.metadata.get_input_schema().inputs]
    ex = mlflow.models.Model.load(f"models:/{name}@champion").load_input_example(m.metadata.artifact_path if False else client.download_artifacts(champ.run_id, "model"))
    out = m.predict(ex[cols])
    assert len(out) == len(ex) and (out >= 0).all()
    assert exp["rollback"]["verified_by_loading_alias"] and exp["rollback"]["champion_after"] != exp["rollback"]["champion_before_drill"]
    run = client.get_run(champ.run_id)
    assert run.data.tags.get("git_commit") and run.data.tags.get("dataset.features_hash")
    assert any(k.startswith("val_wape") for k in run.data.metrics) and "train_seconds" in run.data.metrics


def test_selection_is_frozen_on_validation_and_baseline_kept_if_rejected(exp):
    s = exp["tr2"]["selection"]
    assert s["decision_basis"] == "validation only" and len(s["selection_sha256"]) == 64
    if not s["accepted"]:
        assert s["selected"] == "seasonal_naive"
    else:
        assert s["relative_wape_improvement"] >= s["criteria"]["min_relative_wape_improvement"]
        assert abs(s["val_rel_bias_challenger"]) <= s["criteria"]["max_abs_relative_bias"]


def test_monitoring_detects_strong_shift_and_reports_exist(exp, tiny_cfg):
    d = exp["drift_sum"].set_index("scenario")
    assert d.loc["strong", "drift_detected"] and not d.loc["none", "drift_detected"]
    out = Path(tiny_cfg["paths"]["reports_dir"])
    for f in ["metrics.json", "pipeline_benchmark.csv", "data_quality_report.csv", "reconciliation_results.csv", "idempotency_results.csv",
              "model_comparison.csv", "drift_monitoring.csv", "run_manifest.json", "architecture.md", "evaluation_report.md", "monitoring_report.md"]:
        assert (out / f).exists() and (out / f).stat().st_size > 50, f
    assert len(list((out / "figures").glob("*.png"))) >= 6
    assert json.loads((out / "run_manifest.json").read_text())["cloud_execution"].startswith("NONE")


def test_dq_pass_rate_and_summary_fields(exp, tiny_cfg):
    dq = pd.read_csv(Path(tiny_cfg["paths"]["reports_dir"]) / "data_quality_report.csv")
    names = set(dq[dq.section == "summary"].check_name)
    assert {"total_input_rows", "accepted_rows", "rejected_rows_quarantined", "duplicate_rows", "corrected_rows", "quality_check_pass_rate",
            "missing_values_price", "missing_values_timestamp"} <= names
    checks = dq[(dq.section == "check") & (dq.run_type == "INITIAL")]
    # The first batch carries ordinary defects only and must pass every threshold. Later batches deliberately contain
    # late/too-late/stale rows, so the quarantine-rate check is ALLOWED (and expected) to trip there; nothing else may.
    first = checks[checks.batch_id == "batch_001"]
    assert (first.status == "FAIL").sum() == 0
    failed_later = checks[(checks.batch_id != "batch_001") & (checks.status == "FAIL")]
    assert set(failed_later.check_name) <= {"quarantine_rate"}
    assert {"primary_key_unique", "referential_integrity_product_id", "referential_integrity_store_id", "valid_date_range", "data_freshness_days",
            "schema_changes", "duplicate_transaction_rate", "outlier_rate"} <= set(checks.check_name)


def test_sql_equivalents_match_pyspark_results(exp, spark_session, tiny_cfg):
    from src.common.lakehouse import Lakehouse
    lh = Lakehouse(spark_session, tiny_cfg)
    root = Path(__file__).resolve().parents[1]
    # 1) silver classification SQL == PySpark categories for the first batch
    sql = (root / "sql/silver/classify_sales_initial_batch.sql").read_text().format(
        bronze_sales=lh.ident("bronze", "sales_transactions"), silver_stores=lh.ident("silver", "stores"), silver_products=lh.ident("silver", "products"),
        silver_prices=lh.ident("silver", "prices"), batch_id="batch_001", batch_date=exp["manifest"]["batches"]["batch_001"]["batch_date"],
        valid_min=tiny_cfg["silver"]["valid_date_min"], max_qty=tiny_cfg["silver"]["max_quantity"]).rstrip().rstrip(";")
    got = {r["category"]: r["row_count"] for r in spark_session.sql(sql).collect()}
    want = {k: v for k, v in exp["s1"]["sales"]["categories"].items() if v}
    assert got == want
    # 2) gold daily_sales SQL == gold table
    mm = lh.read("gold", "daily_sales").agg(F.min("sale_date"), F.max("sale_date")).first()
    sql2 = (root / "sql/gold/daily_sales.sql").read_text().format(
        silver_sales=lh.ident("silver", "sales_transactions"), silver_stores=lh.ident("silver", "stores"), silver_products=lh.ident("silver", "products"),
        from_date=mm[0], to_date=mm[1]).rstrip().rstrip(";")
    from src.common.lakehouse import business_fingerprint
    assert business_fingerprint(spark_session.sql(sql2)) == business_fingerprint(lh.read("gold", "daily_sales"))
