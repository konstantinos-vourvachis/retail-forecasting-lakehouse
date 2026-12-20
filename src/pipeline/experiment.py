"""The full reproducible experiment: ingest -> process -> replay -> corrections -> late arrivals -> train/register/rollback
-> predict -> monitor, recording evidence for every claim into reports/."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import functions as F

from src.bronze.ingest import ingest_batch
from src.common.config import ROOT
from src.common.lakehouse import Lakehouse, business_fingerprint, new_run_id
from src.common.util import Timer, dir_size_bytes, env_info, git_info
from src.gold.build import build_gold, gold_fingerprints
from src.inference.predict import predict_batch
from src.inference.registry import (
    alias_version,
    evaluate_versions,
    promote_if_better,
    registry_evidence,
    rollback,
)
from src.ingestion.generate_data import generate
from src.monitoring.drift import shift_experiment
from src.monitoring.performance import operational_checks, realised_accuracy
from src.pipeline.stages import reset_state, session
from src.silver.quality import export_reports, run_gold_checks, run_silver_checks
from src.silver.transform import SALES_BUSINESS_COLS, process_batch, silver_sales_fingerprint
from src.training.dataset import to_pandas_features
from src.training.train import mlflow_setup, train_and_register


class Evidence:
    def __init__(self):
        self.rows: list[dict] = []

    def check(self, step: str, check: str, expected, observed, detail: str = "", ok: bool | None = None):
        passed = bool(expected == observed) if ok is None else bool(ok)
        self.rows.append({"step": step, "check": check, "expected": str(expected), "observed": str(observed), "passed": passed, "detail": detail})
        return passed


def _pred_fp(lh: Lakehouse):
    p = lh.read("gold", "predictions")
    n, h = business_fingerprint(p, ["store_id", "product_id", "origin_date", "target_date", "horizon", "prediction", "model_name", "model_version"])
    return n, h


def _bronze_counts(lh):
    return {t: lh.count("bronze", t) for t in ["sales_transactions", "products", "stores", "calendar", "prices", "promotions", "inventory_snapshots"]}


def _make_bad_batch(cfg, src_batch: str) -> str:
    """A batch whose sales file lost the required `quantity` column (simulated upstream schema break)."""
    raw = Path(cfg["paths"]["raw_dir"])
    bad = raw / "batch_900_bad_schema"
    shutil.rmtree(bad, ignore_errors=True)
    bad.mkdir(parents=True)
    df = pd.read_csv(raw / src_batch / "sales_transactions.csv", dtype=str).drop(columns=["quantity"])
    df.to_csv(bad / "sales_transactions.csv", index=False)
    import hashlib
    sha = hashlib.sha256((bad / "sales_transactions.csv").read_bytes()).hexdigest()
    (bad / "_manifest.json").write_text(json.dumps({"batch_id": bad.name, "batch_date": "2025-07-20", "schema_version": "2",
                                                    "files": {"sales_transactions.csv": {"rows": len(df), "sha256": sha}}}))
    return bad.name


def run_experiment(cfg, with_monitoring_shift: bool = True) -> dict:
    t_all = time.perf_counter()
    reports = Path(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "figures").mkdir(exist_ok=True)
    reset_state(cfg)
    timer = Timer()
    ev = Evidence()
    run_id = new_run_id("exp")
    batches = [b["id"] for b in cfg["dataset"]["batches"]]
    assert len(batches) == 3, "experiment expects exactly three batches (initial, corrections, late arrivals)"
    b1, b2, b3 = batches

    with timer.stage("generate_data") as rec:
        manifest = generate(cfg)
        rec["records_in"] = manifest["total_sales_rows_all_batches"]
    spark, lh = session(cfg)
    expected = {b: manifest["batches"][b] for b in batches}
    all_pipeline_dq = []
    recon_ok = {}

    def ingest_and_process(b, tag):
        with timer.stage("bronze_ingest", batch_id=b) as rec:
            r = ingest_batch(spark, lh, cfg, b, run_id)
            rec["records_in"] = sum(t["rows_read"] for t in r["tables"].values())
            rec["sales_rows"] = r["tables"]["sales_transactions"]["rows_read"]
        with timer.stage("silver_transform", batch_id=b) as rec:
            s = process_batch(spark, lh, cfg, b, run_id, "INITIAL")
            rec["records_in"] = s["sales"]["input_rows"]
            rec["sales_rows"] = s["sales"]["input_rows"]
        all_pipeline_dq.extend(run_silver_checks(spark, lh, cfg, run_id, b, "INITIAL", s["sales"], r))
        e = expected[b]["expected_categories"]
        diff = {k: (v, s["sales"]["categories"].get(k)) for k, v in e.items() if v != s["sales"]["categories"].get(k)}
        recon_ok[b] = ev.check(tag, f"{b}: reconciliation categories equal generator-injected counts", "{}", json.dumps(diff), ok=not diff)
        ev.check(tag, f"{b}: sum(categories) == input rows", s["sales"]["input_rows"], sum(s["sales"]["categories"].values()))
        return r, s

    def gold(tag, mode="incremental", name=None):
        with timer.stage(name or f"gold_{mode}") as rec:
            g = build_gold(spark, lh, cfg, run_id, mode)
            rec["records_in"] = g.get("daily_sales_rows")
            rec["detail"] = json.dumps({k: g.get(k) for k in ("mode", "refresh_from", "noop")})
        for k, v in g.get("stages", {}).items():
            timer.rows.append({"stage": k, "records_in": g.get("daily_sales_rows"), "seconds": v, "batch_id": name or tag})
        if not g.get("noop"):
            all_pipeline_dq.extend(run_gold_checks(spark, lh, cfg, run_id))
        return g

    # ===== STEP 1-2: ingest the initial batch and process the entire pipeline
    r1, s1 = ingest_and_process(b1, "1-2 initial batch")
    g1 = gold("1-2 initial batch", "incremental", "gold_initial_build")
    ev.check("1-2 initial batch", "gold built from scratch (full)", "full", g1["mode"])
    fp_silver_1 = silver_sales_fingerprint(lh)
    fp_gold_1 = gold_fingerprints(lh)
    bronze_1 = _bronze_counts(lh)
    quar_1 = lh.count("silver", "quarantine_sales")
    silver_v1 = lh.version("silver", "sales_transactions")
    ev.check("1-2 initial batch", "silver rows == ACCEPTED_NEW", s1["sales"]["categories"]["ACCEPTED_NEW"], fp_silver_1[0])

    # ===== model v1 on the initial data + first batch predictions
    with timer.stage("model_training", batch_id=b1) as rec:
        tr1 = train_and_register(spark, lh, cfg, run_id, tag="v1_after_batch_001")
        rec["records_in"] = tr1["rows"]["train"]
    client = mlflow_setup(cfg)
    v1 = tr1["registered"]["version"]
    dec1 = promote_if_better(client, cfg, v1, tr1["_val_frame_for_registry"][0])
    ev.check("model v1", "first registered version becomes champion", v1, alias_version(client, cfg, cfg["mlflow"]["champion_alias"]))
    with timer.stage("batch_inference", batch_id=b1) as rec:
        p1 = predict_batch(spark, lh, cfg, run_id)
        rec["records_in"] = p1["rows_scored"]
    pfp_1 = _pred_fp(lh)
    ev.check("8 prediction keys", "prediction keys unique after batch_001 scoring", p1["rows_scored"], lh.read("gold", "predictions").select("store_id", "product_id", "origin_date", "target_date").distinct().count())

    # ===== STEP 3-4: reprocess the SAME batch and confirm business records are unchanged
    st = "3-4 replay of batch_001"
    rp_skip = ingest_batch(spark, lh, cfg, b1, run_id)
    ev.check(st, "re-ingest is skipped (batch already ingested)", "SKIPPED_ALREADY_INGESTED", rp_skip["status"])
    rp_force = ingest_batch(spark, lh, cfg, b1, run_id, force=True)
    ev.check(st, "forced bronze replay inserts 0 rows", 0, rp_force["rows_inserted"], f"rows_read={rp_force['rows_read']}")
    ev.check(st, "bronze row counts unchanged after replay", json.dumps(bronze_1, sort_keys=True), json.dumps(_bronze_counts(lh), sort_keys=True))
    with timer.stage("silver_replay", batch_id=b1) as rec:
        rs = process_batch(spark, lh, cfg, b1, run_id, "REPLAY")
        rec["records_in"] = rs["sales"]["input_rows"]
    all_pipeline_dq.extend(run_silver_checks(spark, lh, cfg, run_id, b1, "REPLAY", rs["sales"], None))
    rc = rs["sales"]["categories"]
    ev.check(st, "replay: ACCEPTED_NEW == 0", 0, rc["ACCEPTED_NEW"])
    ev.check(st, "replay: every previously accepted row is DUPLICATE_REPLAY", s1["sales"]["categories"]["ACCEPTED_NEW"], rc["DUPLICATE_REPLAY"])
    ev.check(st, "silver business fingerprint (rows, hash) unchanged", fp_silver_1, silver_sales_fingerprint(lh))
    ev.check(st, "silver Delta version unchanged by replay (no commit)", silver_v1, lh.version("silver", "sales_transactions"))
    ev.check(st, "quarantine row count unchanged", quar_1, lh.count("silver", "quarantine_sales"))
    gr = gold("3-4 replay", "incremental", "gold_after_replay")
    ev.check(st, "gold incremental after replay is a no-op", True, gr["noop"])
    ev.check(st, "gold fingerprints unchanged", json.dumps(fp_gold_1, sort_keys=True), json.dumps(gold_fingerprints(lh), sort_keys=True))
    p1b = predict_batch(spark, lh, cfg, run_id)
    ev.check(st, "re-scoring same origin leaves predictions unchanged", pfp_1, _pred_fp(lh))
    ev.check(st, "re-scoring inserted 0 new prediction rows", 0, p1b["rows_inserted"])

    # ===== STEP 5: corrected transactions (batch_002 also brings new days)
    st = "5 corrections (batch_002)"
    pre_b2_silver_v = lh.version("silver", "sales_transactions")
    r2, s2 = ingest_and_process(b2, st)
    g2 = gold(st, "incremental", "gold_incremental_batch_002")
    audit = lh.read("silver", "sales_corrections_audit")
    n_corr = s2["sales"]["categories"]["ACCEPTED_CORRECTION"]
    ev.check(st, "corrections audit rows == ACCEPTED_CORRECTION", n_corr, audit.filter(F.col("batch_id") == b2).count())
    sil = lh.read("silver", "sales_transactions")
    applied = (audit.filter(F.col("batch_id") == b2).join(sil, "txn_id")
               .filter((F.col("revision") == F.col("new_revision")) & (F.col("quantity") == F.col("new_quantity"))
                       & (F.abs(F.col("unit_price") - F.col("new_unit_price")) < 0.0051)).count())
    ev.check(st, "every correction visible in silver with new quantity/price/revision", n_corr, applied)
    corrected_ids = audit.filter(F.col("batch_id") == b2).select("txn_id")
    old = lh.read("silver", "sales_transactions", pre_b2_silver_v).join(corrected_ids, "txn_id", "left_anti")
    cur = sil.filter(F.col("first_batch_id") != b2).join(corrected_ids, "txn_id", "left_anti")
    ev.check(st, "all NON-corrected records unchanged (time-travel fingerprint, Delta version "
             f"{pre_b2_silver_v} vs now)", business_fingerprint(old, SALES_BUSINESS_COLS), business_fingerprint(cur, SALES_BUSINESS_COLS))
    ev.check(st, "new rows added == ACCEPTED_NEW", fp_silver_1[0] + s2["sales"]["categories"]["ACCEPTED_NEW"], sil.count())
    ev.check(st, "gold refresh started at/after earliest affected event date", True, g2["refresh_from"] <= str(sil.filter(F.col("first_batch_id") == b2).agg(F.min("txn_date")).first()[0]),
             f"refresh_from={g2['refresh_from']}")
    with timer.stage("batch_inference", batch_id=b2) as rec:
        p2 = predict_batch(spark, lh, cfg, run_id)
        rec["records_in"] = p2["rows_scored"]
    ev.check("8 prediction keys", "prediction keys unique after batch_002 scoring", True, p2["missing_predictions"] == 0 and lh.read("gold", "predictions").count() == lh.read("gold", "predictions").select("store_id", "product_id", "origin_date", "target_date").distinct().count())

    # ===== STEP 6: late-arriving records (+ corrections, stale re-sends, too-late rows) in batch_003
    st = "6 late arrivals (batch_003)"
    r3, s3 = ingest_and_process(b3, st)
    c3 = s3["sales"]["categories"]
    sil = lh.read("silver", "sales_transactions")
    ev.check(st, "late-flagged silver rows == generator-injected late rows",
             expected[b3]["late_flagged_rows"], sil.filter((F.col("first_batch_id") == b3) & F.col("is_late")).count())
    ev.check(st, "too-late rows quarantined (older than max_lateness_days)", expected[b3]["expected_categories"]["QUARANTINED_TOO_LATE"], c3["QUARANTINED_TOO_LATE"])
    ev.check(st, "stale re-sent revisions ignored", expected[b3]["expected_categories"]["STALE_REVISION"], c3["STALE_REVISION"])
    with timer.stage("gold_incremental_batch_003") as rec:
        g3 = build_gold(spark, lh, cfg, run_id, "incremental")
        rec["records_in"] = g3.get("daily_sales_rows")
    for k, v in g3.get("stages", {}).items():
        timer.rows.append({"stage": k, "records_in": g3.get("daily_sales_rows"), "seconds": v, "batch_id": "gold_incremental_batch_003"})
    all_pipeline_dq.extend(run_gold_checks(spark, lh, cfg, run_id))
    min_late_day = sil.filter((F.col("first_batch_id") == b3) & F.col("is_late")).agg(F.min("txn_date")).first()[0]
    ev.check(st, "gold recomputed from the earliest late-arriving event date (not just new days)", True, g3["refresh_from"] <= str(min_late_day),
             f"refresh_from={g3['refresh_from']} earliest_late_event={min_late_day}")
    fp_inc = gold_fingerprints(lh)
    t0 = time.perf_counter()
    g_full = build_gold(spark, lh, cfg, run_id, "full")
    full_secs = time.perf_counter() - t0
    timer.rows.append({"stage": "gold_full_refresh_after_batch_003", "records_in": g_full["daily_sales_rows"], "seconds": full_secs, "batch_id": "gold_full_refresh"})
    fp_full = gold_fingerprints(lh)
    ev.check(st, "incremental gold == full-refresh gold (all 6 tables, row count + content hash)", json.dumps(fp_inc, sort_keys=True), json.dumps(fp_full, sort_keys=True))

    # ground truth comparison
    gt = pd.read_parquet(Path(cfg["paths"]["raw_dir"]) / "_ground_truth" / "final_transactions.parquet")
    sv = lh.read("silver", "sales_transactions").toPandas()
    m = gt.merge(sv, on="txn_id", how="outer", suffixes=("_gt", "_sv"), indicator=True)
    ev.check(st, "silver txn_id set == ground truth after all batches", 0, int((m["_merge"] != "both").sum()), f"gt={len(gt)} silver={len(sv)}")
    both = m[m["_merge"] == "both"]
    ev.check(st, "silver quantity/revision == ground truth", 0, int(((both.quantity_gt != both.quantity_sv) | (both.revision_gt != both.revision_sv)).sum()))
    ev.check(st, "silver unit_price == ground truth (incl. imputed prices, +-0.005)", 0, int(((both.unit_price_gt - both.unit_price_sv).abs() > 0.0051).sum()))
    gt_daily = gt.assign(d=pd.to_datetime(gt.txn_ts).dt.date).groupby(["store_id", "product_id", "d"]).quantity.sum().reset_index(name="u")
    gd = lh.read("gold", "daily_sales").filter("units > 0").toPandas()
    gd["d"] = pd.to_datetime(gd.sale_date).dt.date
    mm = gt_daily.merge(gd, on=["store_id", "product_id", "d"], how="outer")
    ev.check(st, "gold daily units == ground-truth daily units (every store/product/day)", 0, int(((mm.u.fillna(0) != mm.units.fillna(0))).sum()))

    # ===== model v2 on the complete data; candidate vs champion; rollback; final scoring
    st = "model registry"
    with timer.stage("model_training", batch_id=b3) as rec:
        tr2 = train_and_register(spark, lh, cfg, run_id, tag="v2_after_batch_003")
        rec["records_in"] = tr2["rows"]["train"]
    v2 = tr2["registered"]["version"]
    cmp_val = evaluate_versions(client, cfg, tr2["_val_frame_for_registry"][0], [v1, v2])
    dec2 = promote_if_better(client, cfg, v2, tr2["_val_frame_for_registry"][0])
    ev.check(st, "two registry versions exist", 2, len(client.search_model_versions(f"name='{cfg['mlflow']['model_name']}'")))
    ev.check(st, "champion alias resolves to the promoted version", dec2["champion_after"], alias_version(client, cfg, cfg["mlflow"]["champion_alias"]), json.dumps(dec2, default=str))
    sample = tr2["_val_frame_for_registry"][0].head(200)
    # Switch the champion alias to the version that is NOT currently champion, so the switch is never a no-op.
    # If v2 was promoted this is a genuine rollback to v1; if v2 was rejected it is an alias-switch drill to v2.
    champ_now = dec2["champion_after"]
    rb_target = v1 if champ_now != v1 else v2
    rb_kind = "rollback" if champ_now == v2 else "alias-switch drill (candidate was not promoted)"
    rb = rollback(client, cfg, rb_target, sample)
    rb["kind"], rb["champion_before_drill"] = rb_kind, champ_now
    ev.check(st, f"{rb_kind}: alias moved v{champ_now} -> v{rb_target} and the model loads/scores through the alias",
             True, bool(rb["verified_by_loading_alias"] and rb["champion_after"] != champ_now), json.dumps(rb))
    restored = rollback(client, cfg, dec2["champion_after"], sample)
    ev.check(st, "roll-forward: champion restored to the promoted version", dec2["champion_after"], restored["champion_after"])
    with timer.stage("batch_inference", batch_id=b3) as rec:
        p3 = predict_batch(spark, lh, cfg, run_id)
        rec["records_in"] = p3["rows_scored"]
    pred = lh.read("gold", "predictions")
    n_series = lh.read("gold", "daily_sales").select("store_id", "product_id").distinct().count()
    ev.check("8 prediction keys", "prediction keys unique after final scoring (3 origins)", pred.count(), pred.select("store_id", "product_id", "origin_date", "target_date").distinct().count())
    ev.check("8 prediction keys", "rows == origins x series x horizon", 3 * n_series * 7, pred.count())
    p3b = predict_batch(spark, lh, cfg, run_id)
    ev.check("8 prediction keys", "re-scoring final origin inserts 0 rows (idempotent upsert)", 0, p3b["rows_inserted"])

    # ===== failure injection: broken upstream batch must fail loudly and change nothing
    st = "pipeline failure handling"
    fp_before = silver_sales_fingerprint(lh)
    bad = _make_bad_batch(cfg, b3)
    failed = False
    try:
        ingest_batch(spark, lh, cfg, bad, run_id)
    except RuntimeError as e:
        failed = "SCHEMA_MISMATCH" in str(e)
    ev.check(st, "batch with missing required column raises SCHEMA_MISMATCH", True, failed)
    ev.check(st, "failure recorded in ops.batch_log with status FAILED", 1, lh.read_ops("batch_log").filter((F.col("batch_id") == bad) & (F.col("status") == "FAILED")).count())
    ev.check(st, "silver untouched by the failed batch", fp_before, silver_sales_fingerprint(lh))

    # ===== monitoring
    with timer.stage("monitoring") as rec:
        feats = to_pandas_features(lh.read("gold", "features_daily").drop("_silver_version", "_run_id", "_built_at"))
        mx = feats.origin_date.max()
        cur_days, ref_days = cfg["monitoring"]["current_days"], cfg["monitoring"]["reference_days"]
        cur_w = feats[feats.origin_date > mx - pd.Timedelta(days=cur_days)]
        ref_w = feats[(feats.origin_date <= mx - pd.Timedelta(days=cur_days)) & (feats.origin_date > mx - pd.Timedelta(days=cur_days + ref_days))]
        drift_feat, drift_sum = shift_experiment(ref_w, cur_w, cfg)
        rec["records_in"] = len(cur_w)
    ops = operational_checks(spark, lh, cfg, p3)
    val_wape = tr2["results"][tr2["selection"]["selected"]]["val"]["wape"]
    perf = realised_accuracy(spark, lh, cfg, val_wape)
    total_secs = time.perf_counter() - t_all

    # ===== storage + benchmark
    storage = {layer: dir_size_bytes(str(Path(cfg["paths"]["lakehouse_dir"]) / layer)) for layer in ("bronze", "silver", "gold", "ops")}
    storage["raw_csv"] = dir_size_bytes(cfg["paths"]["raw_dir"])
    storage["mlflow_store"] = dir_size_bytes(cfg["paths"]["mlflow_dir"])
    pipeline_rows = sum(timer.rows[i].get("records_in") or 0 for i in range(len(timer.rows)) if timer.rows[i]["stage"] == "silver_transform")
    result = dict(run_id=run_id, manifest=manifest, timer=timer.rows, evidence=ev.rows, tr1=tr1, tr2=tr2, dec1=dec1, dec2=dec2, rollback=rb,
                  restored=restored, cmp_val=cmp_val, drift_feat=drift_feat, drift_sum=drift_sum, ops=ops, perf=perf,
                  p1=p1, p2=p2, p3=p3, storage=storage, total_seconds=total_secs, full_refresh_seconds=full_secs,
                  incremental_seconds=[r for r in timer.rows if r["stage"] == "gold_incremental_batch_003"][0]["seconds"],
                  silver_input_rows=pipeline_rows, s1=s1, s2=s2, s3=s3, g1=g1, g3=g3, v1=v1, v2=v2, bad_batch=bad,
                  dq_rows=len(all_pipeline_dq), features_rows=lh.count("gold", "features_daily"), series=n_series)
    export_reports(spark, lh, cfg, reports)
    result["registry"] = registry_evidence(client, cfg)
    result["lineage"] = lh.read_ops("lineage").toPandas()
    result["delta_history"] = {f"{lyr}.{t}": lh.history(lyr, t).toPandas().assign(table=f"{lyr}.{t}") for lyr, t in
                               [("bronze", "sales_transactions"), ("silver", "sales_transactions"), ("silver", "quarantine_sales"),
                                ("gold", "daily_sales"), ("gold", "features_daily"), ("gold", "predictions")]}
    result["recon_ok"] = recon_ok
    spark_conf = {"master": cfg["spark"]["master"], "shuffle_partitions": cfg["spark"]["shuffle_partitions"], "driver_memory": cfg["spark"]["driver_memory"]}
    result["env"] = {**env_info(), **git_info(ROOT), "spark_conf": spark_conf}
    return result
