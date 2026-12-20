"""Write every required report from an experiment result (all numbers come from the executed run)."""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.common.config import ROOT
from src.common.util import write_json
from src.pipeline import figures as fg

CENTRAL = Path(os.environ["RETAIL_CENTRAL_REPORTS"]) if os.environ.get("RETAIL_CENTRAL_REPORTS") else ROOT / "reports"


def _md(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    if df.empty:
        return "_(none)_\n"
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "|".join(["---"] * len(d.columns)) + "|\n"
    return head + "\n".join("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |" for r in d.itertuples(index=False)) + "\n"


def benchmark_frame(cfg, res) -> pd.DataFrame:
    rows = []
    ds = cfg["dataset"]
    scale = {"profile": cfg["profile"], "stores": ds["n_stores"], "products": ds["n_products"], "series": res["series"],
             "event_days": sum(b["days"] for b in ds["batches"])}
    for r in res["timer"]:
        sec = r["seconds"]
        n = r.get("records_in")
        rows.append({**scale, "stage": r["stage"], "batch_id": r.get("batch_id", ""), "records_in": n, "seconds": round(sec, 4),
                     "records_per_second": round(n / sec, 1) if n and sec > 0 else None, "detail": r.get("detail", "")})
    rows.append({**scale, "stage": "pipeline_total_runtime", "batch_id": "", "records_in": res["silver_input_rows"], "seconds": round(res["total_seconds"], 3),
                 "records_per_second": round(res["silver_input_rows"] / res["total_seconds"], 1), "detail": "whole experiment incl. data generation, training x2, monitoring"})
    inc, full = res["incremental_seconds"], res["full_refresh_seconds"]
    rows.append({**scale, "stage": "gold_incremental_vs_full_ratio", "batch_id": "batch_003", "records_in": None, "seconds": None, "records_per_second": None,
                 "detail": f"incremental {inc:.2f}s vs full {full:.2f}s (identical output verified)"})
    for k, v in res["storage"].items():
        rows.append({**scale, "stage": f"storage_bytes_{k}", "batch_id": "", "records_in": None, "seconds": None, "records_per_second": v, "detail": f"{v/1e6:.2f} MB"})
    return pd.DataFrame(rows)


def merge_central_benchmark(df: pd.DataFrame, profile: str) -> None:
    CENTRAL.mkdir(exist_ok=True)
    p = CENTRAL / "pipeline_benchmark.csv"
    old = pd.read_csv(p) if p.exists() else pd.DataFrame()
    if not old.empty:
        old = old[old.profile != profile]
    out = pd.concat([old, df], ignore_index=True)
    order = {"demo": 0, "m5": 1, "tiny": 2}
    out["_o"] = out.profile.map(order).fillna(9)
    out.sort_values("_o", kind="stable").drop(columns="_o").to_csv(p, index=False)


def aggregate_benchmarks() -> str:
    return f"central benchmark file: {CENTRAL / 'pipeline_benchmark.csv'}"


def model_comparison_frame(res) -> pd.DataFrame:
    rows = []
    tr = res["tr2"]
    sel = tr["selection"]["selected"]
    for name, r in tr["results"].items():
        for split in ("val", "test"):
            m = r[split]
            rows.append({"comparison_type": "benchmark", "model": name, "version": "", "split": split, "mae": m["mae"], "rmse": m["rmse"], "wape": m["wape"],
                         "bias_units": m["bias"], "rel_bias": m["rel_bias"], "n": m["n"], "train_seconds": r["train_seconds"],
                         "inference_seconds": r[f"{split}_inference_seconds"],
                         "inference_ms_per_1k_rows": 1000 * r[f"{split}_inference_seconds"] / m["n"] * 1000 if m["n"] else None,
                         "selected_by_frozen_rule": name == sel, "notes": json.dumps(r["params"], default=str)})
    for r in res["cmp_val"].itertuples():
        rows.append({"comparison_type": "registry_versions_on_current_validation_window", "model": r.selected_model, "version": r.version, "split": "val",
                     "mae": r.mae, "rmse": r.rmse, "wape": r.wape, "bias_units": r.bias, "rel_bias": r.rel_bias, "n": r.n, "train_seconds": None,
                     "inference_seconds": None, "inference_ms_per_1k_rows": None,
                     "selected_by_frozen_rule": r.version == res["dec2"]["champion_after"], "notes": f"train_period_end={r.train_period_end}"})
    v1 = res["tr1"]
    for name, r in v1["results"].items():
        for split in ("val", "test"):
            m = r[split]
            rows.append({"comparison_type": "benchmark_v1_after_batch_001", "model": name, "version": "", "split": split, "mae": m["mae"], "rmse": m["rmse"],
                         "wape": m["wape"], "bias_units": m["bias"], "rel_bias": m["rel_bias"], "n": m["n"], "train_seconds": r["train_seconds"],
                         "inference_seconds": r[f"{split}_inference_seconds"], "inference_ms_per_1k_rows": None,
                         "selected_by_frozen_rule": name == v1["selection"]["selected"], "notes": "trained on data available after batch_001"})
    return pd.DataFrame(rows)


def write_all_reports(cfg, res) -> None:
    out = Path(cfg["paths"]["reports_dir"])
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    # --- CSVs
    bench = benchmark_frame(cfg, res)
    bench.to_csv(out / "pipeline_benchmark.csv", index=False)
    merge_central_benchmark(bench, cfg["profile"])
    idem = pd.DataFrame(res["evidence"])
    idem.to_csv(out / "idempotency_results.csv", index=False)
    cmp_df = model_comparison_frame(res)
    cmp_df.to_csv(out / "model_comparison.csv", index=False)
    df, ds = res["drift_feat"].copy(), res["drift_sum"].copy()
    df.insert(0, "row_type", "feature")
    ds.insert(0, "row_type", "scenario_summary")
    pd.concat([df, ds], ignore_index=True).to_csv(out / "drift_monitoring.csv", index=False)
    res["ops"].to_csv(out / "monitoring_checks.csv", index=False)
    res["perf"].to_csv(out / "forecast_accuracy_realised.csv", index=False)
    res["lineage"].drop(columns=["logged_at"]).drop_duplicates().to_csv(out / "lineage_edges.csv", index=False)
    pd.concat([h for h in res["delta_history"].values()]).assign(operationParameters=lambda d: d.operationParameters.astype(str),
                                                                 operationMetrics=lambda d: d.operationMetrics.astype(str)).to_csv(out / "delta_history_summary.csv", index=False)
    write_json(out / "mlflow_registry_evidence.json", {"registry": res["registry"], "promotion_decision_v1": res["dec1"], "promotion_decision_v2": res["dec2"],
                                                       "rollback_test": res["rollback"], "roll_forward_test": res["restored"],
                                                       "benchmark_summaries": {"v1": {"selection": res["tr1"]["selection"], "registered": res["tr1"]["registered"]},
                                                                               "v2": {"selection": res["tr2"]["selection"], "registered": res["tr2"]["registered"]}}})
    # --- figures
    recon = pd.read_csv(out / "reconciliation_results.csv")
    fg.architecture(figs / "architecture.png")
    fg.lineage(res["lineage"], figs / "data_lineage.png")
    fg.benchmark(bench, figs / "benchmark_stage_times.png", figs / "benchmark_throughput.png")
    fg.model_comparison(cmp_df, figs / "model_comparison.png")
    fg.drift(res["drift_feat"], res["drift_sum"], cfg, figs / "drift_shift_experiment.png")
    fg.reconciliation(recon, figs / "reconciliation_by_category.png")
    # --- metrics.json
    tr = res["tr2"]
    sel = tr["selection"]["selected"]
    dq = pd.read_csv(out / "data_quality_report.csv")
    summ = dq[(dq.section == "summary") & (dq.run_type == "INITIAL")].pivot_table(index="batch_id", columns="check_name", values="observed", aggfunc="first")
    metrics = {
        "profile": cfg["profile"], "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "processed_records": {"sales_rows_ingested_all_batches": res["manifest"]["total_sales_rows_all_batches"],
                              "silver_input_rows_all_batches": res["silver_input_rows"], "accepted_silver_transactions_final": res["manifest"]["ground_truth_rows"],
                              "gold_daily_sales_rows": res["g3"]["daily_sales_rows"], "gold_feature_rows": res["features_rows"], "series": res["series"]},
        "data_quality": {b: {k: (None if pd.isna(v) else float(v)) for k, v in row.items()} for b, row in summ.to_dict("index").items()},
        "idempotency": {"checks": len(idem), "passed": int(idem.passed.sum()), "failed": int((~idem.passed).sum())},
        "model": {"selected_by_frozen_rule": sel, "accepted_challenger": tr["selection"]["accepted"], "best_challenger": tr["selection"]["best_challenger"],
                  "val_wape_baseline": tr["selection"]["val_wape_baseline"], "val_wape_challenger": tr["selection"]["val_wape_challenger"],
                  "relative_wape_improvement_on_val": tr["selection"]["relative_wape_improvement"],
                  "test": {n: {k: tr["results"][n]["test"][k] for k in ("mae", "rmse", "wape", "bias", "rel_bias")} for n in tr["results"]},
                  "val": {n: {k: tr["results"][n]["val"][k] for k in ("mae", "rmse", "wape", "bias", "rel_bias")} for n in tr["results"]},
                  "train_seconds": {n: tr["results"][n]["train_seconds"] for n in tr["results"]},
                  "test_inference_seconds": {n: tr["results"][n]["test_inference_seconds"] for n in tr["results"]},
                  "split_bounds": tr["bounds"], "rows": tr["rows"]},
        "mlflow": {"registered_model_versions": [v["version"] for v in res["registry"]["versions"]], "aliases": res["registry"]["aliases"],
                   "promotion_v2": {k: res["dec2"].get(k) for k in ("promoted", "reason", "champion_before", "champion_after", "champion_val_wape", "candidate_val_wape")},
                   "rollback_verified": res["rollback"]["verified_by_loading_alias"]},
        "monitoring": {"shift_experiment": res["drift_sum"][["scenario", "demand_multiplier", "affected_share", "n_alert", "max_psi", "drift_detected", "outcome"]].to_dict("records"),
                       "operational_checks": res["ops"].to_dict("records")},
        "benchmark": {"total_pipeline_seconds": res["total_seconds"], "incremental_gold_seconds": res["incremental_seconds"], "full_gold_seconds": res["full_refresh_seconds"]},
        "evidence_checks_passed": f"{int(idem.passed.sum())}/{len(idem)}",
    }
    write_json(out / "metrics.json", metrics)
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
    write_json(out / "run_manifest.json", {
        "run_id": res["run_id"], "profile": cfg["profile"], "generated_at_utc": datetime.now(timezone.utc).isoformat(), "config_sha256": cfg_hash,
        "environment": res["env"], "dataset": {"source": cfg["dataset"]["source"], "seed": cfg["dataset"]["seed"], "stores": cfg["dataset"]["n_stores"],
                                             "products": cfg["dataset"]["n_products"], "batches": cfg["dataset"]["batches"],
                                             "generation_manifest": res["manifest"]},
        "delta_versions": {k: int(v["version"].max()) for k, v in res["delta_history"].items()},
        "mlflow": {"tracking_store": "sqlite (local)", "registered_model": res["registry"]["registered_model"], "aliases": res["registry"]["aliases"],
                   "benchmark_run_ids": {"v1": res["tr1"]["parent_run_id"], "v2": res["tr2"]["parent_run_id"]}},
        "commands": ["make setup", "make reproduce"], "wall_clock_seconds": res["total_seconds"],
        "cloud_execution": "NONE - no Databricks/Azure resources were used or contacted"})
    (out / "architecture.md").write_text(_architecture_md(res))
    (out / "monitoring_report.md").write_text(_monitoring_md(cfg, res))
    (out / "evaluation_report.md").write_text(_evaluation_md(cfg, res, bench, idem, cmp_df, dq, recon))


def _architecture_md(res) -> str:
    lin = res["lineage"]
    edges = sorted({(("raw CSV batches" if str(s).endswith(".csv") else s), r.target) for r in lin.itertuples() for s in str(r.sources).split(",")})
    mer = "\n".join(f"    {a.replace('.', '_').replace(' ', '_')}[\"{a}\"] --> {b.replace('.', '_')}[\"{b}\"]" for a, b in edges)
    return f"""# Architecture

![architecture](figures/architecture.png)

## Layers

| Layer | Tables (Delta) | Purpose |
|---|---|---|
| Bronze | `bronze.*` (7 source tables) | Immutable raw ingestion. Original columns as strings + `_batch_id`, `_source_file`, `_ingested_at`, `_source_record_hash`, `_dup_ordinal`, `_row_key`. Inserted with `MERGE ... WHEN NOT MATCHED`, so replays cannot duplicate rows. |
| Silver | `silver.sales_transactions`, `silver.stores/products/calendar/prices/promotions/inventory_snapshots`, `silver.quarantine_sales`, `silver.quarantine_dimensions`, `silver.sales_corrections_audit` | Typed, validated, deduplicated, referentially checked data. Corrections and late arrivals handled with Delta `MERGE`. Invalid rows are quarantined, never dropped silently. |
| Gold | `gold.daily_sales`, `gold.inventory_daily`, `gold.price_daily`, `gold.promo_daily`, `gold.features_daily`, `gold.training_labels`, `gold.predictions`, `gold.rpt_*` | Dense store x product x day demand, point-in-time features (Spark SQL), labels, predictions and BI reporting tables. |
| Ops | `ops.batch_log`, `ops.ingestion_log`, `ops.reconciliation`, `ops.dq_results`, `ops.change_log`, `ops.gold_consumed`, `ops.lineage` | Batch tracking, idempotency, lineage, data-quality results, incremental-processing bookkeeping. |

## Incremental processing
1. Bronze skips a batch already recorded as `INGESTED` (checksum of the batch manifest must match, otherwise the run fails with `BATCH_CONTENT_CHANGED`).
2. Silver classifies each bronze row into exactly one reconciliation category and MERGEs only `ACCEPTED_NEW` / `ACCEPTED_CORRECTION` rows.
3. Silver writes the earliest affected **event date** to `ops.change_log`; Gold recomputes only event dates `>=` that date (plus look-back context) with `replaceWhere`.
4. Event time (`txn_ts`) and ingestion time (`_ingested_at`, `first_ingested_at`) are stored separately; lateness is measured against the silver watermark (max event date accepted so far).

## Lineage (captured at run time in `ops.lineage`, rendered from this run)

![lineage](figures/data_lineage.png)

```mermaid
flowchart LR
{mer}
```
"""


def _monitoring_md(cfg, res) -> str:
    m = cfg["monitoring"]
    ds = res["drift_sum"]
    perf = res["perf"]
    top = res["drift_feat"][res["drift_feat"].scenario == "strong"].sort_values("psi", ascending=False).head(8)[["feature", "psi", "ks_stat", "mean_shift_pct", "status"]]
    return f"""# Monitoring report (example, generated by the executed run `{res['run_id']}`)

## 1. Operational checks
{_md(res['ops'])}
## 2. Realised forecast accuracy (predictions made earlier vs actuals that arrived later)
{_md(perf) if len(perf) else '_no realised actuals yet_'}
Alert rules: |relative bias| > {m['bias_alert']:.0%} -> BIAS; WAPE > validation WAPE x (1 + {m['wape_degradation_alert']:.0%}) -> ACCURACY.

## 3. Data drift - controlled distribution-shift experiment
Reference window: last {m['reference_days']} origin days before the current window; current window: last {m['current_days']} origin days.
Shift is injected into the **current-window feature table** (demand lags/rolling stats scaled for a random {m['shift_scenarios'][1]['affected_share']:.0%} of series; the `price_hike` scenario also scales price features and lowers demand).

Alert rule: **drift alert when >= {m['min_features_alert']} monitored features have PSI > {m['psi_alert']}** (PSI > {m['psi_warn']} = warning). KS p-value (< {m['ks_pvalue']}) is reported but not used for alerting because with thousands of rows it flags immaterial shifts.

{_md(ds[['scenario','demand_multiplier','affected_share','price_multiplier','n_features','n_alert','n_warn','max_psi','drift_detected','outcome']])}
Top PSI features in the `strong` scenario:
{_md(top)}
![drift](figures/drift_shift_experiment.png)

## 4. Limitations of this monitoring (read before trusting it)
* The shift is **injected synthetically at the feature level**; it proves the detector reacts to a known change, not that it would catch every real-world failure mode.
* PSI levels (0.10 warn / 0.20 alert) are the usual rules of thumb. The **alert rule itself was refined after looking at an early run on the small `tiny` profile**: a feature alerts at PSI > 0.20, or at PSI > 0.10 with a significant KS test, and the planned promo-calendar features are reported but not counted (they differ between any two windows). Results on `tiny` are therefore *not* an independent test; the `demo` and `m5` runs were evaluated with the rule frozen. The `mild` scenario (+10% demand on 30% of series) is the sensitivity edge - see the outcome column for what was actually detected or missed. Several shifts are missed on some profiles: with many series, a change confined to 30% of them barely moves the pooled feature distribution, so this detector is a coarse tripwire, not a sensitive one.
* Reference and current windows are short ({m['reference_days']} / {m['current_days']} days), so natural seasonality, promotions and stock-outs can move PSI without any fault (false-positive risk). The `none` scenario measures this on the real windows.
* Data-drift detection uses features only; it is blind to concept drift (changed relationship between features and demand). Realised bias/WAPE monitoring covers that but only after actuals arrive (>= 7 days).
* Freshness is evaluated against the logical batch date, not wall-clock time, because the data is simulated.
* There is no alert routing (email/Slack/pager) in this repository; alerts are rows in CSV/Delta tables and exit codes.
"""


def _evaluation_md(cfg, res, bench, idem, cmp_df, dq, recon) -> str:
    tr = res["tr2"]
    sel = tr["selection"]
    env = res["env"]
    ds = cfg["dataset"]
    tl = tr["results"]
    test_tbl = pd.DataFrame([{"model": n, **{k: tl[n]["test"][k] for k in ("mae", "rmse", "wape", "bias", "rel_bias")}, "train_s": tl[n]["train_seconds"],
                              "test_inference_s": tl[n]["test_inference_seconds"], "selected": n == sel["selected"]} for n in tl])
    val_tbl = pd.DataFrame([{"model": n, **{k: tl[n]["val"][k] for k in ("mae", "rmse", "wape", "bias", "rel_bias")}} for n in tl])
    bsum = bench[bench.stage.isin(["generate_data", "bronze_ingest", "silver_transform", "silver_replay", "gold_initial_build", "gold_incremental_batch_002",
                                   "gold_incremental_batch_003", "gold_full_refresh_after_batch_003", "gold_features", "model_training", "batch_inference", "monitoring",
                                   "pipeline_total_runtime"])][["stage", "batch_id", "records_in", "seconds", "records_per_second"]]
    dqs = dq[(dq.section == "summary") & (dq.run_type == "INITIAL")].pivot_table(index="check_name", columns="batch_id", values="observed", aggfunc="first").reset_index()
    checks = dq[(dq.section == "check") & (dq.run_type == "INITIAL")][["batch_id", "check_name", "scope", "status", "observed", "threshold"]]
    rc = recon[(recon.table_name == "sales_transactions") & (recon.run_type == "INITIAL")].pivot_table(index="category", columns="batch_id", values="row_count", aggfunc="sum").reset_index()
    rcr = recon[(recon.table_name == "sales_transactions") & (recon.run_type == "REPLAY") & (recon.row_count > 0)][["batch_id", "category", "row_count"]]
    reg = res["registry"]
    reg_tbl = pd.DataFrame([{"version": v["version"], "model": v["tags"].get("selected_model"), "aliases": ",".join(v["aliases"]), "val_wape": v["tags"].get("val_wape"),
                             "train_period_end": v["tags"].get("train_period_end"), "run_id": v["run_id"][:12]} for v in reg["versions"]])
    trials = pd.DataFrame(tr["trials"])
    trials["params"] = trials["params"].map(lambda p: json.dumps(p, default=str))
    return f"""# Evaluation report - profile `{cfg['profile']}`

> Generated by `python -m src.cli experiment --profile {cfg['profile']}`; every number below was measured in that run
> (run id `{res['run_id']}`). Nothing was extrapolated. Cloud execution: **none**.

## 1. Setup
* Data: **{ds['source']}** ({ds['n_stores']} stores x {ds['n_products']} products = {res['series']} series; {sum(b['days'] for b in ds['batches'])} event days in 3 batches
  {[b['days'] for b in ds['batches']]}), seed {ds['seed']}.
* Hardware / software: {env['cpu_model']} x{env['cpu_count']} cores, {env['memory_total']} RAM; {env['platform']}; Python {env['python']}; {env['java']};
  PySpark {env['pyspark']}; delta-spark {env['delta_spark']}; MLflow {env['mlflow']}; LightGBM {env['lightgbm']}; scikit-learn {env['scikit_learn']}.
  Spark: `{env['spark_conf']}`. Git: `{env['git_commit'][:12]}` (dirty={env['git_dirty']}).

## 2. Pipeline correctness evidence ({int(idem.passed.sum())}/{len(idem)} checks passed)
Experiment: ingest batch_001 -> full pipeline -> replay the same batch -> corrections (batch_002) -> late arrivals (batch_003) -> compare to ground truth -> prediction-key uniqueness.

{_md(idem[['step','check','expected','observed','passed']].assign(expected=lambda d: d.expected.str.slice(0,60), observed=lambda d: d.observed.str.slice(0,60)))}
Full-precision values and details: `idempotency_results.csv`.

## 3. Data quality & reconciliation
Every input row lands in exactly one category (`reconciliation_results.csv`; first-run counts equal the generator's injected-defect manifest).

{_md(rc)}
Replay of batch_001 (all rows must be duplicates or re-quarantined, none new):
{_md(rcr)}
Summary metrics per batch:
{_md(dqs)}
Check results (initial runs):
{_md(checks)}
![reconciliation](figures/reconciliation_by_category.png)

## 4. Performance (measured locally; single machine; not a production-scale claim)
{_md(bsum, '{:.3f}')}
Incremental gold refresh after batch_003 took **{res['incremental_seconds']:.2f}s**; a full refresh took **{res['full_refresh_seconds']:.2f}s**; outputs were verified identical.
At this data size local Spark overhead dominates, so the incremental/full ratio says little about production behaviour.
Storage (bytes): {json.dumps(res['storage'])}.

![durations](figures/benchmark_stage_times.png)
![throughput](figures/benchmark_throughput.png)

## 5. Forecasting benchmark (7-day horizon, direct multi-horizon)
Chronological splits by *target date*: {json.dumps(tr['bounds'])}; rows {tr['rows']}.
Model selection **frozen on validation before the test set was evaluated** (`selection_frozen.json` in MLflow, sha256 `{sel['selection_sha256'][:16]}...`).
Acceptance criteria: challenger needs >= {sel['criteria']['min_relative_wape_improvement']:.0%} relative validation-WAPE improvement over seasonal naive AND |relative bias| <= {sel['criteria']['max_abs_relative_bias']:.0%}.
Outcome: best challenger **{sel['best_challenger']}**, improvement {sel['relative_wape_improvement']:.1%}, challenger bias {sel['val_rel_bias_challenger']:+.2%} -> **{'ACCEPTED' if sel['accepted'] else 'REJECTED, baseline kept'}**; selected model: **{sel['selected']}**.

Validation:
{_md(val_tbl)}
Test (reported once, after the freeze):
{_md(test_tbl)}
WAPE = sum|error|/sum(actual); `bias` = mean(pred - actual) in units; `rel_bias` = sum(pred - actual)/sum(actual).
Hyper-parameter trials (validation only): 
{_md(trials[['model','params','val_wape','train_seconds']])}
![models](figures/model_comparison.png)

Model v1 was trained after batch_001 only; v2 after all batches. Registry versions compared on the *same* current validation window:
{_md(res['cmp_val'])}
Promotion decision for v2: `{json.dumps({k: res['dec2'].get(k) for k in ('promoted','reason','champion_before','champion_after','champion_val_wape','candidate_val_wape')}, default=str)}`.
Caveat: v2's validation window was used for its early stopping/selection, so the v1-vs-v2 comparison favours v2 slightly.

## 6. MLflow registry (local sqlite backend)
{_md(reg_tbl)}
Aliases: `{reg['aliases']}`. Rollback test: `{json.dumps(res['rollback'])}`.
Registration, aliasing, loading through `models:/{reg['registered_model']}@champion`, scoring and rollback were executed and are asserted in `idempotency_results.csv`
(rows under step "model registry"); raw registry dump in `mlflow_registry_evidence.json`.

## 7. Monitoring
See `monitoring_report.md` (shift experiment, realised accuracy, operational checks).

## 8. Honest limitations
* Synthetic data is generated by a simple demand model (Poisson-gamma + weekday/promo/price effects); model accuracy numbers say little about real retail data.
* The M5 profile is a separate, secondary run (see README).
* Local single-node Spark at tiny scale; throughput numbers are not transferable to a cluster.
* Cloud (Databricks/Azure DevOps) artefacts are validated for syntax only; they were never executed.
"""


def monitor_only(spark, lh, cfg) -> str:
    import mlflow  # noqa: F401

    from src.monitoring.drift import shift_experiment
    from src.monitoring.performance import operational_checks, realised_accuracy
    from src.training.dataset import to_pandas_features
    from src.training.train import mlflow_setup

    client = mlflow_setup(cfg)
    out = Path(cfg["paths"]["reports_dir"])
    out.mkdir(parents=True, exist_ok=True)
    feats = to_pandas_features(lh.read("gold", "features_daily").drop("_silver_version", "_run_id", "_built_at"))
    mx = feats.origin_date.max()
    m = cfg["monitoring"]
    cur = feats[feats.origin_date > mx - pd.Timedelta(days=m["current_days"])]
    ref = feats[(feats.origin_date <= mx - pd.Timedelta(days=m["current_days"])) & (feats.origin_date > mx - pd.Timedelta(days=m["current_days"] + m["reference_days"]))]
    df, ds = shift_experiment(ref, cur, cfg)
    df.insert(0, "row_type", "feature")
    ds.insert(0, "row_type", "scenario_summary")
    pd.concat([df, ds], ignore_index=True).to_csv(out / "drift_monitoring.csv", index=False)
    ops = operational_checks(spark, lh, cfg, None)
    ops.to_csv(out / "monitoring_checks.csv", index=False)
    mv = client.get_model_version_by_alias(cfg["mlflow"]["model_name"], cfg["mlflow"]["champion_alias"])
    perf = realised_accuracy(spark, lh, cfg, float(mv.tags.get("val_wape", "nan")))
    perf.to_csv(out / "forecast_accuracy_realised.csv", index=False)
    return f"drift scenarios: {ds[['scenario','outcome']].to_dict('records')}; ops: {ops[['check','status']].to_dict('records')}"
