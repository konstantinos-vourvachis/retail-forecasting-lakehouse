# Retail Demand Forecasting Lakehouse

End-to-end, **locally executable** retail demand-forecasting pipeline: PySpark + Delta Lake (medallion architecture),
idempotent incremental ingestion with late arrivals and corrections, data-quality quarantine, point-in-time features,
a 7-day forecast benchmark (seasonal naive vs ridge vs LightGBM), a real MLflow registry with alias-based promotion
and rollback, drift/accuracy monitoring, and Databricks / Azure DevOps / GitHub Actions configuration.

> **Honesty box.** Everything under "Verified locally" below was actually run in one Linux container (4 vCPU, 15 GB RAM,
> Delta Lake *open source*, MLflow with a local SQLite store). **Nothing was run on Databricks, Azure, or Azure DevOps.**
> The primary dataset is **synthetic** (generated with injected defects so that expected outcomes are known).
> A secondary run uses real M5 sales, but its defects are also injected, and it has no inventory or promotion data.
> **GitHub Actions: [run 50635754111](https://github.com/kvourva/retail-forecasting-lakehouse/actions/runs/50635754111) on commit `0032863` passed (lint, config validation, 45 tests, 9m26s). An earlier run failed because bare `pytest` could not import `tests.helpers`; fixed. Runs after that commit change only reports and README text.**

## Contents
1. [Executive summary](#1-executive-summary) · 2. [Business problem](#2-business-problem) · 3. [Architecture](#3-architecture)
4. [Repository layout](#4-repository-layout) · 5. [Run it locally](#5-run-it-locally) · 6. [Results (measured)](#6-results-measured)
7. [MLflow workflow](#7-mlflow-workflow) · 8. [CI/CD](#8-cicd-architecture) · 9. [Databricks deployment](#9-databricks-deployment-untested)
10. [Cloud verification status](#10-verification-status) · 11. [Limitations](#11-limitations) · 12. [Troubleshooting](#12-troubleshooting) · 13. [Interview Q&A](#13-interview-qa)

## 1. Executive summary

* **What it does:** ingests daily retail transactions in three batches (180 + 10 + 10 days), validates and de-duplicates them,
  applies corrections and late arrivals with Delta `MERGE`, builds point-in-time features, trains and benchmarks three
  7-day-ahead forecasters, registers the selected model in MLflow, scores in batch, and monitors drift and realised accuracy.
* **Scale actually processed (`demo` profile, 10 stores x 100 products = 1,000 series):**
  128,664 raw sales rows in -> 122,474 accepted silver transactions,
  200,000 dense gold daily rows, 172,000 feature rows. This is a *small* dataset;
  nothing here demonstrates behaviour at production volume.
* **Idempotency/incremental evidence:** 47/47 assertions pass (replay changes nothing,
  corrections change only the corrected keys, late arrivals are flagged/quarantined as designed, incremental gold equals a full rebuild,
  silver equals the generator's ground truth, prediction keys are unique). Details: [`reports/idempotency_results.csv`](reports/idempotency_results.csv).
* **Model:** LightGBM beat seasonal-naive by about 20% in validation WAPE and was accepted by the pre-declared rule
  (WAPE is still ~0.83 - this is noisy, low-volume, store x product x day demand; see limitations).
* **Not done / weak:** no cloud execution of any kind; the drift detector **missed every injected shift on the `demo` profile** (section 6.6); the trainer ran out of memory above 1,000 series (section 6.2).

## 2. Business problem

A retailer needs a 7-day-ahead unit forecast for every store x product to drive replenishment. The data engineering problems
dominate the modelling problem: transactions arrive in batches with duplicates, bad keys, missing prices and timestamps, late
events and later *corrections*; a forecast built on silently wrong data is worse than none. The project therefore treats
(a) re-runnable ingestion, (b) explicit accounting of every rejected row, (c) leakage-free features and (d) controlled model
promotion as first-class requirements.

## 3. Architecture

```mermaid
flowchart LR
  subgraph SRC[Raw batches - CSV + manifest]
    B1[batch_001<br/>180 days] --- B2[batch_002<br/>10 days<br/>+corrections] --- B3[batch_003<br/>10 days<br/>+late + stale]
  end
  SRC --> BR[(Bronze<br/>raw strings + provenance<br/>MERGE on _row_key)]
  BR --> SI[(Silver<br/>typed, validated<br/>MERGE corrections)]
  SI -->|reject| Q[(quarantine_sales<br/>+ reason + payload)]
  SI -->|change_log: earliest affected date| GO[(Gold<br/>daily_sales, features_daily,<br/>training_labels, reports)]
  GO --> TR[Train 3 models<br/>freeze selection<br/>then score test]
  TR --> ML[(MLflow<br/>experiments + registry<br/>alias champion/candidate)]
  ML --> PR[Batch inference<br/>MERGE on store,product,origin,target]
  PR --> GP[(gold.predictions)]
  GP --> MO[Monitoring<br/>drift, bias, freshness,<br/>missing preds, failures]
  OPS[(ops: batch_log, reconciliation,<br/>dq_results, lineage)] -.-> BR & SI & GO
```

**Medallion layers.** *Bronze* keeps every source value as a string plus `_batch_id`, `_source_file`, `_ingested_at`,
`_source_record_hash` and a deterministic `_row_key`; `MERGE ... WHEN NOT MATCHED` on that key makes replays a no-op (genuine in-file
duplicates are preserved, distinguished by an ordinal). *Silver* types and validates; each input row lands in exactly one
reconciliation category, rejects go to a quarantine table with their raw payload, and corrections update the current row while
the old value goes to an audit table. *Gold* builds dense daily series, feature tables (Spark SQL, backward-looking windows only),
labels, predictions and report tables. Gold recomputes only event dates from the earliest change recorded in `ops.change_log`.
Full design: [`reports/architecture.md`](reports/architecture.md); defect -> category mapping: [`docs/expected_validation_outcomes.md`](docs/expected_validation_outcomes.md).

**Lineage.** Every layer writes `ops.lineage` (source table + Delta version -> target table + version + rows changed); rendered edges are in
[`reports/lineage_edges.csv`](reports/lineage_edges.csv) and [`reports/figures/data_lineage.png`](reports/figures/data_lineage.png). Delta history
and version-aware reads (`versionAsOf`) are used by the experiment to prove that only corrected keys changed
([`reports/delta_history_summary.csv`](reports/delta_history_summary.csv)).

**Event time vs ingestion time.** `txn_ts` is event time; `_ingested_at` is ingestion time. The silver watermark is the maximum accepted
event date. A new transaction older than the *previous* watermark is "late" (accepted, flagged, forces an incremental gold rebuild from
that date) unless it is more than `max_lateness_days` (30) behind, in which case it is quarantined as `TOO_LATE`.

**Point-in-time features.** For forecast origin *t* only data with event date <= *t* is used (lags 0-13/21/28, rolling mean/std, sales frequency,
price, stock, product/store attributes). Promotions count only if `announced_date <= t`; calendar features of the *target* day are used because
they are known in advance. Splits are chronological by *target* date. Leakage is tested ([`tests/test_sql_and_features.py`](tests/test_sql_and_features.py)).

## 4. Repository layout

```
configs/            base.yml + profiles: tiny, demo, m5 (real data), dev, prod (Databricks, untested)
src/common/         config loader, Spark session, Lakehouse (Delta I/O, MERGE, history), utils
src/ingestion/      synthetic generator with defects/ground truth; M5 adapter
src/bronze/         idempotent batch ingestion      src/silver/  validation, MERGE, quarantine, DQ checks
src/gold/           incremental/full gold build     src/features/ point-in-time feature SQL
src/training/       datasets, metrics, pyfunc wrapper, benchmark + MLflow registration
src/inference/      registry (promotion, rollback) and batch prediction
src/monitoring/     drift (PSI/KS), realised accuracy, operational checks
src/pipeline/       end-to-end experiment, reports, figures     src/cli.py   command line
sql/                rendered Spark SQL (features, labels, bronze/silver/gold, monitoring)
databricks/         asset bundle, job definitions, entry-point notebook, cluster-policy example   (UNTESTED)
azure-pipelines.yml Azure DevOps pipeline (UNEXECUTED)    .github/workflows/ci.yml  GitHub Actions
tests/              pytest suite (unit, Spark integration, end-to-end)     data/sample/  tiny readable sample
reports/            outputs of the runs described below (committed)        docs/  validation outcomes, Databricks notes
```

## 5. Run it locally

Requirements: Python 3.11, Java 17 or 21, ~5 GB free disk. First run downloads Delta jars from Maven (Ivy cache).

```bash
make setup                 # venv + locked dependencies (requirements.lock.txt)
make PROFILE=tiny reproduce   # ~6 min: whole experiment on 80 series -> data/run_reports/tiny
make reproduce             # demo profile (default), ~10 min -> reports/
```

Step by step (each target is idempotent and was run in this order on the `tiny` profile with no activated venv):

```bash
make PROFILE=tiny generate-data ingest transform train predict monitor
make test                  # full suite (about 8 min here; the end-to-end fixture runs the whole tiny experiment once)
make mlflow                # UI on http://127.0.0.1:5000 (needs the run above)
make m5                    # optional: real M5 subset; needs data/external/m5 (CC BY 4.0, download via Zenodo record 12636070)
```

M5 files are never committed (`data/external/` is git-ignored). Docker: `docker build` / `docker-compose.yml` are provided but were **not built or run** here.

## 6. Results (measured)

All numbers below are copied from the files in [`reports/`](reports/) produced by `make PROFILE=demo reproduce` at commit `0032863`
(`git_dirty=False`), on 4 vCPU / 15.7 GiB, Python 3.11.18, Spark 3.5.3, Delta 3.2.1,
MLflow 2.17.2, `local[4]`. The `tiny` and `m5` runs used the same commit. They describe this machine and this synthetic data only; do **not** extrapolate them to production volume.

### 6.1 Records processed

128,664 sales rows across 3 batches -> 122,474 accepted transactions (final, after corrections) in silver;
1,000 store x product series; 200,000 gold daily rows; 172,000 feature rows; 7,000 predictions per forecast origin.

### 6.2 Pipeline benchmark (`demo`)

| stage | calls | records | seconds | records/s |
|---|---|---|---|---|
| bronze_ingest | 3 | 360,134 | 42.627 | 8,449 |
| silver_transform | 3 | 128,664 | 91.989 | 1,399 |
| silver_replay | 1 | 113,737 | 27.311 | 4,164 |
| gold_initial_build | 1 | 180,000 | 19.804 | 9,089 |
| gold_full_refresh_after_batch_003 | 1 | 200,000 | 20.007 | 9,997 |
| model_training | 2 | 1,428,000 | 186.660 | 7,650 |
| batch_inference | 3 | 21,000 | 12.583 | 1,669 |
| monitoring | 1 | 14,000 | 7.142 | 1,960 |

`bronze_ingest` counts rows of **all seven** source tables (not just sales). Incremental vs full gold (same final state, verified equal):

| gold build | seconds | gold input rows |
|---|---|---|
| gold_incremental_batch_002 | 18.831 | 190,000 |
| gold_incremental_batch_003 | 22.975 | 200,000 |
| gold_full_refresh_after_batch_003 | 20.007 | 200,000 |

At this size the incremental gold build is *not* faster than a full refresh (fixed Spark job overhead dominates); the incremental design is justified by
correctness tests and by scaling behaviour I did **not** measure. Storage after the run: bronze 49.7 MB, silver 7.0 MB, gold 33.0 MB, ops 39.7 MB, raw_csv 15.7 MB, mlflow_store 10.4 MB.

Across the profiles I ran ([`reports/pipeline_benchmark.csv`](reports/pipeline_benchmark.csv) has every stage):

| profile | series | sales rows (all batches) | end-to-end s | bronze s | silver s | gold build s (3 builds) | training s (2 fits) |
|---|---|---|---|---|---|---|---|
| tiny | 80 | 11,289 | 318.562 | 39.730 | 90.608 | 49.521 | 9.845 |
| demo | 1000 | 128,664 | 549.279 | 42.627 | 91.989 | 61.609 | 186.660 |
| m5 | 900 | 323,279 | 475.265 | 42.712 | 69.243 | 57.357 | 141.440 |

**Scaling limit (measured, not extrapolated).** I also tried larger synthetic profiles. 20 stores x 300 products (6,000 series) was killed by the kernel (out of memory) during the first model fit;
20 x 120 (2,400 series) completed ingestion, silver, gold, the first fit and registration, replay and batches 2-3, and was then killed during the second fit (about 5 GB resident in the Python
process after the first fit, 15 GB machine). The trainer collects the whole feature matrix into one pandas frame, so **1,000 series is the largest size that completed on this machine**; those two
failed attempts produced no reports. Distributed training would be needed beyond this; I did not build it.

### 6.3 Data quality and reconciliation (`demo`)

| batch | input rows | accepted | quarantined | duplicates | corrections applied | superseded/stale | price missing (imputed) | timestamp missing | check pass-rate |
|---|---|---|---|---|---|---|---|---|---|
| batch_001 | 113737 | 110040 | 2016 | 1681 | 0 | 0 | 1121 | 336 | 1.000 |
| batch_002 | 7034 | 6841 | 105 | 88 | 1100 | 0 | 58 | 18 | 1.000 |
| batch_003 | 7893 | 7272 | 410 | 95 | 579 | 116 | 63 | 19 | 0.947 |

Batch 3 intentionally contains too-late rows, so its quarantine rate exceeds the 5% threshold; the DQ report flags it (`FAIL` on `quarantine_rate`) and
that is the *expected* behaviour: batch_003:quarantine_rate=0.0519.
Every input row is in exactly one category and the observed counts equal the generator's injected counts
(`matches_expected`: batch_001=True, batch_002=True, batch_003=True):

| category | batch_001 | batch_002 | batch_003 |
|---|---|---|---|
| ACCEPTED_CORRECTION | 0 | 1100 | 579 |
| ACCEPTED_NEW | 110040 | 5741 | 6693 |
| DUPLICATE_IN_BATCH | 1681 | 88 | 95 |
| QUARANTINED_INVALID_PRODUCT | 560 | 29 | 32 |
| QUARANTINED_INVALID_STORE | 448 | 23 | 25 |
| QUARANTINED_INVALID_TIMESTAMP_RANGE | 112 | 6 | 6 |
| QUARANTINED_MISSING_TIMESTAMP | 336 | 18 | 19 |
| QUARANTINED_NEGATIVE_QUANTITY | 448 | 23 | 25 |
| QUARANTINED_OUTLIER_QUANTITY | 112 | 6 | 6 |
| QUARANTINED_TOO_LATE | 0 | 0 | 297 |
| STALE_REVISION | 0 | 0 | 116 |

### 6.4 Idempotency and incremental processing

47/47 assertions in [`reports/idempotency_results.csv`](reports/idempotency_results.csv) pass, including: re-ingesting a batch is skipped; a *forced* bronze replay inserts 0 rows;
silver business fingerprint and Delta version are unchanged by a replay; corrections touch only the corrected transaction ids (checked through Delta time travel);
late arrivals and stale revisions land in the predicted categories; incremental gold == full gold for all report tables; silver == generator ground truth;
prediction keys are unique and a re-score inserts 0 rows; a batch with a broken schema fails with `SCHEMA_MISMATCH`, is logged `FAILED`, and leaves silver untouched.

### 6.5 Model performance (`demo`, 7-day horizon, chronological split, test touched once after the selection was frozen)

| model | split | mae | rmse | wape | bias (pred-actual) | rel. bias | train s | inference s |
|---|---|---|---|---|---|---|---|---|
| seasonal_naive | val | 1.220 | 2.485 | 1.033 | -0.016 | -0.014 |  | 0.001 |
| seasonal_naive | test | 1.207 | 2.436 | 1.049 | 0.025 | 0.022 |  | 0.001 |
| ridge | val | 1.000 | 1.853 | 0.847 | 0.017 | 0.014 | 7.810 | 0.383 |
| ridge | test | 0.969 | 1.713 | 0.842 | 0.040 | 0.035 |  | 0.352 |
| lightgbm | val | 0.976 | 1.808 | 0.826 | -0.004 | -0.004 | 25.710 | 2.449 |
| lightgbm | test | 0.952 | 1.692 | 0.827 | 0.021 | 0.018 |  | 2.083 |

* Splits (by target date): 2025-05-24 train end; validation 2025-05-25 to 2025-06-21; test 2025-06-22 to 2025-07-19.
* Rule: a challenger replaces the baseline only if validation WAPE improves by >= 3% *and* |relative bias| <= 5%. Selected: **lightgbm**
  (validation WAPE 1.033 -> 0.826, 20.0% better).
  The selection is written to `selection_frozen.json` with a hash *before* test metrics are computed.
* WAPE near 0.8 means the typical absolute error is about 80% of average daily units: at store x product x day level, demand is small and noisy. Part of that is irreducible
  noise in the synthetic generator (Poisson counts); I did not compute an oracle bound, so I cannot say how close to it the models are.
* Model v1 (trained after batch 1 only) vs v2 (all data): v2 validation WAPE 0.8265 vs v1 0.8278 on the same current validation window.
  That is a tie in practical terms; the rule promotes on non-inferiority (`candidate meets rule`), so promotion here reflects "no worse and trained on more data", not a measured accuracy gain.

### 6.6 Monitoring experiment (`demo`)

Controlled shift injected **at the feature level** into the current window (demand x multiplier on 30% of series; `price_hike` also raises price 20%). A feature alerts at PSI > 0.20, or
PSI > 0.10 with a significant KS test; data drift is declared when >= 2 alert-eligible features alert. Planned promo-calendar features are reported but excluded from the count.

| scenario | demand_multiplier | affected_share | n_alert | max_psi | drift_detected | outcome |
|---|---|---|---|---|---|---|
| none | 1.000 | 0.000 | 0 | 0.009 | False | TRUE_NEGATIVE |
| mild | 1.100 | 0.300 | 0 | 0.028 | False | MISSED |
| medium | 1.250 | 0.300 | 0 | 0.028 | False | MISSED |
| strong | 1.500 | 0.300 | 0 | 0.041 | False | MISSED |
| price_hike | 0.800 | 0.300 | 0 | 0.043 | False | MISSED |

This detector is a coarse tripwire: it correctly stays quiet when nothing changed, but on `demo` it **missed every injected shift**, including +50% demand on 30% of series,
because pooling 1,000 series dilutes a change in a minority of them. On the smaller `tiny` profile the strong shift *was* detected, and on M5 only the price hike was
(section 6.7), so sensitivity depends strongly on data size. The alert rule was refined after seeing an early `tiny` run, so `tiny` is not an independent test; `demo` and `m5` ran with the rule frozen.
Operational checks and realised accuracy ([`reports/monitoring_report.md`](reports/monitoring_report.md)):

| check | observed | threshold | status | detail |
|---|---|---|---|---|
| pipeline_failures | 1 | == 0 unexpected | ALERT | bronze:batch_900_bad_schema |
| data_freshness_days | 0 | <= 2 | OK | latest batch date 2025-07-19, latest event 2025-07-19 |
| missing_predictions | 0 | == 0 | OK | scored 7000 of 7000 expected for origin 2025-07-19 |
| prediction_key_uniqueness | 0 | == 0 | OK |  |

(`pipeline_failures` = 1 is the *deliberately injected* bad-schema batch, so that alert is expected.)

| origin_date | model_version | rows_with_actuals | wape | mae | rmse | rel_bias | val_wape_reference | alerts |
|---|---|---|---|---|---|---|---|---|
| 2025-06-29 | 1 | 7000 | 0.832 | 0.961 | 1.753 | 0.016 | 0.826 | NONE |
| 2025-07-09 | 1 | 7000 | 0.825 | 0.952 | 1.688 | -0.004 | 0.826 | NONE |

### 6.7 Secondary run on real M5 data (`m5`)

Real Walmart M5 daily sales (3 stores x 300 top items x 200 days, 323,279 rows after splitting into transaction lines with synthetic timestamps) with the **same injected defects**.
There are no promotions or inventory in M5 (empty tables), store size/format are constants, and timestamps within a day are invented. 47/47 evidence checks pass.

| model | split | mae | rmse | wape | rel_bias |
|---|---|---|---|---|---|
| seasonal_naive | val | 3.895 | 6.286 | 0.645 | 0.010 |
| seasonal_naive | test | 3.916 | 6.125 | 0.624 | -0.012 |
| ridge | val | 3.112 | 4.802 | 0.515 | 0.008 |
| ridge | test | 3.119 | 4.792 | 0.497 | -0.017 |
| lightgbm | val | 3.017 | 4.687 | 0.499 | 0.003 |
| lightgbm | test | 3.021 | 4.628 | 0.481 | -0.014 |

| scenario | demand_multiplier | affected_share | n_alert | max_psi | drift_detected | outcome |
|---|---|---|---|---|---|---|
| none | 1.000 | 0.000 | 0 | 0.009 | False | TRUE_NEGATIVE |
| mild | 1.100 | 0.300 | 0 | 0.011 | False | MISSED |
| medium | 1.250 | 0.300 | 0 | 0.020 | False | MISSED |
| strong | 1.500 | 0.300 | 0 | 0.052 | False | MISSED |
| price_hike | 0.800 | 0.300 | 2 | 0.193 | True | TRUE_POSITIVE |

### 6.8 Tests

**45 tests.** At code commit `9e67f14` the then-42 tests passed (0 failures) in a fresh `git clone`: new virtualenv built only from `requirements.lock.txt` + `pip install --no-deps -e .`, empty environment (no activated venv), Java 21, about 8 minutes. After an automated review found three real bugs (missing declared files skipped, dimension updates and moved correction dates not invalidating gold), I fixed them, added 3 regression tests, and re-ran demo, tiny and m5 on the fixed code (`0032863`). The tests cover config/metrics, generator, SQL/feature correctness and leakage, bronze/silver on hand-made batches (categories, MERGE, replay, schema break, modified batch, missing file, moved date, dimension update), training/monitoring, repo hygiene (secrets, restricted data) and the full end-to-end experiment. `ruff check .` passes. The full 45-test suite also passed on GitHub Actions (Java 17): 45 passed in 9m26s, [run 50635754111](https://github.com/kvourva/retail-forecasting-lakehouse/actions/runs/50635754111), commit `0032863`.

## 7. MLflow workflow

Local SQLite backend under `mlflow_store/<profile>/`. For each training run: parameters, dataset version/hash, feature configuration, split bounds, git commit, timings, validation/test metrics,
a custom `pyfunc` model with **signature and input example**, and the frozen-selection artifact. Registered model `retail_demand_forecaster`; aliases `candidate` and `champion`
(aliases rather than deprecated stages). Executed and asserted in the experiment: register v1 -> promote (no champion yet) -> train v2 -> evaluate v1 and v2 on the *same current validation window* ->
promote only if non-inferior and unbiased -> load through `models:/retail_demand_forecaster@champion` and score -> **alias switch/rollback test** (move the alias to the other version, prove by loading and
scoring, restore). Rollback verified: **True**. In this run v2 was promoted (champion after: v2).
Evidence: [`reports/mlflow_registry_evidence.json`](reports/mlflow_registry_evidence.json) and screenshots of the local MLflow UI taken from this run's store: [registry](reports/figures/mlflow_model_registry.png) (versions, aliases, tags) and [experiment runs](reports/figures/mlflow_experiment_runs.png). Nothing was registered in or deployed to any remote registry or serving endpoint.

## 8. CI/CD architecture

* **GitHub Actions** (`.github/workflows/ci.yml`): checkout, Java 17, Python 3.11, locked install, `ruff`, config validation, full `pytest` on the small profile. No secrets needed. **GitHub Actions: [run 50635754111](https://github.com/kvourva/retail-forecasting-lakehouse/actions/runs/50635754111) on commit `0032863` passed (lint, config validation, 45 tests, 9m26s). An earlier run failed because bare `pytest` could not import `tests.helpers`; fixed. Runs after that commit change only reports and README text.**
* **Azure DevOps** (`azure-pipelines.yml`): Test -> Deploy dev (main) -> Deploy prod (environment approval). Secrets only via variable groups. **Never executed.**
* **Databricks Asset Bundle** (`databricks/`): dev/prod targets, two jobs (daily scoring, weekly training), schedules paused. **Never validated against a workspace** (the CLI was not available).
* `python scripts/validate_configs.py` checks that all of these YAML files parse; that is the only validation they received.

## 9. Databricks deployment (untested)

See [`docs/databricks_deployment.md`](docs/databricks_deployment.md) for steps, secret handling (GitHub secrets, Azure DevOps variable groups/Key Vault, `dbutils.secrets`) and the known gaps
(Unity Catalog registry naming, Auto Loader, table optimisation, alert routing). Dev/prod config examples: `configs/dev.yml`, `configs/prod.yml`; no credentials are stored anywhere in the repo
(`tests/test_repo_hygiene.py` checks for key-shaped strings and restricted data files).

## 10. Verification status

| Capability | Status |
|---|---|
| Synthetic data generation, defect injection, ground truth | Verified locally |
| Bronze/Silver/Gold on Delta Lake OSS, MERGE, time travel, replay idempotency | Verified locally (tests + experiment) |
| Late arrivals, corrections, quarantine, reconciliation | Verified locally |
| Point-in-time features / leakage tests | Verified locally |
| Model benchmark, frozen selection, MLflow tracking + local registry, alias rollback | Verified locally |
| Drift/accuracy monitoring | Verified locally (with the sensitivity limits above) |
| Real M5 run | Verified locally (secondary; synthetic defects) |
| Clean install from lockfile in a fresh clone | Verified locally (see 6.8) |
| GitHub Actions workflow | **GitHub Actions: [run 50635754111](https://github.com/kvourva/retail-forecasting-lakehouse/actions/runs/50635754111) on commit `0032863` passed (lint, config validation, 45 tests, 9m26s). An earlier run failed because bare `pytest` could not import `tests.helpers`; fixed. Runs after that commit change only reports and README text.** |
| Docker image / compose | **Not built, not run** |
| Databricks bundle, jobs, Unity Catalog mode | **Not run** (syntax parsed only) |
| Azure DevOps pipeline | **Not run** (syntax parsed only) |
| Java 17 (used by CI) | **Not run locally** (local runs used Java 21) |
| Behaviour at production volume / on a multi-node cluster | **Unknown** |

## 11. Limitations

* Synthetic primary data: demand is Poisson-gamma with simple effects; results say how the *pipeline* behaves, not how well this approach forecasts a real retailer.
* Small scale (hundreds of thousands of rows, one machine; the single-process trainer ran out of memory at 2,400 series). Incremental gold is not faster than full refresh at this size.
* Forecast accuracy is modest (WAPE ~0.8 on synthetic, ~0.5 on M5) and model v2 vs v1 is a statistical tie.
* Drift shift is injected on features, not on raw data, and the detector misses minority-series shifts on larger profiles. Concept drift is only caught via realised accuracy after actuals arrive.
* Missing prices are imputed from the as-of shelf price, ignoring promo discounts. M5 has no promotions/inventory; its transaction timestamps and all defects are synthetic.
* Late/too-late and correction rates are generator settings, not measured retailer behaviour.
* No streaming ingestion, no Auto Loader, no Unity Catalog run, no Docker run, no cloud run of any pipeline.
* The repository was created **private** (it already existed that way and its visibility was preserved).

## 12. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `JAVA_HOME` / `Unable to locate a Java Runtime` | Install JDK 17 or 21 and ensure `java -version` works |
| First Spark start is slow, `repos.spark-packages.org` errors | Delta jars are resolved via Ivy from Maven; the spark-packages errors are non-fatal. Needs internet once |
| `Failed to connect to /192.0.2.x` | The code pins `spark.driver.bindAddress/host` to 127.0.0.1; do not override them |
| `PYTHON_VERSION_MISMATCH` | Fixed by pinning workers to the driver interpreter; occurs if you bypass `src.common.spark` |
| `ImportError ... FallbackAsyncAdaptedQueuePool` | SQLAlchemy 2.1 with MLflow 2.17; use the pinned `requirements.lock.txt` |
| `No space left on device` | `make clean` removes `data/lakehouse`, `data/raw`, `mlflow_store`, `data/run_reports` |
| Tests very slow | The end-to-end fixture runs the full tiny experiment (~6 min) once per session; use `make test-fast` for unit tests |

## 13. Interview Q&A

**Q1. How do you make ingestion idempotent when batches can be replayed and rows can legitimately repeat?**
Each bronze row gets a deterministic `_row_key` = hash(batch id, source file, record hash, duplicate ordinal). Inserts are `MERGE ... WHEN NOT MATCHED` on that key, so a replay inserts zero rows,
while real in-file duplicates (same record hash, different ordinal) are kept and counted later in silver. Batches are immutable: a manifest checksum that differs from the first ingestion fails the run.
The proof is in the tests: the silver fingerprint and Delta version are identical after a forced replay.

**Q2. How do you avoid leakage and keep model selection honest?**
Features for origin *t* use only event dates <= *t*; promotions need `announced_date <= t`; splits are chronological by target date; a test checks that the seasonal-naive input for each horizon is an observed day.
Model choice and hyper-parameters use validation only; the selection is hashed to `selection_frozen.json` before the test set is scored, and a challenger must beat the baseline by >= 3% with |bias| <= 5%.
In one run (tiny, v2) a challenger improved WAPE by 17% but was rejected for 7% bias; the baseline was kept - the rule has actually fired.

**Q3. What would you change to run this in production on Databricks?**
Replace the file-drop generator with Auto Loader into Unity Catalog tables, switch the registry to Unity Catalog (three-level model name, `registry_uri=databricks-uc`), use job clusters with a pinned runtime and cluster policy,
run Delta `OPTIMIZE`/`VACUUM` and liquid clustering, route monitoring alerts to a pager, and add per-segment drift checks (the pooled PSI here misses minority-series shifts).
Then validate everything the repo currently only parses: the bundle, the jobs and the pipelines have never touched a workspace.

## Data and licence

Code: MIT (see `LICENSE`). Synthetic data is generated on demand. M5 data (CC BY 4.0, Makridakis et al.) is used only locally and is not redistributed in this repository.
