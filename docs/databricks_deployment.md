# Databricks deployment (NOT executed - no workspace was available)

Everything in `databricks/`, `azure-pipelines.yml` and `configs/{dev,prod}.yml` is **syntax-checked only**
(`python scripts/validate_configs.py` parses the YAML, and CI runs it). No Databricks workspace, Azure subscription or
Azure DevOps organisation was used or contacted. Treat the first real deploy as a test of these files, not as a
formality; expect to adjust cluster policy, node types, runtime version and Unity Catalog names.

## What is in the box

| File | Purpose |
|---|---|
| `databricks/databricks.yml` | Asset-bundle definition with `dev` and `prod` targets; host and service principal come from environment variables |
| `databricks/jobs/retail_daily.yml` | `retail_daily_forecast` (ingest -> transform -> predict -> monitor) and `retail_weekly_train` jobs, code pulled via `git_source`, serverless environment (`client: "2"`) with pinned `mlflow`; schedules are **paused** |
| `databricks/notebooks/run_stage.py` | Thin entry point (`--stage ingest|transform|train|predict|monitor`, `--profile`, extra args are passed on) that calls the same `src.cli` code |
| `databricks/conf/cluster_policy_example.json` | Example policy for *classic* clusters (pinned runtime 15.4.x, two node types, <= 2 workers, 20 min auto-termination). The job file itself targets serverless, so the policy is only relevant if you switch to job clusters |
| `configs/dev.yml`, `configs/prod.yml` | `storage.mode: unity_catalog`; table names resolve to `<catalog>.<schema>.<table>`; no credentials |
| `azure-pipelines.yml` | Test -> deploy dev (main) -> deploy prod (manual approval) |

## Steps (when you have a workspace)

1. Create a Unity Catalog catalog + schemas (`bronze`, `silver`, `gold`, `ops`) per target and grant the job principal
   `USE CATALOG`, `USE SCHEMA`, `CREATE TABLE`, `SELECT`, `MODIFY`.
2. Install the Databricks CLI (>= 0.2xx) and authenticate with **OAuth / a service principal**, not a personal token in a file.
3. The jobs use `git_source` (branch `main` of the URL in the `git_url` bundle variable), so `src/` arrives with the checkout; no wheel is built. Fork/rename the repo and change `git_url` accordingly.
4. Land raw batches in the Volume that `paths.raw_root` points to (`/Volumes/retail_dev/landing/raw` in `configs/dev.yml`), one folder per batch with a `_manifest.json`, as the local generator writes them. The generator is a development aid, not a production source.
5. `cd databricks && databricks bundle validate -t dev && databricks bundle deploy -t dev && databricks bundle run retail_daily -t dev`.
6. MLflow tracking uses the workspace (`mlflow.experiment` in the profile). **Aliases (`champion`/`candidate`) are used instead of stages**, which the Unity Catalog registry supports. The code does not configure `registry_uri=databricks-uc` or a three-level model name yet; that is a required change before a UC deployment.

## Secrets

* Local: nothing needed. `.env.example` lists optional variables; `.env` is git-ignored.
* GitHub Actions: CI needs **no secrets**. A deploy workflow would use repository/environment secrets
  `DATABRICKS_HOST` and OIDC/service-principal credentials - none are defined here.
* Azure DevOps: variable groups `retail-databricks-dev` / `retail-databricks-prod` hold `DATABRICKS_HOST` and a
  *secret* `DATABRICKS_TOKEN` (or, preferably, a service-principal client id/secret linked to Key Vault). Pipeline YAML only
  references `$(VAR)`; it never contains values.
* Databricks: read runtime secrets with `dbutils.secrets.get(scope, key)`; never write them to tables, logs or MLflow params.
* `tests/test_repo_hygiene.py` fails the build if key-shaped strings or restricted data files are committed.

## Known gaps versus a real deployment

* Unity Catalog code path (`Lakehouse` in `unity_catalog` mode, `replaceWhere`, `MERGE` by table name) is written against the
  same Delta API but **has not been run**.
* No structured-streaming / Auto Loader ingestion: batches are file drops processed on a schedule.
* Delta table properties (liquid clustering, optimize/vacuum schedules, change data feed) are not configured.
* No alert routing: monitoring outputs are tables/CSV, not pager/email.
