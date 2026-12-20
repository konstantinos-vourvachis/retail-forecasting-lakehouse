# Architecture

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
    bronze_calendar["bronze.calendar"] --> silver_calendar["silver.calendar"]
    bronze_inventory_snapshots["bronze.inventory_snapshots"] --> silver_inventory_snapshots["silver.inventory_snapshots"]
    bronze_prices["bronze.prices"] --> silver_prices["silver.prices"]
    bronze_products["bronze.products"] --> silver_products["silver.products"]
    bronze_promotions["bronze.promotions"] --> silver_promotions["silver.promotions"]
    bronze_sales_transactions["bronze.sales_transactions"] --> silver_sales_transactions["silver.sales_transactions"]
    bronze_stores["bronze.stores"] --> silver_stores["silver.stores"]
    gold_features_daily["gold.features_daily"] --> gold_predictions["gold.predictions"]
    mlflow:retail_demand_forecaster@v1["mlflow:retail_demand_forecaster@v1"] --> gold_predictions["gold.predictions"]
    mlflow:retail_demand_forecaster@v2["mlflow:retail_demand_forecaster@v2"] --> gold_predictions["gold.predictions"]
    raw_CSV_batches["raw CSV batches"] --> bronze_calendar["bronze.calendar"]
    raw_CSV_batches["raw CSV batches"] --> bronze_inventory_snapshots["bronze.inventory_snapshots"]
    raw_CSV_batches["raw CSV batches"] --> bronze_prices["bronze.prices"]
    raw_CSV_batches["raw CSV batches"] --> bronze_products["bronze.products"]
    raw_CSV_batches["raw CSV batches"] --> bronze_promotions["bronze.promotions"]
    raw_CSV_batches["raw CSV batches"] --> bronze_sales_transactions["bronze.sales_transactions"]
    raw_CSV_batches["raw CSV batches"] --> bronze_stores["bronze.stores"]
    silver_inventory_snapshots["silver.inventory_snapshots"] --> gold_daily_sales["gold.daily_sales"]
    silver_inventory_snapshots["silver.inventory_snapshots"] --> gold_features_daily["gold.features_daily"]
    silver_inventory_snapshots["silver.inventory_snapshots"] --> gold_inventory_daily["gold.inventory_daily"]
    silver_inventory_snapshots["silver.inventory_snapshots"] --> gold_price_daily["gold.price_daily"]
    silver_inventory_snapshots["silver.inventory_snapshots"] --> gold_promo_daily["gold.promo_daily"]
    silver_inventory_snapshots["silver.inventory_snapshots"] --> gold_training_labels["gold.training_labels"]
    silver_prices["silver.prices"] --> gold_daily_sales["gold.daily_sales"]
    silver_prices["silver.prices"] --> gold_features_daily["gold.features_daily"]
    silver_prices["silver.prices"] --> gold_inventory_daily["gold.inventory_daily"]
    silver_prices["silver.prices"] --> gold_price_daily["gold.price_daily"]
    silver_prices["silver.prices"] --> gold_promo_daily["gold.promo_daily"]
    silver_prices["silver.prices"] --> gold_training_labels["gold.training_labels"]
    silver_prices["silver.prices"] --> silver_sales_transactions["silver.sales_transactions"]
    silver_products["silver.products"] --> silver_sales_transactions["silver.sales_transactions"]
    silver_promotions["silver.promotions"] --> gold_daily_sales["gold.daily_sales"]
    silver_promotions["silver.promotions"] --> gold_features_daily["gold.features_daily"]
    silver_promotions["silver.promotions"] --> gold_inventory_daily["gold.inventory_daily"]
    silver_promotions["silver.promotions"] --> gold_price_daily["gold.price_daily"]
    silver_promotions["silver.promotions"] --> gold_promo_daily["gold.promo_daily"]
    silver_promotions["silver.promotions"] --> gold_training_labels["gold.training_labels"]
    silver_sales_transactions["silver.sales_transactions"] --> gold_daily_sales["gold.daily_sales"]
    silver_sales_transactions["silver.sales_transactions"] --> gold_features_daily["gold.features_daily"]
    silver_sales_transactions["silver.sales_transactions"] --> gold_inventory_daily["gold.inventory_daily"]
    silver_sales_transactions["silver.sales_transactions"] --> gold_price_daily["gold.price_daily"]
    silver_sales_transactions["silver.sales_transactions"] --> gold_promo_daily["gold.promo_daily"]
    silver_sales_transactions["silver.sales_transactions"] --> gold_training_labels["gold.training_labels"]
    silver_stores["silver.stores"] --> silver_sales_transactions["silver.sales_transactions"]
```
