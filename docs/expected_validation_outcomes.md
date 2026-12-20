# Expected validation outcomes (defect -> reconciliation category)

The generator injects each defect at a configured rate (`configs/base.yml -> dataset.defects`) and records the
**expected** outcome per batch in `data/raw/<profile>/_generation_manifest.json`. After processing, the pipeline's
actual counts (`silver` stage) are compared with those expectations; the comparison is exported to
`reports/reconciliation_results.csv` (`expected_count`, `observed_count`, `matches_expected`) and asserted by the test-suite.

Every input row lands in **exactly one** category, so `sum(categories) == input_rows` for every batch.

| Injected defect / situation | Reconciliation category | Where the row ends up |
|---|---|---|
| Clean, first time seen | `ACCEPTED_NEW` | `silver.sales_transactions` |
| Same `txn_id` + revision, identical content, twice in one batch | `DUPLICATE_IN_BATCH` (1 copy accepted, extras counted) | dropped, counted |
| Two revisions of one `txn_id` in one batch | highest revision `ACCEPTED_*`, the other `SUPERSEDED_IN_BATCH` | dropped, counted |
| Higher revision of an already-accepted `txn_id` (corrected transaction) | `ACCEPTED_CORRECTION` | Delta `MERGE` updates the row; old value kept in `silver.sales_corrections_audit` |
| Lower/equal revision of an already-accepted `txn_id` re-sent | `STALE_REVISION` | ignored, counted |
| Whole already-ingested batch replayed | `DUPLICATE_REPLAY` / bronze insert = 0 rows | no change at all (idempotent) |
| `product_id` not in products | `QUARANTINED_INVALID_PRODUCT` | `silver.quarantine_sales` (raw payload kept) |
| `store_id` not in stores | `QUARANTINED_INVALID_STORE` | quarantine |
| `quantity < 0` | `QUARANTINED_NEGATIVE_QUANTITY` | quarantine |
| `quantity > silver.max_quantity` | `QUARANTINED_OUTLIER_QUANTITY` | quarantine |
| Missing/blank timestamp | `QUARANTINED_MISSING_TIMESTAMP` | quarantine |
| Unparseable timestamp, or outside `[valid_date_min, batch_date]` | `QUARANTINED_INVALID_TIMESTAMP_RANGE` | quarantine |
| Missing `txn_id`/store/product/quantity/revision | `QUARANTINED_MISSING_REQUIRED_FIELD` | quarantine |
| Event older than the watermark by more than `max_lateness_days` (new txn) | `QUARANTINED_TOO_LATE` | quarantine |
| Missing `unit_price` | *accepted*, `price_imputed = true` (as-of shelf price) | silver (flagged); counted as `missing_values_price` |
| Event older than the watermark but within `max_lateness_days` | *accepted as normal* (`ACCEPTED_NEW`), flagged **late** | silver; triggers incremental gold rebuild from that date |
| Source file lacks a required column / checksum differs from the first ingestion | batch **fails** (`SCHEMA_MISMATCH` / `BATCH_CONTENT_CHANGED`), logged `FAILED` in `ops.batch_log` | silver/gold untouched |

Notes on what is deliberately *not* promised:

* Missing prices are imputed from the as-of shelf price. That ignores any promo discount on the day, so imputed
  rows slightly overstate net price on promo days. They are flagged so downstream users can exclude them.
* The watermark is the maximum `txn_date` accepted so far; "late" is relative to the *previous* batches' watermark.
