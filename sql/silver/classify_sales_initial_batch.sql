-- Spark SQL equivalent of src/silver/transform.py::classify_sales for a batch processed against an EMPTY silver sales table
-- (first batch). Returns the reconciliation category counts. Verified against the PySpark result in tests/test_sql_equivalence.py.
-- Placeholders: {bronze_sales} {silver_stores} {silver_products} {silver_prices} {batch_id} {batch_date} {valid_min} {max_qty}
WITH typed AS (
  SELECT nullif(trim(txn_id), '')      AS txn_id,
         nullif(trim(store_id), '')    AS store_id,
         nullif(trim(product_id), '')  AS product_id,
         nullif(trim(txn_ts), '')      AS ts_raw,
         try_cast(nullif(trim(txn_ts), '') AS timestamp)     AS txn_ts,
         try_cast(nullif(trim(quantity), '') AS int)         AS quantity,
         try_cast(nullif(trim(unit_price), '') AS double)    AS unit_price,
         try_cast(nullif(trim(revision), '') AS int)         AS revision,
         _row_key, _source_record_hash
  FROM {bronze_sales}
  WHERE _batch_id = '{batch_id}'
),
enriched AS (
  SELECT t.*, to_date(t.txn_ts) AS txn_date,
         EXISTS (SELECT 1 FROM {silver_stores}   s WHERE s.store_id = t.store_id)     AS store_ok,
         EXISTS (SELECT 1 FROM {silver_products} p WHERE p.product_id = t.product_id) AS product_ok,
         EXISTS (SELECT 1 FROM {silver_prices} pr WHERE pr.store_id = t.store_id AND pr.product_id = t.product_id
                   AND pr.effective_date <= to_date(t.txn_ts))                         AS price_exists
  FROM typed t
),
validated AS (
  SELECT *,
    CASE WHEN txn_id IS NULL OR store_id IS NULL OR product_id IS NULL OR quantity IS NULL OR revision IS NULL THEN 'QUARANTINED_MISSING_REQUIRED_FIELD'
         WHEN ts_raw IS NULL THEN 'QUARANTINED_MISSING_TIMESTAMP'
         WHEN txn_ts IS NULL OR txn_date < DATE'{valid_min}' OR txn_date > DATE'{batch_date}' THEN 'QUARANTINED_INVALID_TIMESTAMP_RANGE'
         WHEN NOT store_ok THEN 'QUARANTINED_INVALID_STORE'
         WHEN NOT product_ok THEN 'QUARANTINED_INVALID_PRODUCT'
         WHEN quantity < 0 THEN 'QUARANTINED_NEGATIVE_QUANTITY'
         WHEN quantity > {max_qty} THEN 'QUARANTINED_OUTLIER_QUANTITY'
         WHEN unit_price IS NULL AND NOT price_exists THEN 'QUARANTINED_UNRESOLVABLE_PRICE'
    END AS reason
  FROM enriched
),
ranked AS (
  SELECT *,
    row_number() OVER (PARTITION BY txn_id ORDER BY revision DESC, _source_record_hash, _row_key) AS rn,
    max(revision) OVER (PARTITION BY txn_id) AS top_rev
  FROM validated WHERE reason IS NULL
)
SELECT category, count(*) AS row_count FROM (
  SELECT reason AS category FROM validated WHERE reason IS NOT NULL
  UNION ALL
  SELECT CASE WHEN rn = 1 THEN 'ACCEPTED_NEW'
              WHEN revision = top_rev THEN 'DUPLICATE_IN_BATCH' ELSE 'SUPERSEDED_IN_BATCH' END FROM ranked
) GROUP BY category;
