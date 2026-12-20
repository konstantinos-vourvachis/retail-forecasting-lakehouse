-- Delta MERGE used for corrected and new transactions (SQL form of the PySpark merge in process_sales).
-- `moves` holds only rows classified ACCEPTED_NEW or ACCEPTED_CORRECTION for the batch.
MERGE INTO silver.sales_transactions AS t
USING moves AS s
  ON t.txn_id = s.txn_id
WHEN MATCHED AND s.revision > t.revision THEN UPDATE SET
  t.store_id = s.store_id, t.product_id = s.product_id, t.txn_ts = s.txn_ts, t.txn_date = s.txn_date,
  t.quantity = s.quantity, t.unit_price = s.unit_price, t.price_imputed = s.price_imputed, t.revision = s.revision,
  t.lateness_days = s.lateness_days, t.last_batch_id = s.last_batch_id, t.last_updated_at = s.last_updated_at
WHEN NOT MATCHED THEN INSERT *;
