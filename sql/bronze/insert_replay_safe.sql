-- Bronze is append-only and replay-safe: a re-delivered batch inserts nothing.
-- `staged_batch` = the batch's CSV rows plus _batch_id, _source_file, _ingested_at, _source_record_hash, _dup_ordinal, _row_key.
MERGE INTO bronze.sales_transactions AS t
USING staged_batch AS s
  ON t._row_key = s._row_key
WHEN NOT MATCHED THEN INSERT *;
