# Sample data

A few hundred rows cut from the `tiny` synthetic profile (seed fixed in `configs/base.yml`) so you can read the raw
schema and the injected defects without running anything. **Synthetic - no real retail data.**
`batch_002/sales_transactions.csv` contains corrected revisions (`revision` > 1), duplicates, blank prices/timestamps,
negative quantities and invalid product/store ids. These files are for reading only; the pipeline regenerates its
own batches with `make generate-data`.
