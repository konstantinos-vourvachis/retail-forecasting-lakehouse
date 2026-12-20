import json
from pathlib import Path

import pandas as pd

from src.ingestion.generate_data import generate


def test_generator_deterministic_counted_and_long_enough(unit_cfg):
    m1 = generate(unit_cfg)
    raw = Path(unit_cfg["paths"]["raw_dir"])
    h1 = pd.util.hash_pandas_object(pd.read_csv(raw / "batch_001" / "sales_transactions.csv", dtype=str)).sum()
    m2 = generate(unit_cfg)
    h2 = pd.util.hash_pandas_object(pd.read_csv(raw / "batch_001" / "sales_transactions.csv", dtype=str)).sum()
    assert h1 == h2 and m1["ground_truth_rows"] == m2["ground_truth_rows"], "same seed must give identical data"
    # >= 180 days of history and all seven source tables delivered
    inv = pd.read_csv(raw / "batch_001" / "inventory_snapshots.csv")
    assert inv.snapshot_date.nunique() >= 180
    for f in ["sales_transactions", "products", "stores", "calendar", "prices", "promotions", "inventory_snapshots"]:
        assert (raw / "batch_001" / f"{f}.csv").exists()
    # every input row of every batch is assigned to exactly one expected category
    for b, v in m1["batches"].items():
        assert sum(v["expected_categories"].values()) == v["sales_rows"]
        mf = json.loads((raw / b / "_manifest.json").read_text())
        assert mf["files"]["sales_transactions.csv"]["rows"] == v["sales_rows"]


def test_injected_defects_are_really_in_the_files(unit_cfg):
    generate(unit_cfg)
    raw = Path(unit_cfg["paths"]["raw_dir"])
    s = pd.read_csv(raw / "batch_001" / "sales_transactions.csv", dtype=str, keep_default_na=False)
    assert s.duplicated().sum() > 0                                # exact duplicate rows
    assert (s.product_id == "P_UNKNOWN").sum() > 0                  # invalid product
    assert (s.store_id == "ST_NONE").sum() > 0                      # invalid store
    assert (s.unit_price == "").sum() > 0                           # missing price
    assert (s.txn_ts == "").sum() > 0                               # missing timestamp
    assert (pd.to_numeric(s.quantity) < 0).sum() > 0                # negative quantity
    s2 = pd.read_csv(raw / "batch_002" / "sales_transactions.csv", dtype=str, keep_default_na=False)
    assert (s2.revision.astype(int) >= 2).sum() > 0                 # corrected transactions
    s3 = pd.read_csv(raw / "batch_003" / "sales_transactions.csv", dtype=str, keep_default_na=False)
    late = pd.to_datetime(s3[s3.txn_ts != ""].txn_ts) < pd.Timestamp("2025-07-10")
    assert late.sum() > 0                                           # late-arriving events (event time older than batch_002)
