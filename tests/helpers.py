"""Build tiny hand-made raw batches so the REAL bronze/silver code can be tested on exactly-known rows."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

SALES_COLS = ["txn_id", "store_id", "product_id", "txn_ts", "quantity", "unit_price", "revision"]


def sale(txn_id, ts="2025-03-10 10:00:00", store="S1", prod="P1", qty="2", price="2.50", rev="1"):
    return dict(txn_id=txn_id, store_id=store, product_id=prod, txn_ts=ts, quantity=qty, unit_price=price, revision=rev)


def write_batch(raw_dir: str, batch_id: str, batch_date: str, sales: list[dict], dims: bool = False, drop_cols: list[str] | None = None):
    d = Path(raw_dir) / batch_id
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(sales, columns=SALES_COLS)
    if drop_cols:
        df = df.drop(columns=drop_cols)
    df.to_csv(d / "sales_transactions.csv", index=False)
    files = ["sales_transactions.csv"]
    if dims:
        pd.DataFrame({"product_id": ["P1", "P2"], "dept_id": ["FOODS_1", "HOBBIES_1"], "category_id": ["FOODS", "HOBBIES"], "base_price": [2.5, 9.0]}).to_csv(d / "products.csv", index=False)
        pd.DataFrame({"store_id": ["S1", "S2"], "state_id": ["CA", "TX"], "region": ["WEST", "SOUTH"], "store_size_sqm": [1000, 2000], "store_format": ["urban", "mall"]}).to_csv(d / "stores.csv", index=False)
        cal = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=120).strftime("%Y-%m-%d")})
        cal["weekday"] = "x"; cal["dow"] = pd.to_datetime(cal.date).dt.dayofweek + 1; cal["month"] = 1; cal["day_of_month"] = 1
        cal["is_weekend"] = 0; cal["event_name"] = None; cal["event_type"] = None
        cal.to_csv(d / "calendar.csv", index=False)
        pd.DataFrame({"store_id": ["S1", "S1", "S2"], "product_id": ["P1", "P2", "P1"], "effective_date": ["2025-01-01"] * 3, "price": [2.5, 9.0, 2.6]}).to_csv(d / "prices.csv", index=False)
        pd.DataFrame(columns=["promo_id", "product_id", "start_date", "end_date", "discount_pct", "announced_date"]).to_csv(d / "promotions.csv", index=False)
        pd.DataFrame({"snapshot_date": ["2025-03-10"], "store_id": ["S1"], "product_id": ["P1"], "on_hand": [5]}).to_csv(d / "inventory_snapshots.csv", index=False)
        files += ["products.csv", "stores.csv", "calendar.csv", "prices.csv", "promotions.csv", "inventory_snapshots.csv"]
    meta = {fn: {"rows": int(len(pd.read_csv(d / fn))), "sha256": hashlib.sha256((d / fn).read_bytes()).hexdigest()} for fn in files}
    (d / "_manifest.json").write_text(json.dumps({"batch_id": batch_id, "batch_date": batch_date, "schema_version": "1", "files": meta}))
