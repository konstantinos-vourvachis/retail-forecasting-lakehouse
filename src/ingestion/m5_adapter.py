"""Adapter: real M5 (Walmart) sales -> the project's `Clean` world, so the same batching/defect injector applies.

What is REAL: daily unit sales per store/item, weekly sell prices, the calendar and events.
What is NOT: M5 has no transaction timestamps (daily units are split into 1-3 synthetic lines with random
times of day), no inventory and no promotions (both tables are empty), no store size/format (constants).
All defects (duplicates, bad IDs, negative quantities, ...) are SYNTHETIC and injected afterwards.

The data is CC BY 4.0 (M5, Zenodo record 12636070); it lives in data/external/ which is git-ignored.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.generate_data import STATE_REGION, Clean

LAST_D = 1941  # sales_train_evaluation.csv covers d_1..d_1941


def build_m5(cfg) -> Clean:
    ds = cfg["dataset"]
    root = Path(ds["m5_dir"])
    if not (root / "sales_train_evaluation.csv").exists():
        raise FileNotFoundError(f"M5 files not found in {root}; see README ('Real data: M5') for the download step")
    T = sum(b["days"] for b in ds["batches"])
    n_items = int(ds["m5_items_per_store"])
    stores_sel = list(ds["m5_stores"])
    rng = np.random.default_rng(ds["seed"])

    cal_raw = pd.read_csv(root / "calendar.csv", parse_dates=["date"])
    cal_raw["dnum"] = cal_raw["d"].str[2:].astype(int)
    first_d = LAST_D - T + 1
    win = cal_raw[(cal_raw.dnum >= first_d) & (cal_raw.dnum <= LAST_D + 14)].reset_index(drop=True)
    start = win["date"].iloc[0]
    day_cols = [f"d_{i}" for i in range(first_d, LAST_D + 1)]

    sales = pd.read_csv(root / "sales_train_evaluation.csv", usecols=["item_id", "dept_id", "cat_id", "store_id", "state_id", *day_cols])
    sales = sales[sales.store_id.isin(stores_sel)]
    prices_raw = pd.read_csv(root / "sell_prices.csv")
    weeks = sorted(win.wm_yr_wk.unique())
    pr = prices_raw[prices_raw.store_id.isin(stores_sel) & prices_raw.wm_yr_wk.isin(weeks[: (T + 6) // 7 + 1])]
    # keep only series that have a price in every week of the history window (otherwise "not yet on sale")
    hist_weeks = sorted(win[win.dnum <= LAST_D].wm_yr_wk.unique())
    cnt = pr[pr.wm_yr_wk.isin(hist_weeks)].groupby(["store_id", "item_id"]).wm_yr_wk.nunique().reset_index(name="n")
    ok = cnt[cnt.n == len(hist_weeks)][["store_id", "item_id"]]
    sales = sales.merge(ok, on=["store_id", "item_id"])
    # rank by total volume inside each store, take the top n_items that exist in ALL selected stores
    sales["tot"] = sales[day_cols].sum(axis=1)
    common = set.intersection(*[set(g.item_id) for _, g in sales.groupby("store_id")])
    sales = sales[sales.item_id.isin(common)]
    top = sales.groupby("item_id").tot.sum().sort_values(ascending=False).head(n_items).index
    sales = sales[sales.item_id.isin(top)].reset_index(drop=True)
    # M5 sells wide: tidy it
    long = sales.melt(id_vars=["item_id", "store_id"], value_vars=day_cols, var_name="d", value_name="quantity")
    long["day_idx"] = long["d"].str[2:].astype(int) - first_d
    long = long[long.quantity > 0]

    # ---- dimensions
    items = sales[["item_id", "dept_id", "cat_id"]].drop_duplicates("item_id")
    pr = pr.merge(items[["item_id"]], on="item_id")
    base = pr.groupby("item_id").sell_price.median().round(2)
    products = pd.DataFrame({"product_id": items.item_id.to_numpy(), "dept_id": items.dept_id.to_numpy(),
                             "category_id": items.cat_id.to_numpy(), "base_price": base.reindex(items.item_id).to_numpy()})
    products = products.sort_values("product_id").reset_index(drop=True)
    st = sales[["store_id", "state_id"]].drop_duplicates("store_id").sort_values("store_id")
    stores = pd.DataFrame({"store_id": st.store_id.to_numpy(), "state_id": st.state_id.to_numpy(),
                           "region": st.state_id.map(STATE_REGION).to_numpy(), "store_size_sqm": 2000, "store_format": "unknown"})

    # ---- calendar (history + 14 horizon days)
    cal = pd.DataFrame({"date": win["date"]})
    cal["weekday"] = cal["date"].dt.day_name()
    cal["dow"] = cal["date"].dt.dayofweek + 1
    cal["month"] = cal["date"].dt.month
    cal["day_of_month"] = cal["date"].dt.day
    cal["is_weekend"] = (cal["dow"] >= 6).astype(int)
    cal["event_name"] = win["event_name_1"].to_numpy()
    cal["event_type"] = win["event_type_1"].to_numpy()

    # ---- prices: weekly shelf price, effective on the first window date of that M5 week
    wk_start = win.groupby("wm_yr_wk").date.min()
    prices = pr[pr.wm_yr_wk.isin(wk_start.index)].copy()
    prices["effective_date"] = prices.wm_yr_wk.map(wk_start)
    prices = prices[["store_id", "item_id", "effective_date", "sell_price"]].rename(columns={"item_id": "product_id", "sell_price": "price"})
    prices = prices.sort_values(["store_id", "product_id", "effective_date"]).reset_index(drop=True)

    # ---- transactions: split daily units into 1-3 lines with random time of day; unit price = that week's shelf price
    price_wk = prices.assign(wk=prices.effective_date).set_index(["store_id", "product_id", "wk"]).price
    long = long.rename(columns={"item_id": "product_id"})
    u = long.quantity.to_numpy()
    n = np.where(u <= 2, 1, np.where(u <= 6, 2, 3))
    idx = np.repeat(np.arange(len(long)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    qty = (u // n)[idx] + (k < (u % n)[idx]).astype(int)
    tx = long.iloc[idx][["store_id", "product_id", "day_idx"]].reset_index(drop=True)
    tx["quantity"] = qty
    secs = rng.integers(8 * 3600, 22 * 3600, len(tx))
    tx["txn_ts"] = start + pd.to_timedelta(tx.day_idx, unit="D") + pd.to_timedelta(secs, unit="s")
    dates_tx = start + pd.to_timedelta(tx.day_idx, unit="D")
    wk_of = win.set_index("date").wm_yr_wk.reindex(dates_tx).to_numpy()
    ws = wk_start.reindex(wk_of).to_numpy()
    key = pd.MultiIndex.from_arrays([tx.store_id, tx.product_id, ws])
    tx["unit_price"] = price_wk.reindex(key).to_numpy()
    tx = tx.dropna(subset=["unit_price"])
    tx = tx.sort_values(["txn_ts", "store_id", "product_id"], kind="mergesort").reset_index(drop=True)
    tx.insert(0, "txn_id", [f"T{i + 1:09d}" for i in range(len(tx))])
    tx = tx[["txn_id", "store_id", "product_id", "txn_ts", "day_idx", "quantity", "unit_price"]]

    promos = pd.DataFrame({"promo_id": pd.Series(dtype=str), "product_id": pd.Series(dtype=str),
                           "start_date": pd.Series(dtype="datetime64[ns]"), "end_date": pd.Series(dtype="datetime64[ns]"),
                           "discount_pct": pd.Series(dtype=float), "announced_date": pd.Series(dtype="datetime64[ns]")})
    inv = pd.DataFrame({"snapshot_date": pd.Series(dtype="datetime64[ns]"), "store_id": pd.Series(dtype=str),
                        "product_id": pd.Series(dtype=str), "on_hand": pd.Series(dtype="int64")})
    return Clean(products, stores, cal, prices, promos, inv, tx, start, T, "m5")
