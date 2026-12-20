"""Reproducible synthetic retail data generator with *injected, counted* data-quality defects.

Produces, under <raw_dir>/<batch_id>/ :
  sales_transactions.csv, products.csv, stores.csv, calendar.csv, prices.csv, promotions.csv,
  inventory_snapshots.csv, _manifest.json
and under <raw_dir>/ :
  _generation_manifest.json   (expected reconciliation categories per batch)
  _ground_truth/final_transactions.parquet (what a correct pipeline must hold after all batches)

The same batching / defect machinery is reused by the M5 adapter (src/ingestion/m5_adapter.py).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_VERSION = "1"
SALES_COLS = ["txn_id", "store_id", "product_id", "txn_ts", "quantity", "unit_price", "revision"]
DEPTS = ["FOODS_1", "FOODS_2", "HOUSEHOLD_1", "HOUSEHOLD_2", "HOBBIES_1", "HOBBIES_2"]
STATE_REGION = {"CA": "WEST", "TX": "SOUTH", "WI": "MIDWEST"}
EVENTS = [("01-01", "NewYear", "National"), ("02-14", "Valentines", "Cultural"), ("05-26", "MemorialDay", "National"),
          ("07-04", "IndependenceDay", "National"), ("09-01", "LaborDay", "National"), ("10-31", "Halloween", "Cultural"),
          ("11-27", "Thanksgiving", "National"), ("12-25", "Christmas", "National"), ("03-17", "StPatricks", "Cultural"),
          ("06-15", "FathersDay", "Cultural")]


@dataclass
class Clean:
    products: pd.DataFrame
    stores: pd.DataFrame
    calendar: pd.DataFrame
    prices: pd.DataFrame
    promotions: pd.DataFrame
    inventory: pd.DataFrame
    txns: pd.DataFrame  # txn_id, store_id, product_id, txn_ts, day_idx, quantity, unit_price
    start_date: pd.Timestamp
    total_days: int
    source: str = "synthetic"


# ---------------------------------------------------------------------------------------------
# 1. clean synthetic world
# ---------------------------------------------------------------------------------------------
def build_synthetic(cfg) -> Clean:
    ds = cfg["dataset"]
    rng = np.random.default_rng(ds["seed"])
    S, P = int(ds["n_stores"]), int(ds["n_products"])
    T = sum(b["days"] for b in ds["batches"])
    start = pd.Timestamp(ds["start_date"])
    dates = pd.date_range(start, periods=T + 14)  # calendar extends past history for horizon targets

    stores = pd.DataFrame({
        "store_id": [f"ST{i + 1:03d}" for i in range(S)],
        "state_id": [["CA", "TX", "WI"][i % 3] for i in range(S)],
        "store_size_sqm": rng.choice([800, 1500, 2500, 4000], S),
        "store_format": rng.choice(["urban", "suburban", "mall"], S),
    })
    stores["region"] = stores["state_id"].map(STATE_REGION)
    stores = stores[["store_id", "state_id", "region", "store_size_sqm", "store_format"]]
    dept = rng.choice(DEPTS, P)
    base_price = np.round(np.clip(np.exp(rng.normal(1.4, 0.6, P)), 0.6, 60), 2)
    base_rate = np.clip(np.exp(rng.normal(-0.2, 0.9, P)), 0.05, 12.0)
    products = pd.DataFrame({
        "product_id": [f"P{i + 1:05d}" for i in range(P)], "dept_id": dept,
        "category_id": [d.split("_")[0] for d in dept], "base_price": base_price})

    # calendar
    ev = {}
    for md, name, typ in EVENTS:
        for y in range(start.year, dates[-1].year + 1):
            ev[pd.Timestamp(f"{y}-{md}")] = (name, typ)
    cal = pd.DataFrame({"date": dates})
    cal["weekday"] = cal["date"].dt.day_name()
    cal["dow"] = cal["date"].dt.dayofweek + 1
    cal["month"] = cal["date"].dt.month
    cal["day_of_month"] = cal["date"].dt.day
    cal["is_weekend"] = (cal["dow"] >= 6).astype(int)
    cal["event_name"] = cal["date"].map(lambda d: ev.get(d, (None, None))[0])
    cal["event_type"] = cal["date"].map(lambda d: ev.get(d, (None, None))[1])
    event_flag = cal["event_name"].notna().to_numpy()

    # promotions (chain-wide, per product), announced 14 days ahead
    promo_rows = []
    pa = np.zeros((T + 14, P))
    disc = np.zeros((T + 14, P))
    pid = 0
    for p in range(P):
        for _ in range(rng.integers(0, 4)):
            s0 = int(rng.integers(5, T + 10))
            ln = int(rng.integers(3, 8))
            e0 = min(s0 + ln - 1, T + 13)
            if pa[s0:e0 + 1, p].any():
                continue
            d_ = float(rng.choice([0.10, 0.15, 0.20, 0.25, 0.30]))
            pa[s0:e0 + 1, p] = 1
            disc[s0:e0 + 1, p] = d_
            pid += 1
            promo_rows.append({"promo_id": f"PR{pid:06d}", "product_id": products.product_id[p],
                               "start_date": dates[s0], "end_date": dates[e0], "discount_pct": d_,
                               "announced_date": dates[max(s0 - 14, 0)]})
    promos = pd.DataFrame(promo_rows, columns=["promo_id", "product_id", "start_date", "end_date",
                                               "discount_pct", "announced_date"])

    # weekly shelf prices per store/product
    nweeks = (T + 13) // 7 + 1
    store_pm = np.exp(rng.normal(0, 0.04, S))
    wk = np.ones((nweeks, S, P))
    for w in range(1, nweeks):
        chg = rng.random((S, P)) < 0.10
        wk[w] = wk[w - 1] * np.where(chg, np.exp(rng.normal(0, 0.08, (S, P))), 1.0)
        wk[w] = np.clip(wk[w], 0.6, 1.6)
    shelf_w = np.round(base_price[None, None, :] * store_pm[None, :, None] * wk, 2)  # (W,S,P)
    day_week = np.arange(T + 14) // 7
    shelf = shelf_w[day_week]  # (T+14, S, P)
    wi, si, pi = np.meshgrid(np.arange(nweeks), np.arange(S), np.arange(P), indexing="ij")
    prices = pd.DataFrame({"store_id": stores.store_id.to_numpy()[si.ravel()],
                           "product_id": products.product_id.to_numpy()[pi.ravel()],
                           "effective_date": dates[0] + pd.to_timedelta(wi.ravel() * 7, unit="D"),
                           "price": shelf_w[wi.ravel(), si.ravel(), pi.ravel()]})

    # demand
    cat = products.category_id.to_numpy()
    dow = cal["dow"].to_numpy() - 1
    prof = {"FOODS": [0.90, 0.92, 0.95, 1.0, 1.15, 1.30, 1.10], "HOUSEHOLD": [1.0, 1.0, 1.0, 1.0, 1.05, 1.10, 0.95],
            "HOBBIES": [0.80, 0.80, 0.85, 0.95, 1.10, 1.45, 1.35]}
    dowm = np.stack([np.array(prof[c])[dow] for c in cat], axis=1)  # (T+14, P)
    store_m = np.exp(rng.normal(0, 0.3, S)) * (stores.store_size_sqm.to_numpy() / 2000.0) ** 0.5
    trend = 1 + rng.normal(0, 0.15, P)[None, :] * (np.arange(T + 14)[:, None] / max(T, 1))
    price_eff = (shelf / (base_price[None, None, :] * store_pm[None, :, None])) ** (-1.0)
    lam = (base_rate[None, None, :] * store_m[None, :, None] * (dowm * trend)[:, None, :]
           * (1 + 0.25 * event_flag)[:, None, None] * (1 + 2.0 * disc)[:, None, :] * price_eff)
    dem = rng.poisson(lam * rng.gamma(3.0, 1 / 3.0, lam.shape))

    # inventory with weekly deliveries (creates natural stock-outs / censored sales)
    target = np.ceil(base_rate[None, :] * store_m[:, None] * 7 * rng.uniform(0.75, 1.6, (S, P))) + 1
    on_hand = target.copy()
    deliv = np.arange(S) % 7
    sales = np.zeros((T, S, P), dtype=np.int64)
    inv = np.zeros((T, S, P), dtype=np.int64)
    for d in range(T):
        restock = (d % 7 == deliv)[:, None]
        start_stock = np.where(restock, np.maximum(on_hand, target), on_hand)
        sold = np.minimum(dem[d], start_stock)
        on_hand = start_stock - sold
        sales[d], inv[d] = sold, on_hand
    di, si2, pi2 = np.meshgrid(np.arange(T), np.arange(S), np.arange(P), indexing="ij")
    inventory = pd.DataFrame({"snapshot_date": dates[di.ravel()],
                              "store_id": stores.store_id.to_numpy()[si2.ravel()],
                              "product_id": products.product_id.to_numpy()[pi2.ravel()],
                              "on_hand": inv.ravel()})

    # transactions: split daily units into 1-3 lines
    d_, s_, p_ = np.nonzero(sales)
    u = sales[d_, s_, p_]
    n = np.where(u <= 2, 1, np.where(u <= 6, 2, 3))
    idx = np.repeat(np.arange(len(u)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    qty = (u // n)[idx] + (k < (u % n)[idx]).astype(int)
    d2, s2, p2 = d_[idx], s_[idx], p_[idx]
    net_price = np.round(shelf[d2, s2, p2] * (1 - disc[d2, p2]), 2)
    secs = rng.integers(8 * 3600, 22 * 3600, len(idx))
    ts = dates[0] + pd.to_timedelta(d2, unit="D") + pd.to_timedelta(secs, unit="s")
    tx = pd.DataFrame({"store_id": stores.store_id.to_numpy()[s2], "product_id": products.product_id.to_numpy()[p2],
                       "txn_ts": ts, "day_idx": d2, "quantity": qty, "unit_price": net_price})
    tx = tx.sort_values(["txn_ts", "store_id", "product_id"], kind="mergesort").reset_index(drop=True)
    tx.insert(0, "txn_id", [f"T{i + 1:09d}" for i in range(len(tx))])
    return Clean(products, stores, cal, prices, promos, inventory, tx, start, T, "synthetic")


# ---------------------------------------------------------------------------------------------
# 2. batching + defect injection (shared with the M5 adapter)
# ---------------------------------------------------------------------------------------------
def _fmt_sales(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["txn_id"] = df["txn_id"]
    out["store_id"] = df["store_id"]
    out["product_id"] = df["product_id"]
    out["txn_ts"] = pd.to_datetime(df["txn_ts"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out["quantity"] = df["quantity"].map(lambda v: "" if pd.isna(v) else str(int(v)))
    out["unit_price"] = df["unit_price"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    out["revision"] = df["revision"].astype(int).astype(str)
    return out


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _pick(rng, pool: np.ndarray, n: int) -> np.ndarray:
    n = min(n, len(pool))
    return rng.choice(pool, n, replace=False) if n > 0 else np.array([], dtype=pool.dtype)


def _shelf_price(prices: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """As-of shelf price for (store, product, txn date) rows (what silver imputes for missing prices)."""
    left = pd.DataFrame({"store_id": rows["store_id"].to_numpy(), "product_id": rows["product_id"].to_numpy(),
                         "d": pd.to_datetime(rows["txn_ts"]).dt.normalize().to_numpy()}).reset_index()
    left = left.sort_values("d")
    right = prices.sort_values("effective_date")[["store_id", "product_id", "effective_date", "price"]]
    m = pd.merge_asof(left, right, left_on="d", right_on="effective_date", by=["store_id", "product_id"])
    return m.sort_values("index")["price"].to_numpy()


def write_batches(cfg, clean: Clean) -> dict:
    ds = cfg["dataset"]
    rng = np.random.default_rng(ds["seed"] + 1)
    raw = Path(cfg["paths"]["raw_dir"])
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    batches = ds["batches"]
    nb = len(batches)
    ends = np.cumsum([b["days"] for b in batches])
    starts = ends - np.array([b["days"] for b in batches])
    dfc = ds["defects"]
    max_late = int(cfg["silver"]["max_lateness_days"])
    max_qty = int(cfg["silver"]["max_quantity"])
    last = nb - 1

    tx = clean.txns.copy()
    tx["revision"] = 1
    nat_b = np.minimum(np.searchsorted(ends, tx["day_idx"].to_numpy(), side="right"), last)
    tx["natural_batch"] = nat_b
    tx["deliver_batch"] = nat_b
    tx["role"] = "natural"
    base_by_id = tx.set_index("txn_id")[["store_id", "product_id", "txn_ts", "day_idx", "quantity", "unit_price"]]

    # late / too-late arrivals are withheld from their natural batch and delivered in the LAST batch
    prior_end = int(ends[last - 1]) if last >= 1 else int(ends[0])
    if last >= 1:
        lw = int(ds["late_window_days"])
        assert lw <= max_late, "late_window_days must not exceed silver.max_lateness_days"
        pool = tx.index[(tx.day_idx >= prior_end - lw) & (tx.day_idx < prior_end) & (tx.natural_batch < last)].to_numpy()
        late_idx = _pick(rng, pool, int(round(len(pool) * ds["late_arrival_rate"])))
        tx.loc[late_idx, "deliver_batch"] = last
        tx.loc[late_idx, "role"] = "late"
        pool2 = tx.index[(tx.day_idx < prior_end - 1 - max_late - 1) & (tx.natural_batch < last)
                         & (tx.role == "natural")].to_numpy()
        tl_idx = _pick(rng, pool2, int(round(len(pool2) * ds["too_late_rate"])))
        tx.loc[tl_idx, "deliver_batch"] = last
        tx.loc[tl_idx, "role"] = "too_late"

    manifest = {"schema_version": SCHEMA_VERSION, "source": clean.source, "seed": ds["seed"], "batches": {}}
    state = tx.set_index("txn_id")[["quantity", "unit_price", "revision"]].copy()  # current truth per txn
    accepted_ids: set[str] = set()
    truth_excluded: set[str] = set()
    missing_price_ids: set[str] = set()
    corrected_before: set[str] = set()
    wm_day = -1  # max event day among rows accepted so far (mirrors the silver watermark)

    for bi, b in enumerate(batches):
        bid = b["id"]
        batch_date = clean.start_date + timedelta(days=int(ends[bi]) - 1)
        base = tx[tx.deliver_batch == bi]
        nat = base[base.role == "natural"].reset_index(drop=True)
        late = base[base.role == "late"]
        too_late = base[base.role == "too_late"]
        if len(too_late):
            assert ((wm_day - too_late.day_idx) > max_late).all()
        if len(late):
            assert ((wm_day - late.day_idx) <= max_late).all()
        exp: dict[str, int] = {}

        # ---- corrections (revision+1 of rows silver already holds) and stale re-sends
        corr = pd.DataFrame()
        crate = ds["corrections"].get(bid, 0.0)
        if crate and accepted_ids:
            ids = _pick(rng, np.array(sorted(accepted_ids)), int(round(len(accepted_ids) * crate)))
            corr = base_by_id.loc[ids].reset_index()
            cur = state.loc[ids]
            corr["quantity"] = np.maximum(1, cur["quantity"].to_numpy() + rng.choice([-2, -1, 1, 2, 3], len(corr)))
            corr["unit_price"] = np.round(cur["unit_price"].to_numpy() * rng.uniform(0.92, 1.08, len(corr)), 2)
            corr["revision"] = cur["revision"].to_numpy() + 1
            state.loc[ids, "quantity"] = corr["quantity"].to_numpy()
            state.loc[ids, "unit_price"] = corr["unit_price"].to_numpy()
            state.loc[ids, "revision"] = corr["revision"].to_numpy()
        stale = pd.DataFrame()
        if bi == last and ds.get("stale_resend_rate", 0):
            pool_s = np.array(sorted(corrected_before - set(corr.get("txn_id", []))))
            ids = _pick(rng, pool_s, max(1, int(round(len(accepted_ids) * ds["stale_resend_rate"])))) if len(pool_s) else []
            if len(ids):
                stale = base_by_id.loc[ids].reset_index()
                stale["revision"] = 1  # ORIGINAL revision: older than what silver already holds
        exp["ACCEPTED_CORRECTION"] = int(len(corr))
        exp["STALE_REVISION"] = int(len(stale))

        # ---- defect mutations on natural rows (disjoint row sets)
        nat["_defect"] = ""
        free = nat.index.to_numpy()
        for dname in ["invalid_product", "invalid_store", "negative_quantity", "missing_timestamp",
                      "future_timestamp", "outlier_quantity", "missing_price"]:
            chosen = _pick(rng, free, int(round(len(nat) * dfc[dname])))
            free = np.setdiff1d(free, chosen)
            nat.loc[chosen, "_defect"] = dname
        mut = nat.copy()
        mut.loc[mut._defect == "invalid_product", "product_id"] = "P_UNKNOWN"
        mut.loc[mut._defect == "invalid_store", "store_id"] = "ST_NONE"
        m = mut._defect == "negative_quantity"
        mut.loc[m, "quantity"] = -mut.loc[m, "quantity"]
        mut.loc[mut._defect == "outlier_quantity", "quantity"] = max_qty * 5
        mut.loc[mut._defect == "missing_price", "unit_price"] = np.nan
        ts_str = _fmt_sales(mut)
        ts_str.loc[mut._defect == "missing_timestamp", "txn_ts"] = ""
        fut = (mut._defect == "future_timestamp").to_numpy()
        ts_str.loc[fut, "txn_ts"] = (batch_date + timedelta(days=2) + pd.to_timedelta(36000, unit="s")).strftime("%Y-%m-%d %H:%M:%S")

        parts = [ts_str]
        for extra_df in (late, too_late, corr, stale):
            if len(extra_df):
                parts.append(_fmt_sales(extra_df))
        pure = nat.index[nat._defect == ""].to_numpy()
        dups = ts_str.loc[_pick(rng, pure, int(round(len(nat) * dfc["duplicate"])))]
        parts.append(dups)
        out = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=int(ds["seed"]) + bi).reset_index(drop=True)

        # ---- expected reconciliation categories (ground truth for the test-suite)
        dcount = nat._defect.value_counts().to_dict()
        bad = ["invalid_product", "invalid_store", "negative_quantity", "missing_timestamp", "future_timestamp", "outlier_quantity"]
        acc_nat = nat[~nat._defect.isin(bad)]
        exp.update({
            "ACCEPTED_NEW": int(len(acc_nat) + len(late)),
            "DUPLICATE_IN_BATCH": int(len(dups)),
            "QUARANTINED_TOO_LATE": int(len(too_late)),
            "QUARANTINED_INVALID_PRODUCT": int(dcount.get("invalid_product", 0)),
            "QUARANTINED_INVALID_STORE": int(dcount.get("invalid_store", 0)),
            "QUARANTINED_NEGATIVE_QUANTITY": int(dcount.get("negative_quantity", 0)),
            "QUARANTINED_MISSING_TIMESTAMP": int(dcount.get("missing_timestamp", 0)),
            "QUARANTINED_INVALID_TIMESTAMP_RANGE": int(dcount.get("future_timestamp", 0)),
            "QUARANTINED_OUTLIER_QUANTITY": int(dcount.get("outlier_quantity", 0)),
            "DUPLICATE_REPLAY": 0,
        })
        n_late_flag = int(((late.day_idx < wm_day).sum() + (acc_nat.day_idx < wm_day).sum())) if wm_day >= 0 else 0
        miss_ids = set(nat.loc[nat._defect == "missing_price", "txn_id"])
        extra = {"missing_price_rows": len(miss_ids), "late_flagged_rows": n_late_flag, "prior_watermark_day_idx": wm_day,
                 "input_rows": int(len(out))}
        corrected_before |= set(corr.get("txn_id", []))
        missing_price_ids |= miss_ids
        accepted_ids |= set(acc_nat.txn_id) | set(late.txn_id)
        truth_excluded |= set(nat.loc[nat._defect.isin(bad), "txn_id"]) | set(too_late.txn_id)
        new_days = list(acc_nat.day_idx) + list(late.day_idx)
        if new_days:
            wm_day = max(wm_day, int(max(new_days)))

        # ---- write files
        bdir = raw / bid
        bdir.mkdir()
        out.to_csv(bdir / "sales_transactions.csv", index=False)
        lo, hi = int(starts[bi]), int(ends[bi])
        d0 = clean.start_date + timedelta(days=lo)
        d1 = clean.start_date + timedelta(days=hi - 1) if bi < last else pd.Timestamp.max.normalize()
        if bi == 0:
            d0 = pd.Timestamp.min
        fnames = ["sales_transactions.csv"]
        if bi == 0:
            clean.products.to_csv(bdir / "products.csv", index=False)
            clean.stores.to_csv(bdir / "stores.csv", index=False)
            c2 = clean.calendar.copy()
            c2["date"] = c2["date"].dt.strftime("%Y-%m-%d")
            c2.to_csv(bdir / "calendar.csv", index=False)
            fnames += ["products.csv", "stores.csv", "calendar.csv"]
        pr = clean.prices[(clean.prices.effective_date >= d0) & (clean.prices.effective_date <= d1)].copy()
        pr["effective_date"] = pr["effective_date"].dt.strftime("%Y-%m-%d")
        pr.to_csv(bdir / "prices.csv", index=False)
        pm = clean.promotions[(clean.promotions.announced_date >= d0) & (clean.promotions.announced_date <= d1)].copy()
        for c in ("start_date", "end_date", "announced_date"):
            pm[c] = pd.to_datetime(pm[c]).dt.strftime("%Y-%m-%d")
        pm.to_csv(bdir / "promotions.csv", index=False)
        iv = clean.inventory[(clean.inventory.snapshot_date >= d0) & (clean.inventory.snapshot_date <= d1)].copy()
        iv["snapshot_date"] = pd.to_datetime(iv["snapshot_date"]).dt.strftime("%Y-%m-%d")
        iv.to_csv(bdir / "inventory_snapshots.csv", index=False)
        fnames += ["prices.csv", "promotions.csv", "inventory_snapshots.csv"]
        fmeta = {fn: {"rows": int(sum(1 for _ in open(bdir / fn)) - 1), "sha256": _sha256(bdir / fn)} for fn in fnames}
        bm = {"batch_id": bid, "batch_date": batch_date.strftime("%Y-%m-%d"), "schema_version": SCHEMA_VERSION, "files": fmeta}
        (bdir / "_manifest.json").write_text(json.dumps(bm, indent=2))
        manifest["batches"][bid] = {"batch_date": bm["batch_date"], "sales_rows": int(len(out)),
                                    "expected_categories": exp, **extra}
        assert sum(exp.values()) == len(out), (bid, exp, len(out))

    # ---- ground truth: what a correct pipeline must hold after all batches
    gt = tx[tx.txn_id.isin(accepted_ids - truth_excluded)][["txn_id", "store_id", "product_id", "txn_ts", "day_idx"]]
    gt = gt.join(state[["quantity", "unit_price", "revision"]], on="txn_id")
    mp = gt.txn_id.isin(missing_price_ids) & (gt.revision == 1)
    gt["price_imputed"] = mp
    if mp.any():
        gt.loc[mp, "unit_price"] = _shelf_price(clean.prices, gt[mp])
    gdir = raw / "_ground_truth"
    gdir.mkdir()
    gt.reset_index(drop=True).to_parquet(gdir / "final_transactions.parquet", index=False)
    manifest["ground_truth_rows"] = int(len(gt))
    manifest["total_sales_rows_all_batches"] = int(sum(v["sales_rows"] for v in manifest["batches"].values()))
    (raw / "_generation_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def generate(cfg) -> dict:
    if cfg["dataset"].get("source", "synthetic") == "m5":
        from src.ingestion.m5_adapter import build_m5

        clean = build_m5(cfg)
    else:
        clean = build_synthetic(cfg)
    return write_batches(cfg, clean)
