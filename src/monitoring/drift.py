"""Feature-distribution drift (PSI + KS) and a controlled-shift experiment."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.training.dataset import BASE_NUMERIC

MONITORED = [c for c in BASE_NUMERIC if c not in ("cal_dow", "cal_is_weekend", "cal_month", "cal_event_today", "base_price", "store_size_sqm")]
EPS = 1e-4
# Planned/exogenous business-calendar features: reported, but excluded from the alert count because the promo
# schedule legitimately differs between any two windows (observed baseline PSI 0.24 with no shift injected).
PLANNED = ("promo_days_last_28", "promo_discount_t", "promo_active_t", "promo_next_7")


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                      # near-constant feature: use value-based bins
        vals = np.unique(np.concatenate([ref, cur]))
        r = np.array([(ref == v).mean() for v in vals])
        c = np.array([(cur == v).mean() for v in vals])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def compute_drift(ref: pd.DataFrame, cur: pd.DataFrame, cfg, features: list[str] | None = None) -> pd.DataFrame:
    m = cfg["monitoring"]
    rows = []
    for f in features or MONITORED:
        a, b = ref[f].to_numpy(dtype=float), cur[f].to_numpy(dtype=float)
        a2, b2 = a[~np.isnan(a)], b[~np.isnan(b)]
        if len(a2) < 30 or len(b2) < 30:
            continue
        p = psi(a, b)
        ks = stats.ks_2samp(a2, b2)
        # ALERT: large PSI, or moderate PSI that is also statistically significant (KS). Large n makes KS alone too eager.
        status = ("ALERT" if (p > m["psi_alert"] or (p > m["psi_warn"] and ks.pvalue < m["ks_pvalue"]))
                  else "WARN" if p > m["psi_warn"] else "OK")
        counted = f not in PLANNED
        rows.append({"feature": f, "psi": p, "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue), "ref_mean": float(a2.mean()),
                     "cur_mean": float(b2.mean()), "mean_shift_pct": float((b2.mean() - a2.mean()) / (abs(a2.mean()) + 1e-9) * 100), "status": status,
                     "counted_in_alert": counted})
    return pd.DataFrame(rows)


def summarize(drift: pd.DataFrame, cfg) -> dict:
    c = drift[drift.counted_in_alert]
    n_alert = int((c.status == "ALERT").sum())
    return {"n_features": len(drift), "n_alert": n_alert, "n_warn": int((c.status == "WARN").sum()),
            "max_psi": float(c.psi.max()), "drift_detected": n_alert >= cfg["monitoring"]["min_features_alert"]}


DEMAND_COLS = [f"units_lag_{k}" for k in range(0, 14)] + ["units_lag_21", "units_lag_28", "roll_mean_7", "roll_mean_14", "roll_mean_28",
                                                            "roll_std_7", "roll_std_14", "roll_std_28"]
PRICE_COLS = ["price_t", "price_mean_28", "avg_net_price_28"]


def apply_shift(cur: pd.DataFrame, scenario: dict, seed: int = 7) -> pd.DataFrame:
    """Controlled distribution shift on the CURRENT window: scale demand (and optionally price) of a random share of series."""
    out = cur.copy()
    if scenario["affected_share"] <= 0:
        return out
    rng = np.random.default_rng(seed)
    series = out[["store_id", "product_id"]].drop_duplicates()
    chosen = series.sample(frac=scenario["affected_share"], random_state=int(rng.integers(0, 1 << 30)))
    mask = out.merge(chosen.assign(_hit=True), on=["store_id", "product_id"], how="left")["_hit"].fillna(False).to_numpy(dtype=bool)
    for c in DEMAND_COLS:
        out[c] = out[c].astype(float)
        out.loc[mask, c] = out.loc[mask, c] * scenario["demand_multiplier"]
    for c in ("sales_freq_7", "sales_freq_14", "sales_freq_28"):
        out.loc[mask, c] = np.clip(out.loc[mask, c] * (scenario["demand_multiplier"] ** 0.5), 0, 1)
    pm = scenario.get("price_multiplier")
    if pm:
        for c in PRICE_COLS:
            out.loc[mask, c] = out.loc[mask, c] * pm
    return out


def shift_experiment(ref: pd.DataFrame, cur: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    feat_rows, sums = [], []
    for sc in cfg["monitoring"]["shift_scenarios"]:
        shifted = apply_shift(cur, sc)
        d = compute_drift(ref, shifted, cfg)
        d.insert(0, "scenario", sc["name"])
        feat_rows.append(d)
        s = summarize(d, cfg)
        expected = sc["demand_multiplier"] != 1.0 or bool(sc.get("price_multiplier"))
        sums.append({"scenario": sc["name"], "demand_multiplier": sc["demand_multiplier"], "affected_share": sc["affected_share"],
                     "price_multiplier": sc.get("price_multiplier"), "shift_injected": expected, **s,
                     "outcome": ("TRUE_POSITIVE" if s["drift_detected"] else "MISSED") if expected else ("FALSE_POSITIVE" if s["drift_detected"] else "TRUE_NEGATIVE")})
    return pd.concat(feat_rows, ignore_index=True), pd.DataFrame(sums)
