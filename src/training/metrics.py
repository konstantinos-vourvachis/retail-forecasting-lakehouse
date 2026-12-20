from __future__ import annotations

import numpy as np
import pandas as pd


def forecast_metrics(y, p) -> dict:
    """MAE, RMSE, WAPE and signed bias. bias = mean(pred - actual) (units); rel_bias = sum(pred-actual)/sum(actual)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    e = p - y
    tot = float(y.sum())
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "wape": float(np.abs(e).sum() / tot) if tot > 0 else float("nan"),
            "bias": float(e.mean()), "rel_bias": float(e.sum() / tot) if tot > 0 else float("nan"),
            "n": int(len(y)), "actual_mean": float(y.mean())}


def by_horizon(df: pd.DataFrame, pred_col: str = "pred", y_col: str = "y") -> pd.DataFrame:
    rows = []
    for h, g in df.groupby("horizon"):
        rows.append({"horizon": int(h), **forecast_metrics(g[y_col], g[pred_col])})
    return pd.DataFrame(rows)
