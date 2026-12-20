"""Seven-day benchmark: Seasonal Naive vs Ridge vs LightGBM, chronological splits, frozen selection, MLflow tracking."""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from pyspark.sql import functions as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.config import ROOT
from src.common.lakehouse import Lakehouse, business_fingerprint
from src.common.util import git_info
from src.training.dataset import (
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    attach_labels,
    build_model_frame,
    chronological_split,
    to_pandas_features,
)
from src.training.metrics import by_horizon, forecast_metrics
from src.training.pyfunc_model import ForecastModel


def mlflow_setup(cfg) -> mlflow.MlflowClient:
    d = Path(cfg["paths"]["mlflow_dir"])
    d.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{d / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    exp = cfg["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(exp) is None:
        mlflow.create_experiment(exp, artifact_location=(d / "artifacts").as_uri())
    mlflow.set_experiment(exp)
    return mlflow.MlflowClient()


def _pre(scale: bool) -> ColumnTransformer:
    num = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), *( [StandardScaler()] if scale else []))
    return ColumnTransformer([("num", num, NUMERIC), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])


def _timed_predict(model, X):
    t = time.perf_counter()
    p = np.clip(np.asarray(model.predict(X)), 0, None)
    return p, time.perf_counter() - t


def load_training_data(spark, lh: Lakehouse, cfg, feat_version=None, labels_version=None):
    feats = to_pandas_features(lh.read("gold", "features_daily", feat_version).drop("_silver_version", "_run_id", "_built_at"))
    labels = lh.read("gold", "training_labels", labels_version).toPandas()
    cal = lh.read("silver", "calendar").toPandas()
    max_date = pd.Timestamp(lh.read("gold", "daily_sales").agg(F.max("sale_date")).first()[0])
    base = attach_labels(feats, labels.drop(columns=[]))
    frame = build_model_frame(base.drop(columns=[c for c in base.columns if c.startswith("y_h")]), cal, base)
    return frame, max_date


def dataset_version(lh: Lakehouse) -> dict:
    nf, hf = business_fingerprint(lh.read("gold", "features_daily"))
    nl, hl = business_fingerprint(lh.read("gold", "training_labels"))
    return {"silver_sales_version": lh.version("silver", "sales_transactions"), "gold_features_version": lh.version("gold", "features_daily"),
            "gold_labels_version": lh.version("gold", "training_labels"), "features_rows": nf, "features_hash": hf,
            "labels_rows": nl, "labels_hash": hl}


def train_and_register(spark, lh: Lakehouse, cfg, run_id: str, tag: str = "", register: bool = True) -> dict:
    client = mlflow_setup(cfg)
    tc = cfg["training"]
    t_start = time.perf_counter()
    frame, max_date = load_training_data(spark, lh, cfg)
    sp = chronological_split(frame, max_date, tc["val_days"], tc["test_days"])
    tr, va, te = sp["train"], sp["val"], sp["test"]
    assert tr.target_date.max() < va.target_date.min() and va.target_date.max() < te.target_date.min(), "splits must be chronological"
    dsv = dataset_version(lh)
    feature_cfg = {"numeric": NUMERIC, "categorical": CATEGORICAL, "horizon": tc["horizon"], "lookback_days": cfg["features"]["lookback_days"]}
    git = git_info(ROOT)
    ytr = tr["y"].to_numpy()
    results: dict[str, dict] = {}
    fitted: dict[str, object] = {}
    trials: list[dict] = []

    # ---- seasonal naive (no fitting)
    results["seasonal_naive"] = {"kind": "snaive", "params": {}, "train_seconds": 0.0}
    fitted["seasonal_naive"] = None

    # ---- ridge grid
    best = None
    for a in tc["ridge_alphas"]:
        t0 = time.perf_counter()
        pre = _pre(True)
        Xt = pre.fit_transform(tr[FEATURES])
        m = Ridge(alpha=float(a)).fit(Xt, ytr)
        pipe = Pipeline([("pre", pre), ("model", m)])
        secs = time.perf_counter() - t0
        pv, _ = _timed_predict(pipe, va[FEATURES])
        met = forecast_metrics(va["y"], pv)
        trials.append({"model": "ridge", "params": {"alpha": a}, "val_wape": met["wape"], "train_seconds": secs})
        if best is None or met["wape"] < best[0]:
            best = (met["wape"], pipe, {"alpha": a}, secs)
    results["ridge"] = {"kind": "ridge", "params": best[2], "train_seconds": best[3]}
    fitted["ridge"] = best[1]

    # ---- lightgbm grid (early stopping on VALIDATION only; test is never touched before selection is frozen)
    best = None
    pre_l = _pre(False)
    Xt = pre_l.fit_transform(tr[FEATURES]).astype("float32")
    Xv = pre_l.transform(va[FEATURES]).astype("float32")
    for g in tc["lightgbm_grid"]:
        t0 = time.perf_counter()
        params = dict(g)
        n_est = params.pop("n_estimators")
        m = lgb.LGBMRegressor(n_estimators=n_est, random_state=tc["seed"], n_jobs=4, verbose=-1, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, **params)
        m.fit(Xt, ytr, eval_set=[(Xv, va["y"].to_numpy())], eval_metric="l1",
              callbacks=[lgb.early_stopping(tc["early_stopping_rounds"], verbose=False)])
        secs = time.perf_counter() - t0
        pipe = Pipeline([("pre", pre_l), ("model", m)])
        pv, _ = _timed_predict(pipe, va[FEATURES])
        met = forecast_metrics(va["y"], pv)
        trials.append({"model": "lightgbm", "params": {**g, "best_iteration": int(m.best_iteration_ or n_est)}, "val_wape": met["wape"], "train_seconds": secs})
        if best is None or met["wape"] < best[0]:
            best = (met["wape"], pipe, {**g, "best_iteration": int(m.best_iteration_ or n_est)}, secs)
    results["lightgbm"] = {"kind": "lightgbm", "params": best[2], "train_seconds": best[3]}
    fitted["lightgbm"] = best[1]

    # ---- validation metrics for every candidate
    preds_val: dict[str, np.ndarray] = {}
    for name in results:
        if name == "seasonal_naive":
            p, secs = np.clip(va["snaive"].fillna(0).to_numpy(), 0, None), 0.0
            t0 = time.perf_counter(); p = np.clip(va["snaive"].fillna(0).to_numpy(), 0, None); secs = time.perf_counter() - t0
        else:
            p, secs = _timed_predict(fitted[name], va[FEATURES])
        preds_val[name] = p
        results[name]["val"] = forecast_metrics(va["y"], p)
        results[name]["val_inference_seconds"] = secs

    # ---- FREEZE model selection using validation only (before the test set is evaluated)
    acc = tc["acceptance"]
    chall = min(("ridge", "lightgbm"), key=lambda n: results[n]["val"]["wape"])
    base_w = results["seasonal_naive"]["val"]["wape"]
    c = results[chall]["val"]
    improvement = (base_w - c["wape"]) / base_w
    accepted = bool(improvement >= acc["min_relative_wape_improvement"] and abs(c["rel_bias"]) <= acc["max_abs_relative_bias"])
    selected = chall if accepted else "seasonal_naive"
    selection = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "best_challenger": chall, "selected": selected, "accepted": accepted,
                 "criteria": acc, "val_wape_baseline": base_w, "val_wape_challenger": c["wape"], "relative_wape_improvement": improvement,
                 "val_rel_bias_challenger": c["rel_bias"], "decision_basis": "validation only",
                 "val_bounds": {k: v for k, v in sp["bounds"].items() if k.startswith(("train", "val"))}}
    selection["selection_sha256"] = hashlib.sha256(json.dumps(selection, sort_keys=True, default=str).encode()).hexdigest()

    # ---- test evaluation (once, after the freeze), for reporting
    for name in results:
        if name == "seasonal_naive":
            t0 = time.perf_counter(); p = np.clip(te["snaive"].fillna(0).to_numpy(), 0, None); secs = time.perf_counter() - t0
        else:
            p, secs = _timed_predict(fitted[name], te[FEATURES])
        results[name]["test"] = forecast_metrics(te["y"], p)
        results[name]["test_inference_seconds"] = secs
        results[name]["test_by_horizon"] = by_horizon(te.assign(pred=p)).to_dict("records")

    # ---- MLflow logging: parent + one child per final candidate (+ trial children)
    sample = va[FEATURES].head(50)
    out = {"selection": selection, "bounds": sp["bounds"], "results": results, "trials": trials, "dataset": dsv,
           "rows": {"train": len(tr), "val": len(va), "test": len(te)}}
    with mlflow.start_run(run_name=f"benchmark_{tag or run_id}") as parent:
        mlflow.set_tags({"git_commit": git["git_commit"], "git_dirty": str(git["git_dirty"]), "pipeline_run_id": run_id,
                         "dataset.silver_sales_version": dsv["silver_sales_version"], "dataset.gold_features_version": dsv["gold_features_version"],
                         "dataset.features_hash": dsv["features_hash"], "dataset.labels_hash": dsv["labels_hash"],
                         "selected_model": selected, "selection_accepted": str(accepted)})
        mlflow.log_params({"horizon": tc["horizon"], "val_days": tc["val_days"], "test_days": tc["test_days"], "seed": tc["seed"],
                           **{f"split.{k}": v for k, v in sp["bounds"].items()}})
        mlflow.log_dict(feature_cfg, "feature_config.json")
        mlflow.log_dict(selection, "selection_frozen.json")
        mlflow.log_dict({"trials": trials}, "hyperparameter_trials.json")
        mlflow.log_metrics({"acceptance_relative_wape_improvement": improvement})
        child_ids = {}
        for name, r in results.items():
            with mlflow.start_run(run_name=name, nested=True) as ch:
                child_ids[name] = ch.info.run_id
                mlflow.set_tags({"model_kind": r["kind"], "git_commit": git["git_commit"], "pipeline_run_id": run_id,
                                 "dataset.gold_features_version": dsv["gold_features_version"], "dataset.features_hash": dsv["features_hash"]})
                mlflow.log_params({f"hp.{k}": v for k, v in r["params"].items()})
                mlflow.log_param("train_period_end", sp["bounds"]["train_end"])
                mlflow.log_param("trained_at_utc", datetime.now(timezone.utc).isoformat())
                for split in ("val", "test"):
                    mlflow.log_metrics({f"{split}_{k}": v for k, v in r[split].items() if isinstance(v, float)})
                mlflow.log_metrics({"train_seconds": r["train_seconds"], "val_inference_seconds": r["val_inference_seconds"],
                                    "test_inference_seconds": r["test_inference_seconds"]})
                cols = ["snaive"] if name == "seasonal_naive" else FEATURES
                example = sample[cols].reset_index(drop=True)
                sig = infer_signature(example, np.zeros(len(example)))
                pm = ForecastModel(r["kind"], cols)
                artifacts = None
                if name != "seasonal_naive":
                    tmp = Path(tempfile.mkdtemp()) / "model.joblib"
                    joblib.dump(fitted[name], tmp)
                    artifacts = {"model": str(tmp)}
                mlflow.pyfunc.log_model("model", python_model=pm, artifacts=artifacts, signature=sig, input_example=example,
                                        code_paths=[str(ROOT / "src")], pip_requirements=["mlflow==2.17.2", "scikit-learn", "lightgbm", "pandas", "numpy", "joblib"])
        out["parent_run_id"] = parent.info.run_id
        out["child_run_ids"] = child_ids
        reg = None
        if register:
            mname = cfg["mlflow"]["model_name"]
            mv = mlflow.register_model(f"runs:/{child_ids[selected]}/model", mname)
            client.set_model_version_tag(mname, mv.version, "selected_model", selected)
            client.set_model_version_tag(mname, mv.version, "val_wape", f"{results[selected]['val']['wape']:.6f}")
            client.set_model_version_tag(mname, mv.version, "val_rel_bias", f"{results[selected]['val']['rel_bias']:.6f}")
            client.set_model_version_tag(mname, mv.version, "train_period_end", sp["bounds"]["train_end"])
            client.set_model_version_tag(mname, mv.version, "dataset_features_hash", str(dsv["features_hash"]))
            client.set_registered_model_alias(mname, cfg["mlflow"]["candidate_alias"], mv.version)
            reg = {"name": mname, "version": int(mv.version), "run_id": child_ids[selected], "selected_model": selected}
        out["registered"] = reg
        mlflow.log_dict(json.loads(json.dumps({k: v for k, v in out.items() if k in ("selection", "bounds", "dataset", "rows", "registered")}, default=str)), "benchmark_summary.json")
        mlflow.log_metric("pipeline_training_total_seconds", time.perf_counter() - t_start)
    out["total_seconds"] = time.perf_counter() - t_start
    out["_val_frame_for_registry"] = (va, FEATURES)
    return out
