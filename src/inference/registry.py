"""Local MLflow model-registry operations (sqlite backend): evaluate versions, promote by rule, roll back, evidence."""
from __future__ import annotations

from datetime import datetime, timezone

import mlflow
import numpy as np
import pandas as pd

from src.training.dataset import FEATURES
from src.training.metrics import forecast_metrics


def _load(name: str, ref: str):
    return mlflow.pyfunc.load_model(f"models:/{name}{ref}")


def _predict_frame(model, frame: pd.DataFrame, cols_from_signature: bool = True) -> np.ndarray:
    sig = model.metadata.get_input_schema()
    cols = [c.name for c in sig.inputs] if sig is not None else FEATURES
    return np.asarray(model.predict(frame[cols]), dtype=float)


def evaluate_versions(client, cfg, frame: pd.DataFrame, versions: list[int]) -> pd.DataFrame:
    name = cfg["mlflow"]["model_name"]
    rows = []
    for v in versions:
        m = _load(name, f"/{v}")
        met = forecast_metrics(frame["y"], _predict_frame(m, frame))
        tags = client.get_model_version(name, str(v)).tags
        rows.append({"version": v, "selected_model": tags.get("selected_model"), "train_period_end": tags.get("train_period_end"), **met})
    return pd.DataFrame(rows)


def alias_version(client, cfg, alias: str) -> int | None:
    try:
        return int(client.get_model_version_by_alias(cfg["mlflow"]["model_name"], alias).version)
    except Exception:
        return None


def promote_if_better(client, cfg, new_version: int, frame: pd.DataFrame) -> dict:
    """Candidate replaces champion only if validation WAPE does not regress and bias is within bounds."""
    name = cfg["mlflow"]["model_name"]
    pr = cfg["training"]["promotion"]
    champ = alias_version(client, cfg, cfg["mlflow"]["champion_alias"])
    decision = {"candidate_version": new_version, "champion_before": champ, "evaluated_on": "current validation window",
                "rule": pr, "decided_at_utc": datetime.now(timezone.utc).isoformat()}
    if champ is None or champ == new_version:
        decision.update(promoted=True, reason="no existing champion" if champ is None else "already champion")
    else:
        ev = evaluate_versions(client, cfg, frame, [champ, new_version]).set_index("version")
        c, n = ev.loc[champ], ev.loc[new_version]
        ok = bool(n["wape"] <= c["wape"] * (1 + pr["max_wape_regression"]) and abs(n["rel_bias"]) <= pr["max_abs_relative_bias"])
        decision.update(promoted=ok, champion_val_wape=float(c["wape"]), candidate_val_wape=float(n["wape"]),
                        champion_val_rel_bias=float(c["rel_bias"]), candidate_val_rel_bias=float(n["rel_bias"]),
                        reason="candidate meets rule" if ok else "candidate worse than champion or biased")
    if decision["promoted"]:
        client.set_registered_model_alias(name, cfg["mlflow"]["champion_alias"], new_version)
        client.set_model_version_tag(name, str(new_version), "promoted_at_utc", decision["decided_at_utc"])
    decision["champion_after"] = alias_version(client, cfg, cfg["mlflow"]["champion_alias"])
    return decision


def rollback(client, cfg, to_version: int, sample: pd.DataFrame) -> dict:
    """Point the champion alias at an earlier version and PROVE it by loading + scoring through the alias."""
    name = cfg["mlflow"]["model_name"]
    alias = cfg["mlflow"]["champion_alias"]
    before = alias_version(client, cfg, alias)
    client.set_registered_model_alias(name, alias, to_version)
    loaded = _load(name, f"@{alias}")
    resolved = alias_version(client, cfg, alias)
    p = _predict_frame(loaded, sample)
    return {"champion_before": before, "champion_after": resolved, "rolled_back_to": to_version, "verified_by_loading_alias": resolved == to_version,
            "sample_rows_scored": int(len(p)), "sample_prediction_mean": float(np.mean(p)), "at_utc": datetime.now(timezone.utc).isoformat()}


def registry_evidence(client, cfg) -> dict:
    name = cfg["mlflow"]["model_name"]
    rm = client.get_registered_model(name)
    versions = []
    for mv in client.search_model_versions(f"name='{name}'"):
        run = client.get_run(mv.run_id)
        versions.append({"version": int(mv.version), "run_id": mv.run_id, "status": mv.status, "aliases": list(mv.aliases),
                         "tags": dict(mv.tags), "source": mv.source,
                         "run_metrics": {k: v for k, v in run.data.metrics.items() if k.startswith(("val_wape", "val_rel_bias", "test_wape"))},
                         "git_commit_tag": run.data.tags.get("git_commit")})
    return {"registered_model": name, "aliases": dict(rm.aliases), "versions": sorted(versions, key=lambda v: v["version"])}
