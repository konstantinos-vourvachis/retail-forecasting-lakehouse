"""Configuration loading: configs/base.yml deep-merged with configs/<profile>.yml."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


class AttrDict(dict):
    """dict with attribute access (read-only convenience)."""

    def __getattr__(self, item: str) -> Any:
        try:
            v = self[item]
        except KeyError as e:  # pragma: no cover
            raise AttributeError(item) from e
        return v


def _wrap(o: Any) -> Any:
    if isinstance(o, dict):
        return AttrDict({k: _wrap(v) for k, v in o.items()})
    if isinstance(o, list):
        return [_wrap(v) for v in o]
    return o


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(p: str) -> str:
    if "://" in p or p.startswith("/") or p.startswith("dbfs:"):
        return p
    base = Path(os.environ.get("RETAIL_DATA_ROOT", ROOT))
    return str((base / p).resolve())


def load_config(profile: str | None = None, overrides: dict | None = None) -> AttrDict:
    profile = profile or os.environ.get("RETAIL_PROFILE", "demo")
    base = yaml.safe_load((CONFIG_DIR / "base.yml").read_text())
    pfile = CONFIG_DIR / f"{profile}.yml"
    if not pfile.exists():
        raise FileNotFoundError(f"unknown profile '{profile}' (no {pfile})")
    cfg = deep_merge(base, yaml.safe_load(pfile.read_text()) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["profile"] = profile
    for k in ("raw_root", "lakehouse_root", "mlflow_root", "reports_dir"):
        cfg["paths"][k] = _resolve(cfg["paths"][k])
    # profile-scoped locations
    cfg["paths"]["raw_dir"] = str(Path(cfg["paths"]["raw_root"]) / profile)
    cfg["paths"]["lakehouse_dir"] = str(Path(cfg["paths"]["lakehouse_root"]) / profile)
    cfg["paths"]["mlflow_dir"] = str(Path(cfg["paths"]["mlflow_root"]) / profile)
    if cfg["dataset"].get("m5_dir"):
        cfg["dataset"]["m5_dir"] = _resolve(cfg["dataset"]["m5_dir"])
    return _wrap(cfg)
