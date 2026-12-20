"""Render the generated SQL templates into sql/ (single source of truth stays in Python; files are verified by a test)."""
from __future__ import annotations

from src.common.config import ROOT
from src.features.sql_builder import build_features_sql, build_labels_sql


def write_sql_files() -> list[str]:
    out = []
    for rel, text in [("sql/features/features_daily.sql", build_features_sql()), ("sql/features/training_labels.sql", build_labels_sql())]:
        p = ROOT / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        out.append(rel)
    return out
