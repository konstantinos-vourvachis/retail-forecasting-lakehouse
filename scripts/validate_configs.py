"""Syntax validation of every YAML/JSON configuration (workflows, Azure DevOps, Databricks bundle, app configs).

This validates *syntax and required keys only*. It does not prove that a Databricks bundle deploys or that an
Azure DevOps pipeline runs - neither was executed.
"""
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
errors = []


def load(p: Path):
    try:
        return yaml.safe_load(p.read_text()) if p.suffix in (".yml", ".yaml") else json.loads(p.read_text())
    except Exception as e:  # noqa: BLE001
        errors.append(f"{p.relative_to(ROOT)}: {e}")


files = [p for pat in ("configs/*.yml", ".github/workflows/*.yml", "azure-pipelines.yml", "databricks/**/*.yml", "databricks/**/*.json", "docker-compose.yml")
         for p in ROOT.glob(pat)]
docs = {p.relative_to(ROOT).as_posix(): load(p) for p in files}
need = {"azure-pipelines.yml": ["stages", "pool"], ".github/workflows/ci.yml": ["jobs"], "databricks/databricks.yml": ["bundle", "targets"]}
for f, keys in need.items():
    d = docs.get(f)
    if not isinstance(d, dict):
        errors.append(f"{f}: missing or not a mapping")
        continue
    for k in keys:
        if k not in d and not (k == "on" or k is True):
            errors.append(f"{f}: missing key '{k}'")
# crude secret scan on committed config text (Databricks PAT / Azure storage keys)
import re  # noqa: E402

for p in files:
    t = p.read_text()
    if re.search(r"dapi[0-9a-f]{20,}", t) or re.search(r"AccountKey=[A-Za-z0-9+/=]{20,}", t):
        errors.append(f"{p.relative_to(ROOT)}: credential-like pattern found")
print(f"validated {len(docs)} files")
if errors:
    print("\n".join(errors))
    sys.exit(1)
