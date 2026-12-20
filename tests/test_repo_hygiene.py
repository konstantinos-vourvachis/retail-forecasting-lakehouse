import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_config_files_validate():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/validate_configs.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_no_secrets_committed():
    pat = re.compile(r"(dapi[0-9a-f]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|AccountKey=[A-Za-z0-9+/=]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|password\s*[:=]\s*['\"][^'\"]{4,})", re.I)
    for p in subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).split():
        f = ROOT / p
        if f.suffix in {".png", ".parquet"} or not f.is_file() or p == "tests/test_repo_hygiene.py":
            continue
        assert not pat.search(f.read_text(errors="ignore")), f"credential-like string in {p}"


def test_no_restricted_data_committed():
    files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).split()
    assert not [f for f in files if f.startswith(("data/external", "data/raw", "data/lakehouse")) or f.endswith((".zip", ".db"))]
    for f in files:
        if f.startswith("data/sample") and (ROOT / f).stat().st_size > 5_000_000:
            raise AssertionError(f"{f} too large for a sample file")
