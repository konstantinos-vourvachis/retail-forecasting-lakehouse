from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


class Timer:
    """Collects wall-clock timings per named stage."""

    def __init__(self):
        self.rows: list[dict] = []

    @contextmanager
    def stage(self, name: str, records_in: int | None = None, **extra):
        t0 = time.perf_counter()
        rec = {"stage": name, "records_in": records_in, **extra}
        try:
            yield rec
        finally:
            rec["seconds"] = time.perf_counter() - t0
            self.rows.append(rec)


def git_info(root: Path) -> dict:
    def run(*a):
        try:
            return subprocess.check_output(["git", *a], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return ""

    # `reports/` is this run's own output, so it must not make the *code* look modified.
    sha = run("rev-parse", "HEAD")
    return {"git_commit": sha or "uncommitted", "git_dirty": bool(run("status", "--porcelain", "--", ".", ":(exclude)reports", ":(exclude)data/sample")) if sha else True,
            "git_branch": run("rev-parse", "--abbrev-ref", "HEAD")}


def env_info() -> dict:
    import importlib.metadata as md

    cpu = mem = java = ""
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.startswith("model name"):
                cpu = ln.split(":", 1)[1].strip()
                break
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal"):
                mem = f"{int(ln.split()[1]) / 1024 / 1024:.1f} GiB"
                break
    except Exception:
        pass
    try:
        out = subprocess.check_output(["java", "-version"], stderr=subprocess.STDOUT, text=True).splitlines()
        java = [x for x in out if "version" in x and "Picked" not in x][0].strip()
    except Exception:
        pass
    v = lambda p: md.version(p)  # noqa: E731
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu_model": cpu,
            "cpu_count": os.cpu_count(), "memory_total": mem, "java": java, "pyspark": v("pyspark"),
            "delta_spark": v("delta-spark"), "mlflow": v("mlflow"), "lightgbm": v("lightgbm"),
            "scikit_learn": v("scikit-learn"), "pandas": v("pandas"), "numpy": v("numpy")}


def dir_size_bytes(path: str) -> int:
    p = Path(path)
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
