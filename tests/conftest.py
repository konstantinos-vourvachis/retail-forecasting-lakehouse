from __future__ import annotations

import os

import pytest

from src.common.config import load_config


@pytest.fixture(scope="session")
def tiny_cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("lakehouse_e2e")
    os.environ["RETAIL_CENTRAL_REPORTS"] = str(root / "central_reports")
    return load_config("tiny", overrides={"paths": {"raw_root": str(root / "raw"), "lakehouse_root": str(root / "lh"),
                                                    "mlflow_root": str(root / "mlflow"), "reports_dir": str(root / "reports")}})


@pytest.fixture(scope="session")
def spark_session(tiny_cfg):
    from src.common.spark import get_spark

    return get_spark(tiny_cfg, "pytest")


@pytest.fixture()
def unit_cfg(tmp_path):
    """Isolated config for fast Spark unit tests (own lakehouse dir)."""
    return load_config("tiny", overrides={"paths": {"raw_root": str(tmp_path / "raw"), "lakehouse_root": str(tmp_path / "lh"),
                                                    "mlflow_root": str(tmp_path / "mlflow"), "reports_dir": str(tmp_path / "reports")}})


@pytest.fixture()
def lh(spark_session, unit_cfg):
    from src.common.lakehouse import Lakehouse

    return Lakehouse(spark_session, unit_cfg)


@pytest.fixture(scope="session")
def exp(tiny_cfg, spark_session):
    """The full end-to-end experiment, executed once for the whole test session (slow)."""
    from src.pipeline.experiment import run_experiment
    from src.pipeline.reporting import write_all_reports

    res = run_experiment(tiny_cfg)
    write_all_reports(tiny_cfg, res)
    return res
