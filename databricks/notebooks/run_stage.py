# Databricks notebook source
# Parameterised entry point for Databricks Jobs (spark_python_task). On a cluster the ambient SparkSession is used
# (src.common.spark detects DATABRICKS_RUNTIME_VERSION) and tables resolve to Unity Catalog names via configs/<profile>.yml.
# UNTESTED on Databricks: the same code path is only verified locally with Delta Lake OSS.
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.cli import main  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["ingest", "transform", "train", "predict", "monitor"])
    ap.add_argument("--profile", default="dev")
    a, rest = ap.parse_known_args()
    main([a.stage, "--profile", a.profile, *rest])
