"""CLI: python -m src.cli <command> [--profile demo]"""
from __future__ import annotations

import argparse
import json
import sys

from src.common.config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="retail-lakehouse")
    ap.add_argument("command", choices=["generate", "ingest", "transform", "train", "predict", "monitor", "experiment", "sql", "aggregate-benchmarks"])
    ap.add_argument("--profile", default=None)
    ap.add_argument("--batches", nargs="*")
    ap.add_argument("--force", action="store_true", help="force bronze replay (still idempotent)")
    ap.add_argument("--full", action="store_true", help="full-refresh gold instead of incremental")
    ap.add_argument("--origin", default=None, help="forecast origin date for predict (default: latest)")
    a = ap.parse_args(argv)
    cfg = load_config(a.profile)

    if a.command == "generate":
        from src.ingestion.generate_data import generate
        m = generate(cfg)
        print(json.dumps({b: v["sales_rows"] for b, v in m["batches"].items()}, indent=1))
    elif a.command == "sql":
        from src.pipeline.sqlfiles import write_sql_files
        print(write_sql_files())
    elif a.command == "aggregate-benchmarks":
        from src.pipeline.reporting import aggregate_benchmarks
        print(aggregate_benchmarks())
    elif a.command in ("ingest", "transform", "train", "predict", "monitor"):
        from src.pipeline import stages
        spark, lh = stages.session(cfg)
        if a.command == "ingest":
            for r in stages.stage_ingest(spark, lh, cfg, a.batches, a.force):
                print(r["batch_id"], r["status"], {k: v["rows_inserted"] for k, v in r.get("tables", {}).items()})
        elif a.command == "transform":
            r = stages.stage_transform(spark, lh, cfg, a.batches, "full" if a.full else "incremental")
            for s in r["silver"]:
                print(s["batch_id"], s["sales"]["categories"])
            print("gold:", {k: v for k, v in r["gold"].items() if k != "stages"})
        elif a.command == "train":
            from src.common.lakehouse import new_run_id
            from src.inference.registry import promote_if_better
            from src.training.train import mlflow_setup, train_and_register
            rid = new_run_id("train")
            t = train_and_register(spark, lh, cfg, rid, tag=rid)
            client = mlflow_setup(cfg)
            d = promote_if_better(client, cfg, t["registered"]["version"], t["_val_frame_for_registry"][0])
            print(json.dumps({"selection": t["selection"], "registered": t["registered"], "promotion": d}, indent=1, default=str))
        elif a.command == "predict":
            from src.common.lakehouse import new_run_id
            from src.inference.predict import predict_batch
            print(json.dumps(predict_batch(spark, lh, cfg, new_run_id("predict"), a.origin), indent=1, default=str))
        elif a.command == "monitor":
            from src.pipeline.reporting import monitor_only
            print(monitor_only(spark, lh, cfg))
    elif a.command == "experiment":
        from src.pipeline.experiment import run_experiment
        from src.pipeline.reporting import write_all_reports
        res = run_experiment(cfg)
        write_all_reports(cfg, res)
        failed = [e for e in res["evidence"] if not e["passed"]]
        print(f"experiment complete: {len(res['evidence']) - len(failed)}/{len(res['evidence'])} evidence checks passed in {res['total_seconds']:.0f}s")
        for e in failed:
            print("FAILED:", e["step"], "|", e["check"], "| expected", e["expected"], "| observed", e["observed"])
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
