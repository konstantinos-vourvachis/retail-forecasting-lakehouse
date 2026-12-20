"""Matplotlib figures (architecture, lineage, benchmark, model comparison, drift, reconciliation)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

COL = {"src": "#cfd8dc", "bronze": "#d7a86e", "silver": "#b0bec5", "gold": "#ffd54f", "ml": "#90caf9", "ops": "#c5e1a5", "mon": "#f48fb1"}


def _box(ax, x, y, w, h, text, color, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#37474f", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def _arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#455a64", lw=1.2))


def architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 7.5))
    ax.set_xlim(0, 15); ax.set_ylim(0, 7.5); ax.axis("off")
    ax.set_title("Retail demand forecasting lakehouse - architecture (local Delta/MLflow; Databricks config provided, cloud untested)", fontsize=11)
    _box(ax, 0.2, 3.2, 1.9, 1.6, "Raw batches\n(CSV + manifest)\nsynthetic generator\n/ M5 adapter", COL["src"])
    _box(ax, 2.7, 3.2, 2.0, 1.6, "BRONZE (Delta)\nraw strings + provenance\n_batch_id _source_file\n_ingested_at _record_hash\nMERGE-insert, replay-safe", COL["bronze"], 7.5)
    _box(ax, 5.3, 3.2, 2.2, 1.6, "SILVER (Delta)\ncast + validate + dedupe\nquarantine, late data\nMERGE corrections\nreconciliation + DQ", COL["silver"], 7.5)
    _box(ax, 8.1, 3.2, 2.2, 1.6, "GOLD (Delta)\ndense daily demand\nprice/promo/inventory\nSpark SQL features (PIT)\nlabels, reports", COL["gold"], 7.5)
    _box(ax, 10.9, 5.1, 2.0, 1.3, "Training\nSeasonal naive / Ridge\n/ LightGBM\nchronological splits", COL["ml"], 7.5)
    _box(ax, 10.9, 3.2, 2.0, 1.3, "MLflow tracking +\nModel Registry (sqlite)\naliases: candidate/champion", COL["ml"], 7.5)
    _box(ax, 10.9, 1.3, 2.0, 1.3, "Batch inference\ngold.predictions\nMERGE upsert, unique keys", COL["ml"], 7.5)
    _box(ax, 13.3, 3.2, 1.5, 1.6, "Monitoring\ndrift PSI/KS\nbias, accuracy\nfreshness\nfailures", COL["mon"], 7.5)
    _box(ax, 3.4, 0.5, 5.4, 1.2, "ops tables (Delta): batch_log, ingestion_log, reconciliation, dq_results,\nchange_log, gold_consumed, lineage  |  Delta history + time travel = version-aware reads", COL["ops"], 7.5)
    for a, b in [((2.1, 4.0), (2.7, 4.0)), ((4.7, 4.0), (5.3, 4.0)), ((7.5, 4.0), (8.1, 4.0)), ((10.3, 4.2), (10.9, 5.6)), ((11.9, 5.1), (11.9, 4.5)),
                 ((11.9, 3.2), (11.9, 2.6)), ((12.9, 4.0), (13.3, 4.0)), ((10.3, 3.8), (10.9, 2.0)), ((12.9, 2.0), (13.6, 3.2))]:
        _arrow(ax, *a, *b)
    _arrow(ax, 6.4, 3.2, 6.0, 1.7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def lineage(lin: pd.DataFrame, path: Path) -> None:
    edges = set()
    for r in lin.itertuples():
        for s in str(r.sources).split(","):
            s = "raw CSV batches" if s.endswith(".csv") else s
            edges.add((s, r.target))
    layer = lambda n: 0 if n.startswith("raw") else 1 if n.startswith("bronze") else 2 if n.startswith("silver") else 3 if n.startswith("gold") else 4  # noqa: E731
    nodes = sorted({n for e in edges for n in e}, key=lambda n: (layer(n), n))
    cols: dict[int, list[str]] = {}
    for n in nodes:
        cols.setdefault(layer(n), []).append(n)
    pos = {}
    H = max(len(v) for v in cols.values())
    for c, ns in cols.items():
        for i, n in enumerate(ns):
            pos[n] = (c * 3.6, (H - 1) * 0.5 - i * (H / max(len(ns), 1)) * 0.0 - i + (H - len(ns)) * 0.5)
    fig, ax = plt.subplots(figsize=(17, max(6, H * 0.7)))
    for a, b in edges:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.annotate("", xy=(x2 - 1.0, y2), xytext=(x1 + 1.0, y1), arrowprops=dict(arrowstyle="->", color="#78909c", lw=0.8, alpha=0.8))
    colors = [COL["src"], COL["bronze"], COL["silver"], COL["gold"], COL["ml"]]
    for n, (x, y) in pos.items():
        _box(ax, x - 1.0, y - 0.3, 2.0, 0.6, n, colors[layer(n)], 7)
    ax.set_xlim(-1.5, 4 * 3.6 + 1.6); ax.set_ylim(min(p[1] for p in pos.values()) - 1, max(p[1] for p in pos.values()) + 1); ax.axis("off")
    ax.set_title("Data lineage (edges read from ops.lineage written by the pipeline at run time)", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def benchmark(bench: pd.DataFrame, path_time: Path, path_tp: Path) -> None:
    b = bench[bench["stage"].isin(["bronze_ingest", "silver_transform", "gold_features", "gold_daily_sales", "model_training", "batch_inference",
                                   "gold_incremental_batch_003", "gold_full_refresh_after_batch_003", "silver_replay", "monitoring"])]
    b = b.groupby("stage", as_index=False)["seconds"].sum().sort_values("seconds")
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(b["stage"], b["seconds"], color="#5c8fc5")
    for i, v in enumerate(b["seconds"]):
        ax.text(v, i, f" {v:.1f}s", va="center", fontsize=8)
    ax.set_xlabel("wall-clock seconds (local, summed over batches)"); ax.set_title("Measured stage durations")
    fig.tight_layout(); fig.savefig(path_time, dpi=140); plt.close(fig)
    t = bench[bench["stage"].isin(["bronze_ingest", "silver_transform"]) & bench["records_per_second"].notna()]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [f"{r.stage}\n{r.batch_id}" for r in t.itertuples()]
    ax.bar(labels, t["records_per_second"], color=["#d7a86e" if s == "bronze_ingest" else "#90a4ae" for s in t["stage"]])
    ax.set_ylabel("input rows / second"); ax.set_title("Measured throughput (per batch, local[4]; NOT a production-scale claim)")
    plt.xticks(fontsize=7); fig.tight_layout(); fig.savefig(path_tp, dpi=140); plt.close(fig)


def model_comparison(cmp_df: pd.DataFrame, path: Path) -> None:
    d = cmp_df[(cmp_df.comparison_type == "benchmark") & cmp_df.split.isin(["val", "test"])]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, m in zip(axs, ["wape", "rmse", "rel_bias"], strict=False):
        piv = d.pivot(index="model", columns="split", values=m)[["val", "test"]]
        piv.plot.bar(ax=ax, color=["#5c8fc5", "#e08a3c"], rot=15)
        ax.set_title(m.upper()); ax.axhline(0, color="k", lw=0.5)
    fig.suptitle("Seven-day benchmark (selection frozen on validation; test reported once)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def drift(drift_feat: pd.DataFrame, drift_sum: pd.DataFrame, cfg, path: Path) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    s = drift_sum.set_index("scenario")
    axs[0].bar(s.index, s["n_alert"], color=["#9ccc65" if o in ("TRUE_NEGATIVE",) else "#ef5350" if o == "MISSED" else "#42a5f5" for o in s["outcome"]])
    axs[0].axhline(cfg["monitoring"]["min_features_alert"], color="k", ls="--", lw=1)
    axs[0].set_title(f"# features with PSI > {cfg['monitoring']['psi_alert']}  (dashed = alert threshold)")
    axs[0].tick_params(axis="x", rotation=20)
    top = drift_feat[drift_feat.scenario == "strong"].sort_values("psi", ascending=False).head(12)
    axs[1].barh(top.feature[::-1], top.psi[::-1], color="#42a5f5")
    axs[1].axvline(cfg["monitoring"]["psi_alert"], color="r", ls="--"); axs[1].set_title("PSI by feature - 'strong' shift scenario (top 12)")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def reconciliation(recon: pd.DataFrame, path: Path) -> None:
    r = recon[(recon.table_name == "sales_transactions") & (recon.run_type == "INITIAL") & (recon.row_count > 0)]
    piv = r.pivot_table(index="batch_id", columns="category", values="row_count", aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(12, 5))
    piv.plot.barh(stacked=True, ax=ax, colormap="tab20")
    ax.set_title("Input-row reconciliation by category (every input row in exactly one category)")
    ax.legend(fontsize=6, bbox_to_anchor=(1.0, 1.0)); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def forecast_example(actual: pd.DataFrame, path: Path) -> None:
    if actual.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(actual["date"], actual["actual"], label="actual (all series)", marker="o")
    ax.plot(actual["date"], actual["pred"], label="champion prediction (origin = previous batch end)", marker="x")
    ax.legend(); ax.set_title("Realised check: predictions made before the actuals arrived"); fig.autofmt_xdate()
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)
