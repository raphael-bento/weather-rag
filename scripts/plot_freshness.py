"""Generate freshness figures from results/freshness_canary.csv and results/freshness_aoi.csv.

Usage:
    python scripts/plot_freshness.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def plot_canary() -> Path | None:
    csv_path = RESULTS / "freshness_canary.csv"
    if not csv_path.exists():
        print(f"skipping canary plot ({csv_path} not found)")
        return None

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None

    xs = [int(r["probe_idx"]) + 1 for r in rows]
    ret = [float(r["inject_to_retrieved_s"]) for r in rows if r["inject_to_retrieved_s"]]
    ans = [float(r["inject_to_answer_s"]) for r in rows if r["inject_to_answer_s"]]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs[:len(ret)], ret, marker="o", label="Inject → Retrieved in Qdrant")
    ax.plot(xs[:len(ans)], ans, marker="s", label="Inject → Mentioned in Answer")
    ax.set_xlabel("Canary probe #")
    ax.set_ylabel("Freshness latency (seconds)")
    ax.set_title("End-to-End Answer Freshness (Synthetic Canary Probes)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "freshness_canary.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def plot_aoi() -> Path | None:
    csv_path = RESULTS / "freshness_aoi.csv"
    if not csv_path.exists():
        print(f"skipping AoI plot ({csv_path} not found)")
        return None

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "config" not in rows[0]:
        return None

    configs = sorted({r["config"] for r in rows})
    newest_by_cfg = [
        [float(r["newest_age_s"]) / 60.0 for r in rows if r["config"] == c and r["newest_age_s"]]
        for c in configs
    ]
    mean_by_cfg = [
        [float(r["mean_age_s"]) / 60.0 for r in rows if r["config"] == c and r["mean_age_s"]]
        for c in configs
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].boxplot(newest_by_cfg, tick_labels=configs)
    axes[0].set_ylabel("Age of newest evidence (min)")
    axes[0].set_title("Newest Evidence Age (AoI)")
    axes[0].grid(True, alpha=0.3)

    axes[1].boxplot(mean_by_cfg, tick_labels=configs)
    axes[1].set_ylabel("Mean evidence age (min)")
    axes[1].set_title("Mean Retrieved Evidence Age")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "freshness_aoi.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    plot_canary()
    plot_aoi()
