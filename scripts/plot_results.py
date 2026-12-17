"""Figures for the report from results/*.json|csv (needs matplotlib: pip install matplotlib).

    python scripts/plot_results.py      -> results/figures/*.png
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIG = RESULTS / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, DOWN = "#191919", "#666666", "#e6e6e6", "#ececec"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
})


def load_csv(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8") as f:
        return [{k: (float(v) if v not in ("", None) and k != "run" else v) for k, v in r.items()}
                for r in csv.DictReader(f)]


def latency() -> None:
    rows = load_csv("benchmark_latency.csv")
    x = [r["target_rate"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    capacity = None
    tp = RESULTS / "benchmark_throughput.json"
    if tp.exists():
        capacity = max(v["index_events_per_s"]["mean"] for v in json.loads(tp.read_text())["summary"].values())
        ax.axvline(capacity, color=TEXT2, linewidth=1, linestyle="--", zorder=1)
        ax.text(capacity, 0.98, f" indexer capacity\n ≈{capacity:.0f} events/s", transform=ax.get_xaxis_transform(),
                va="top", ha="left", color=TEXT2, fontsize=8)
    for p, color, dy in ((50, BLUE, 0), (95, ORANGE, -7), (99, AQUA, 7)):
        y = [r[f"pipeline_p{p}"] for r in rows]
        ax.plot(x, y, color=color, marker="o", markersize=6, label=f"p{p}")
        ax.annotate(f"p{p}", (x[-1], y[-1]), xytext=(7, dy), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.minorticks_off()
    ax.set_xlabel("Arrival rate (events/s)")
    ax.set_ylabel("Produce → searchable in Qdrant (s)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left")
    ax.set_xlim(right=x[-1] * 1.25)
    ax.set_title("Event-to-indexed latency vs. arrival rate", loc="left", color=TEXT, fontsize=11)
    fig.savefig(FIG / "latency_vs_rate.png")
    plt.close(fig)


def throughput() -> None:
    data = json.loads((RESULTS / "benchmark_throughput.json").read_text())["summary"]
    sizes = list(data)
    means = [data[s]["index_events_per_s"]["mean"] for s in sizes]
    stds = [data[s]["index_events_per_s"]["std"] for s in sizes]
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    bars = ax.bar(sizes, means, yerr=stds, color=BLUE, width=0.55, capsize=4,
                  error_kw={"ecolor": TEXT2, "elinewidth": 1})
    ax.bar_label(bars, labels=[f"{m:.1f}" for m in means], padding=3, color=TEXT, fontsize=9)
    ax.set_xlabel("Indexer micro-batch size (messages)")
    ax.set_ylabel("Indexing throughput (events/s)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Indexer throughput (mean ± sd)", loc="left", color=TEXT, fontsize=11)
    fig.savefig(FIG / "indexer_throughput.png")
    plt.close(fig)


def fault_lag() -> None:
    path = RESULTS / "fault_tolerance.json"
    if not path.exists():
        return
    scenarios = json.loads(path.read_text())["scenarios"]
    order = ("indexer-kill", "indexer-crash-before-commit", "broker-kill")
    names = sorted(scenarios, key=lambda k: (order.index(k.split("@")[0]), "@session10s" in k))

    def csv_name(key: str) -> str:   # "indexer-kill@session10s" -> fault_indexer-kill-st10000_lag.csv
        if "@session" in key:
            base, sec = key.split("@session")
            return f"fault_{base}-st{int(sec.rstrip('s')) * 1000}_lag.csv"
        return f"fault_{key}_lag.csv"

    fig, axes = plt.subplots(len(names), 1, figsize=(6.8, 2.1 * len(names)), sharex=True, squeeze=False)
    x_end = 0.0
    for ax, name in zip(axes[:, 0], names):
        rows = load_csv(csv_name(name))
        marks = scenarios[name]["marks"]
        down = [(t, lb) for t, lb in marks if "killed" in lb or "crashed" in lb]
        up = [(t, lb) for t, lb in marks if "restarted" in lb]
        if down and up:
            ax.axvspan(down[0][0], up[0][0], color=DOWN, zorder=0)
            ax.text((down[0][0] + up[0][0]) / 2, 0.97, "down", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", color=TEXT2, fontsize=8)
        # no sample while the broker is down: leave a gap rather than drawing a flat line
        ts = [r["t_s"] for r in rows]
        lag = [r["lag_total"] if r["lag_total"] not in ("", None) else float("nan") for r in rows]
        ax.plot(ts, lag, color=BLUE, linewidth=2)
        last_busy = max((t for t, v in zip(ts, lag) if v == v and v > 0), default=0)
        x_end = max(x_end, last_busy + 15)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Consumer lag\n(messages)")
        ax.set_title(name.replace("@session", "  ·  session timeout "), loc="left", color=TEXT, fontsize=10)
    axes[-1, 0].set_xlabel("Time since scenario start (s)")
    axes[-1, 0].set_xlim(left=0, right=x_end)
    fig.tight_layout()
    fig.savefig(FIG / "fault_tolerance_lag.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for fn, needs in ((latency, "benchmark_latency.csv"), (throughput, "benchmark_throughput.json"),
                      (fault_lag, "fault_tolerance.json")):
        if (RESULTS / needs).exists():
            fn()
            print("ok", fn.__name__)


if __name__ == "__main__":
    main()
