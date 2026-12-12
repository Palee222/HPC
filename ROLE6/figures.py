#!/usr/bin/env python3
"""Regenerate figures from passing Role 6 audit entries."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def gnn_figures(rows, output):
    rows = sorted(rows, key=lambda row: (tuple(map(int, row["layout"].split("+"))), int(row["job_id"])))
    labels = [f'{row["layout"]} (job {row["job_id"]})' for row in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for index, (metric, label) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))):
        positions = [position + (index - 1) * 0.25 for position in range(len(rows))]
        ax.bar(positions, [100 * row[metric] for row in rows], width=0.25, label=label)
    ax.set_xticks(range(len(rows)), labels)
    ax.set(xlabel="GPU layout", ylabel="Illicit-class test metric (%)", ylim=(0, 100),
           title="Recorded original-feature GNN test metrics")
    ax.legend()
    fig.savefig(output / "gnn_metrics.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for row, label in zip(rows, labels):
        scores = [100 * score for score in row["validation_f1"]]
        line, = ax.plot(range(1, len(scores) + 1), scores, label=label)
        epoch = row["best_epoch"]
        ax.scatter(epoch, scores[epoch - 1], color=line.get_color(), marker="D", s=35, zorder=3)
    ax.set(xlabel="Epoch", ylabel="Illicit-class validation F1 (%)", ylim=(0, 100),
           title="Recorded validation F1 and selected epochs")
    ax.legend()
    fig.savefig(output / "gnn_validation_f1.png", dpi=180)
    plt.close(fig)


def cpu_figures(name, rows, output):
    metrics = {
        "speedup": "Speedup vs. one CPU",
        "efficiency": "Efficiency (speedup per CPU)",
        "median_seconds": "Median elapsed time (s)",
    }
    modes = sorted({row["mode"] for row in rows})
    for metric, ylabel in metrics.items():
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for mode in modes:
            series = sorted((row for row in rows if row["mode"] == mode), key=lambda row: row["cpus"])
            ax.plot([row["cpus"] for row in series], [row[metric] for row in series], marker="o", label=mode)
        ax.set(xlabel="CPU count", ylabel=ylabel, title=f"Recorded CPU benchmark ({name})")
        ax.legend()
        fig.savefig(output / f"cpu_{name}_{metric}.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, run in audit.items():
        if run["status"] != "pass":
            continue
        if name == "gnn":
            gnn_figures(run["rows"], args.out)
        elif name.startswith("cpu:"):
            cpu_figures(name.removeprefix("cpu:"), run["rows"], args.out)
    print(f"Figures from passing audit entries written to {args.out}")


if __name__ == "__main__":
    main()
