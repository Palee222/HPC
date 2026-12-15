#!/usr/bin/env python3
"""Regenerate figures from passing Role 6 audit entries."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

METRICS = (("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))
CPU_LABELS = {"openmp": "OpenMP", "mpi": "MPI", "hybrid": "Hybrid"}


def gnn_figures(rows, labels, output, prefix, heading):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    width = 0.24
    for index, (metric, label) in enumerate(METRICS):
        positions = [position + (index - 1) * width for position in range(len(rows))]
        values = [100 * row[metric] for row in rows]
        bars = ax.bar(positions, values, width=width, label=label)
        if prefix == "gnn_ablation":
            ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax.set_xticks(range(len(rows)), labels)
    ax.set(ylabel="Illicit-class test metric (%)", ylim=(0, 100), title=f"{heading} test metrics")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()
    fig.savefig(output / f"{prefix}_metrics.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for row, label in zip(rows, labels):
        scores = [100 * score for score in row["validation_f1"]]
        line, = ax.plot(range(1, len(scores) + 1), scores, label=label)
        epoch = row["best_epoch"]
        ax.scatter(epoch, scores[epoch - 1], color=line.get_color(), marker="D", s=35, zorder=3)
    ax.set(xlabel="Epoch (diamonds mark selected checkpoints)", ylabel="Illicit-class validation F1 (%)",
           ylim=(0, 100), title=f"{heading} validation F1")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.savefig(output / f"{prefix}_validation_f1.png", dpi=180)
    plt.close(fig)


def confusion_figures(rows, labels, job, output):
    fig, axes = plt.subplots(1, len(rows), figsize=(8.5, 4), layout="constrained")
    for ax, row, label in zip(axes, rows, labels):
        c = row["test_counts"]
        counts = [[c["tp"], c["fn"]], [c["fp"], c["tn"]]]
        proportions = [[count / sum(actual) for count in actual] for actual in counts]
        shading = ax.imshow(proportions, vmin=0, vmax=1, cmap="Blues")
        for i, actual in enumerate(counts):
            for j, count in enumerate(actual):
                proportion = proportions[i][j]
                ax.text(j, i, f"{count:,}\n{proportion:.1%}", ha="center", va="center",
                        color="white" if proportion > 0.55 else "black")
        ax.set_xticks([0, 1], ["Illicit", "Licit"])
        ax.set_yticks([0, 1], ["Illicit", "Licit"])
        ax.set(title=label, xlabel="Predicted label")
    axes[0].set_ylabel("Actual label")
    fig.colorbar(shading, ax=axes, format=PercentFormatter(xmax=1), label="Share of actual class")
    fig.suptitle(f"Paired GNN test confusion matrices (job {job})")
    fig.savefig(output / "gnn_ablation_confusion.png", dpi=180)
    plt.close(fig)


def cpu_figures(name, run, output):
    rows = run["rows"]
    metrics = {
        "median_seconds": "Median elapsed time (s)",
        "speedup": "Speedup vs. one CPU in the same mode",
        "efficiency": "Parallel efficiency",
    }
    modes = sorted({row["mode"] for row in rows}, key=list(CPU_LABELS).index)
    cpus = sorted({row["cpus"] for row in rows})
    for metric, ylabel in metrics.items():
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for mode in modes:
            series = sorted((row for row in rows if row["mode"] == mode), key=lambda row: row["cpus"])
            x = [row["cpus"] for row in series]
            y = [row[metric] for row in series]
            if metric == "median_seconds":
                ranges = [[row["median_seconds"] - row["min_seconds"] for row in series],
                          [row["max_seconds"] - row["median_seconds"] for row in series]]
                ax.errorbar(x, y, ranges, marker="o", capsize=3, label=CPU_LABELS[mode])
            else:
                ax.plot(x, y, marker="o", label=CPU_LABELS[mode])
        if metric == "efficiency":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set_xscale("log", base=2)
        ax.set_xticks(cpus, cpus)
        ax.minorticks_off()
        job = run["environment"]["slurm_job_id"]
        caption = f"Role 3 benchmark • Slurm job {job}" if job != "none" else name
        xlabel = "Allocated CPUs (ranks × threads)"
        if metric == "median_seconds":
            xlabel += f"\nBars show min–max across {run['repetitions']} repetitions"
        ax.set(xlabel=xlabel, ylabel=ylabel, title=caption)
        ax.grid(axis="y", alpha=0.25)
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
            rows = sorted(run["rows"], key=lambda row: (tuple(map(int, row["layout"].split("+"))), int(row["job_id"])))
            labels = [f'{row["layout"]} (job {row["job_id"]})' for row in rows]
            gnn_figures(rows, labels, args.out, "gnn", "Historical original-feature GNN")
        elif name == "gnn_ablation":
            rows = run["rows"]
            labels = [row["variant"].title() for row in rows]
            gnn_figures(rows, labels, args.out, name, f"Paired GNN (job {run['job_id']})")
            confusion_figures(rows, labels, run["job_id"], args.out)
        elif name.startswith("cpu:"):
            cpu_figures(name.removeprefix("cpu:"), run, args.out)
    print(f"Figures from passing audit entries written to {args.out}")


if __name__ == "__main__":
    main()
