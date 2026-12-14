#!/usr/bin/env python3
"""Small synthetic dataset in the same layout as Role 1's generated files.

    python3 src/pipeline/smoke_data.py OUT --nodes 3000 --edges 4500 --seed 42

writes
    OUT/data/transaction_mapping.csv, node_labels.csv, node_edges.csv,
             node_splits.csv, node_masks.csv
    OUT/elliptic_bitcoin_dataset/elliptic_txs_features.csv   (165 random features)

The graph comes from Role 2's generator (tests/gen_graph.py, 49 steps, hub-heavy).
Labels are random, so this data is only for checking that the pipeline runs
and the interfaces line up. It says nothing about fraud detection.
"""
import argparse
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--nodes", type=int, default=3000)
    ap.add_argument("--edges", type=int, default=4500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    n_steps = manifest["total_time_steps"]
    splits = manifest["splits"]
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "elliptic_bitcoin_dataset").mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(ROOT / "tests/gen_graph.py"), tmp,
                        "--nodes", str(a.nodes), "--edges", str(a.edges),
                        "--steps", str(n_steps), "--seed", str(a.seed), "--noise", "0"], check=True)
        with open(Path(tmp) / "transaction_mapping.csv", newline="") as f:
            mapping = sorted((int(r["node_id"]), r["transaction_id"], int(r["time_step"]))
                             for r in csv.DictReader(f))
        with open(Path(tmp) / "node_edges.csv", newline="") as f:
            raw_edges = [(int(r["source_node"]), int(r["target_node"])) for r in csv.DictReader(f)]

    # Elliptic has no self-loops or duplicate edges, so the synthetic copy doesn't either
    edges, seen = [], set()
    for u, v in raw_edges:
        if u != v and (u, v) not in seen:
            seen.add((u, v))
            edges.append((u, v))

    def split_of(step):
        return next(name for name, (lo, hi) in splits.items() if lo <= step <= hi)

    rng = random.Random(a.seed)
    labels = []
    for _ in mapping:
        r = rng.random()
        labels.append("1" if r < 0.04 else "2" if r < 0.30 else "unknown")
    # Role 4's loader needs both classes in every split
    for name in splits:
        members = [i for i, _, t in mapping if split_of(t) == name]
        for k, cls in enumerate(("1", "2")):
            if not any(labels[i] == cls for i in members):
                labels[members[k]] = cls

    d = out / "data"
    with open(d / "transaction_mapping.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["transaction_id", "node_id", "time_step"])
        for i, tx, t in mapping:
            w.writerow([tx, i, t])
    with open(d / "node_labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "label"])
        for i, label in enumerate(labels):
            w.writerow([i, label])
    with open(d / "node_edges.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_node", "target_node"])
        w.writerows(edges)
    with open(d / "node_splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "split"])
        for i, _, t in mapping:
            w.writerow([i, split_of(t)])
    with open(d / "node_masks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["node_id", "train_mask", "val_mask", "test_mask"])
        for i, _, t in mapping:
            s = split_of(t) if labels[i] != "unknown" else None
            w.writerow([i, int(s == "train"), int(s == "validation"), int(s == "test")])

    # raw features file: no header, txId, time step, 165 features (Role 1 README)
    with open(out / "elliptic_bitcoin_dataset/elliptic_txs_features.csv", "w", newline="") as f:
        w = csv.writer(f)
        for i, tx, t in mapping:
            w.writerow([tx, t] + [f"{rng.gauss(0, 1):.6f}" for _ in range(manifest["node_features"])])

    print(f"smoke data: {len(mapping)} nodes, {len(edges)} edges, {n_steps} steps -> {out}")


if __name__ == "__main__":
    main()
