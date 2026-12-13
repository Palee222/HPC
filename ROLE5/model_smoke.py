#!/usr/bin/env python3
"""Check that the adapter's tensor plugs into Role 4's model (CPU, one step).

    python3 ROLE5/model_smoke.py --root ROOT --features graph_features.npy

ROOT has Role 1's layout (data/*.csv and elliptic_bitcoin_dataset/). The
script imports Role 4's own read_data, sampled_subgraph and GCN from
role4_GNN_Training/src/train.py, so nothing about the model is redefined
here. It loads the data with Role 4's loader, appends the 11 graph features,
and runs one forward and backward pass for the original and the augmented
input width. It is a wiring test, not training: the scaling below copies what
Role 4 does to its own features (train-period mean/std, clip at 10), and
Role 4 decides how the real augmented run treats them.

Exits 0 with a SKIP line if torch is not installed.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ROLE5"))
sys.path.insert(0, str(ROOT / "role4_GNN_Training/src"))

try:
    import torch
except ImportError:
    print("SKIP: torch not installed, model smoke step not run")
    sys.exit(0)

import numpy as np  # noqa: E402

import train  # noqa: E402  (Role 4)
from adapter import load_graph_features  # noqa: E402


def one_step(x, labels, seeds, neighbors, fanouts, seed):
    torch.manual_seed(seed)
    model = train.GCN(x.shape[1], 64, 0.3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batch = seeds[0][:128]
    nodes, src, dst, target = train.sampled_subgraph(batch, neighbors, fanouts, np.random.default_rng(seed))
    logits = model(torch.from_numpy(x[nodes]), torch.from_numpy(src), torch.from_numpy(dst))
    loss = torch.nn.functional.cross_entropy(logits[torch.from_numpy(target)], torch.from_numpy(labels[batch]))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    finite = bool(torch.isfinite(logits).all()) and bool(torch.isfinite(loss))
    return finite, loss.item(), len(nodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    x, labels, steps, split, seeds, neighbors, mu, sd = train.read_data(a.root, "role1")
    g = load_graph_features(a.features, n_nodes=len(x),
                            mapping=Path(a.root) / "data/transaction_mapping.csv")
    print(f"Role 4 loader: x {x.shape}, labeled train/val/test {[len(s) for s in seeds]}")
    print(f"graph features: {g.shape}, row i = node_id i")

    train_rows = split == 0
    g_mean = g[train_rows].mean(axis=0)
    g_std = g[train_rows].std(axis=0)
    g_std[g_std == 0] = 1
    x_aug = np.hstack([x, np.clip((g - g_mean) / g_std, -10, 10)]).astype(np.float32)

    fanouts = [10, 5, 5, 5]
    ok = True
    for name, inputs in (("original", x), ("augmented", x_aug)):
        finite, loss, sub = one_step(inputs, labels, seeds, neighbors, fanouts, a.seed)
        print(f"{name:9s} input width {inputs.shape[1]:3d}: subgraph {sub} nodes, loss {loss:.4f}, finite={finite}")
        ok = ok and finite
    if x_aug.shape[1] != x.shape[1] + g.shape[1]:
        ok = False
    print("PASS: augmented tensor loads into Role 4's GCN" if ok else "FAIL: model smoke step")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
