"""Four-layer, sampled GCN baseline for the Elliptic transaction graph.

One MPI rank owns one GPU. MPI averages gradients after each optimizer step.
Run from the repository root; see README.md for the evaluation-policy caveat.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
from structural_features import load as load_structural, manifest_path

try:
    import torch
    from torch import nn
except ImportError as exc:
    raise SystemExit("PyTorch is required; see role4_GNN_Training/README.md") from exc


def read_data(root, policy, structural_tensor=None):
    root = Path(root)
    mapping = list(csv.DictReader((root / "data/transaction_mapping.csv").open(newline="")))
    n = len(mapping)
    if [int(r["node_id"]) for r in mapping] != list(range(n)):
        raise ValueError("mapping must be complete and in canonical node_id order")
    ids = [r["transaction_id"] for r in mapping]
    steps = np.array([int(r["time_step"]) for r in mapping], dtype=np.int16)
    x = np.empty((n, 165), dtype=np.float32)
    seen = np.zeros(n, dtype=bool)
    by_id = {v: i for i, v in enumerate(ids)}
    with (root / "elliptic_bitcoin_dataset/elliptic_txs_features.csv").open(newline="") as f:
        for r in csv.reader(f):
            i = by_id[r[0]]
            if seen[i] or int(r[1]) != steps[i] or len(r) != 167:
                raise ValueError("raw feature row disagrees with canonical mapping")
            x[i] = np.asarray(r[2:], dtype=np.float32)
            seen[i] = True
    if not seen.all() or not np.isfinite(x).all():
        raise ValueError("missing or nonfinite input features")
    labels = np.full(n, -1, dtype=np.int64)
    label_seen = np.zeros(n, dtype=bool)
    with (root / "data/node_labels.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            i = int(r["node_id"])
            if not 0 <= i < n or label_seen[i] or r["label"] not in ("1", "2", "unknown"):
                raise ValueError("invalid or duplicate label")
            labels[i] = {"1": 1, "2": 0, "unknown": -1}[r["label"]]
            label_seen[i] = True
    if not label_seen.all():
        raise ValueError("missing labels")
    edge_rows = []
    with (root / "data/node_edges.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            u, v = int(r["source_node"]), int(r["target_node"])
            if not (0 <= u < n and 0 <= v < n) or steps[u] != steps[v]:
                raise ValueError("edge endpoint or temporal boundary invalid")
            edge_rows.append((u, v))
    if policy == "role1":
        split = np.full(n, -1, dtype=np.int8)
        with (root / "data/node_splits.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                i = int(r["node_id"])
                if split[i] != -1:
                    raise ValueError("duplicate split ID")
                split[i] = {"train": 0, "validation": 1, "test": 2}[r["split"]]
        if (split < 0).any():
            raise ValueError("missing split ID")
    else:
        # Keep entire time steps together. For this dataset the nearest cutoffs
        # to 90% and 95% of all nodes are after steps 44 and 46.
        counts = np.bincount(steps)
        cumulative = counts.cumsum()
        cut1 = min(range(1, len(counts) - 2), key=lambda t: abs(cumulative[t] / n - .90))
        cut2 = min(range(cut1 + 1, len(counts) - 1), key=lambda t: abs(cumulative[t] / n - .95))
        split = np.where(steps <= cut1, 0, np.where(steps <= cut2, 1, 2)).astype(np.int8)
        print(f"Chronological 90/5/5 approximation: train <= {cut1}, validation <= {cut2}, test > {cut2}", flush=True)
    seeds = [np.flatnonzero((split == j) & (labels >= 0)) for j in range(3)]
    if any(len(a) == 0 or len(np.unique(labels[a])) < 2 for a in seeds):
        raise ValueError("each split needs both labeled classes")
    neighbors = [set() for _ in range(n)]
    for u, v in edge_rows:
        neighbors[u].add(v)
        neighbors[v].add(u)
    neighbors = [np.asarray(sorted(a), dtype=np.int32) for a in neighbors]
    if structural_tensor:
        structural, _ = load_structural(root, structural_tensor, steps)
        x = np.concatenate((x, structural.astype(np.float32)), axis=1)
    # Train-only statistics prevent validation/test distribution leakage.
    mu = x[split == 0].mean(axis=0)
    sd = x[split == 0].std(axis=0)
    sd[sd == 0] = 1
    x = np.clip((x - mu) / sd, -10, 10).astype(np.float32)
    return x, labels, steps, split, seeds, neighbors, mu, sd


def sampled_subgraph(seed_ids, neighbors, fanouts, rng):
    selected = set(int(i) for i in seed_ids)
    frontier = selected.copy()
    for cap in fanouts:
        following = set()
        for u in frontier:
            ns = neighbors[u]
            if len(ns) > cap:
                ns = rng.choice(ns, cap, replace=False)
            following.update(int(v) for v in ns)
        following.difference_update(selected)
        selected.update(following)
        frontier = following
    nodes = np.fromiter(sorted(selected), dtype=np.int32)
    local = {int(v): i for i, v in enumerate(nodes)}
    src, dst = [], []
    for u in nodes:
        for v in neighbors[u]:
            if int(v) in local:
                src.append(local[int(u)])
                dst.append(local[int(v)])
    target = np.fromiter((local[int(v)] for v in seed_ids), dtype=np.int64)
    return nodes, np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64), target


class Layer(nn.Module):
    def __init__(self, width_in, width_out):
        super().__init__()
        self.linear = nn.Linear(width_in, width_out)

    def forward(self, x, src, dst, degree):
        # Symmetric GCN-style normalization with explicit self loops.
        source = torch.cat((src, torch.arange(x.size(0), device=x.device)))
        target = torch.cat((dst, torch.arange(x.size(0), device=x.device)))
        weight = degree[source].rsqrt() * degree[target].rsqrt()
        agg = torch.zeros_like(x)
        agg.index_add_(0, target, x[source] * weight[:, None])
        return self.linear(agg)


class GCN(nn.Module):
    def __init__(self, input_width, hidden, dropout):
        super().__init__()
        self.layers = nn.ModuleList([Layer(input_width, hidden)] +
                                    [Layer(hidden, hidden) for _ in range(2)] +
                                    [Layer(hidden, 2)])
        self.dropout = dropout

    def forward(self, x, src, dst):
        degree = torch.bincount(dst, minlength=x.size(0)).to(x.dtype) + 1
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x, src, dst, degree))
            x = nn.functional.dropout(x, self.dropout, self.training)
        return self.layers[-1](x, src, dst, degree)


def metrics(actual, predicted):
    tp = int(((actual == 1) & (predicted == 1)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, precision=precision,
                recall=recall, f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                support_illicit=tp + fn, support_licit=tn + fp)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def predict(model, x, labels, ids, neighbors, fanouts, device):
    model.eval()
    truth, probs = [], []
    # Deterministic sampled neighborhoods, including the same unlabeled graph
    # context permitted for training. Sampling seed is fixed across epochs.
    for start in range(0, len(ids), 384):
        seeds = ids[start:start + 384]
        nodes, src, dst, target = sampled_subgraph(seeds, neighbors, fanouts,
                                                   np.random.default_rng(100000 + start))
        logits = model(torch.from_numpy(x[nodes]).to(device),
                       torch.from_numpy(src).to(device), torch.from_numpy(dst).to(device))
        probs.extend(torch.softmax(logits[target], 1)[:, 1].cpu().numpy())
        truth.extend(labels[seeds])
    return np.asarray(truth), np.asarray(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--split-policy", choices=["role1", "chronological-90-5-5"], default="role1")
    ap.add_argument("--output", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--global-batch", type=int, default=384)
    ap.add_argument("--fanouts", type=int, nargs=4, default=[10, 5, 5, 5])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=.3)
    ap.add_argument("--lr", type=float, default=.001)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--structural-tensor", "--graph-features", dest="structural_tensor",
                    help="Role 5 .npy + .json or Role 4 .npz + .manifest.json")
    ap.add_argument("--smoke", action="store_true", help="one epoch and at most two global batches")
    a = ap.parse_args()
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank, world = comm.rank, comm.size
    except ImportError:
        if int(os.environ.get("SLURM_NTASKS", "1")) > 1:
            raise SystemExit("mpi4py is required for multi-rank jobs")
        comm = None
        rank, world = 0, 1
    if a.global_batch % world or a.global_batch <= 0 or a.epochs <= 0 or a.patience <= 0:
        raise ValueError("global batch must be positive and divisible by MPI world size")
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for the Slurm training configurations")
    # Slurm exposes one GPU per task via --gpus-per-task.
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    root = Path(a.root).resolve()
    out = Path(a.output).resolve()
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    if comm: comm.Barrier()
    x, labels, steps, split, seeds, neighbors, mu, sd = read_data(root, a.split_policy, a.structural_tensor)
    experiment = dict(variant="augmented" if a.structural_tensor else "original", input_width=x.shape[1],
                      parameter_count=None, structural_tensor_sha256=file_sha256(Path(a.structural_tensor)) if a.structural_tensor else None,
                      structural_manifest=json.loads(manifest_path(a.structural_tensor).read_text()) if a.structural_tensor else None,
                      split_policy=a.split_policy, smoke=a.smoke,
                      trainer_sha256=file_sha256(Path(__file__)),
                      split_sha256=file_sha256(root / 'data/node_splits.csv') if a.split_policy == 'role1' else None)
    model = GCN(x.shape[1], a.hidden, a.dropout).to(device)
    experiment["parameter_count"] = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    weights = np.bincount(labels[seeds[0]], minlength=2).astype(float)
    weights = torch.tensor(weights.sum() / np.maximum(weights, 1), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best, stale = -1.0, 0
    log = []
    if rank == 0:
        print(json.dumps(dict(nodes=len(x), labeled=[len(v) for v in seeds], rank_count=world,
                              batch=a.global_batch, split_policy=a.split_policy, host=socket.gethostname())), flush=True)
    print(json.dumps(dict(rank=rank, host=socket.gethostname(),
                          visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))), flush=True)
    for epoch in range(1, (1 if a.smoke else a.epochs) + 1):
        start = time.monotonic()
        model.train()
        order = np.random.default_rng(a.seed + epoch).permutation(seeds[0])
        total_batches = len(order) // a.global_batch
        if a.smoke: total_batches = min(total_batches, 2)
        running, comm_seconds = 0.0, 0.0
        per_rank = a.global_batch // world
        for batch in range(total_batches):
            global_ids = order[batch * a.global_batch:(batch + 1) * a.global_batch]
            local_ids = global_ids[rank * per_rank:(rank + 1) * per_rank]
            nodes, src, dst, target = sampled_subgraph(local_ids, neighbors, a.fanouts,
                                                       np.random.default_rng(a.seed + epoch * 100000 + batch * world + rank))
            feature = torch.from_numpy(x[nodes]).to(device)
            src = torch.from_numpy(src).to(device)
            dst = torch.from_numpy(dst).to(device)
            target = torch.from_numpy(target).to(device)
            y = torch.from_numpy(labels[local_ids]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(feature, src, dst)
            loss = loss_fn(logits[target], y)
            if not torch.isfinite(loss): raise RuntimeError("nonfinite training loss")
            loss.backward()
            if comm:
                t = time.monotonic()
                for p in model.parameters():
                    grad = p.grad.detach().cpu().numpy()
                    reduced = np.empty_like(grad)
                    comm.Allreduce(grad, reduced, op=MPI.SUM)
                    p.grad.copy_(torch.from_numpy(reduced / world).to(device))
                comm_seconds += time.monotonic() - t
            optimizer.step()
            running += loss.item()
        # All ranks must finish with identical parameters after MPI averaging.
        checksum = sum(float(p.detach().double().sum().item()) for p in model.parameters())
        checksums = comm.allgather(checksum) if comm else [checksum]
        if max(checksums) - min(checksums) > 1e-6:
            raise RuntimeError(f"MPI parameter synchronization failed: {checksums}")
        if comm:
            comm_seconds = comm.allreduce(comm_seconds, op=MPI.MAX)
            comm.Barrier()
        if rank == 0:
            actual, prob = predict(model, x, labels, seeds[1][:512] if a.smoke else seeds[1],
                                   neighbors, a.fanouts, device)
            # Threshold selected using validation only.
            thresholds = np.arange(.05, .951, .05)
            scored = [(metrics(actual, (prob >= t).astype(int))["f1"], float(t)) for t in thresholds]
            val_f1, threshold = max(scored, key=lambda z: (z[0], -z[1]))
            row = dict(epoch=epoch, loss=running / total_batches, validation_f1=val_f1,
                       threshold=threshold, epoch_seconds=time.monotonic() - start,
                       mpi_gradient_seconds=comm_seconds, gpu_peak_mib=torch.cuda.max_memory_allocated() / 2**20)
            log.append(row)
            print(json.dumps(row), flush=True)
            if val_f1 > best + 1e-8:
                best, stale = val_f1, 0
                torch.save(dict(model=model.state_dict(), config=vars(a), mean=mu, std=sd,
                                epoch=epoch, threshold=threshold, experiment=experiment), out / "best.pt")
            else:
                stale += 1
            stop = stale >= a.patience
        else:
            stop = None
        if comm: stop = comm.bcast(stop, root=0)
        if stop: break
    if rank == 0:
        checkpoint = torch.load(out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        actual, prob = predict(model, x, labels, seeds[2][:512] if a.smoke else seeds[2],
                               neighbors, a.fanouts, device)
        result = dict(experiment=experiment, test=metrics(actual, (prob >= checkpoint["threshold"]).astype(int)),
                      best_epoch=checkpoint["epoch"], threshold=checkpoint["threshold"],
                      split_counts=np.bincount(split, minlength=3).tolist(),
                      labeled_counts=[len(v) for v in seeds],
                      mpi_ranks=world, host=socket.gethostname(),
                      torch_version=torch.__version__, seed=a.seed,
                      data_sha256={name: file_sha256(root / name)
                                   for name in ("data/transaction_mapping.csv", "data/node_labels.csv",
                                                "data/node_edges.csv", "elliptic_bitcoin_dataset/elliptic_txs_features.csv")})
        (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        (out / "epochs.json").write_text(json.dumps(log, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
