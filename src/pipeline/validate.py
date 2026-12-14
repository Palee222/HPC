#!/usr/bin/env python3
"""Interface checks between roles (Role 5).

    python3 src/pipeline/validate.py data     --data data [--elliptic] [--raw DIR]
    python3 src/pipeline/validate.py features FEATURES.csv --mapping data/transaction_mapping.csv
                                       [--meta FILE] [--sha256 FILE] [--elliptic]
    python3 src/pipeline/validate.py tensor   graph_features.npy [--csv FEATURES.csv] [--mapping FILE]

data      Role 1 contract: canonical IDs, labels, edges, splits and masks
features  Role 2 contract: header, one row per node_id in order, aligned with
          the mapping, finite values (docs/feature_spec.md section 5)
tensor    Role 5 adapter output: shape, dtype, row order and hashes

Nothing here changes a file. Every check prints PASS or FAIL, and the exit
code is 1 if anything failed. --json writes the same results to a file.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# docs/feature_spec.md section 5.1, exact order
FEATURE_HEADER = [
    "node_id", "time_step", "in_degree", "out_degree", "total_degree",
    "undirected_degree", "nbr_deg_mean", "nbr_deg_max", "two_hop_reach",
    "triangles", "clustering", "component_size", "pagerank",
]
FLOAT_COLUMNS = {"nbr_deg_mean", "clustering", "pagerank"}
FEATURE_CONTRACT = "role2-v1"


class Checks:
    """Collects PASS/FAIL lines so one run reports every problem, not just the first."""

    def __init__(self, title):
        self.title = title
        self.results = []
        print(f"== {title}")

    def check(self, name, ok, detail=""):
        self.results.append({"check": name, "ok": bool(ok), "detail": detail})
        line = f"  {'PASS' if ok else 'FAIL'}  {name}"
        if detail:
            line += f" ({detail})"
        print(line)
        return ok

    @property
    def failed(self):
        return sum(not r["ok"] for r in self.results)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        return header, list(reader)


def load_manifest():
    return json.loads((ROOT / "data/manifest.json").read_text())


def split_of(step, splits):
    for name, (start, end) in splits.items():
        if start <= step <= end:
            return name
    return None


# ---------------------------------------------------------------- Role 1 data

def check_data(c, data_dir, elliptic=False, raw_dir=None):
    manifest = load_manifest()
    data_dir = Path(data_dir)
    files = manifest["files"]

    for name, columns in files.items():
        path = data_dir / name
        if not c.check(f"{name} exists", path.is_file(), str(path)):
            return
        header, _ = read_rows(path)
        c.check(f"{name} header", header == columns, ",".join(header))

    # mapping: node_id must equal the row number (Role 4 reads it in this order)
    _, rows = read_rows(data_dir / "transaction_mapping.csv")
    n = len(rows)
    ids_in_order = all(int(r[1]) == i for i, r in enumerate(rows))
    c.check("mapping node_id is 0..N-1 in row order", ids_in_order, f"N={n}")
    c.check("mapping transaction_id unique", len({r[0] for r in rows}) == n)
    max_step = manifest["total_time_steps"]
    steps = [int(r[2]) for r in rows]
    c.check(f"mapping time_step in 1..{max_step}", all(1 <= t <= max_step for t in steps))
    if not ids_in_order:
        return  # everything below indexes by node_id

    # labels
    _, rows = read_rows(data_dir / "node_labels.csv")
    labels = [None] * n
    bad = 0
    for r in rows:
        i = int(r[0])
        if not 0 <= i < n or labels[i] is not None or r[1] not in manifest["labels"]:
            bad += 1
        else:
            labels[i] = r[1]
    c.check("one valid label per node", bad == 0 and None not in labels,
            f"{bad} bad rows" if bad else "")

    # edges: endpoints resolve, same time step (no future information)
    _, rows = read_rows(data_dir / "node_edges.csv")
    out_of_range = cross_step = self_loops = 0
    seen = set()
    duplicates = 0
    for r in rows:
        u, v = int(r[0]), int(r[1])
        if not (0 <= u < n and 0 <= v < n):
            out_of_range += 1
            continue
        if steps[u] != steps[v]:
            cross_step += 1
        if u == v:
            self_loops += 1
        if (u, v) in seen:
            duplicates += 1
        seen.add((u, v))
    n_edges = len(rows)
    c.check("every edge endpoint is a node_id", out_of_range == 0, f"{out_of_range} unresolved")
    c.check("edges stay inside one time step", cross_step == 0, f"{cross_step} cross-step")
    c.check("no self-loops or duplicate edges", self_loops + duplicates == 0,
            f"{self_loops} self-loops, {duplicates} duplicates")

    # splits follow the manifest's chronological ranges
    splits = manifest["splits"]
    _, rows = read_rows(data_dir / "node_splits.csv")
    split = [None] * n
    bad = 0
    for r in rows:
        i = int(r[0])
        if not 0 <= i < n or split[i] is not None:
            bad += 1
        else:
            split[i] = r[1]
    c.check("every node in exactly one split", bad == 0 and None not in split)
    wrong = sum(split[i] != split_of(steps[i], splits) for i in range(n))
    c.check("splits are chronological " + " / ".join(f"{k} {a}-{b}" for k, (a, b) in splits.items()),
            wrong == 0, f"{wrong} nodes in the wrong split")

    # masks: labeled nodes only, at most one mask, mask matches the split
    _, rows = read_rows(data_dir / "node_masks.csv")
    mask_of = {"train": 1, "validation": 2, "test": 3}
    seen_ids = set()
    bad = unknown_masked = 0
    counts = [0, 0, 0]
    for r in rows:
        i = int(r[0])
        m = [int(x) for x in r[1:4]]
        if not 0 <= i < n or i in seen_ids or sum(m) > 1:
            bad += 1
            continue
        seen_ids.add(i)
        if labels[i] == "unknown":
            unknown_masked += sum(m)
        elif sum(m) != 1 or m[mask_of[split[i]] - 1] != 1:
            bad += 1
        for k in range(3):
            counts[k] += m[k]
    c.check("one mask row per node, masks disjoint and match split", bad == 0 and len(seen_ids) == n)
    c.check("unknown labels never masked as targets", unknown_masked == 0)
    labeled = sum(l != "unknown" for l in labels)
    c.check("masked nodes = labeled nodes", sum(counts) == labeled,
            f"train/val/test = {counts[0]}/{counts[1]}/{counts[2]}")

    if elliptic:
        c.check("node count matches data/manifest.json", n == manifest["total_nodes"], str(n))
        c.check("edge count matches data/manifest.json", n_edges == manifest["total_edges"], str(n_edges))
        # per-step label counts against Role 1's saved audit
        expected = {}
        for line in (ROOT / "data/time_distribution.txt").read_text().splitlines()[2:]:
            step, illicit, licit, unknown = (int(x) for x in line.split("|"))
            expected[step] = (illicit, licit, unknown)
        actual = {}
        for i in range(n):
            col = {"1": 0, "2": 1, "unknown": 2}[labels[i]]
            actual.setdefault(steps[i], [0, 0, 0])[col] += 1
        actual = {k: tuple(v) for k, v in actual.items()}
        c.check("label counts per step match data/time_distribution.txt", actual == expected)

    if raw_dir:
        expected = json.loads((ROOT / "data/checksums.json").read_text())
        for name, digest in expected.items():
            path = Path(raw_dir) / name
            c.check(f"raw {name} checksum", path.is_file() and sha256(path) == digest)

    return n


# ----------------------------------------------------------- Role 2 features

def read_mapping_steps(path):
    """time_step by node_id, from any of Role 1's mapping files (row order not assumed)."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        steps = {}
        for r in reader:
            steps[int(r["node_id"])] = int(r["time_step"])
    return [steps[i] for i in range(len(steps))] if set(steps) == set(range(len(steps))) else None


def check_features(c, features, mapping, meta=None, sha_file=None, elliptic=False):
    features = Path(features)
    if not c.check("feature file exists", features.is_file(), str(features)):
        return None
    raw = features.read_bytes()
    c.check("ASCII with \\n line endings", b"\r" not in raw and raw.isascii())

    steps = read_mapping_steps(mapping)
    if not c.check("mapping has every node_id 0..N-1 once", steps is not None):
        return None
    n = len(steps)

    header, rows = read_rows(features)
    c.check("header matches docs/feature_spec.md 5.1", header == FEATURE_HEADER,
            "" if header == FEATURE_HEADER else ",".join(header))
    c.check("one row per node", len(rows) == n, f"{len(rows)} rows, mapping has {n}")
    if header != FEATURE_HEADER:
        return None

    width = len(FEATURE_HEADER)
    short = order = step_mismatch = bad_int = nonfinite = 0
    inconsistent = 0
    pr_sum, pr_count = {}, {}
    for i, r in enumerate(rows):
        if len(r) != width:
            short += 1
            continue
        if r[0] != str(i):
            order += 1
        row = dict(zip(FEATURE_HEADER, r))
        values = {}
        for col, text in row.items():
            if col in FLOAT_COLUMNS:
                x = float(text)
                if not math.isfinite(x):
                    nonfinite += 1
            else:
                if not text.lstrip("-").isdigit():
                    bad_int += 1
                    x = 0
                else:
                    x = int(text)
            values[col] = x
        node = values["node_id"]
        if 0 <= node < n and values["time_step"] != steps[node]:
            step_mismatch += 1
        # relations that follow from the definitions; a broken row breaks one
        if (values["total_degree"] != values["in_degree"] + values["out_degree"]
                or values["undirected_degree"] > values["total_degree"]
                or values["two_hop_reach"] < values["undirected_degree"]
                or values["component_size"] < 1
                or not 0 <= values["clustering"] <= 1
                or min(values[k] for k in ("in_degree", "out_degree", "triangles")) < 0):
            inconsistent += 1
        t = values["time_step"]
        pr_sum[t] = pr_sum.get(t, 0.0) + values["pagerank"]
        pr_count[t] = pr_count.get(t, 0) + 1

    c.check("every row has 13 fields", short == 0, f"{short} short rows")
    c.check("row i is node_id i", order == 0, f"{order} rows out of order")
    c.check("time_step agrees with the mapping", step_mismatch == 0, f"{step_mismatch} mismatches")
    c.check("integer columns are integers", bad_int == 0, f"{bad_int} bad values")
    c.check("no NaN or Inf", nonfinite == 0, f"{nonfinite} values")
    c.check("degree / clustering / component values consistent", inconsistent == 0,
            f"{inconsistent} rows")
    worst = max((abs(pr_sum[t] / pr_count[t] - 1) for t in pr_sum), default=0.0)
    c.check("pagerank mean is 1 in every time step", worst < 1e-9, f"max |mean-1| = {worst:.1e}")

    if meta:
        m = json.loads(Path(meta).read_text())
        c.check("metadata contract version", m.get("feature_contract_version") == FEATURE_CONTRACT,
                str(m.get("feature_contract_version")))
        c.check("metadata node count", m.get("n_nodes") == n)
    if sha_file:
        expected = Path(sha_file).read_text().split()[0]
        c.check("sha256 matches " + Path(sha_file).name, sha256(features) == expected,
                sha256(features)[:16] + "...")
    if elliptic:
        c.check("Elliptic node count", n == load_manifest()["total_nodes"], str(n))
    return n


# --------------------------------------------------------- Role 5 tensor file

def check_tensor(c, npy, csv_path=None, mapping=None):
    import numpy as np

    npy = Path(npy)
    side = npy.with_suffix(".json")
    if not (c.check("tensor file exists", npy.is_file(), str(npy))
            and c.check("sidecar exists", side.is_file(), str(side))):
        return None
    info = json.loads(side.read_text())
    c.check("tensor sha256 matches sidecar", sha256(npy) == info["npy_sha256"])
    x = np.load(npy, allow_pickle=False)
    c.check("shape matches sidecar", list(x.shape) == info["shape"], str(x.shape))
    c.check("columns are the 11 feature columns", info["columns"] == FEATURE_HEADER[2:])
    c.check("dtype", str(x.dtype) == info["dtype"], str(x.dtype))
    c.check("all values finite", bool(np.isfinite(x).all()))
    if mapping:
        c.check("mapping sha256 matches the one the tensor was built from",
                sha256(mapping) == info["mapping_sha256"], sha256(mapping)[:16] + "...")
    if csv_path:
        c.check("source CSV sha256 matches sidecar", sha256(csv_path) == info["source_csv_sha256"])
        header, rows = read_rows(csv_path)
        same = len(rows) == x.shape[0] and all(
            float(rows[i][j + 2]) == x[i, j] for i in range(len(rows)) for j in range(x.shape[1]))
        c.check("tensor equals CSV values exactly, same row order", same)
    return x.shape


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)

    d = sub.add_parser("data")
    d.add_argument("--data", default="data", help="folder with Role 1's generated CSVs")
    d.add_argument("--elliptic", action="store_true", help="also check full-dataset counts")
    d.add_argument("--raw", help="raw Elliptic folder, to check data/checksums.json")

    f = sub.add_parser("features")
    f.add_argument("csv")
    f.add_argument("--mapping", default="data/transaction_mapping.csv")
    f.add_argument("--meta")
    f.add_argument("--sha256", help="checksum file, e.g. results/reference/elliptic_graph_features.sha256")
    f.add_argument("--elliptic", action="store_true")

    t = sub.add_parser("tensor")
    t.add_argument("npy")
    t.add_argument("--csv", help="feature CSV the tensor was made from")
    t.add_argument("--mapping", help="Role 1 mapping the model uses; must match the tensor's recorded sha256")

    for p in (d, f, t):
        p.add_argument("--json", help="also write the results here")
    a = ap.parse_args()

    if a.what == "data":
        c = Checks(f"Role 1 data contract: {a.data}")
        check_data(c, a.data, a.elliptic, a.raw)
    elif a.what == "features":
        c = Checks(f"Role 2 feature contract: {a.csv}")
        check_features(c, a.csv, a.mapping, a.meta, a.sha256, a.elliptic)
    else:
        c = Checks(f"model tensor: {a.npy}")
        check_tensor(c, a.npy, a.csv, a.mapping)

    passed = len(c.results) - c.failed
    print(f"passed: {passed}  failed: {c.failed}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"check": c.title, "passed": passed, "failed": c.failed,
                                            "results": c.results}, indent=2) + "\n")
    return 1 if c.failed else 0


if __name__ == "__main__":
    sys.exit(main())
