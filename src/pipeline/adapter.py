#!/usr/bin/env python3
"""Feature-to-model adapter (Role 5).

Turns Role 2's feature CSV into the array the GNN reads, without changing any
value or the row order:

    python3 src/pipeline/adapter.py results/reference/graph_features.csv \
        --mapping data/transaction_mapping.csv \
        --out results/pipeline/graph_features.npy

Output:
  graph_features.npy   float64, shape (N, 11), row i = node_id i
  graph_features.json  columns, shape, dtype and the hashes that tie the
                       tensor to the CSV and to Role 1's mapping

node_id and time_step are left out: the row index already is the node_id and
time_step is not a model input in Role 4's loader. float64 holds every integer
count and every %.17g value exactly, so the tensor equals the CSV bit for bit.
No scaling is done here. Role 1's policy is that scaling is fitted on the
training period only, which is the model's job (Role 4 already does this for
the 165 original features).

From Python (Role 4):

    from adapter import load_graph_features
    g = load_graph_features("results/pipeline/graph_features.npy", n_nodes=len(x),
                            mapping="data/transaction_mapping.csv")
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate import FEATURE_CONTRACT, FEATURE_HEADER, Checks, check_features, read_rows, sha256  # noqa: E402

ADAPTER_VERSION = "role5-adapter-v1"
COLUMNS = FEATURE_HEADER[2:]


def convert(features, mapping, out, meta=None):
    # refuse to convert anything that breaks the Role 2 contract
    c = Checks(f"adapter input: {features}")
    n = check_features(c, features, mapping, meta)
    if c.failed or n is None:
        raise SystemExit(f"adapter: {c.failed} contract checks failed, nothing written")

    _, rows = read_rows(features)
    x = np.array([[float(v) for v in r[2:]] for r in rows], dtype=np.float64)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, x, allow_pickle=False)

    # read it back and compare with the text, value by value
    back = np.load(out, allow_pickle=False)
    if back.shape != (n, len(COLUMNS)) or not np.array_equal(back, x):
        raise SystemExit("adapter: tensor read back differs from the CSV")

    contract = FEATURE_CONTRACT
    if meta:
        contract = json.loads(Path(meta).read_text()).get("feature_contract_version", contract)
    info = {
        "adapter": ADAPTER_VERSION,
        "feature_contract_version": contract,
        "columns": COLUMNS,
        "shape": [n, len(COLUMNS)],
        "dtype": "float64",
        "row_order": "row i is canonical node_id i (data/transaction_mapping.csv)",
        "normalized": False,
        "source_csv": str(features),
        "source_csv_sha256": sha256(features),
        "mapping_sha256": sha256(mapping),
        "npy_sha256": sha256(out),
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"wrote {out} {x.shape} {x.dtype}, sha256 {info['npy_sha256'][:16]}...")
    return info


def load_graph_features(path, n_nodes=None, mapping=None):
    """Load the adapter output and refuse it if it is not what the sidecar says.

    mapping: Role 1's transaction_mapping.csv that the model uses. Its sha256
    must equal the one recorded when the tensor was made, otherwise row i of
    the tensor may not be node_id i of the model's data, and loading stops.
    """
    path = Path(path)
    info = json.loads(path.with_suffix(".json").read_text())
    if sha256(path) != info["npy_sha256"]:
        raise ValueError(f"{path}: sha256 does not match {path.with_suffix('.json').name}")
    if mapping is not None and sha256(mapping) != info["mapping_sha256"]:
        raise ValueError(f"{mapping}: sha256 differs from the mapping {path.name} was built from "
                         f"({info['mapping_sha256'][:16]}...), rows may not line up")
    x = np.load(path, allow_pickle=False)
    if list(x.shape) != info["shape"] or info["columns"] != COLUMNS:
        raise ValueError(f"{path}: shape or columns differ from the sidecar")
    if n_nodes is not None and x.shape[0] != n_nodes:
        raise ValueError(f"{path}: {x.shape[0]} rows but the model has {n_nodes} nodes")
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: nonfinite values")
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("features", help="Role 2 / Role 3 feature CSV")
    ap.add_argument("--mapping", default="data/transaction_mapping.csv")
    ap.add_argument("--meta", help="metadata JSON written next to the CSV")
    ap.add_argument("--out", default="results/pipeline/graph_features.npy")
    a = ap.parse_args()
    convert(a.features, a.mapping, a.out, a.meta)


if __name__ == "__main__":
    main()
