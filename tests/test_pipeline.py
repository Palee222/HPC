"""Tests for the Role 5 validators and adapter.

    python3 -m pytest -q tests/test_pipeline.py

Uses Role 2's golden fixtures and a small synthetic dataset, so it needs the
reference built (make reference) but no Elliptic files.
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src/pipeline"))

import adapter  # noqa: E402
import validate  # noqa: E402

GRAPHFEAT = ROOT / "src/reference/graphfeat"
FIXTURE = ROOT / "fixtures/k4_mixed"


def run_check(fn, *args):
    c = validate.Checks("test")
    fn(c, *args)
    return c


def failed_names(c):
    return [r["check"] for r in c.results if not r["ok"]]


def edit_csv(src, dst, change):
    with open(src, newline="") as f:
        rows = list(csv.reader(f))
    change(rows)
    with open(dst, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    return dst


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    """Synthetic Role 1 files plus reference features."""
    if not GRAPHFEAT.exists():
        subprocess.run(["make", "-s", "-C", str(ROOT / "src/reference"), "graphfeat"], check=True)
    out = tmp_path_factory.mktemp("smoke")
    subprocess.run([sys.executable, str(ROOT / "src/pipeline/smoke_data.py"), str(out),
                    "--nodes", "600", "--edges", "900", "--seed", "3"], check=True)
    data = out / "data"
    subprocess.run([str(GRAPHFEAT), "--mapping", str(data / "transaction_mapping.csv"),
                    "--edges", str(data / "node_edges.csv"), "--out", str(out / "features.csv"),
                    "--meta", str(out / "features.meta.json")], check=True, capture_output=True)
    return out


# ------------------------------------------------------------------ features

def test_golden_fixtures_pass():
    for d in sorted((ROOT / "fixtures").iterdir()):
        if d.is_dir():
            c = run_check(validate.check_features, d / "expected.csv", d / "mapping.csv")
            assert c.failed == 0, (d.name, failed_names(c))


def test_swapped_rows_rejected(tmp_path):
    def swap(rows):
        rows[1], rows[2] = rows[2], rows[1]
    bad = edit_csv(FIXTURE / "expected.csv", tmp_path / "f.csv", swap)
    c = run_check(validate.check_features, bad, FIXTURE / "mapping.csv")
    assert "row i is node_id i" in failed_names(c)


def test_wrong_header_rejected(tmp_path):
    def rename(rows):
        rows[0][-1] = "page_rank"
    bad = edit_csv(FIXTURE / "expected.csv", tmp_path / "f.csv", rename)
    c = run_check(validate.check_features, bad, FIXTURE / "mapping.csv")
    assert "header matches docs/feature_spec.md 5.1" in failed_names(c)


def test_nan_rejected(tmp_path):
    def nan(rows):
        rows[1][-1] = "nan"
    bad = edit_csv(FIXTURE / "expected.csv", tmp_path / "f.csv", nan)
    c = run_check(validate.check_features, bad, FIXTURE / "mapping.csv")
    assert "no NaN or Inf" in failed_names(c)


def test_missing_row_rejected(tmp_path):
    bad = edit_csv(FIXTURE / "expected.csv", tmp_path / "f.csv", lambda rows: rows.pop())
    c = run_check(validate.check_features, bad, FIXTURE / "mapping.csv")
    assert "one row per node" in failed_names(c)


def test_time_step_misalignment_rejected(tmp_path):
    def shift(rows):
        rows[1][1] = str(int(rows[1][1]) + 1)
    bad = edit_csv(FIXTURE / "expected.csv", tmp_path / "f.csv", shift)
    c = run_check(validate.check_features, bad, FIXTURE / "mapping.csv")
    assert "time_step agrees with the mapping" in failed_names(c)


def test_inconsistent_degree_rejected(tmp_path):
    def degree(rows):
        rows[1][4] = str(int(rows[1][4]) + 1)  # total_degree no longer in+out
    bad = edit_csv(FIXTURE / "expected.csv", tmp_path / "f.csv", degree)
    c = run_check(validate.check_features, bad, FIXTURE / "mapping.csv")
    assert "degree / clustering / component values consistent" in failed_names(c)


def test_checksum_file(tmp_path):
    good = tmp_path / "ok.sha256"
    good.write_text(validate.sha256(FIXTURE / "expected.csv") + "  expected.csv\n")
    c = run_check(validate.check_features, FIXTURE / "expected.csv", FIXTURE / "mapping.csv", None, good)
    assert c.failed == 0
    bad = tmp_path / "bad.sha256"
    bad.write_text("0" * 64 + "  expected.csv\n")
    c = run_check(validate.check_features, FIXTURE / "expected.csv", FIXTURE / "mapping.csv", None, bad)
    assert c.failed == 1


# ---------------------------------------------------------------------- data

def test_smoke_data_passes(smoke):
    c = run_check(validate.check_data, smoke / "data")
    assert c.failed == 0, failed_names(c)


def copy_data(smoke, tmp_path):
    d = tmp_path / "data"
    shutil.copytree(smoke / "data", d)
    return d


def test_cross_step_edge_rejected(smoke, tmp_path):
    d = copy_data(smoke, tmp_path)
    n = sum(1 for _ in open(d / "transaction_mapping.csv")) - 1
    with open(d / "node_edges.csv", "a") as f:
        f.write(f"0,{n - 1}\n")
    assert "edges stay inside one time step" in failed_names(run_check(validate.check_data, d))


def test_unknown_label_in_mask_rejected(smoke, tmp_path):
    d = copy_data(smoke, tmp_path)
    with open(d / "node_labels.csv", newline="") as f:
        unknown = next(int(r["node_id"]) for r in csv.DictReader(f) if r["label"] == "unknown")

    def mask(rows):
        rows[unknown + 1][1] = "1"
    edit_csv(d / "node_masks.csv", d / "node_masks.csv", mask)
    assert "unknown labels never masked as targets" in failed_names(run_check(validate.check_data, d))


def test_wrong_split_rejected(smoke, tmp_path):
    d = copy_data(smoke, tmp_path)

    def move(rows):
        rows[1][1] = "test"  # node 0 is in step 1
    edit_csv(d / "node_splits.csv", d / "node_splits.csv", move)
    failed = failed_names(run_check(validate.check_data, d))
    assert any(name.startswith("splits are chronological") for name in failed)


def test_shuffled_mapping_rejected(smoke, tmp_path):
    d = copy_data(smoke, tmp_path)

    def swap(rows):
        rows[1], rows[2] = rows[2], rows[1]
    edit_csv(d / "transaction_mapping.csv", d / "transaction_mapping.csv", swap)
    assert "mapping node_id is 0..N-1 in row order" in failed_names(run_check(validate.check_data, d))


# ------------------------------------------------------------------- adapter

def test_adapter_round_trip(smoke, tmp_path):
    npy = tmp_path / "g.npy"
    info = adapter.convert(smoke / "features.csv", smoke / "data/transaction_mapping.csv", npy,
                           smoke / "features.meta.json")
    x = adapter.load_graph_features(npy, n_nodes=600)
    assert x.shape == (600, 11) and x.dtype == np.float64
    assert info["columns"] == validate.FEATURE_HEADER[2:]
    with open(smoke / "features.csv", newline="") as f:
        rows = list(csv.reader(f))[1:]
    assert all(int(r[0]) == i for i, r in enumerate(rows))
    assert np.array_equal(x, np.array([[float(v) for v in r[2:]] for r in rows]))
    c = run_check(validate.check_tensor, npy, smoke / "features.csv")
    assert c.failed == 0, failed_names(c)


def test_adapter_refuses_broken_csv(smoke, tmp_path):
    def swap(rows):
        rows[1], rows[2] = rows[2], rows[1]
    bad = edit_csv(smoke / "features.csv", tmp_path / "bad.csv", swap)
    with pytest.raises(SystemExit):
        adapter.convert(bad, smoke / "data/transaction_mapping.csv", tmp_path / "g.npy")
    assert not (tmp_path / "g.npy").exists()


def test_loader_refuses_tampered_tensor(smoke, tmp_path):
    npy = tmp_path / "g.npy"
    adapter.convert(smoke / "features.csv", smoke / "data/transaction_mapping.csv", npy)
    x = np.load(npy)
    x[0, 0] += 1
    np.save(npy, x)
    with pytest.raises(ValueError, match="sha256"):
        adapter.load_graph_features(npy)


def test_loader_refuses_wrong_node_count(smoke, tmp_path):
    npy = tmp_path / "g.npy"
    adapter.convert(smoke / "features.csv", smoke / "data/transaction_mapping.csv", npy)
    with pytest.raises(ValueError, match="rows"):
        adapter.load_graph_features(npy, n_nodes=601)


def test_sidecar_records_hashes(smoke, tmp_path):
    npy = tmp_path / "g.npy"
    adapter.convert(smoke / "features.csv", smoke / "data/transaction_mapping.csv", npy)
    info = json.loads(npy.with_suffix(".json").read_text())
    assert info["source_csv_sha256"] == validate.sha256(smoke / "features.csv")
    assert info["mapping_sha256"] == validate.sha256(smoke / "data/transaction_mapping.csv")
    assert info["normalized"] is False


# ------------------------------------------------- mapping checksum (Role 4)

def make_tensor(smoke, tmp_path):
    npy = tmp_path / "g.npy"
    adapter.convert(smoke / "features.csv", smoke / "data/transaction_mapping.csv", npy)
    return npy


def test_loader_accepts_matching_mapping(smoke, tmp_path):
    npy = make_tensor(smoke, tmp_path)
    x = adapter.load_graph_features(npy, n_nodes=600, mapping=smoke / "data/transaction_mapping.csv")
    assert x.shape == (600, 11)


def test_loader_rejects_reordered_mapping(smoke, tmp_path):
    npy = make_tensor(smoke, tmp_path)

    def swap(rows):
        rows[1], rows[2] = rows[2], rows[1]
    other = edit_csv(smoke / "data/transaction_mapping.csv", tmp_path / "mapping.csv", swap)
    with pytest.raises(ValueError, match="rows may not line up"):
        adapter.load_graph_features(npy, mapping=other)


def test_loader_rejects_mapping_from_other_dataset(smoke, tmp_path):
    npy = make_tensor(smoke, tmp_path)
    other = tmp_path / "other"
    subprocess.run([sys.executable, str(ROOT / "src/pipeline/smoke_data.py"), str(other),
                    "--nodes", "650", "--edges", "900", "--seed", "3"], check=True, capture_output=True)
    with pytest.raises(ValueError, match="rows may not line up"):
        adapter.load_graph_features(npy, mapping=other / "data/transaction_mapping.csv")


def test_tensor_check_mapping(smoke, tmp_path):
    npy = make_tensor(smoke, tmp_path)
    c = run_check(validate.check_tensor, npy, None, smoke / "data/transaction_mapping.csv")
    assert c.failed == 0, failed_names(c)
    other = edit_csv(smoke / "data/transaction_mapping.csv", tmp_path / "m.csv", lambda rows: rows.pop())
    c = run_check(validate.check_tensor, npy, None, other)
    assert "mapping sha256 matches the one the tensor was built from" in failed_names(c)
