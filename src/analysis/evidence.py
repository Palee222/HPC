#!/usr/bin/env python3
"""Audit the repository's recorded evidence without rewriting upstream files."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
HASH = re.compile(r"[0-9a-fA-F]{64}")
ENV_FIELDS = (
    "date", "host", "os", "compiler", "mpi_compiler", "mpi_runtime",
    "cflags", "openmp_flags", "slurm_job_id", "repetitions",
    "allow_oversubscribe", "mapping_sha256", "edges_sha256",
    "omp_places", "omp_proc_bind",
)
COUNTS = ("tp", "fp", "fn", "tn")
RUN_FILES = ("metrics.json", "epochs.json", "environment.txt", "probe.log", "train.log", "best.pt")
AUDIT_ERRORS = (
    OSError, ValueError, KeyError, TypeError, IndexError, tarfile.TarError,
    csv.Error, subprocess.SubprocessError, zipfile.BadZipFile,
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksum_entries(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        checksum, name = line.split(maxsplit=1)
        name = name.removeprefix("*")
        relative = PurePosixPath(name)
        require(
            HASH.fullmatch(checksum) and name not in entries and name == relative.as_posix()
            and not relative.is_absolute() and ".." not in relative.parts and "\\" not in name and ":" not in name,
            f"{path.name}: invalid or duplicate checksum entry {line!r}",
        )
        entries[name] = checksum.lower()
    return entries


def close(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-10)


def environment(path):
    fields = {}
    errors = []
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition(":")
        if separator and key in ENV_FIELDS:
            if key in fields:
                errors.append(f"{key} (duplicate)")
            fields[key] = value.strip()
    errors.extend(key for key in ENV_FIELDS if not fields.get(key))
    for key in ("mapping_sha256", "edges_sha256"):
        if fields.get(key) and not HASH.fullmatch(fields[key]):
            errors.append(f"{key} (invalid hash)")
    return fields, errors


def dataset(base):
    manifest = read_json(base / "manifest.json")
    steps = {}
    for line in (base / "time_distribution.txt").read_text(encoding="utf-8").splitlines()[2:]:
        step, illicit, licit, unknown = map(int, line.split("|"))
        require(step not in steps and min(illicit, licit, unknown) >= 0, f"invalid step {step}")
        steps[step] = (illicit, licit, unknown)
    step_count = manifest["total_time_steps"]
    require(set(steps) == set(range(1, step_count + 1)), "incomplete time distribution")
    require(sum(map(sum, steps.values())) == manifest["total_nodes"], "dataset node count mismatch")
    checksums = read_json(base / manifest["checksum_file"])
    require(len(checksums) == 3 and all(HASH.fullmatch(h) for h in checksums.values()),
            "invalid dataset checksum declarations")
    ranges = [manifest["splits"][name] for name in ("train", "validation", "test")]
    require([step for start, end in ranges for step in range(start, end + 1)] == sorted(steps),
            "non-contiguous or overlapping chronological splits")
    split_counts, labeled_counts, illicit_counts = [], [], []
    for start, end in ranges:
        illicit, licit, unknown = (sum(column) for column in zip(*(steps[s] for s in range(start, end + 1))))
        split_counts.append(illicit + licit + unknown)
        labeled_counts.append(illicit + licit)
        illicit_counts.append(illicit)
    return {
        "scope": "repository metadata; raw dataset not checked",
        "nodes": manifest["total_nodes"], "edges": manifest["total_edges"], "steps": step_count,
        "split_counts": split_counts, "labeled_counts": labeled_counts, "illicit_counts": illicit_counts,
        "features_sha256": checksums["elliptic_txs_features.csv"],
    }


def reference(base, data):
    metadata = read_json(base / "elliptic_laptop_run1.meta.json")
    checksums = checksum_entries(base / "elliptic_graph_features.sha256")
    require(set(checksums) == {"graph_features.csv"}, "unexpected reference checksum entries")
    if data["status"] == "pass":
        require(
            (metadata["n_nodes"], metadata["n_time_steps"], metadata["edges_read"])
            == (data["nodes"], data["steps"], data["edges"]),
            "reference metadata disagrees with Role 1 manifest",
        )
    require(metadata["implementation"] == "sequential-reference", "unexpected reference implementation")
    features = base / "graph_features.csv"
    verified = features.is_file()
    if verified:
        require(sha256(features) == checksums[features.name], "reference feature CSV hash mismatch")
    return {
        "scope": "historical laptop record",
        "recorded_total_seconds": metadata["timings_sec"]["total"],
        "feature_csv_sha256": checksums[features.name],
        "feature_csv_verified": verified,
    }


def gnn_files(base):
    manifest = checksum_entries(base / "SHA256SUMS")
    checksum_name = "provenance/role4_training_results.sha256"
    required = {checksum_name, "provenance/job_status.txt", "provenance/training_image.sha256", "results.csv"}
    require(required <= manifest.keys(), f"missing manifest entries: {sorted(required - manifest.keys())}")
    archive = base / "provenance/role4_training_results.tar.gz"
    archived = {}
    if archive.is_file():
        checksums = checksum_entries(base / checksum_name)
        require(sha256(archive) == checksums["evidence/role4_training_results.tar.gz"], "Role 4 archive checksum mismatch")
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                name = member.name.removeprefix("role4_GNN_Training/")
                if not member.isfile() or not name.startswith("runs/") or name not in manifest:
                    continue
                require(name not in archived, f"duplicate archive member: {name}")
                require(member.size <= 100_000_000, f"oversized archive member: {name}")
                with tar.extractfile(member) as stream:
                    archived[name] = stream.read()

    verified_json = {}
    errors = []
    for name, expected in manifest.items():
        path = (base / name).resolve()
        require(path.is_relative_to(base.resolve()), f"unsafe manifest path: {name}")
        # A checked-out copy and an archived copy, if both exist, must both agree.
        copies = []
        if path.is_file():
            copies.append(("file", path.read_bytes()))
        if name in archived:
            copies.append(("archive", archived[name]))
        if not copies:
            errors.append(f"missing {name}")
        for origin, content in copies:
            if hashlib.sha256(content).hexdigest() != expected:
                errors.append(f"hash mismatch {name} ({origin})")
        if copies and name.startswith("runs/") and name.endswith(".json"):
            verified_json[name] = copies[0][1]
    require(not errors, "; ".join(errors))
    return manifest, verified_json


def gnn_run(row, raw, epochs, data):
    counts = {name: int(row[name]) for name in COUNTS}
    test = raw["test"]
    require(all(test[key] == value for key, value in counts.items()), "raw and CSV confusion counts differ")
    tp, fp, fn, tn = (counts[key] for key in COUNTS)
    require(min(tp, fp, fn, tn) >= 0 and tp + fp + fn + tn > 0, "invalid confusion counts")
    require(tp + fn == test["support_illicit"] and tn + fp == test["support_licit"],
            "raw test supports disagree with confusion counts")
    require(sum(counts.values()) == raw["labeled_counts"][-1], "raw labeled test count mismatch")
    if data["status"] == "pass":
        require(raw["split_counts"] == data["split_counts"] and raw["labeled_counts"] == data["labeled_counts"]
                and tp + fn == data["illicit_counts"][-1], "raw test counts disagree with Role 1 time distribution")
        require(raw["data_sha256"]["elliptic_bitcoin_dataset/elliptic_txs_features.csv"] == data["features_sha256"],
                "recorded feature-input hash disagrees with Role 1 checksum")

    metrics = {
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
    }
    for key, value in metrics.items():
        require(close(value, float(row[key])) and close(value, test[key]), f"{key} mismatch")

    epochs_completed = int(row["epochs_completed"])
    best_epoch = int(row["best_epoch"])
    require(epochs and [entry["epoch"] for entry in epochs] == list(range(1, epochs_completed + 1)),
            "epoch history disagrees with CSV")
    curve = [entry["validation_f1"] for entry in epochs]
    require(all(0 <= score <= 1 for score in curve), "invalid validation F1")
    # Match the collected training implementation's strict improvement threshold.
    expected_epoch, best_score = 0, -1
    for epoch, score in enumerate(curve, start=1):
        if score > best_score + 1e-8:
            expected_epoch, best_score = epoch, score
    require(raw["best_epoch"] == best_epoch == expected_epoch, "selected epoch mismatch")
    require(0 <= raw["threshold"] <= 1 and close(raw["threshold"], epochs[best_epoch - 1]["threshold"]),
            "selected threshold disagrees with epoch history")
    require(raw["mpi_ranks"] == sum(map(int, row["layout"].split("+"))), "layout and MPI ranks differ")
    return {
        "layout": row["layout"], "job_id": row["job_id"], "seed": raw["seed"],
        "epochs_completed": epochs_completed, "best_epoch": best_epoch,
        "validation_f1": curve, "test_counts": counts, **metrics,
    }


def gnn(base, data):
    manifest, raw_files = gnn_files(base)
    rows = []
    seen = set()
    for row in read_csv(base / "results.csv"):
        layout, job = row["layout"], row["job_id"]
        require(re.fullmatch(r"[1-9]\d*(?:\+[1-9]\d*)*", layout) and re.fullmatch(r"\d+", job) and job not in seen,
                f"invalid layout or duplicate job ID: {layout!r}, {job!r}")
        seen.add(job)
        run = f"runs/{layout}_job_{job}"
        require(all(f"{run}/{name}" in manifest for name in RUN_FILES), f"incomplete manifest for {run}")
        try:
            rows.append(gnn_run(
                row, json.loads(raw_files[f"{run}/metrics.json"]), json.loads(raw_files[f"{run}/epochs.json"]), data,
            ))
        except AUDIT_ERRORS as error:
            raise ValueError(f"{run}: {error}") from error
    require(rows, "empty Role 4 results.csv")
    return {
        "scope": "historical GPU runs; checksums, metric arithmetic and epoch records checked",
        "manifest_entries": len(manifest), "rows": rows,
    }


def ablation_archive(base, entries, job):
    archive = base / f"provenance/role4_ablation_{job}.tar.gz"
    archive_key = archive.relative_to(base).as_posix()
    supplied = checksum_entries(archive.with_suffix("").with_suffix(".sha256"))
    require(supplied[f"evidence/{archive.name}"] == entries[archive_key] == sha256(archive),
            "ablation archive digest mismatch")
    expected = {name for name in entries if name.startswith(("features/", "runs/", "source_snapshot/"))}
    status_name = f"ablation_{job}_job_status.txt"
    expected.add(f"provenance/{status_name}")
    seen = set()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = member.name.removeprefix("role4_GNN_Training/")
            if name.startswith("artifacts/features/"):
                name = name.removeprefix("artifacts/")
            elif name.startswith(("src/", "slurm/")) or name == "training.def":
                name = f"source_snapshot/{name}"
            elif name == f"evidence/{status_name}":
                name = f"provenance/{status_name}"
            if name not in expected:
                continue
            require(name not in seen and member.size <= 100_000_000, f"invalid archive member: {name}")
            with tar.extractfile(member) as stream:
                checksum = hashlib.sha256(stream.read()).hexdigest()
            require(checksum == entries[name], f"archive and repository disagree: {name}")
            seen.add(name)
    require(seen == expected, f"missing archive members: {sorted(expected - seen)}")
    return len(seen)


def gnn_ablation(base, data, reproduction):
    entries = checksum_entries(base / "SHA256SUMS")
    check_files(base, entries)
    runs = list((base / "runs").glob("ablation_1_job_*"))
    require(len(runs) == 1, "expected one paired GNN job")
    run = runs[0]
    job = run.name.rsplit("_", 1)[-1]
    require(job.isdecimal(), "invalid ablation job ID")
    archive_members = ablation_archive(base, entries, job)
    job_status = base / f"provenance/ablation_{job}_job_status.txt"
    job_lines = [line.split() for line in job_status.read_text(encoding="utf-8").splitlines()]
    steps = [line for line in job_lines if line and (line[0] == job or line[0].startswith(job + "."))]
    require({line[0] for line in steps} == {job, *(f"{job}.{s}" for s in ("batch", 0, 1, 2, 3))}
            and all(line[2:4] == ["COMPLETED", "0:0"] for line in steps),
            f"job {job} or one of its steps lacks recorded successful completion")

    tensor = read_json(base / "features/structural.manifest.json")
    reference = read_json(base / "features/reference.meta.json")
    trainer = entries["source_snapshot/src/train.py"]
    require(tensor["adapter_sha256"] == entries["source_snapshot/src/structural_features.py"],
            "structural adapter digest differs from the collected source")
    require(tensor["schema_version"] == 1 and tensor["feature_contract"] == reference["feature_contract_version"]
            and tensor["dtype"] == "float64" and tensor["normalization"] == "raw"
            and tensor["shape"] == [reference["n_nodes"], len(tensor["feature_names"])]
            and len(set(tensor["feature_names"])) == len(tensor["feature_names"]),
            "invalid structural tensor contract")
    require(HASH.fullmatch(tensor["tensor_sha256"]) and HASH.fullmatch(tensor["feature_csv_sha256"]),
            "invalid structural artifact hashes")
    structural_inputs = tensor["input_sha256"]
    require(set(structural_inputs) == {"transaction_mapping.csv", "node_edges.csv"}
            and all(HASH.fullmatch(h) for h in structural_inputs.values()), "invalid structural input provenance")
    if reproduction:
        require(tensor["feature_csv_sha256"] == reproduction["outputs"]["features.csv"]
                and tensor["feature_names"] == reproduction["feature_columns"],
                "structural source CSV hash or feature order disagrees with the independent OpenMP result")

    image = (base / "features/image.sha256").read_text(encoding="utf-8").split()[0]
    require(HASH.fullmatch(image), "invalid image checksum")
    rows = {}
    identity = {}
    diagnostics = []
    for summary in read_csv(base / "results.csv"):
        variant = summary["variant"]
        require(variant in ("original", "augmented") and variant not in rows, f"invalid paired variant: {variant}")
        directory = run / variant
        relative = directory.relative_to(base).as_posix()
        require(all(f"{relative}/{name}" in entries for name in RUN_FILES), f"incomplete ablation manifest: {variant}")
        raw = read_json(directory / "metrics.json")
        epochs = read_json(directory / "epochs.json")
        experiment = raw["experiment"]
        require(experiment["variant"] == variant and experiment["trainer_sha256"] == trainer
                and experiment["split_policy"] == "role1" and experiment["smoke"] is False,
                f"experiment identity mismatch: {variant}")
        for field in ("input_width", "parameter_count"):
            require(int(summary[field]) == experiment[field] > 0, f"{field} mismatch: {variant}")
        selected_tensor = tensor if variant == "augmented" else None
        require(experiment["structural_manifest"] == selected_tensor
                and experiment["structural_tensor_sha256"] == (selected_tensor or {}).get("tensor_sha256"),
                f"structural tensor provenance mismatch: {variant}")
        inputs = raw["data_sha256"]
        require(all(HASH.fullmatch(h) for h in inputs.values()) and HASH.fullmatch(experiment["split_sha256"]),
                f"invalid input hashes: {variant}")
        require(all(inputs[f"data/{name}"] == h for name, h in structural_inputs.items()),
                f"structural graph input hashes differ from training inputs: {variant}")
        if reproduction:
            require(all(inputs[name] == reproduction["inputs"][name] for name in
                        ("data/transaction_mapping.csv", "data/node_edges.csv", "data/node_labels.csv"))
                    and experiment["split_sha256"] == reproduction["inputs"]["data/node_splits.csv"],
                    f"recorded training inputs differ from the independent Role 6 data: {variant}")

        probe = read_json(directory / "probe.log")
        placement = probe["placement"]
        require(probe["layout"] == "1" and len(placement) == 1 and placement[0]["rank"] == 0
                and placement[0]["host"] == raw["host"] and probe["torch"] == raw["torch_version"],
                f"recorded placement disagrees with metrics: {variant}")
        env = (directory / "environment.txt").read_text(encoding="utf-8")
        require(re.search(rf"^JobId={job}\b", env, re.M)
                and re.search(rf"^{image}\s+.+\.sif$", env, re.M),
                f"job ID or image hash disagrees with environment: {variant}")

        train_log = (directory / "train.log").read_text(encoding="utf-8")
        records = [json.loads(line) for line in train_log.splitlines() if line.startswith("{")]
        require([entry for entry in records if "epoch" in entry] == epochs
                and [entry for entry in records if "test" in entry] == [raw],
                f"train log and raw JSON differ: {variant}")
        starts = [entry for entry in records if "rank_count" in entry]
        require(len(starts) == 1 and starts[0]["nodes"] == reference["n_nodes"]
                and starts[0]["labeled"] == raw["labeled_counts"] and starts[0]["rank_count"] == 1
                and starts[0]["split_policy"] == experiment["split_policy"]
                and starts[0]["host"] == raw["host"] and starts[0]["batch"] > 0,
                f"logged startup disagrees with experiment: {variant}")
        require(all(0 <= epoch["threshold"] <= 1
                    and all(math.isfinite(epoch[k]) and epoch[k] >= 0 for k in
                            ("loss", "epoch_seconds", "mpi_gradient_seconds", "gpu_peak_mib"))
                    for epoch in epochs), f"invalid epoch record: {variant}")
        if "A requested component was not found" in train_log:
            diagnostics.append(f"{variant}: recorded PMIx component warning; epoch/test logs and job steps completed.")

        identity[variant] = (raw["seed"], experiment["split_sha256"], inputs, placement, raw["torch_version"], starts[0])
        metrics = gnn_run(dict(summary, layout="1", job_id=job, epochs_completed=len(epochs)), raw, epochs, data)
        rows[variant] = dict(metrics, variant=variant, input_width=experiment["input_width"],
                             parameter_count=experiment["parameter_count"], threshold=raw["threshold"])

    require(set(rows) == {"original", "augmented"}, "incomplete original/augmented pair")
    require(identity["original"] == identity["augmented"], "seed, data, split or placement differ between arms")
    require(rows["augmented"]["input_width"] - rows["original"]["input_width"] == tensor["shape"][1],
            "input-width change differs from the structural feature count")
    return {
        "scope": "historical Role 4 single-seed paired experiment",
        "job_id": job, "manifest_entries": len(entries), "archive_members_verified": archive_members,
        "gpu": identity["original"][3][0]["gpu"], "host": identity["original"][3][0]["host"],
        "warnings": diagnostics,
        "limitations": [
            "The raw structural tensor and SIF bytes are external; the recorded hashes were reconciled.",
            "The job did not record a Git revision; recorded trainer and adapter hashes match the collected source.",
            "Training, test predictions and checkpoint execution were not reproduced by Role 6.",
        ],
        "rows": [rows["original"], rows["augmented"]],
    }


def check_role5(path, root):
    return subprocess.run(
        [sys.executable, str(root / ("src/pipeline/release.py" if (root / "src/pipeline/release.py").is_file() else "ROLE5/release.py")), "check", str(path)],
        cwd=root, capture_output=True, encoding="utf-8", errors="replace", timeout=60,
    )


def check_role5_snapshot(path, root, commit, entries):
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=60)

    if git("merge-base", "--is-ancestor", commit, "HEAD").returncode:
        return None
    diff = git("diff", "--name-only", "-z", "HEAD")
    local_paths = set(diff.stdout.decode("utf-8", errors="surrogateescape").split("\0"))
    if diff.returncode or entries.keys() & local_paths:
        return None

    with tempfile.TemporaryDirectory(prefix="role5-release-") as directory:
        archive_path = Path(directory) / "snapshot.zip"
        # The reorganized package may be extracted below a history-bearing checkout.
        # Git archive otherwise selects only the current subdirectory of the old commit.
        top = git("rev-parse", "--show-toplevel")
        if top.returncode:
            return None
        archive = git("-C", top.stdout.decode().strip(), "archive", "--format=zip", "-o", str(archive_path), commit)
        if archive.returncode:
            return None
        snapshot = Path(directory) / "snapshot"
        with zipfile.ZipFile(archive_path) as zipped:
            zipped.extractall(snapshot)
        return check_role5(path, snapshot)


def role5_release(path, root):
    manifest = read_json(path)
    require(manifest["kind"] == "role5-release", "expected a Role 5 release manifest")
    release = manifest["release"]
    commit = manifest["generated_from_commit"]
    require(isinstance(release, str) and release.strip() and re.fullmatch(r"[0-9a-f]{40}", commit),
            "invalid Role 5 release identity")
    files = manifest["files"]
    require(isinstance(files, dict) and files, "empty or invalid Role 5 release file list")

    clean_run = manifest["clean_run"]
    require(clean_run["passed"] is True, "Role 5 clean-run record did not pass")
    log = clean_run["dir"] + "/clean_run.log"
    log_hash = clean_run["log_sha256"]
    require(files.get(log, log_hash) == log_hash, "conflicting clean-run log hashes")
    entries = {**files, log: log_hash}
    for name, checksum in entries.items():
        relative = PurePosixPath(name)
        require(
            relative.as_posix() == name and not relative.is_absolute()
            and ".." not in relative.parts and "\\" not in name and ":" not in name
            and (root / name).resolve().is_relative_to(root),
            f"unsafe Role 5 release path: {name}",
        )
        require(isinstance(checksum, str) and re.fullmatch(r"[0-9a-f]{64}", checksum),
                f"invalid Role 5 release checksum: {name}")

    checkout = check_role5(path, root)
    checkout_output = (checkout.stdout + checkout.stderr).splitlines()
    result = checkout
    verification_source = "checkout"
    if checkout.returncode:
        snapshot = check_role5_snapshot(path, root, commit, entries)
        if snapshot is not None:
            result = snapshot
            verification_source = "manifest commit"

    output = (result.stdout + result.stderr).splitlines()
    if result.returncode:
        return {"status": "fail", "errors": output, "checker_exit_code": result.returncode,
                "verification_source": verification_source, "checkout_checker_output": checkout_output}
    return {
        "scope": "historical Role 5 release snapshot and clean-run log integrity",
        "release": release,
        "generated_from_commit": commit,
        "verified_entries": len(entries),
        "clean_run_log": log,
        "verification_source": verification_source,
        "checker_output": output,
        "checkout_checker_exit_code": checkout.returncode,
        "checkout_checker_output": checkout_output,
    }


def configuration(row):
    mode, ranks, threads = row["mode"], int(row["ranks"]), int(row["threads"])
    require(mode in {"openmp", "mpi", "hybrid"} and min(ranks, threads) >= 1
            and (mode != "openmp" or ranks == 1) and (mode != "mpi" or threads == 1)
            and int(row["total_cpus"]) == ranks * threads, f"invalid CPU configuration: {row}")
    return mode, ranks, threads


GRAPH_FIELDS = (
    "feature_contract_version", "n_nodes", "n_time_steps", "mapping_rows", "edges_read",
    "cross_step_dropped", "self_loops_dropped", "duplicates_dropped",
    "directed_edges", "undirected_edges", "pagerank_damping", "pagerank_iterations",
)
TIMING_FIELDS = (
    "degrees", "neighbor_degree", "two_hop", "triangles", "components", "pagerank", "write_csv",
)
PARITY = re.compile(r"^PASS: (\d+) rows, max \|pagerank diff\| = ([\d.eE+-]+)$", re.M)


def check_files(base, entries):
    for name, checksum in entries.items():
        path = (base / name).resolve()
        require(path.is_relative_to(base.resolve()), f"unsafe manifest path: {name}")
        require(path.is_file() and sha256(path) == checksum, f"missing or changed file: {name}")


def independent_record(base):
    entries = checksum_entries(base / "SHA256SUMS")
    require("manifest.json" in entries, "independent manifest missing from checksum list")
    check_files(base, entries)
    manifest = read_json(base / "manifest.json")
    require(manifest["kind"] == "role5-pipeline-run" and manifest["status"] == "pass",
            "independent run manifest did not pass")
    require("graph_features.json" in entries, "independent feature sidecar missing from checksum list")
    manifest["feature_columns"] = read_json(base / "graph_features.json")["columns"]
    return {"scope": "independent Role 6 committed provenance", "manifest": manifest}


def cpu_measurement(base, row, key, repeat, reference_meta):
    mode, ranks, threads = key
    run = base / "raw" / f"{mode}_r{ranks}_t{threads}" / f"run{repeat}"
    meta = read_json(run.with_suffix(".meta.json"))
    log = run.with_suffix(".log").read_text(encoding="utf-8")
    expected_tag = "openmp" if mode == "openmp" else "mpi+openmp"
    require(meta["implementation"] == expected_tag, f"implementation mismatch: {run}")
    require(all(meta[field] == reference_meta[field] for field in GRAPH_FIELDS),
            f"graph metadata differs from sequential reference: {run}")
    if mode != "openmp":
        require((meta["mpi_ranks"], meta["omp_threads_per_rank"]) == (ranks, threads),
                f"MPI rank/thread mismatch: {run}")
    require(f"mode={mode} ranks={ranks} threads={threads}" in log.splitlines(),
            f"configuration missing from log: {run}")
    matches = PARITY.findall(log)
    require(len(matches) == 1 and not re.search(r"^FAIL:", log, re.M), f"missing or invalid parity pass: {run}")
    rows, difference = int(matches[0][0]), float(matches[0][1])
    require(rows == reference_meta["n_nodes"] > 0 and 0 <= difference <= 1e-9,
            f"parity outside tolerance: {run}")

    raw = meta["timings_sec"]
    timings = {field: raw[field] for field in TIMING_FIELDS}
    timings.update(
        graph_setup=raw["load_and_build_csr" if mode == "openmp" else "load_and_broadcast_graph"],
        mpi_reduce=0.0 if mode == "openmp" else raw["mpi_reduce_results"],
    )
    for name, timing in timings.items():
        require(math.isfinite(timing) and timing >= 0 and close(timing, float(row[f"{name}_seconds"])),
                f"raw timing differs from measurement for {name}: {run}")
    elapsed = raw["total"]
    require(math.isfinite(elapsed) and elapsed > 0 and close(elapsed, float(row["elapsed_seconds"])),
            f"invalid or inconsistent total timing: {run}")
    return elapsed, difference, timings


def reconcile_scaling(path, results, repeats):
    reported = {}
    for row in read_csv(path):
        key = configuration(row)
        require(key not in reported and int(row["repetitions"]) == repeats,
                f"duplicate row or wrong repetitions in {path.name}: {key}")
        reported[key] = row
    require(set(reported) == results.keys(), f"configuration set mismatch in {path.name}")
    for key, row in results.items():
        for metric in ("median_seconds", "speedup", "efficiency"):
            require(math.isclose(float(reported[key][metric]), row[metric], rel_tol=0, abs_tol=5.1e-10),
                    f"reported {metric} differs from raw recalculation: {key}")


def cpu(base, data, reproduction):
    env, errors = environment(base / "environment.txt")
    require(not errors, f"invalid environment.txt fields: {', '.join(errors)}")
    date = datetime.fromisoformat(env["date"])
    require(date.tzinfo is not None, "benchmark timestamp lacks a timezone")
    require(env["allow_oversubscribe"] in ("0", "1"), "invalid oversubscription setting")
    repeats = int(env["repetitions"])
    plan = [configuration(row) for row in read_csv(base / "configurations.csv")]
    require(repeats > 0 and plan and len(plan) == len(set(plan)), "invalid repetitions or configuration plan")
    reference_meta = read_json(base / "reference.meta.json")
    require(reference_meta["implementation"] == "sequential-reference", "unexpected reference implementation")
    require((base / "reference.log").read_text(encoding="utf-8").startswith(
        f'graphfeat: {reference_meta["n_nodes"]} nodes, {reference_meta["n_time_steps"]} steps, '
        f'{reference_meta["edges_read"]} edges read'
    ), "reference log and metadata differ")
    if data["status"] == "pass":
        require((reference_meta["n_nodes"], reference_meta["n_time_steps"], reference_meta["edges_read"])
                == (data["nodes"], data["steps"], data["edges"]), "benchmark dataset dimensions differ from Role 1")

    input_match = None
    if reproduction:
        input_match = all(
            env[f"{name}_sha256"].lower() == reproduction["inputs"][f"data/{file}"]
            for name, file in (("mapping", "transaction_mapping.csv"), ("edges", "node_edges.csv"))
        )
        require(input_match, "benchmark input hashes differ from the independently reproduced Elliptic graph")

    groups = {key: {} for key in plan}
    for row in read_csv(base / "measurements.csv"):
        key, repeat = configuration(row), int(row["repeat"])
        require(key in groups and 1 <= repeat <= repeats and repeat not in groups[key],
                f"unexpected or duplicate CPU run: {key}, repeat {repeat}")
        groups[key][repeat] = cpu_measurement(base, row, key, repeat, reference_meta)
    require(all(len(runs) == repeats for runs in groups.values()), "incomplete CPU repetition plan")
    expected_logs = {f"{mode}_r{ranks}_t{threads}/run{repeat}{suffix}"
                     for mode, ranks, threads in plan for repeat in range(1, repeats + 1)
                     for suffix in (".log", ".meta.json")}
    found_logs = {path.relative_to(base / "raw").as_posix() for path in (base / "raw").glob("*/run*")
                  if path.name.endswith((".log", ".meta.json"))}
    require(expected_logs == found_logs, "raw run file set differs from configuration plan")

    results = {}
    medians = {key: statistics.median(run[0] for run in runs.values()) for key, runs in groups.items()}
    for key, runs in sorted(groups.items()):
        mode, ranks, threads = key
        baseline = (mode, 1, 1)
        require(baseline in medians, f"missing one-core baseline: {mode}")
        cpus = ranks * threads
        median = medians[key]
        speedup = medians[baseline] / median
        samples = [elapsed for elapsed, _, _ in runs.values()]
        stage_medians = {name: statistics.median(run[2][name] for run in runs.values())
                         for name in next(iter(runs.values()))[2]}
        results[key] = dict(
            mode=mode, ranks=ranks, threads=threads, cpus=cpus, median_seconds=median,
            min_seconds=min(samples), max_seconds=max(samples), speedup=speedup, efficiency=speedup / cpus,
            max_pagerank_diff=max(run[1] for run in runs.values()), median_timings_sec=stage_medians,
        )
    reconcile_scaling(base / "scaling.csv", results, repeats)

    job = env["slurm_job_id"]
    require(job == "none" or re.fullmatch(r"\d+", job), "invalid Slurm job ID")
    job_log = base / f"slurm-benchmark-{job}.out"
    if not job_log.exists():
        job_log = base / f"slurm-role3-{job}.out"
    job_log_verified = job_log.is_file()
    if job_log_verified:
        log = job_log.read_text(encoding="utf-8")
        passes = re.findall(r"^PASS: (\w+) ranks=(\d+) threads=(\d+) repeat=(\d+)$", log, re.M)
        reported = {(mode, int(ranks), int(threads), int(repeat)) for mode, ranks, threads, repeat in passes}
        expected = {(*key, repeat) for key in plan for repeat in range(1, repeats + 1)}
        require(reported == expected and len(passes) == len(expected) and not re.search(r"^FAIL:", log, re.M),
                "Slurm transcript does not confirm the entire run plan")
        require(log.rstrip().endswith((f"Benchmark results: results/parallel/{base.name}", f"Benchmark results: results/role3/{base.name}")),
                "Slurm transcript does not identify this benchmark directory")

    manifest = base / "SHA256SUMS"
    entries = checksum_entries(manifest) if manifest.is_file() else {}
    if manifest.is_file():
        expected_files = {path.relative_to(base).as_posix() for path in base.rglob("*")
                          if path.is_file() and path != manifest}
        require(entries.keys() == expected_files, "CPU transfer manifest coverage differs from bundle contents")
        check_files(base, entries)

    limitations = [
        "Historical parity transcripts were audited; benchmark feature CSVs and binaries were not supplied.",
        "Allocation and submission-time commit cannot be independently established from this bundle.",
    ]
    if not job_log_verified:
        limitations.append("No matching Slurm transcript was supplied.")
    if not entries:
        limitations.append("No transfer checksum manifest was supplied.")
    if input_match is None:
        limitations.append("No independent Role 6 input hashes were available for comparison.")
    return {
        "scope": "historical Role 3 benchmark audit",
        "environment": env, "input_hashes_match_independent_run": input_match,
        "slurm_transcript_verified": job_log_verified, "transfer_entries": len(entries),
        "repetitions": repeats, "reference_rows": reference_meta["n_nodes"], "parity_runs": len(plan) * repeats,
        "reported_scaling_verified": True, "limitations": limitations, "rows": list(results.values()),
    }


def audit(check, path, root, *args):
    source = path.relative_to(root) if path.is_relative_to(root) else path
    try:
        return {"status": "pass", "source": source.as_posix(), **check(path, *args)}
    except AUDIT_ERRORS as error:
        return {"status": "fail", "source": source.as_posix(), "errors": [str(error)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cpu", type=Path, help="audit a specific Role 3 benchmark directory")
    parser.add_argument("--out", type=Path, help="write the audit JSON to this path")
    parser.add_argument("--env-only", type=Path, help="check the required fields in one CPU environment file")
    args = parser.parse_args()
    if args.env_only:
        try:
            _, errors = environment(args.env_only)
        except AUDIT_ERRORS as error:
            errors = [str(error)]
        print(json.dumps({"errors": errors}, indent=2))
        return int(bool(errors))

    root = args.root.resolve()
    data = audit(dataset, root / "data", root)
    reproduction_path = root / "results/analysis/evidence/elliptic_openmp_20261213/manifest.json"
    reproduction = None
    if reproduction_path.is_file():
        independent = audit(independent_record, reproduction_path.parent, root)
        if independent["status"] == "pass":
            reproduction = independent["manifest"]
    report = {
        "dataset": data,
        "reference": audit(reference, root / "results/reference", root, data),
        "gnn": audit(gnn, root / "results/graph_ml", root, data),
        "gnn_ablation": audit(gnn_ablation, root / "results/graph_ml/ablation_45170",
                              root, data, reproduction),
    }
    if reproduction_path.is_file():
        report["independent_openmp"] = independent
    runs = [args.cpu.resolve()] if args.cpu else sorted((root / "results/parallel").glob("bench_*/"))
    if runs:
        report.update({f"cpu:{run.name}": audit(cpu, run, root, data, reproduction) for run in runs})
    else:
        report["cpu"] = {"status": "pending", "reason": "No Role 3 benchmark directory found"}
    report["role5"] = audit(role5_release, root / "src/pipeline/release/MANIFEST.json", root, root)

    output = json.dumps(report, indent=2)
    print(output)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    return int(any(item["status"] == "fail" for item in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
