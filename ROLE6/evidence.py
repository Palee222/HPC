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
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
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


def check_role5(path, root):
    return subprocess.run(
        [sys.executable, str(root / "ROLE5/release.py"), "check", str(path)],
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
        archive = git("archive", "--format=zip", "-o", str(archive_path), commit)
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


def cpu(base):
    env, errors = environment(base / "environment.txt")
    require(not errors, f"invalid environment.txt fields: {', '.join(errors)}")
    repeats = int(env["repetitions"])
    plan = [configuration(row) for row in read_csv(base / "configurations.csv")]
    require(repeats > 0 and plan and len(plan) == len(set(plan)), "invalid repetitions or configuration plan")
    groups = {key: {} for key in plan}
    for row in read_csv(base / "measurements.csv"):
        key = configuration(row)
        mode, ranks, threads = key
        repeat = int(row["repeat"])
        require(key in groups and 1 <= repeat <= repeats and repeat not in groups[key],
                f"unexpected or duplicate CPU run: {key}, repeat {repeat}")
        run = base / "raw" / f"{mode}_r{ranks}_t{threads}" / f"run{repeat}"
        meta = read_json(run.with_suffix(".meta.json"))
        log = run.with_suffix(".log").read_text(encoding="utf-8")
        expected_tag = "openmp" if mode == "openmp" else "mpi+openmp"
        require(meta["implementation"] == expected_tag, f"implementation mismatch: {run}")
        if mode != "openmp":
            require((meta["mpi_ranks"], meta["omp_threads_per_rank"]) == (ranks, threads),
                    f"MPI rank/thread mismatch: {run}")
        require(f"mode={mode} ranks={ranks} threads={threads}" in log.splitlines(),
                f"configuration missing from log: {run}")
        parity = re.search(r"^PASS: (\d+) rows, max \|pagerank diff\| = ([\d.eE+-]+)$", log, re.M)
        require(parity and int(parity[1]) == meta["n_nodes"] > 0 and 0 <= float(parity[2]) <= 1e-9,
                f"missing or invalid parity pass: {run}")
        elapsed = meta["timings_sec"]["total"]
        require(math.isfinite(elapsed) and elapsed > 0 and close(elapsed, float(row["elapsed_seconds"])),
                f"invalid or inconsistent timing: {run}")
        groups[key][repeat] = elapsed

    require(all(len(timings) == repeats for timings in groups.values()), "incomplete CPU repetition plan")
    medians = {key: statistics.median(timings.values()) for key, timings in groups.items()}
    rows = []
    for (mode, ranks, threads), median in sorted(medians.items()):
        baseline = (mode, 1, 1)
        require(baseline in medians, f"missing one-core baseline: {mode}")
        cpus = ranks * threads
        speedup = medians[baseline] / median
        rows.append(dict(mode=mode, ranks=ranks, threads=threads, cpus=cpus,
                         median_seconds=median, speedup=speedup, efficiency=speedup / cpus))
    return {"scope": "historical CPU timing and parity records", "environment": env, "rows": rows}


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
    report = {
        "dataset": data,
        "reference": audit(reference, root / "results/role2", root, data),
        "gnn": audit(gnn, root / "role4_GNN_Training/evidence", root, data),
    }
    runs = [args.cpu.resolve()] if args.cpu else sorted((root / "results/role3").glob("bench_*/"))
    if runs:
        report.update({f"cpu:{run.name}": audit(cpu, run, root) for run in runs})
    else:
        report["cpu"] = {"status": "pending", "reason": "No Role 3 benchmark directory found"}
    report["role5"] = audit(role5_release, root / "ROLE5/release/MANIFEST.json", root, root)

    output = json.dumps(report, indent=2)
    print(output)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
    return int(any(item["status"] == "fail" for item in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
