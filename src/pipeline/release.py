#!/usr/bin/env python3
"""Run and release manifests (Role 5).

    python3 src/pipeline/release.py run DIR
        manifest.json for one pipeline run: environment, input and output
        hashes, check results, parity. src/pipeline/pipeline.sh calls this.

    python3 src/pipeline/release.py release --tag TAG --clean-run DIR [--out FILE]
        release manifest: commit, pinned environment, contract versions,
        recorded artifact hashes, the clean-run log and a sha256 for every
        tracked file. Needs a clean working tree.

    python3 src/pipeline/release.py check FILE
        re-hashes everything a run or release manifest lists. Exit 1 on any
        missing or changed file. This is the command for Role 6's audit.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RELEASE_MANIFEST = "src/pipeline/release/MANIFEST.json"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def read_env(path):
    env = {}
    for line in Path(path).read_text().splitlines():
        key, sep, value = line.partition(":")
        if sep:
            env[key.strip()] = value.strip()
    return env


def run_manifest(run_dir):
    run_dir = Path(run_dir)
    env = read_env(run_dir / "environment.txt")
    data = Path(env["data_dir"])
    checks = {}
    for name in ("data", "features", "tensor"):
        path = run_dir / f"check_{name}.json"
        if path.is_file():
            result = json.loads(path.read_text())
            checks[name] = {"passed": result["passed"], "failed": result["failed"]}
    parity = (run_dir / "parity.txt").read_text().strip() if (run_dir / "parity.txt").is_file() else "reference run, no parity step"
    ref_sha = (run_dir / "reference_sha256.txt").read_text().strip() if (run_dir / "reference_sha256.txt").is_file() else "not checked"
    # pipeline.log is still being written by tee while this runs, so it is not hashed
    skip = {"manifest.json", "pipeline.log"}
    outputs = {p.name: sha256(p) for p in sorted(run_dir.iterdir()) if p.is_file() and p.name not in skip}
    tensor = json.loads((run_dir / "graph_features.json").read_text())
    manifest = {
        "kind": "role5-pipeline-run",
        "created": now(),
        "run_dir": rel(run_dir),
        "git_commit": env.get("git_commit"),
        "git_dirty": env.get("git_dirty"),
        "environment": env,
        "contracts": {
            "data_schema": json.loads((ROOT / "data/manifest.json").read_text())["schema_version"],
            "feature_contract": tensor["feature_contract_version"],
            "adapter": tensor["adapter"],
        },
        "inputs": {rel(data / name): sha256(data / name)
                   for name in json.loads((ROOT / "data/manifest.json").read_text())["files"]},
        "outputs": outputs,
        "checks": checks,
        "parity": parity,
        "reference_vs_recorded_sha256": ref_sha,
        "model_tensor": {"file": "graph_features.npy", "shape": tensor["shape"], "dtype": tensor["dtype"],
                         "columns": tensor["columns"]},
        "status": "pass" if checks and all(c["failed"] == 0 for c in checks.values()) else "fail",
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {run_dir / 'manifest.json'} (status {manifest['status']})")
    return manifest


def release_manifest(tag, clean_run, out, allow_dirty=False):
    dirty = git("status", "--porcelain", "--untracked-files=no")
    if dirty and not allow_dirty:
        raise SystemExit("working tree has uncommitted changes; commit first so the manifest matches a commit")
    clean_run = Path(clean_run)
    log = clean_run / "clean_run.log"
    if not log.is_file():
        raise SystemExit(f"no clean_run.log in {clean_run}")
    log_text = log.read_text()
    tracked = [p for p in git("ls-files").splitlines() if p != RELEASE_MANIFEST and (ROOT / p).is_file()]
    role4_image = ROOT / "results/graph_ml/provenance/training_image.sha256"
    manifest = {
        "kind": "role5-release",
        "release": tag,
        "created": now(),
        "generated_from_commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "environment": {
            "python_requirements": (ROOT / "env/requirements.txt").read_text().split("\n"),
            "container": {"file": "env/Dockerfile", "sha256": sha256(ROOT / "env/Dockerfile")},
            "cluster_modules": "env/modules.sh",
            "role4_training_image": role4_image.read_text().strip() if role4_image.is_file() else None,
        },
        "contracts": {
            "data": {"file": "data/manifest.json", "schema_version":
                     json.loads((ROOT / "data/manifest.json").read_text())["schema_version"]},
            "raw_dataset_sha256": json.loads((ROOT / "data/checksums.json").read_text()),
            "features": {"spec": "docs/feature_spec.md", "version": "role2-v1",
                         "elliptic_reference_sha256": (ROOT / "results/reference/elliptic_graph_features.sha256").read_text().split()[0]},
            "adapter": "role5-adapter-v1",
            "role4_evidence": "results/graph_ml/SHA256SUMS",
        },
        "commands": {
            "build": "make",
            "test": "make test",
            "smoke": "bash src/pipeline/smoke_test.sh",
            "pipeline": "bash src/pipeline/pipeline.sh --raw $ELLIPTIC_DATA_DIR --elliptic --mode openmp --threads 16",
            "cluster": "sbatch slurm/pipeline.sbatch",
            "check_release": f"python3 src/pipeline/release.py check {RELEASE_MANIFEST}",
        },
        "clean_run": {
            "dir": rel(clean_run),
            "log_sha256": sha256(log),
            "passed": "CLEAN RUN PASSED" in log_text,
        },
        "files": {p: sha256(ROOT / p) for p in tracked},
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out}: {len(tracked)} files, commit {manifest['generated_from_commit'][:12]}, "
          f"clean run {'passed' if manifest['clean_run']['passed'] else 'NOT passed'}")
    return manifest


def check(path):
    path = Path(path)
    manifest = json.loads(path.read_text())
    problems = []
    if manifest["kind"] == "role5-release":
        base = ROOT
        listed = dict(manifest["files"])
        listed[manifest["clean_run"]["dir"] + "/clean_run.log"] = manifest["clean_run"]["log_sha256"]
        if not manifest["clean_run"]["passed"]:
            problems.append("clean run did not pass")
    elif manifest["kind"] == "role5-pipeline-run":
        base = path.parent
        listed = dict(manifest["outputs"])
        if manifest["status"] != "pass":
            problems.append(f"run status is {manifest['status']}")
    else:
        raise SystemExit(f"{path}: unknown manifest kind {manifest.get('kind')!r}")

    # the big CSV/.npy outputs are not committed (.gitignore); a run copied into
    # the repository is checked without them, and every other file must match
    not_committed = []
    for name, digest in listed.items():
        f = base / name
        if not f.is_file():
            if manifest["kind"] == "role5-pipeline-run" and name.endswith((".csv", ".npy")):
                not_committed.append(name)
            else:
                problems.append(f"missing {name}")
        elif sha256(f) != digest:
            problems.append(f"changed {name}")
    checked = len(listed) - len(not_committed)
    print(f"== {manifest['kind']} {manifest.get('release', manifest.get('run_dir'))}: {len(listed)} files")
    for p in problems:
        print(f"  FAIL  {p}")
    if not_committed:
        print(f"  note  {len(not_committed)} large outputs not in the repository (regenerate with src/pipeline/pipeline.sh): "
              + ", ".join(not_committed))
    print(f"{'PASS' if not problems else 'FAIL'}: {checked - len(problems)} of {checked} match")
    return 1 if problems else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("dir")
    rel_ = sub.add_parser("release")
    rel_.add_argument("--tag", required=True)
    rel_.add_argument("--clean-run", required=True)
    rel_.add_argument("--out", default=str(ROOT / RELEASE_MANIFEST))
    rel_.add_argument("--allow-dirty", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("manifest")
    a = ap.parse_args()
    if a.cmd == "run":
        run_manifest(a.dir)
    elif a.cmd == "release":
        release_manifest(a.tag, a.clean_run, a.out, a.allow_dirty)
    else:
        return check(a.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
