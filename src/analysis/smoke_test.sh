#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
mkdir -p results/analysis
out=$(mktemp -d "results/analysis/smoke_$(date -u +%Y%m%d_%H%M%S)_XXXXXX")

run_smoke() {
    trap 'echo "exit_status=$?"' EXIT
    date -u +%FT%TZ
    git rev-parse HEAD
    git status --short --untracked-files=no
    uname -smr
    cc --version
    python3 --version
    make -B -C src/reference graphfeat
    make -B -C src/parallel openmp_graphfeat

    echo 'Synthetic graph seed=42, nodes=2000, requested_edges=26000, steps=7'
    python3 tests/gen_graph.py "$out" --nodes 2000 --edges 26000 --steps 7 --seed 42
    sha256sum "$out/transaction_mapping.csv" "$out/node_edges.csv"

    src/reference/graphfeat --mapping "$out/transaction_mapping.csv" --edges "$out/node_edges.csv" \
        --out "$out/reference.csv" --meta "$out/reference.meta.json"
    OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=4 OMP_DISPLAY_ENV=TRUE \
        src/parallel/openmp_graphfeat --mapping "$out/transaction_mapping.csv" --edges "$out/node_edges.csv" \
        --out "$out/openmp.csv" --meta "$out/openmp.meta.json"

    python3 tests/compare.py "$out/reference.csv" "$out/openmp.csv"
    sha256sum "$out/reference.csv" "$out/openmp.csv"
    echo 'PASS: synthetic OpenMP parity'
}

run_smoke 2>&1 | tee "$out/smoke.log"
