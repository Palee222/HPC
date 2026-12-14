#!/usr/bin/env bash
# Role 5 end-to-end smoke test. From a fresh checkout:
#
#   bash src/pipeline/smoke_test.sh
#
# 1. builds the C programs (make)
# 2. makes a small synthetic dataset in Role 1's layout (src/pipeline/smoke_data.py)
# 3. runs src/pipeline/pipeline.sh with OpenMP, and with MPI when it is available
# 4. checks that the validators reject broken files
# 5. loads the tensor into Role 4's GCN when torch is installed
#
# Synthetic data only: it tests the wiring, not detection quality.
# SEED, THREADS, NODES and EDGES can be overridden from the environment.
set -euo pipefail
cd "$(dirname "$0")/../.."

SEED="${SEED:-42}"
THREADS="${THREADS:-4}"
NODES="${NODES:-3000}"
EDGES="${EDGES:-4500}"
out="results/pipeline/smoke_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$out"

expect_reject() {
    local what="$1"; shift
    if "$@" > "$out/negative/last.log" 2>&1; then
        echo "FAIL: $what was accepted"
        return 1
    fi
    local why
    why=$(grep -m1 FAIL "$out/negative/last.log" || tail -n 1 "$out/negative/last.log")
    echo "PASS: $what rejected (${why#"${why%%[![:space:]]*}"})"
}

smoke() {
    echo "date: $(date -u +%FT%TZ)"
    echo "commit: $(git rev-parse HEAD 2>/dev/null || echo none)"
    echo "os: $(uname -srm)"
    echo "seed=$SEED nodes=$NODES edges=$EDGES threads=$THREADS"

    echo; echo "## build"
    make all

    echo; echo "## synthetic data"
    python3 src/pipeline/smoke_data.py "$out/input" --nodes "$NODES" --edges "$EDGES" --seed "$SEED"

    echo; echo "## pipeline, OpenMP"
    bash src/pipeline/pipeline.sh --data "$out/input/data" --out "$out/openmp" --mode openmp --threads "$THREADS"

    if [[ -x src/parallel/mpi_graphfeat ]] && command -v mpiexec >/dev/null 2>&1; then
        echo; echo "## pipeline, MPI (2 ranks x 2 threads)"
        ALLOW_OVERSUBSCRIBE=1 bash src/pipeline/pipeline.sh --data "$out/input/data" --out "$out/mpi" \
            --mode mpi --ranks 2 --threads 2
    else
        echo; echo "SKIP: MPI pipeline (src/parallel/mpi_graphfeat or mpiexec not available)"
    fi

    echo; echo "## negative checks"
    mkdir -p "$out/negative"
    local good="$out/openmp/features.csv" map="$out/input/data/transaction_mapping.csv"
    awk 'NR==3 {held=$0; next} NR==4 {print; print held; next} {print}' "$good" > "$out/negative/swapped.csv"
    expect_reject "two swapped feature rows" python3 src/pipeline/validate.py features "$out/negative/swapped.csv" --mapping "$map"
    awk -F, -v OFS=, 'NR==2 {$13="nan"} {print}' "$good" > "$out/negative/nan.csv"
    expect_reject "NaN pagerank" python3 src/pipeline/validate.py features "$out/negative/nan.csv" --mapping "$map"
    head -n 100 "$good" > "$out/negative/short.csv"
    expect_reject "missing rows" python3 src/pipeline/validate.py features "$out/negative/short.csv" --mapping "$map"
    expect_reject "adapter on a broken file" python3 src/pipeline/adapter.py "$out/negative/swapped.csv" \
        --mapping "$map" --out "$out/negative/never.npy"
    cp "$out/openmp/graph_features.npy" "$out/openmp/graph_features.json" "$out/negative/"
    python3 -c 'import sys; p=sys.argv[1]; b=bytearray(open(p,"rb").read()); b[-1]^=1; open(p,"wb").write(b)' \
        "$out/negative/graph_features.npy"
    expect_reject "tampered tensor" python3 src/pipeline/validate.py tensor "$out/negative/graph_features.npy"
    awk 'NR==3 {held=$0; next} NR==4 {print; print held; next} {print}' "$map" > "$out/negative/mapping_swapped.csv"
    expect_reject "mapping that differs from the tensor's" python3 src/pipeline/validate.py tensor \
        "$out/openmp/graph_features.npy" --mapping "$out/negative/mapping_swapped.csv"
    expect_reject "loading the tensor with that mapping" python3 -c \
        'import sys; sys.path.insert(0, "src/pipeline"); from adapter import load_graph_features; load_graph_features(sys.argv[1], mapping=sys.argv[2])' \
        "$out/openmp/graph_features.npy" "$out/negative/mapping_swapped.csv"
    cp -R "$out/input/data" "$out/negative/data"
    last=$(( NODES - 1 ))
    echo "0,$last" >> "$out/negative/data/node_edges.csv"
    expect_reject "edge from step 1 to step 49" python3 src/pipeline/validate.py data --data "$out/negative/data"

    echo; echo "## Role 4 model input"
    python3 src/pipeline/model_smoke.py --root "$out/input" --features "$out/openmp/graph_features.npy"

    echo; echo "## manifests"
    python3 src/pipeline/release.py check "$out/openmp/manifest.json"
    [[ ! -f "$out/mpi/manifest.json" ]] || python3 src/pipeline/release.py check "$out/mpi/manifest.json"

    echo
    echo "SMOKE TEST PASSED: $out"
}

smoke 2>&1 | tee "$out/smoke.log"
exit "${PIPESTATUS[0]}"
