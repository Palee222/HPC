#!/usr/bin/env bash
# End-to-end pipeline (Role 5):
#   Role 1 data -> checks -> Role 2/3 features -> parity -> checks
#   -> model tensor for Role 4 -> run manifest for Role 6
#
#   bash src/pipeline/pipeline.sh [--raw DIR] [--data DIR] [--out DIR] [--elliptic]
#                          [--mode reference|openmp|mpi] [--ranks N] [--threads N]
#
#   --raw DIR    raw Elliptic CSVs. Runs Role 1's four scripts first; they
#                always write into data/, so --data must stay data.
#   --data DIR   Role 1's generated files (default: data)
#   --out DIR    default: results/pipeline/run_<utc time>_<mode>
#   --mode       program whose output goes to the model. The reference runs
#                every time, and an OpenMP/MPI output has to pass
#                tests/compare.py against it before it is used.
#   --elliptic   full-dataset checks: manifest counts, per-step labels and
#                the checksum Role 2 recorded for the reference output
#
# Stops at the first failed step. Everything is logged to OUT/pipeline.log.
set -euo pipefail
cmdline="bash src/pipeline/pipeline.sh $*"
cd "$(dirname "$0")/../.."

raw=""; data=data; out=""; mode=reference; ranks=1; threads=1; elliptic=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --raw)      raw="$2"; shift 2 ;;
        --data)     data="$2"; shift 2 ;;
        --out)      out="$2"; shift 2 ;;
        --mode)     mode="$2"; shift 2 ;;
        --ranks)    ranks="$2"; shift 2 ;;
        --threads)  threads="$2"; shift 2 ;;
        --elliptic) elliptic=1; shift ;;
        -h|--help)  sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done
case "$mode" in
    reference) ranks=1; threads=1 ;;
    openmp)    ranks=1 ;;
    mpi)       ;;
    *) echo "--mode must be reference, openmp or mpi" >&2; exit 2 ;;
esac
if [[ -n "$raw" && "$data" != data ]]; then
    echo "--raw writes Role 1's files into data/, so --data must be data" >&2
    exit 2
fi
out="${out:-results/pipeline/run_$(date -u +%Y%m%d_%H%M%S)_$mode}"
mkdir -p "$out"

file_hash() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -c1-64
    else shasum -a 256 "$1" | cut -c1-64; fi
}
step() { echo; echo "## $*"; }

pipeline() {
    step "environment"
    {
        echo "date: $(date -u +%FT%TZ)"
        echo "host: $(hostname)"
        echo "os: $(uname -srm)"
        echo "git_commit: $(git rev-parse HEAD 2>/dev/null || echo none)"
        echo "git_dirty: $(git status --porcelain --untracked-files=no 2>/dev/null | grep -q . && echo yes || echo no)"
        echo "command: $cmdline"
        echo "compiler: $(${CC:-cc} --version 2>/dev/null | head -1)"
        echo "cflags: ${CFLAGS:--O2 -std=c11 -Wall -Wextra -Wpedantic (Makefile default)}"
        echo "openmp_flags: ${OMPFLAGS:--fopenmp (Makefile default)}"
        echo "mpi_compiler: $(${MPICC:-mpicc} --version 2>/dev/null | head -1 || echo none)"
        echo "mpi_runtime: $(mpiexec --version 2>/dev/null | head -1 || echo none)"
        echo "python: $(python3 --version 2>&1)"
        echo "numpy: $(python3 -c 'import numpy; print(numpy.__version__)')"
        echo "slurm_job_id: ${SLURM_JOB_ID:-none}"
        echo "ompi_mca: pml=${OMPI_MCA_pml:-default} btl=${OMPI_MCA_btl:-default}"
        echo "slurm_nodelist: ${SLURM_JOB_NODELIST:-none}"
        echo "slurm_resources: nodes=${SLURM_JOB_NUM_NODES:-} ntasks=${SLURM_NTASKS:-} cpus_per_task=${SLURM_CPUS_PER_TASK:-} mem_per_node=${SLURM_MEM_PER_NODE:-}"
        echo "modules: ${LOADEDMODULES:-none}"
        echo "mode: $mode"
        echo "ranks: $ranks"
        echo "threads: $threads"
        echo "data_dir: $data"
        echo "elliptic_checks: $elliptic"
    } | tee "$out/environment.txt"

    if [[ -n "$raw" ]]; then
        step "Role 1: checksums, validation, ID mapping, chronological splits"
        export ELLIPTIC_DATA_DIR="$raw"
        python3 data/check_checksums.py
        python3 data/validate_data.py
        python3 data/build_mapping.py
        python3 data/split_data.py
    fi

    step "build"
    make reference
    [[ "$mode" == reference ]] || make "$mode"

    step "Role 1 contract"
    local data_flags=()
    [[ "$elliptic" == 1 ]] && data_flags+=(--elliptic)
    [[ -n "$raw" ]] && data_flags+=(--raw "$raw")
    python3 src/pipeline/validate.py data --data "$data" ${data_flags[@]+"${data_flags[@]}"} --json "$out/check_data.json"
    echo "mapping_sha256: $(file_hash "$data/transaction_mapping.csv")" >> "$out/environment.txt"
    echo "edges_sha256: $(file_hash "$data/node_edges.csv")" >> "$out/environment.txt"

    step "Role 2 reference features"
    src/reference/graphfeat --mapping "$data/transaction_mapping.csv" --edges "$data/node_edges.csv" \
        --out "$out/reference.csv" --meta "$out/reference.meta.json"
    local features="$out/reference.csv" meta="$out/reference.meta.json"

    if [[ "$mode" != reference ]]; then
        step "Role 3 $mode features (ranks=$ranks threads=$threads) and parity"
        local exe=src/parallel/openmp_graphfeat
        [[ "$mode" == mpi ]] && exe=src/parallel/mpi_graphfeat
        bash src/pipeline/launch.sh "$ranks" "$threads" "$exe" \
            --mapping "$data/transaction_mapping.csv" --edges "$data/node_edges.csv" \
            --out "$out/features.csv" --meta "$out/features.meta.json"
        python3 tests/compare.py "$out/reference.csv" "$out/features.csv" | tee "$out/parity.txt"
        features="$out/features.csv"; meta="$out/features.meta.json"
    fi

    step "Role 2 feature contract"
    local feature_flags=()
    [[ "$elliptic" == 1 ]] && feature_flags+=(--elliptic)
    python3 src/pipeline/validate.py features "$features" --mapping "$data/transaction_mapping.csv" \
        --meta "$meta" ${feature_flags[@]+"${feature_flags[@]}"} --json "$out/check_features.json"
    if [[ "$elliptic" == 1 ]]; then
        local want got
        want=$(cut -c1-64 results/reference/elliptic_graph_features.sha256)
        got=$(file_hash "$out/reference.csv")
        if [[ "$want" == "$got" ]]; then
            echo "MATCH: reference output equals results/reference/elliptic_graph_features.sha256" | tee "$out/reference_sha256.txt"
        else
            # Role 2's note: the last bits of pagerank can change with the compiler.
            # Parity against this run's own reference is the check that counts.
            echo "DIFFERENT: reference sha256 $got, recorded $want (compiler/platform, see slurm/reference.sbatch)" \
                | tee "$out/reference_sha256.txt"
        fi
    fi

    step "feature-to-model adapter"
    python3 src/pipeline/adapter.py "$features" --mapping "$data/transaction_mapping.csv" --meta "$meta" \
        --out "$out/graph_features.npy"
    python3 src/pipeline/validate.py tensor "$out/graph_features.npy" --csv "$features" \
        --mapping "$data/transaction_mapping.csv" --json "$out/check_tensor.json"

    step "run manifest"
    python3 src/pipeline/release.py run "$out"

    echo
    echo "PIPELINE PASSED: $out"
}

pipeline 2>&1 | tee "$out/pipeline.log"
exit "${PIPESTATUS[0]}"
