#!/usr/bin/env bash
# Clean-run check: fresh clone of the committed code, build, all tests, smoke test.
#
#   docker build -t hpc-pipeline env
#   docker run --rm -v "$PWD:/src:ro" -v "$PWD/results/pipeline:/out" hpc-pipeline \
#       bash /src/src/pipeline/clean_run.sh /src /out
#
# Only committed files are used (git clone), so a passing run shows that a
# fresh checkout works, not just this working copy. Works on any Linux machine
# with the tools in env/Dockerfile.
#
# With RAW set to the raw Elliptic folder it also runs the full pipeline on the
# real data (OpenMP, then MPI) and the Role 4 model step on the real tensor:
#   docker run --rm -e RAW=/raw -v /path/to/elliptic_bitcoin_dataset:/raw:ro \
#       -v "$PWD:/src:ro" -v "$PWD/results/pipeline:/out" hpc-pipeline bash /src/src/pipeline/clean_run.sh /src /out
set -euo pipefail
src="${1:?usage: clean_run.sh REPO [OUT_DIR]}"
dest="${2:-}"
work="$(mktemp -d)"

# the mounted repo belongs to another user, which git refuses by default
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
git clone --quiet "$src" "$work/repo"
cd "$work/repo"
commit="$(git rev-parse HEAD)"

clean_run() {
    echo "date: $(date -u +%FT%TZ)"
    echo "commit: $commit ($(git rev-parse --abbrev-ref HEAD))"
    echo "os: $(uname -srm)"
    [[ -r /etc/os-release ]] && grep PRETTY_NAME /etc/os-release
    echo "cc: $(cc --version | head -1)"
    echo "mpicc: $(mpicc --version 2>/dev/null | head -1 || echo none)"
    echo "mpiexec: $(mpiexec --version 2>/dev/null | head -1 || echo none)"
    echo "python: $(python3 --version 2>&1)"
    [[ -r /opt/env/pip-freeze.txt ]] && sed 's/^/pip: /' /opt/env/pip-freeze.txt
    echo "nproc: $(nproc 2>/dev/null || sysctl -n hw.ncpu)"

    echo; echo "## make"
    make all
    echo; echo "## make test"
    make test
    echo; echo "## smoke test"
    bash src/pipeline/smoke_test.sh

    if [[ -n "${RAW:-}" ]]; then
        echo; echo "## full Elliptic pipeline, OpenMP"
        # Role 4's loader looks for the raw folder here; it is ignored by git
        ln -s "$RAW" elliptic_bitcoin_dataset
        bash src/pipeline/pipeline.sh --raw "$RAW" --elliptic --mode openmp --threads "${THREADS:-8}" \
            --out results/pipeline/elliptic_openmp
        echo; echo "## full Elliptic pipeline, MPI (4 ranks x 2 threads)"
        ALLOW_OVERSUBSCRIBE=1 bash src/pipeline/pipeline.sh --data data --elliptic --mode mpi --ranks 4 --threads 2 \
            --out results/pipeline/elliptic_mpi
        echo; echo "## Role 4 model input, full dataset"
        python3 src/pipeline/model_smoke.py --root . --features results/pipeline/elliptic_openmp/graph_features.npy
    fi
    echo
    echo "CLEAN RUN PASSED: $commit"
}

clean_run 2>&1 | tee clean_run.log
status="${PIPESTATUS[0]}"

if [[ -n "$dest" ]]; then
    keep="$dest/clean_run_${commit:0:12}"
    mkdir -p "$keep"
    cp clean_run.log "$keep/"
    # logs, manifests and check results; the CSV and .npy outputs can be regenerated
    for d in results/pipeline/smoke_* results/pipeline/elliptic_*; do
        [[ -d "$d" ]] || continue
        cp -R "$d" "$keep/"
    done
    find "$keep" \( -name '*.csv' -o -name '*.npy' \) -delete
    echo "copied logs to $keep"
fi
exit "$status"
