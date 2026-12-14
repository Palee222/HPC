#!/usr/bin/env bash
# Start a feature program with a given number of MPI ranks and OpenMP threads.
#
#   bash src/pipeline/launch.sh RANKS THREADS PROGRAM [ARGS...]
#
# Inside a Slurm allocation it uses srun, one task per rank and THREADS cores
# per task, bound to cores. Outside Slurm it uses mpiexec for more than one
# rank (ALLOW_OVERSUBSCRIBE=1 adds --oversubscribe for laptops) and runs the
# program directly for one rank. Thread placement matches src/parallel/run_benchmarks.sh.
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: bash src/pipeline/launch.sh RANKS THREADS PROGRAM [ARGS...]" >&2
    exit 2
fi
ranks="$1"; threads="$2"; shift 2
for value in "$ranks" "$threads"; do
    if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "RANKS and THREADS must be positive integers" >&2
        exit 2
    fi
done

export OMP_NUM_THREADS="$threads" OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false

if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v srun >/dev/null 2>&1; then
    echo "launch: srun ranks=$ranks threads=$threads ${SLURM_MPI_TYPE:+mpi=$SLURM_MPI_TYPE} $*"
    exec srun --ntasks="$ranks" --cpus-per-task="$threads" --cpu-bind=cores "$@"
elif [[ "$ranks" -gt 1 ]]; then
    if ! command -v mpiexec >/dev/null 2>&1; then
        echo "launch: mpiexec not found (load an MPI module, see env/modules.sh)" >&2
        exit 1
    fi
    extra=()
    [[ "${ALLOW_OVERSUBSCRIBE:-0}" == 1 ]] && extra+=(--oversubscribe)
    echo "launch: mpiexec ranks=$ranks threads=$threads $*"
    exec mpiexec ${extra[@]+"${extra[@]}"} -n "$ranks" -x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES -x OMP_DYNAMIC "$@"
else
    echo "launch: local threads=$threads $*"
    exec "$@"
fi
