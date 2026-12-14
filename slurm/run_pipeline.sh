#!/bin/bash
# Shared body for the Role 5 Slurm jobs. Resources go in the slurm/*.sbatch
# wrappers; this script reads them back from Slurm so the launch always
# matches the allocation.
#
# Environment:
#   ELLIPTIC_DATA_DIR  raw Elliptic CSVs. If set, Role 1's scripts regenerate data/.
#   DATA_DIR           Role 1's generated files (default data)
#   MODE               reference, openmp or mpi (default mpi)
#   SMOKE=1            run src/pipeline/smoke_test.sh instead of the full pipeline
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
source env/modules.sh

ranks="${SLURM_NTASKS:-1}"
threads="${SLURM_CPUS_PER_TASK:-1}"
mode="${MODE:-mpi}"
echo "job ${SLURM_JOB_ID:-} on ${SLURM_JOB_NODELIST:-?}: nodes=${SLURM_JOB_NUM_NODES:-1} ranks=$ranks threads=$threads mode=$mode"

make all

if [[ "${SMOKE:-0}" == 1 ]]; then
    THREADS="$threads" bash src/pipeline/smoke_test.sh
    exit 0
fi

args=(--mode "$mode" --data "${DATA_DIR:-data}" --elliptic
      --out "results/pipeline/job_${SLURM_JOB_ID:-local}_${mode}")
[[ -z "${ELLIPTIC_DATA_DIR:-}" ]] || args+=(--raw "$ELLIPTIC_DATA_DIR")
case "$mode" in
    mpi)    args+=(--ranks "$ranks" --threads "$threads") ;;
    openmp) args+=(--threads "$((ranks * threads))") ;;
esac
bash src/pipeline/pipeline.sh "${args[@]}"
