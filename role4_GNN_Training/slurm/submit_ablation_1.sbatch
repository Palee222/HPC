#!/bin/bash
#SBATCH --job-name=role4-ablation-1
#SBATCH --partition=gpu
#SBATCH --output=role4-ablation-%j.out
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
export CONFIG=1
tensor="${STRUCTURAL_TENSOR:-$PWD/role4_GNN_Training/artifacts/features/structural.npz}"
if [[ ! -r "$tensor" ]]; then
    echo "Cannot read structural tensor: $tensor" >&2
    exit 1
fi
case "$tensor" in
    *.npy) sidecar="${tensor%.npy}.json" ;;
    *.npz) sidecar="${tensor%.npz}.manifest.json" ;;
    *) echo "STRUCTURAL_TENSOR must end in .npy or .npz" >&2; exit 1 ;;
esac
if [[ ! -r "$sidecar" ]]; then
    echo "Cannot read structural tensor sidecar: $sidecar" >&2
    exit 1
fi
base="role4_GNN_Training/runs/ablation_1_job_${SLURM_JOB_ID}"
unset STRUCTURAL_TENSOR
export OUTPUT="$base/original"
bash role4_GNN_Training/slurm/run.sbatch
export STRUCTURAL_TENSOR="$tensor"
export OUTPUT="$base/augmented"
bash role4_GNN_Training/slurm/run.sbatch
