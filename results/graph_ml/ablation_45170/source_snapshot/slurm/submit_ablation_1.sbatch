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
test -r "$tensor"
test -r "${tensor%.npz}.manifest.json"
base="role4_GNN_Training/runs/ablation_1_job_${SLURM_JOB_ID}"
unset STRUCTURAL_TENSOR
export OUTPUT="$base/original"
bash role4_GNN_Training/slurm/run.sbatch
export STRUCTURAL_TENSOR="$tensor"
export OUTPUT="$base/augmented"
bash role4_GNN_Training/slurm/run.sbatch
