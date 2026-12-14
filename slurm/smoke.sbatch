#!/bin/bash
# Smoke test on a compute node (synthetic data, no Elliptic files needed).
#   sbatch slurm/smoke.sbatch
#SBATCH --job-name=pipeline-smoke
#SBATCH --output=pipeline-smoke-%j.out
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
export SMOKE=1
exec bash slurm/run_pipeline.sh
