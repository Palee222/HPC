#!/bin/bash
# Smoke test on a compute node (synthetic data, no Elliptic files needed).
#   sbatch ROLE5/slurm/smoke.sbatch
#SBATCH --job-name=role5-smoke
#SBATCH --output=role5-smoke-%j.out
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
export SMOKE=1
exec bash ROLE5/slurm/run_pipeline.sh
