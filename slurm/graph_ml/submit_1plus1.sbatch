#!/bin/bash
#SBATCH --job-name=graph-ml-1plus1
#SBATCH --output=graph-ml-1plus1-%j.out
#SBATCH --time=08:00:00
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
export CONFIG=1+1
exec bash slurm/graph_ml/run.sbatch
