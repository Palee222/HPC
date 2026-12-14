#!/bin/bash
#SBATCH --job-name=role4-2plus1
#SBATCH --output=role4-2plus1-%j.out
#SBATCH --time=08:00:00
#SBATCH --nodes=2
#SBATCH --ntasks=3
#SBATCH --ntasks-per-node=2
#SBATCH --distribution=block
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
export CONFIG=2+1
exec bash role4_GNN_Training/slurm/run.sbatch
