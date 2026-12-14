#!/bin/bash
# Full Elliptic pipeline on one node: 4 MPI ranks x 4 OpenMP threads.
#   source env/modules.sh
#   sbatch --export=ALL,ELLIPTIC_DATA_DIR=/path/to/elliptic_bitcoin_dataset slurm/pipeline.sbatch
# Leave ELLIPTIC_DATA_DIR unset if data/ already has Role 1's files.
# MODE=openmp runs one process with 16 threads instead.
#SBATCH --job-name=pipeline
#SBATCH --output=pipeline-%j.out
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
exec bash slurm/run_pipeline.sh
