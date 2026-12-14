#!/bin/bash
# Same pipeline with the MPI ranks spread over two nodes (2 per node x 4
# threads), so the graph broadcast and result gather go between nodes.
# Use it to check the multi-node launch; it is not a benchmark (src/parallel owns those).
#   sbatch slurm/pipeline_2nodes.sbatch
#SBATCH --job-name=pipeline-2nodes
#SBATCH --output=pipeline-2nodes-%j.out
#SBATCH --time=00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
export MODE=mpi
exec bash slurm/run_pipeline.sh
