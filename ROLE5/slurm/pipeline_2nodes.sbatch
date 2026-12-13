#!/bin/bash
# Same pipeline with the MPI ranks spread over two nodes (2 per node x 4
# threads), so the graph broadcast and result gather go between nodes.
# Use it to check the multi-node launch; it is not a benchmark (ROLE3 owns those).
#   sbatch ROLE5/slurm/pipeline_2nodes.sbatch
#SBATCH --job-name=role5-2nodes
#SBATCH --output=role5-2nodes-%j.out
#SBATCH --time=00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
export MODE=mpi
exec bash ROLE5/slurm/run_pipeline.sh
