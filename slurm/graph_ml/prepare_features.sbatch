#!/bin/bash
#SBATCH --job-name=graph-ml-features
#SBATCH --output=graph-ml-features-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
: "${APPTAINER_IMAGE:?Export the existing training SIF path}"
export OMP_NUM_THREADS=1
out="results/graph_ml/artifacts/features"
mkdir -p "$out"
if type module >/dev/null 2>&1 && [[ -n "${GCC_MODULE:-}" ]]; then
    module load "$GCC_MODULE"
fi
make -C src/reference clean
make -C src/reference graphfeat
srun src/reference/graphfeat --mapping data/transaction_mapping.csv \
    --edges data/node_edges.csv --out "$out/graph_features.csv" --meta "$out/reference.meta.json"
srun src/reference/graphfeat --mapping data/transaction_mapping.csv \
    --edges data/node_edges.csv --out "$out/repeat.csv"
cmp "$out/graph_features.csv" "$out/repeat.csv"
rm "$out/repeat.csv"
apptainer exec --bind "$PWD:$PWD" --env PYTHONPATH= "$APPTAINER_IMAGE" /usr/local/bin/python \
    src/graph_ml/structural_features.py --root . \
    --features-csv "$out/graph_features.csv" --output "$out/structural.npz"
sha256sum "$APPTAINER_IMAGE" > "$out/image.sha256"
echo 'Feature preparation complete'
