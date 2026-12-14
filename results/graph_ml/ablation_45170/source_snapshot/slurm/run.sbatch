#!/bin/bash
# Select CONFIG=1, 2, 1+1, or 2+1 with sbatch --export=ALL,CONFIG=...
# Resource directives belong in the four submit_*.sbatch wrappers.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"

if type module >/dev/null 2>&1; then
    [[ -z "${PYTHON_MODULE:-}" ]] || module load "$PYTHON_MODULE"
    [[ -z "${CUDA_MODULE:-}" ]] || module load "$CUDA_MODULE"
    [[ -z "${MPI_MODULE:-}" ]] || module load "$MPI_MODULE"
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
OUTPUT="${OUTPUT:-role4_GNN_Training/runs/${CONFIG:?CONFIG is required}_job_${SLURM_JOB_ID}}"
mkdir -p "$OUTPUT"

python_cmd=(python3)
if [[ -n "${APPTAINER_IMAGE:-}" ]]; then
    if [[ ! -r "$APPTAINER_IMAGE" ]]; then
        echo "Cannot read APPTAINER_IMAGE: $APPTAINER_IMAGE" >&2
        exit 1
    fi
    python_cmd=(apptainer exec --nv --bind "$PWD:$PWD" --env PYTHONPATH=
                "$APPTAINER_IMAGE" /usr/local/bin/python)
fi

{
    date -Iseconds
    if commit=$(git rev-parse --verify HEAD 2>/dev/null); then
        printf 'Git commit: %s\n' "$commit"
        git status --short || echo 'Git working tree status unavailable'
    else
        echo 'Git commit: unavailable (no Git checkout or commit)'
    fi
    if [[ -n "${APPTAINER_IMAGE:-}" ]]; then
        apptainer --version
        sha256sum "$APPTAINER_IMAGE"
    fi
    "${python_cmd[@]}" --version
    "${python_cmd[@]}" -c 'import torch,mpi4py; print("torch",torch.__version__,"CUDA build",torch.version.cuda,"mpi4py",mpi4py.__version__)'
    scontrol show job "$SLURM_JOB_ID"
    if [[ -z "${APPTAINER_IMAGE:-}" && "${PROBE_ONLY:-0}" != 1 ]]; then
        srun --label bash -c 'echo rank=$SLURM_PROCID host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES'
    fi
} > "$OUTPUT/environment.txt" 2>&1

if [[ -n "${APPTAINER_IMAGE:-}" || "${PROBE_ONLY:-0}" == 1 ]]; then
    srun --gpu-bind=single:1 --kill-on-bad-exit=1 "${python_cmd[@]}" \
        -m mpi4py role4_GNN_Training/src/probe.py "$CONFIG" | tee "$OUTPUT/probe.log"
    if [[ "${PROBE_ONLY:-0}" == 1 ]]; then
        exit 0
    fi
fi

extra_args=()
if [[ -n "${STRUCTURAL_TENSOR:-}" ]]; then
    extra_args+=(--structural-tensor "$STRUCTURAL_TENSOR")
fi
if [[ "${SMOKE:-0}" == 1 ]]; then
    extra_args+=(--smoke)
fi
srun --gpu-bind=single:1 --kill-on-bad-exit=1 "${python_cmd[@]}" -m mpi4py role4_GNN_Training/src/train.py \
    --root . --output "$OUTPUT" \
    --split-policy "${SPLIT_POLICY:-role1}" \
    --epochs "${EPOCHS:-100}" --patience "${PATIENCE:-15}" \
    --global-batch "${GLOBAL_BATCH:-384}" --seed "${SEED:-42}" \
    "${extra_args[@]}" > "$OUTPUT/train.log" 2>&1

echo "Finished. Outputs: $OUTPUT"
