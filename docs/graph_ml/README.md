# Graph ML training and experiment records

Start here to inspect Sergio's GNN work. All commands below run from the repository root.

The completed original-versus-enhanced comparison from job 45170 is in [evidence/ablation_45170](../../results/graph_ml/ablation_45170/README.md), including the verified download archive, source snapshot, checkpoints, and raw logs. Illicit F1 was 47.41% for original features and 43.91% with 11 added structural features, a decrease of 3.50 percentage points for seed 42.

Structural-feature preparation and paired training are available. Follow [the augmentation instructions](AUGMENTATION.md) to generate the validated 11-column tensor and submit a fresh original-versus-augmented comparison on one GPU.

Role 5's `.npy` plus JSON sidecar is supported directly through `STRUCTURAL_TENSOR` in Slurm or `--graph-features` in Python. The loader verifies its mapping checksum against the current dataset. The existing Role 4 `.npz` format is also supported.

| Location | Contents |
|---|---|
| `src/graph_ml/` | Current training program and GPU/MPI probe |
| `slurm/graph_ml/` | Shared launcher and jobs for 1, 2, 1+1, 2+1 GPUs |
| `env/graph_ml/training.def` | Apptainer environment recipe |
| `docs/graph_ml/RUNBOOK.md` | Environment, data inputs, training method, and launch instructions |
| `results/graph_ml/results.csv` | Summary derived from the three full runs' JSON files |
| `results/graph_ml/runs/` | Metrics, epoch history, checkpoints, raw logs, and GPU placement |
| `results/graph_ml/source_snapshot/` | Source files collected from the cluster with the results |
| `results/graph_ml/provenance/` | Slurm status, image hash, and original archive hash |
| `results/graph_ml/SHA256SUMS` | Checksums relative to the evidence directory |
| `results/graph_ml/artifacts/` | Local original download archive, excluded from Git |

## Recorded results

All three full runs evaluated 8,841 labeled test transactions, including 408 illicit transactions, using seed 42 and Role 1's chronological split.

| Layout | Job | Epochs completed | Best epoch | Illicit precision | Illicit recall | Illicit F1 |
|---|---|---|---|---|---|---|
| 1 | 35064 | 25 | 10 | 60.58% | 40.69% | 48.68% |
| 1+1 | 35065 | 44 | 29 | 65.53% | 37.75% | 47.90% |
| 2 | 35066 | 44 | 29 | 73.30% | 37.01% | 49.19% |

The full training 1+1 run used Blackwell on `fortran` and Ada on `haskell`. Both other runs used Ada on `haskell`. Use the training runs' own probe logs when discussing hardware. The earlier environment probes used different placements.

## Reproduce a launch

```bash
module load OpenMPI/4.1.6-GCC-13.2.0
export SLURM_MPI_TYPE=pmix
export APPTAINER_IMAGE="$PWD/env/graph_ml/training.sif"
unset SMOKE OUTPUT
sbatch --partition=gpu --export=ALL,PROBE_ONLY=0 slurm/graph_ml/submit_1.sbatch
```

Use `submit_2.sbatch` or `submit_1plus1.sbatch` for the other completed configurations. A probe-only run uses `PROBE_ONLY=1`. A training smoke test uses `PROBE_ONLY=0,SMOKE=1`. Fresh job outputs go to the ignored `results/graph_ml/new_runs/` directory. The environment image and raw dataset must be supplied separately.

## Pipeline integration and analysis

Role 5 can find the canonical data input contract and launch instructions in the runbook. Role 6 can read `results.csv`, trace every value to `metrics.json`, generate training curves from `epochs.json`, and inspect placement and provenance in the logs. The recorded checkpoints are included in each evidence run.

Verify evidence integrity on Linux with:

```bash
(cd results/graph_ml && sha256sum -c SHA256SUMS)
```

The archive checksum was verified before extraction. The snapshot identifies source collected after the jobs finished. Its identity with the submission-time source has not been independently established. Current executable paths were reorganized after collection. The snapshot preserves the collected paths and contents.

## Limits relevant to reporting

- Recorded evidence covers the four-layer original-feature GNN across layouts and the one-GPU original-versus-enhanced comparison, with one seed per experiment. Two-layer comparison and repeated-seed results remain outstanding.
- Total job durations include setup and evaluation, and early stopping produced different epoch counts. Hardware also differs across layouts.
- Sampling depends on MPI world size. Rank-local weighted losses are averaged with different class-weight denominators. These implementation choices affect comparisons across GPU counts and still require correction and verification.
- MPI gradients pass through CPU buffers. Equal seed-node counts can produce unequal sampled graph workloads.
- `best.pt` saves the selected model. Restartable optimizer/RNG checkpointing is still outstanding.
- No completed 2+1 training evidence is included.

Retain the SIF in shared artifact storage and record its hash. The downloaded archive is retained locally under `results/graph_ml/artifacts/`. Commit the source, runbook, extracted evidence, and checksums for peer review.
