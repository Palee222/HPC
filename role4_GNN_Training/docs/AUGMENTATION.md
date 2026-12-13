# Run the structural-feature comparison

Run all commands from the cluster repository root. Transfer the updated Role 4 source and Slurm files, and ensure the Role 2 files under `src/reference/` are present. The existing training SIF supplies all dependencies.

## Use Role 5's handoff directly

The trainer accepts Role 5's `graph_features.npy` and adjacent `graph_features.json` through `--structural-tensor` or its alias `--graph-features`. The Role 4 loader checks the tensor hash, role2-v1 contract, raw float64 values, 11 ordered feature names, dimensions, and the sidecar's mapping hash against the current `data/transaction_mapping.csv`. It also checks the mapping IDs and time steps against the trainer's inputs. The source CSV can stay in Role 5's output directory. Its recorded hash is preserved with the sidecar in experiment metadata.

When Role 5's pipeline output is available, set its path and skip feature preparation in step 1:

```bash
export APPTAINER_IMAGE="$PWD/role4_GNN_Training/training.sif"
export STRUCTURAL_TENSOR="$PWD/results/role5/YOUR_RUN/graph_features.npy"
module load OpenMPI/4.1.6-GCC-13.2.0
export SLURM_MPI_TYPE=pmix
sbatch --time=00:30:00 --export=ALL,SMOKE=1,PROBE_ONLY=0 \
  role4_GNN_Training/slurm/submit_ablation_1.sbatch
```

Replace `YOUR_RUN` with the actual Role 5 output directory and keep the JSON sidecar beside the array. After the smoke job succeeds, use the full-training command in step 3 with the same `STRUCTURAL_TENSOR` setting. Both input formats use train-period normalization in Role 4 and produce 176 model inputs. Metrics and checkpoints include the tensor hash and original sidecar contents. Historical job 45170 used the Role 4 NPZ format.

Run the CPU adapter regression checks with `python3 -m unittest discover -s role4_GNN_Training/tests -v`.

## 1. Prepare the tensor in a CPU allocation

```bash
export APPTAINER_IMAGE="$PWD/role4_GNN_Training/training.sif"
sbatch role4_GNN_Training/slurm/prepare_features.sbatch
```

Select the course's CPU partition/account with `sbatch --partition=...` if required. The job uses one CPU, builds the reference, generates the features twice and checks byte equality. It packages the raw structural values in `role4_GNN_Training/artifacts/features/structural.npz` and writes `structural.manifest.json` alongside it. The adapter verifies the Role 2 header, complete ordered canonical IDs, same time steps, finite values, and row count. The tensor uses float64 to preserve parsed CSV values. MPI/OpenMP parity remains a separate extractor check.

Inputs are `data/transaction_mapping.csv` and `data/node_edges.csv`. If the cluster's default compiler is unavailable, export a valid `GCC_MODULE` before submitting. Read `role4-features-<job>.out` and require `COMPLETED 0:0` in `sacct` before continuing. On a shared filesystem, allow this preparation job to finish before launching consumers or another producer writing the same output paths.

## 2. Run a paired smoke test

```bash
module load OpenMPI/4.1.6-GCC-13.2.0
export SLURM_MPI_TYPE=pmix
sbatch --time=00:30:00 --export=ALL,SMOKE=1,PROBE_ONLY=0 \
  role4_GNN_Training/slurm/submit_ablation_1.sbatch
```

Outputs appear under `role4_GNN_Training/runs/ablation_1_job_<id>/original/` and `augmented/`. Each contains its own probe, environment, checkpoint, metrics, and epoch history. Require both metrics files to exist. Their `experiment.input_width` values should be 165 and 176. Smoke metrics cover only a subset and serve as a pipeline check.

## 3. Run full training

```bash
unset SMOKE OUTPUT
sbatch --export=ALL,PROBE_ONLY=0 role4_GNN_Training/slurm/submit_ablation_1.sbatch
```

The pair uses the same physical GPU allocation, seed 42, original graph, Role 1 split, hidden width, four layers, batch size, epoch cap and early stopping policy. It trains each model from scratch. Validation selects each checkpoint and threshold separately with the same procedure. Test scores are recorded after selection. Changing the first-layer width increases parameter count, recorded in metrics. Both models standardize each input column using train-period nodes, then clip to [-10,10], following the existing trainer.

The tensor manifest includes input hashes. Loading rechecks those hashes, tensor checksum, feature names, IDs, and time steps. The augmented checkpoint saves 176-column normalization statistics and experiment metadata. Metrics record the raw tensor hash and manifest, trainer hash, split hash, and parameter count.

To run augmentation with an existing layout launcher, export `STRUCTURAL_TENSOR="$PWD/role4_GNN_Training/artifacts/features/structural.npz"` before submission. Unset it for an original-feature run. Prefer the one-GPU pair for this initial quality comparison. The existing multiple-GPU sampling and weighted-loss reduction limitations described in the main README remain relevant to scaling comparisons.

## 4. Collect the result

Read `original/metrics.json` and `augmented/metrics.json`. Report illicit precision, recall, F1 and TP/TN/FP/FN for both. Calculate augmented F1 minus original F1. Retain the tensor manifest, feature preparation log and reference metadata with the paired run logs for Role 6. Record negative or zero changes as measured outcomes. Additional seeds can be run with `--export=ALL,SEED=43,PROBE_ONLY=0` and the same paired submission script.

The generated tensor is reproduced from the dataset and kept in the ignored artifacts folder. Current local checks verify the adapter on the real Elliptic feature output. GPU training must be verified by the cluster smoke job. Same-time graph visibility and the four-layer departure from the brief retain their documented review status.
