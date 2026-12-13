# Role 4: initial four-layer GNN training

This is an **experimental proposal**, not an accepted Gate D result. It follows the user's requested four-layer model. The default split retains Role 1's steps 1–34 / 35–41 / 42–49. A chronological approximation of the requested 90/5/5 split is available with `--split-policy chronological-90-5-5` (or `SPLIT_POLICY=chronological-90-5-5`), but it has only **7 illicit validation transactions**. Checkpoint and threshold selection from 7 positives is unstable, so it is not the default. The project brief also specifies a two-layer GNN; get the affected reviewers to agree to the four-layer change before using it as the team's official comparison.

## Inputs

From the repository root, have the raw CSVs in `elliptic_bitcoin_dataset/` and generated `data/transaction_mapping.csv`, `node_labels.csv`, `node_edges.csv`, and `node_splits.csv`. The raw data and generated data files are ignored by Git and must be copied to each cluster node's shared filesystem. Verify with `ELLIPTIC_DATA_DIR="$PWD/elliptic_bitcoin_dataset" python3 data/check_checksums.py` before training.

The script checks canonical IDs, 165 numeric features, mapped edge endpoints, and same-time edges. Unknown labels are graph context only. It fits feature mean and standard deviation on train-period nodes, then freezes them for validation and test.

## Environment

The Apptainer recipe starts with the full Python 3.11 image on Debian Bookworm, which already includes the compiler, make, and curl. It installs PyTorch 2.10.0 with CUDA 12.8 and NumPy 2.2.6, and builds mpi4py 4.1.2 against Open MPI 4.1.6. On the cluster, Apptainer's `--nv` exposes the NVIDIA driver and allocated GPUs. Code, data, checkpoints and logs live on shared storage.

From the repository root on a Linux x86-64 build host with Apptainer and registry access:

```bash
apptainer build role4_GNN_Training/training.sif role4_GNN_Training/container/training.def
sha256sum role4_GNN_Training/training.sif
```

If `rust` reports `no LD_PRELOAD in fakeroot environment`, use `apptainer build --ignore-fakeroot-command` with the same two paths. The full Bookworm base avoids the APT and dpkg steps that failed in the cluster's root-mapped namespace. Use a cluster-approved build host or allocation and a writable temporary directory with space for the unpacked image.

Use the same SIF for comparison runs. The build records the resolved Python packages in `/opt/role4/python-packages.txt`. The default base tag can move. To pin it for a rebuild, resolve the official image's digest and add `--build-arg "python_base=python@sha256:$PYTHON_BASE_DIGEST"` to the build command, with `PYTHON_BASE_DIGEST` set to the 64 hex digits. If `rust` disallows builds, build on another permitted Linux x86-64 host and copy the SIF to shared storage.

### Verify the container on the cluster

Run from the repository root. `srun --mpi=list` shows the Slurm MPI plugins. Load the candidate host module and select the site-supported PMIx plugin if the cluster requires an explicit choice. For example, export `SLURM_MPI_TYPE=pmix_v3` only if that plugin is listed and recommended for this module. Matching Open MPI versions is a starting point. The cross-node probe tests actual launcher compatibility.

```bash
module load OpenMPI/4.1.6-GCC-13.2.0
srun --mpi=list
export APPTAINER_IMAGE="$PWD/role4_GNN_Training/training.sif"
sbatch --partition=gpu --time=00:10:00 --export=ALL,PROBE_ONLY=1 role4_GNN_Training/slurm/submit_1.sbatch
```

Once that job passes, repeat with `submit_1plus1.sbatch`. Each probe checks one visible CUDA device per rank, runs a CUDA operation, checks the expected rank layout, and verifies an MPI `Allreduce` on the CPU buffers used by the trainer. Review `probe.log` in the run directory. These probe jobs do not require the dataset. The image and layouts 1, 2, and 1+1 passed cluster probes. Full training results are indexed in the parent README.

With `APPTAINER_IMAGE` exported, the training jobs use the container and run the same probe before training. Without it, the launcher uses cluster Python and supports the existing `PYTHON_MODULE`, `CUDA_MODULE`, and `MPI_MODULE` settings.

## Model and batching

Four symmetric-normalized GCN-style layers, hidden width 64, ReLU between layers, dropout 0.3, Adam learning rate 0.001, weighted cross-entropy, and fixed seed 42. The graph is treated as undirected for message passing; original edge direction is not modeled. The 384 **global labeled seed nodes** are divided equally among MPI ranks (384 / 192 / 128 per GPU for 1 / 2 / 3 GPUs). Each rank samples up to 10/5/5/5 neighbors at four hops and builds an induced subgraph. That can produce unequal actual subgraph sizes and runtime even when seed counts match. Each rank stores the full feature matrix and graph adjacency locally, so this is **data-parallel seed sharding with replicated graph data**, not partitioned graph storage. MPI averages gradients each step. The final incomplete global batch is dropped; reshuffling each epoch changes which seeds are omitted.

Validation chooses a threshold from 0.05 to 0.95 and the checkpoint with best illicit F1. Default maximum is 100 epochs, patience 15. Test uses that frozen checkpoint and threshold. Training and validation sampling use fixed seeds; CUDA operations can still vary slightly by hardware and library version.

## Submit

From the repository root, first do a one-epoch smoke test:

```bash
sbatch --partition=gpu --export=ALL,SMOKE=1 role4_GNN_Training/slurm/submit_1.sbatch
```

Then submit whichever configurations your cluster supports:

```bash
sbatch role4_GNN_Training/slurm/submit_1.sbatch
sbatch role4_GNN_Training/slurm/submit_2.sbatch
sbatch role4_GNN_Training/slurm/submit_1plus1.sbatch
sbatch role4_GNN_Training/slurm/submit_2plus1.sbatch
```

For a cluster with module names, export them before `sbatch`. To deliberately run the requested 90/5/5 approximation, use `sbatch --export=ALL,SPLIT_POLICY=chronological-90-5-5 role4_GNN_Training/slurm/submit_1.sbatch`. Output folders under `role4_GNN_Training/runs/` contain `environment.txt`, `train.log`, `epochs.json`, `metrics.json`, and `best.pt`. Check `environment.txt` to verify the actual 2+1 placement. The job prints placement, versions, commit, and status, but it does not assert Gate D acceptance.

## Current limitations

- The four-layer model has no two-layer control run yet. Do not claim that four layers improve detection until both are compared on the same split and budget.
- The optional 90/5/5 split is by whole time step, so percentages are approximate (90.36/4.47/5.17); no time step is divided between sets. Its validation period has 7 illicit nodes, versus 675 in Role 1's split.
- The validation/test predictions use deterministic sampled neighborhoods. A full-neighborhood evaluation may differ.
- The trainer supports the validated structural-feature package through `--structural-tensor`. See [AUGMENTATION.md](AUGMENTATION.md) for preparation and paired Slurm runs. The archived results cover original features only.
- The graph's same-step edges are assumed visible when predicting that time step; Role 1's final graph-visibility policy is still required.
