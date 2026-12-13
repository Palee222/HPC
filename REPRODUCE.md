# Reproducing the experiments

Commands to rerun the main results from a fresh checkout. Each section points
to the owner's README for details. Run everything from the repository root.
Heavy runs go through Slurm on SciTech, not the login node.

## 0. Code and environment

```bash
git clone https://github.com/Palee222/HPC.git && cd HPC
git checkout <release tag>               # see ROLE5/release/MANIFEST.json
python3 ROLE5/release.py check ROLE5/release/MANIFEST.json   # every file matches the release
```

| What | Version | File |
|---|---|---|
| Cluster modules (C programs) | `OpenMPI/4.1.5-GCC-12.3.0` (GCC 12.3.0), `SciPy-bundle/2023.07-gfbf-2023a` (Python 3.11.3, numpy 1.25.1), `SLURM_MPI_TYPE=pmix`, `OMPI_MCA_pml=ob1`, `OMPI_MCA_btl=self,vader,tcp` | `env/modules.sh` |
| Cluster modules (GNN) | `OpenMPI/4.1.6-GCC-13.2.0` + Apptainer image (Python 3.11, torch 2.10.0+cu128, mpi4py 4.1.2, numpy 2.2.6) | `role4_GNN_Training/container/training.def` |
| Python packages | numpy 2.2.6, pytest 8.3.5, matplotlib 3.10.8 (+ torch 2.10.0 CPU for the model check) | `env/requirements*.txt` |
| Compiler flags | `-O2 -std=c11 -Wall -Wextra -Wpedantic`, OpenMP `-fopenmp`; no `-ffast-math`, no `-march=native` | `src/reference/Makefile`, `ROLE3/Makefile` |
| Local / CI | Ubuntu 24.04, GCC 13.3, Open MPI 4.1.6, Python 3.12 | `env/Dockerfile`, `.github/workflows/role5.yml` |

```bash
source env/modules.sh                    # on SciTech
python3 -m pip install -r env/requirements.txt
make                                     # graphfeat, openmp_graphfeat, mpi_graphfeat
make test                                # expect: passed: 11 failed: 0, and all pytest tests passing
```

## 1. Data (Role 1, [`data/README.md`](data/README.md))

The dataset is not in the repository. Get the three CSVs from
[Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), or
from the PyTorch Geometric mirror (no login):

```bash
mkdir -p ~/elliptic_bitcoin_dataset && cd ~/elliptic_bitcoin_dataset
for f in features edgelist classes; do
    curl -fLO "https://data.pyg.org/datasets/elliptic/elliptic_txs_$f.csv.zip" && unzip -o "elliptic_txs_$f.csv.zip"
done
cd -
export ELLIPTIC_DATA_DIR=~/elliptic_bitcoin_dataset
python3 data/check_checksums.py          # must print CHECKSUM VALIDATION PASSED
python3 data/validate_data.py
python3 data/build_mapping.py
python3 data/split_data.py
```

Expected: 203,769 transactions, 234,355 edges, 49 time steps; 4,545 illicit,
42,019 licit, 157,205 unknown; splits train 1–34, validation 35–41, test 42–49.

## 2. Sequential baseline (Role 2, [`src/reference/README.md`](src/reference/README.md))

```bash
sbatch slurm/role2_reference.sbatch      # 1 core, 3 repetitions, byte-identical check
```

Output in `results/role2/job_<id>/`. The laptop reference has SHA-256
`464557e0…0aed` (`results/role2/elliptic_graph_features.sha256`). Another
compiler may change the last bits of PageRank; `tests/compare.py` decides parity
(on SciTech and other Linux GCC builds the hash is `567d92a7…`, max PageRank difference 6.0e-14, see
`results/role5/elliptic_reference_platforms.txt`).

## 3. OpenMP / MPI / hybrid scaling (Role 3, [`ROLE3/README.md`](ROLE3/README.md))

```bash
mkdir -p results/role3
sbatch --export=ALL,DATA_DIR=data,MPI_MODULE=OpenMPI/4.1.5-GCC-12.3.0 ROLE3/role3_bench.sbatch
```

OpenMP 1/2/4/8/16 threads, MPI 1/2/4/8/16 ranks, hybrid 1×1…8×2, three
repetitions each, every run parity-checked against the reference. Output in
`results/role3/bench_<time>/` (`environment.txt`, raw logs, `measurements.csv`,
`scaling.csv`, `speedup.svg`, `efficiency.svg`).

## 4. End-to-end pipeline and multi-node run (Role 5, [`ROLE5/README.md`](ROLE5/README.md))

```bash
sbatch --export=ALL,ELLIPTIC_DATA_DIR=$ELLIPTIC_DATA_DIR slurm/role5_pipeline.sbatch   # 1 node, 4 ranks x 4 threads
sbatch slurm/role5_pipeline_2nodes.sbatch                                            # 2 nodes x 2 ranks x 4 threads
sbatch slurm/role5_smoke.sbatch                                                      # synthetic, no data needed
```

Each run writes `results/role5/job_<id>_<mode>/` with `environment.txt`
(command, compiler, flags, modules, Slurm resources, MPI settings, input
hashes), the check results, `parity.txt`, the model tensor
`graph_features.npy` and `manifest.json`. Check a run with
`python3 ROLE5/release.py check results/role5/<run>/manifest.json`.

Without Slurm (laptop or container):

```bash
bash ROLE5/pipeline.sh --raw "$ELLIPTIC_DATA_DIR" --elliptic --mode openmp --threads 8
bash ROLE5/smoke_test.sh
```

## 5. GNN training (Role 4, [`role4_GNN_Training/README.md`](role4_GNN_Training/README.md))

```bash
module load OpenMPI/4.1.6-GCC-13.2.0
export SLURM_MPI_TYPE=pmix
export APPTAINER_IMAGE="$PWD/role4_GNN_Training/training.sif"
# multi-node layouts (1+1, 2+1): the cluster admin's MPI fix, passed into the job by sbatch
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
unset SMOKE OUTPUT
sbatch --partition=gpu --export=ALL,PROBE_ONLY=0 role4_GNN_Training/slurm/submit_1.sbatch
sbatch --partition=gpu --export=ALL,PROBE_ONLY=0 role4_GNN_Training/slurm/submit_2.sbatch
sbatch --partition=gpu --export=ALL,PROBE_ONLY=0 role4_GNN_Training/slurm/submit_1plus1.sbatch
```

Seed 42, Role 1 split. Outputs in `role4_GNN_Training/runs/<layout>_job_<id>/`
(`metrics.json`, `epochs.json`, `train.log`, `environment.txt`, `best.pt`).
The augmented run reads the tensor from step 4; see the Role 4 README for how
it is passed in.

## 6. Evidence and figures (Role 6, `ROLE6/README.md`)

```bash
python3 -m pip install matplotlib==3.10.8
python3 ROLE6/evidence.py --out results/role6/audit.json
python3 ROLE6/figures.py results/role6/audit.json results/role6/figures
bash ROLE6/smoke_test.sh
```

## What is recorded for each run

| Item | Where |
|---|---|
| Git commit, dirty flag, release tag | `environment.txt` of each run, `ROLE5/release/MANIFEST.json` |
| Compiler, flags, modules, MPI version and MCA settings | `environment.txt` (Roles 2, 3, 5), `env/modules.sh` |
| Python and package versions | `env/requirements*.txt`, Role 4's `environment.txt` and image hash |
| Random seeds | `tests/gen_graph.py --seed`, `ROLE5/smoke_test.sh` (`SEED`, default 42), Role 4 `--seed` (42) |
| Slurm resources and job ID | `#SBATCH` lines, `environment.txt`, `scontrol show job` in Role 4's `environment.txt` |
| Input data | SHA-256 of raw CSVs (`data/checksums.json`) and of generated inputs (`environment.txt`, `manifest.json`) |
| Exact command | `command:` line in Role 5's `environment.txt`, job scripts for the others |
| Thread placement | `OMP_NUM_THREADS`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores` (`ROLE5/launch.sh`, `ROLE3/run_benchmarks.sh`) |

Slurm may report a job as COMPLETED when a step failed. Check the steps with
`sacct -j <jobid> --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS`.
