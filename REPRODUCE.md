# Reproduce the Elliptic experiments

Use the extracted package root for all commands below. It contains the [archived application and evidence](https://github.com/Palee222/HPC/tree/d6d82ec2773ebf5741f0b48b9c2e81e569872cf1) arranged by purpose. Historical logs, source snapshots and manifests preserve their original paths.

## Audit without cluster time

Run `python3 docs/check_results.py` from the package root with Python 3.11+. The complete audit also needs Git history to check an earlier pipeline release at its recorded commit. In a committed clone containing both the new tree and that history, run these commands from the repository root. For a standalone ZIP, clone the archived project as shown below and place the extracted directory directly inside that clone. Run the audit from the extracted directory. The old release has 206 verified entries at its own revision. The current directory layout differs from that revision.

```bash
# Optional history setup for a standalone archive. Run next to the extracted folder.
git clone --config core.autocrlf=false https://github.com/Palee222/HPC.git HPC-history
git -C HPC-history checkout --detach d6d82ec2773ebf5741f0b48b9c2e81e569872cf1
# Place the extracted package inside HPC-history, then enter the package root.
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r env/requirements.txt
python3 src/analysis/evidence.py --out results/analysis/new_audit.json
python3 -m unittest src.analysis.test_evidence
python3 src/analysis/figures.py results/analysis/new_audit.json results/analysis/figures
```

## Compile the report

The final report uses LaTeX with PGFPlots. From the package root, run `tectonic docs/report/HPC_Final_Report_Required_Structure.tex` or use latexmk with a full TeX Live installation. The plot data are embedded. Section 7 documents the historical checkout. Use the paths below for this package. The [file map](docs/file_map.csv) lists every original submission path. The Python-generated report and preliminary EuroHPC notes in docs/archive are retained for reference only. See docs/analysis/demo.md for a short demonstration.

## SciTech CPU runs

Use the purpose-organized package on shared storage. Run from its root. The synthetic job needs no external data. It builds with GNU Make, GCC 12.3.0 and Open MPI 4.1.5. For a local Linux build use `make all` then `make test` with the dependencies in env/. Cluster settings come from env/modules.sh, including SciPy-bundle/2023.07-gfbf-2023a, Python 3.11.3, NumPy 1.25.1, PMIx and the ob1 self,vader,tcp transport. The C build uses -O2 -std=c11 -Wall -Wextra -Wpedantic -D_POSIX_C_SOURCE=200809L and -fopenmp on parallel targets.

```bash
source env/modules.sh
unset MODE SMOKE DATA_DIR OUT_DIR
sbatch --partition=cpu slurm/smoke.sbatch
```

Obtain the three original CSVs from [Elliptic on Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) or use the mirror below on a transfer host. Keep them directly under elliptic_bitcoin_dataset in the project root for both CPU and GPU jobs. If transferring from a workstation, copy that directory to the SciTech checkout. Do not commit the CSVs.

```bash
mkdir -p elliptic_bitcoin_dataset
(
  set -e
  cd elliptic_bitcoin_dataset
  for f in features edgelist classes; do
    curl -fLO "https://data.pyg.org/datasets/elliptic/elliptic_txs_$f.csv.zip"
    unzip -n "elliptic_txs_$f.csv.zip"
  done
)
```

Run the following on SciTech. Use one job at a time in this checkout because builds and generated inputs share paths. The first job checks data/checksums.json, generates data/, runs the reference and 4 x 4 hybrid extractor and checks parity. The second uses two nodes at 2 ranks per node. The third runs the 15 configurations three times. Wait for COMPLETED and exit 0:0 at each step. Stop on failure and inspect the corresponding Slurm output.

```bash
source env/modules.sh
export ELLIPTIC_DATA_DIR="$PWD/elliptic_bitcoin_dataset"
unset MODE SMOKE DATA_DIR OUT_DIR
sbatch --wait --partition=cpu slurm/pipeline.sbatch &&
sbatch --wait --partition=cpu slurm/pipeline_2nodes.sbatch &&
sbatch --wait --partition=cpu --export=ALL,DATA_DIR=data,REPEATS=3 slurm/benchmark.sbatch
sacct -X -u "$USER" --format=JobID,JobName,State,ExitCode,Elapsed,NNodes,NCPUS
```

Inspect results/pipeline/job_*_mpi/parity.txt, reference.meta.json and features.meta.json. For new runs, check each manifest with `python3 src/pipeline/release.py check PATH_TO_MANIFEST` while large outputs are present. Compare results/parallel/bench_*/measurements.csv and scaling.csv with the archived bench_20261213_121657. Expect 45 parity passes. For additional sequential repeats submit `sbatch --partition=cpu slurm/reference.sbatch`. CPU requests and timeouts are in each script. Record git rev-parse HEAD, git status, module list, scontrol show job and sacct, and keep the build transcript and executable hashes.

## SciTech GPU runs

Start in a fresh login shell in the same project after CPU jobs finish. Keep the CPU module stack separate. Use the existing verified SIF or build once on an approved network-enabled build host with Apptainer 1.5.4. The Python 3.11 Bookworm recipe installs Open MPI 4.1.6, mpi4py 4.1.2, NumPy 2.2.6 and Torch 2.10.0+cu128. A rebuild may differ from the archived image. Preserve its SHA-256.

```bash
export APPTAINER_IMAGE="$PWD/env/graph_ml/training.sif"
# Build host only, when the image is absent
test -f "$APPTAINER_IMAGE" || apptainer build --ignore-fakeroot-command "$APPTAINER_IMAGE" env/graph_ml/training.def
sha256sum "$APPTAINER_IMAGE"
```

For the paired run use the Role 4 NPZ built from the sequential reference. The Role 5 NPY is a separate supported input. The first job uses one CPU. The second uses one GPU, four CPUs and 32 GiB. Keep smoke and probe-only modes disabled for scored results.

```bash
export APPTAINER_IMAGE="$PWD/env/graph_ml/training.sif"
unset SMOKE OUTPUT STRUCTURAL_TENSOR PROBE_ONLY PYTHON_MODULE CUDA_MODULE MPI_MODULE
export GCC_MODULE=GCC/12.3.0
sbatch --wait --partition=cpu slurm/graph_ml/prepare_features.sbatch
```

After successful preparation, run the following.

```bash
module load OpenMPI/4.1.6-GCC-13.2.0
export SLURM_MPI_TYPE=pmix OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
export SPLIT_POLICY=role1 GLOBAL_BATCH=384 EPOCHS=100 PATIENCE=15 SEED=42
sbatch --partition=gpu --export=ALL,PROBE_ONLY=0 slurm/graph_ml/submit_ablation_1.sbatch
```

Compare both metrics.json files in results/graph_ml/new_runs/ablation_1_job_*/ against results/graph_ml/ablation_45170/results.csv. Check the same 8,841 labeled test rows and 408 positives. Numerical differences are possible. Historical snapshots and hashes are under results/graph_ml/. Optional original-feature layout checks, subject to quota, use the same GPU shell and `sbatch --partition=gpu --export=ALL,PROBE_ONLY=0 slurm/graph_ml/submit_1.sbatch`. Replace submit_1 with submit_2 or submit_1plus1 for two GPUs on one or two nodes.
