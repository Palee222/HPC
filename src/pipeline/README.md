# Interfaces and reproducible pipeline

Owner: Owen. This folder connects the other roles' work: it builds the C
programs, checks every handoff between roles, turns the feature CSV into the
tensor the GNN reads, and records what was run so Role 6 can audit it. It does
not change any data policy, feature definition, parallel algorithm or model
setting. Where something needs to change, it is listed under
[open points](#open-points-for-other-owners) for the owner to decide.

## Quick start

From the repository root, on Linux (or in the container below):

```bash
make                         # graphfeat + openmp_graphfeat (+ mpi_graphfeat if mpicc exists)
make test                    # Role 2 suite, Role 1 evaluation tests, Role 5 tests
bash src/pipeline/smoke_test.sh     # end-to-end run on a synthetic graph, about 10 s
```

With the real dataset (download it as in the main README first):

```bash
export ELLIPTIC_DATA_DIR=/path/to/elliptic_bitcoin_dataset
bash src/pipeline/pipeline.sh --raw "$ELLIPTIC_DATA_DIR" --elliptic --mode openmp --threads 8
```

The model tensor ends up in `results/pipeline/run_<time>_openmp/graph_features.npy`.

On macOS the OpenMP build needs Homebrew `libomp`; pass the same flags as
[`src/parallel/README.md`](../parallel/README.md), e.g.
`make OMPFLAGS="-Xpreprocessor -fopenmp -isystem $(brew --prefix libomp)/include" OMPLIBS="-L$(brew --prefix libomp)/lib -lomp"`.

## What the pipeline does

`src/pipeline/pipeline.sh` runs these steps in order and stops at the first failure.
Everything goes to `OUT/pipeline.log`.

| Step | Program | Owner of the logic |
|---|---|---|
| 1. checksums, validation, ID mapping, splits (only with `--raw`) | `data/*.py` | Role 1 |
| 2. build | `make` → Role 2 and Role 3 Makefiles | Roles 2, 3 |
| 3. data contract check | `src/pipeline/validate.py data` | Role 5 |
| 4. reference features | `src/reference/graphfeat` | Role 2 |
| 5. OpenMP or MPI features + parity against step 4 | `src/pipeline/launch.sh`, `src/parallel/*`, `tests/compare.py` | Roles 3, 2 |
| 6. feature contract check | `src/pipeline/validate.py features` | Role 5 |
| 7. CSV → model tensor, then tensor check | `src/pipeline/adapter.py`, `src/pipeline/validate.py tensor` | Role 5 |
| 8. run manifest | `src/pipeline/release.py run` | Role 5 |

`--mode reference|openmp|mpi` picks which program's output goes to the model.
The reference always runs as well, and a parallel output is only used after it
passes `tests/compare.py` (exact integers, PageRank within 1e-9).

Output folder (`--out`, default `results/pipeline/run_<utc>_<mode>/`):

```
environment.txt         date, host, commit, compilers, MPI, Python, ranks/threads, input hashes
check_data.json         Role 1 contract results
reference.csv/.meta.json
features.csv/.meta.json OpenMP/MPI output (parallel modes only)
parity.txt              tests/compare.py result
check_features.json     Role 2 contract results
graph_features.npy/.json model tensor and its sidecar
check_tensor.json
reference_sha256.txt    with --elliptic: reference vs results/reference/elliptic_graph_features.sha256
manifest.json           hashes of all of the above + status
pipeline.log
```

## Interface checks

`src/pipeline/validate.py` prints one PASS/FAIL line per check and exits 1 if any
check fails. `--json FILE` saves the same results.

**Role 1 data** (`validate.py data --data data [--elliptic] [--raw DIR]`):
the five generated files exist with the headers from `data/manifest.json`;
mapping rows are node_id 0..N-1 in order (Role 4's loader relies on this) with
unique transaction IDs; one valid label per node; every edge endpoint
resolves; no edge crosses a time step; no self-loops or duplicate edges; every
node is in the split that its time step gives under `manifest.json`; masks are
disjoint, only on labeled nodes, and match the split. `--elliptic` also checks
203,769 nodes, 234,355 edges and the per-step label counts in
`data/time_distribution.txt`. `--raw` checks the raw files against
`data/checksums.json`.

**Role 2 features** (`validate.py features FILE --mapping ...`): exact header
from `docs/feature_spec.md` 5.1; `\n` line endings; one row per node and row
*i* is node_id *i*; `time_step` agrees with Role 1's mapping (catches a file
aligned to the wrong ID order); integer columns are integers; no NaN/Inf;
relations that follow from the definitions hold (total = in + out,
undirected ≤ total, two-hop ≥ degree, clustering in [0, 1], component ≥ 1);
PageRank mean is 1 in every step (spec 3.1); optional metadata version and
`--sha256` file.

**Model tensor** (`validate.py tensor FILE.npy [--csv FILE] [--mapping FILE]`):
hash matches the sidecar, shape/dtype/columns as recorded, all finite, every
value equal to the CSV in the same row order, and the mapping the model uses
has the sha256 recorded when the tensor was made.

The smoke test feeds deliberately broken files to these checks (swapped rows,
a NaN, missing rows, a tampered tensor, an edge from step 1 to step 49) and
fails if any of them is accepted. `tests/test_pipeline.py` covers the same and
more with pytest.

## For Role 4: the model tensor

`src/pipeline/adapter.py` writes `graph_features.npy`: float64, shape (N, 11), row
*i* = node_id *i*, columns in the spec's order without `node_id` and
`time_step`. float64 keeps every integer and every `%.17g` value exactly, and
the adapter reads the file back to confirm it. Values are **not** scaled.
Under Role 1's policy scaling is fitted on the training period, which is
the model's job, the same way `train.py` already handles the 165 original
features.

```python
sys.path.insert(0, "src/pipeline")
from adapter import load_graph_features

g = load_graph_features("results/pipeline/run_.../graph_features.npy", n_nodes=len(x),
                        mapping="data/transaction_mapping.csv")
# refuses the file if its hash, shape or row count does not match the sidecar,
# or if the mapping's sha256 differs from the one the tensor was built from
```

`src/pipeline/model_smoke.py` shows that this works with the current
`src/graph_ml/train.py`: it calls Role 4's own `read_data`,
appends the 11 columns (165 → 176 inputs), and runs one forward/backward
step of Role 4's `GCN` on CPU for both widths. It does not edit `train.py`.

**The augmented run that is already queued:** please check the feature file
it used against the contract, so the result can be traced:

```bash
python3 src/pipeline/validate.py features PATH/TO/graph_features.csv \
    --mapping data/transaction_mapping.csv --elliptic \
    --sha256 results/reference/elliptic_graph_features.sha256
```

If it was a different file or row order, the checks say where.

## For Role 6: evidence

- **One run**: `python3 src/pipeline/release.py check results/pipeline/<run>/manifest.json`
  re-hashes every output of that run and checks its status.
- **Release**: `python3 src/pipeline/release.py check src/pipeline/release/MANIFEST.json`
  re-hashes every tracked file listed in the release manifest plus the
  clean-run log. Exit code 1 on any missing or changed file. The manifest
  describes one snapshot (`generated_from_commit`, and the release tag once it
  exists), so run it on that commit: after later commits it reports the files
  that changed, and Role 5 regenerates it for the next tag.
- **Committed runs** (`results/pipeline/scitech_20261213/job_*/manifest.json`,
  `clean_run_*/…/manifest.json`): the same `check` command verifies every
  committed file of the run. The CSV and `.npy` outputs are not in Git, so
  they are listed as "not in the repository" rather than failing.
- **Clean run**: `results/pipeline/clean_run_<commit>/clean_run.log` is a full
  run from a fresh `git clone` (build, all tests, smoke test with OpenMP and
  MPI, negative checks, model step) in the container below.

`src/analysis/evidence.py` currently marks Role 5 as pending. The release check
above is the command for that entry; how the audit uses it is Role 6's call.

## Environment

| What | Pin | Where |
|---|---|---|
| Python packages | numpy 2.2.6, pytest 8.3.5, matplotlib 3.10.8; torch 2.10.0 (CPU) for the model step | `env/requirements*.txt` |
| Local/CI build | Ubuntu 24.04, GCC 13, Open MPI 4.1.6, Python 3.12 | `env/Dockerfile` |
| Cluster (C programs) | `OpenMPI/4.1.5-GCC-12.3.0` (GCC 12.3.0), `SciPy-bundle/2023.07-gfbf-2023a` (Python 3.11.3, numpy 1.25.1), `SLURM_MPI_TYPE=pmix`, admin's `OMPI_MCA_*` fix | `env/modules.sh` |
| GNN training | Role 4's Apptainer image (Python 3.11, torch 2.10.0+cu128, mpi4py 4.1.2) | `env/graph_ml/` |

numpy and torch match Role 4's image. The cluster toolchain is the one in the
course's Slurm example and uses the same GCC 12.3.0 that Roles 2 and 3 load.
Role 4's GNN jobs keep `OpenMPI/4.1.6-GCC-13.2.0` to match their container.
Ubuntu 24.04 is also what Role 6 used for the independent runs.

Clean run in the container (only committed files are used):

```bash
docker build -t hpc-pipeline env
docker run --rm -v "$PWD:/src:ro" -v "$PWD/results/pipeline:/out" hpc-pipeline \
    bash /src/src/pipeline/clean_run.sh /src /out
```

GitHub Actions (`.github/workflows/pipeline.yml`) runs `make`, `make test` and
the smoke test on every push to `main` and on pull requests that touch the
pipeline's inputs.

## Cluster

```bash
source env/modules.sh
sbatch slurm/smoke.sbatch                    # synthetic, 2 ranks x 2 threads
sbatch --export=ALL,ELLIPTIC_DATA_DIR=/path/to/elliptic_bitcoin_dataset \
    slurm/pipeline.sbatch                    # Elliptic, 1 node, 4 ranks x 4 threads
sbatch slurm/pipeline_2nodes.sbatch          # MPI ranks on 2 nodes
```

The `.sbatch` files only hold resources; `slurm/run_pipeline.sh` reads
ranks and threads back from Slurm, so changing `--ntasks` or
`--cpus-per-task` at submit time is enough. `MODE=openmp` runs one process
with all the CPUs instead. Results go to `results/pipeline/job_<id>_<mode>/`.

`modules.sh` also sets the cluster admin's fix for segfaults in multi-node
MPI jobs (`OMPI_MCA_pml=ob1`, `OMPI_MCA_btl=self,vader,tcp`), which has to be
in place before `srun`. Slurm can report a job as COMPLETED when one step
failed, so check the steps too:
`sacct -j JOBID --format=JobID,JobName,State,ExitCode`. The Role 5 jobs run
under `set -euo pipefail`, so a failed step fails the job.

`src/pipeline/launch.sh RANKS THREADS PROGRAM ARGS...` is the launcher the pipeline
uses: `srun` with one task per rank and cores bound inside Slurm, `mpiexec`
outside it, and the same `OMP_*` placement as `src/parallel/run_benchmarks.sh`. It
assumes Open MPI (`mpiexec -x`). Benchmarking stays in `src/parallel/`; these jobs
check that the launch works and produce the feature tensor.

## Open points for other owners

Proposed, not changed:

1. **Toolchain (Roles 2, 3, 4).** The C programs use
   `OpenMPI/4.1.5-GCC-12.3.0` (course example, same GCC 12.3.0 as
   `slurm/reference.sbatch` and `slurm/benchmark.sbatch`). Role 3's job
   takes `MPI_MODULE` from the caller, so it should be given this module and
   not a GCC 13 one, which would swap the compiler under it. Role 4 stays on
   `OpenMPI/4.1.6-GCC-13.2.0` for its container. Both exist on SciTech
   (`module avail` on rust, EESSI 2023.06 stack).
2. **Feature input in `train.py` (Role 4).** There is no option to read the
   graph features yet. A small `--graph-features PATH` that calls
   `load_graph_features` and appends the columns to `x` *before* the
   train-period mean/std are fitted would keep scaling under the same policy
   for all 176 inputs. Role 4 decides the treatment (for example whether
   heavy-tailed counts get a log first).
3. **Recorded reference checksum (Role 2).** Checked on the real data
   ([`results/pipeline/elliptic_reference_platforms.txt`](../../results/pipeline/elliptic_reference_platforms.txt)):
   on an Apple Silicon Mac `graphfeat` reproduces the recorded `464557e0…`
   exactly. GCC on Linux (12.3 on SciTech, 13.3 in the container) gives
   `567d92a7…`; only `pagerank` differs, by at most 6.0e-14, so parity holds. Recording one checksum per platform, or
   treating `tests/compare.py` as the check, would avoid confusion on SciTech.
4. **`data/split_data.py` (Role 1)** checks for exactly 203,769 rows, so the
   smoke test writes Role 1's output format directly instead of calling it.
   That is fine for Elliptic; it only matters for synthetic data.

## Results on the real dataset

Full Elliptic run in the container from a fresh clone
([`results/pipeline/clean_run_b88a1fe1ca5c/`](../../results/pipeline/clean_run_b88a1fe1ca5c/clean_run.log)):
raw checksums and Role 1's validation pass; all data, feature and tensor
checks pass (203,769 nodes, 234,355 edges, 49 steps); OpenMP (8 threads) and
MPI (4 ranks × 2 threads) both match the reference with a PageRank difference
of 0; both give the same tensor (sha256 `07ea5e80…`); and Role 4's loader and
GCN take the 176-wide input (labeled train/val/test 29,894 / 7,829 / 8,841).

### On SciTech (13 Dec 2026)

Logs, `sacct` output and run manifests are in
[`results/pipeline/scitech_20261213/`](../../results/pipeline/scitech_20261213/sacct.txt).
Built with GCC 12.3.0 and Open MPI 4.1.5 from `env/modules.sh`, with the
admin's `OMPI_MCA_*` settings.

| Job | Resources | Result |
|---|---|---|
| 45232 `role5_smoke.sbatch` | 1 node, 2 ranks × 2 threads | smoke test passed: OpenMP and MPI parity exact, all negative checks rejected (model step skipped, no torch on the host Python) |
| 45233 `role5_pipeline.sbatch` | 1 node (fortran), 4 ranks × 4 threads | Role 1 scripts + checksums pass on the cluster; 52 checks pass; MPI parity exact; 37 s total |
| 45234 `role5_pipeline_2nodes.sbatch` | 2 nodes (fortran, haskell), 2 ranks/node × 4 threads | MPI across nodes, parity exact, all checks pass; graph broadcast 0.128 s, result gather 0.038 s |

All job steps are COMPLETED in `sacct`. The model tensor has the same sha256
(`07ea5e80…`) on SciTech (1 and 2 nodes) and in the container. The SciTech
reference output is `567d92a7…`, the same as GCC in the container, so on the
cluster that is the checksum to expect (see open point 3).

## Limitations

- The smoke test uses synthetic data with random labels. It shows that the
  pieces fit together. It says nothing about fraud detection.
- These runs check correctness and the launch paths. Timing them is not a
  benchmark: Role 3's `role3_bench.sbatch` owns the scaling numbers.
- The release tag is created after the merge to `main`, so it points at the
  merged commit (`release.py release` refuses a dirty tree).
