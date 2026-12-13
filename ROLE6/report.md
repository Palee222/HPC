# Parallel financial fraud detection

## Research questions

Can parallel execution reduce graph feature computation time while preserving the sequential reference? Do engineered graph features improve illicit transaction detection?

## Data and methods

On 13 December 2026 Role 6 downloaded the three Elliptic CSVs from the [public mirror documented in the reproduction guide](../REPRODUCE.md) and verified all three against [Role 1's SHA-256 declarations](../data/checksums.json). The pipeline validated 203,769 transactions, 234,355 edges, and 49 time steps. It found 4,545 illicit, 42,019 licit, and 157,205 unknown labels, with zero cross-time edges. It regenerated the mapping and chronological splits and matched every per-step label count in the [saved distribution](../data/time_distribution.txt). Unknown labels are excluded from supervised scoring.

| Split | Time steps | Transactions | Labeled transactions |
|---|---:|---:|---:|
| Train | 1–34 | 136,265 | 29,894 |
| Validation | 35–41 | 30,680 | 7,829 |
| Test | 42–49 | 36,824 | 8,841 |

The [Role 2 reference](../src/reference/README.md) implements the shared [feature contract](../docs/feature_spec.md). Role 3 uses OpenMP for node-level parallelism. MPI assigns whole time steps to ranks and replicates the graph across ranks. Its scaling protocol compares each run against the reference before recording elapsed time. Speedup divides the one-core median for the same execution mode by the configuration median. Efficiency divides speedup by ranks times threads. The source and run-plan format are in the [Role 3 handoff](../ROLE3/README.md).

## Independent correctness runs

Role 6 ran the full Elliptic pipeline from a clean checkout of `26b309d2163aa038147c39c34580aa2821a3afc4`, which integrates `main` at `08249f9e63d5c56c1c3881c52bc135a345fd5786`. The environment was Ubuntu 24.04 under WSL2 (x86-64), GCC 13.3.0, Python 3.12.3, and NumPy 2.2.6. OpenMP recorded eight threads with core placement, close binding and dynamic adjustment disabled. [Environment and command](evidence/elliptic_openmp_20261213/environment.txt) · [Pipeline log](evidence/elliptic_openmp_20261213/pipeline.log)

- **Full-dataset parity.** All 203,769 rows matched the fresh sequential reference. The maximum absolute PageRank difference was zero. Both output CSVs had SHA-256 `567d92a7770c61208fec46cef70c2b296ccca1775686e44ce490ac273959855f`. [Independent comparison](evidence/elliptic_openmp_20261213/independent-parity.txt) · [Output hashes](evidence/elliptic_openmp_20261213/output-sha256.txt)
- **Pipeline contracts.** All 52 checks passed (28 data, 15 feature, 9 tensor). The output tensor had shape `(203769, 11)`, dtype `float64`, and all values matched the feature CSV in node-ID order. Its SHA-256 was `07ea5e80bb2f8ca01f2f4b3aabee55563114064ee9d93557621e68097514ef77`. The full local run manifest verified all 12 entries before the large outputs were kept outside Git. [Run manifest](evidence/elliptic_openmp_20261213/manifest.json) · [Manifest check](evidence/elliptic_openmp_20261213/run-manifest-check.log)
- **Regression tests.** The sequential reference passed all 11 checks covering golden fixtures, metadata, Python-oracle parity, determinism and invalid input handling. The Role 1 and Role 5 unit suites passed all 22 tests combined. The four-thread synthetic OpenMP run at seed 42 matched all 2,000 rows with zero PageRank difference and byte-identical feature CSVs. All five Role 6 release-audit tests and the missing-provenance check passed.

The independent Linux reference hash matched the [historical Linux GCC hash](../results/role5/elliptic_reference_platforms.txt). Role 2's historical laptop record reports 0.470916 s and 27.1 MiB and lists the Apple Clang reference hash `464557e0…0aed`. Role 5's recorded cross-platform comparison found a maximum PageRank difference of `6.040e-14`, within the project tolerance of `1e-9`. The independent OpenMP comparison used the reference generated in the same WSL run. [Role 2 laptop metadata](../results/role2/elliptic_laptop_run1.meta.json) · [Independent platform check](evidence/elliptic_openmp_20261213/reference_sha256.txt)

## Historical Role 5 integration evidence

The Role 5 release checker verified all 206 entries for `role5-rc1` at the reproduction revision and at its declared source snapshot `791fe0bf129ae27f24a80ae860dceeb2c29830b5`. After `main` advanced to `a01e6f6`, the direct check found four updated Role 4 files and matched 202 of 206. The audit preserves that direct result separately from the passing snapshot verification. Four historical full-dataset run manifests passed checks of their nine committed outputs each. Each records 203,769 parity rows, zero PageRank difference, and the same tensor hash reproduced by Role 6. The two large feature CSVs and the tensor are represented by recorded hashes in those historical manifests. [Release manifest](../ROLE5/release/MANIFEST.json) · [Release check](evidence/elliptic_openmp_20261213/release-check.log)

| Role 5 record | Configuration | Recorded parity |
|---|---|---|
| [Fresh-clone container OpenMP](../results/role5/clean_run_b88a1fe1ca5c/elliptic_openmp/manifest.json) | 8 threads | Exact |
| [Fresh-clone container MPI](../results/role5/clean_run_b88a1fe1ca5c/elliptic_mpi/manifest.json) | 4 ranks × 2 threads | Exact |
| [SciTech job 45233](../results/role5/scitech_20261213/job_45233_mpi/manifest.json) | 1 node, 4 ranks × 4 threads | Exact |
| [SciTech job 45234](../results/role5/scitech_20261213/job_45234_mpi/manifest.json) | 2 nodes, 2 ranks per node × 4 threads | Exact |

Role 5's [clean-run log](../results/role5/clean_run_b88a1fe1ca5c/clean_run.log) also records a CPU forward/backward compatibility check with 165 original inputs and with 176 inputs after adding the 11 graph features. The independent Role 6 run verified the tensor handoff through CSV-to-tensor validation. Independent MPI execution and model training were outside that run.

## Historical GNN measurements

Role 4 recorded three original-feature, four-layer GNN runs. The checker verified the [archive checksum and manifest](../role4_GNN_Training/evidence/SHA256SUMS), reconciled the CSV with each job's archived metrics JSON, and independently recomputed illicit precision, recall and F1 from the recorded confusion matrix. The epoch history corroborated the selected epoch and threshold for each run. Each job used seed 42.

| GPU layout | Slurm job | Epochs completed | Selected epoch | Illicit precision | Illicit recall | Illicit F1 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 35064 | 25 | 10 | 60.58% | 40.69% | 48.68% |
| 1+1 | 35065 | 44 | 29 | 65.53% | 37.75% | 47.90% |
| 2 | 35066 | 44 | 29 | 73.30% | 37.01% | 49.19% |

The figures `gnn_metrics.png` and `gnn_validation_f1.png` show the archived test metrics and validation curves. Diamonds in the validation figure mark the epochs used for test evaluation. The [Role 4 handoff](../role4_GNN_Training/README.md) documents differences in GPU models, sampling by world size, weighted-loss aggregation and epoch counts. These jobs provide a descriptive comparison at one seed. GPU scaling would require comparable workloads and hardware, and uncertainty would require repeated seeds. The identity of the collected source snapshot with submission-time source remains unverified.

## Outstanding experiments

- CPU scaling awaits Role 3's repeated cluster benchmarks and their raw logs. Role 5's historical integration runs and Role 6's full-dataset run establish parity and pipeline correctness.
- Augmented GNN performance remains pending Role 6 assessment. Role 4 added a single-seed paired artifact in the later `main` update. The original-feature figures retain their original scope, and repeated matched runs are needed to assess the effect across seeds. [Role 4 paired experiment](../role4_GNN_Training/evidence/ablation_45170/README.md)

The [claims table](claims_to_evidence.csv) maps each result to its source and scope. The [reproduction guide](README.md) lists the commands and GitHub Actions artifact.
