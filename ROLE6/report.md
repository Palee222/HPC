# Parallel financial fraud detection

## Research questions

Can parallel execution reduce graph feature computation time while preserving the sequential reference? Do engineered graph features improve illicit transaction detection?

## Data and methods

The [Role 1 manifest](../data/manifest.json) specifies 203,769 transactions, 234,355 edges and 49 time steps. Training covers steps 1–34, validation steps 35–41, and testing steps 42–49. The [saved distribution](../data/time_distribution.txt) reconciles to 36,824 test transactions, including 8,841 labeled transactions and 408 illicit positives. Unknown labels are excluded from supervised scoring. These counts were checked against the repository records. The external CSVs were unavailable for regeneration.

The [Role 2 reference](../src/reference/README.md) implements the shared [feature contract](../docs/feature_spec.md). Role 3 uses OpenMP for node-level parallelism. MPI assigns whole time steps to ranks and replicates the graph across ranks. Its scaling protocol compares each run against the reference before recording elapsed time. Speedup divides the one-core median for the same execution mode by the configuration median. Efficiency divides speedup by ranks times threads. The source and run-plan format are in the [Role 3 handoff](../ROLE3/README.md).

## Independent correctness runs

Role 6 used Ubuntu 24.04 under WSL2, GCC 13.3.0 and Python 3.12.3 with Roles 1–4 at `4c8f3d1be1e4d63d86488aba6bebdc561c3b7ac7`. The Role 1 evaluation unit tests passed 4 of 4. The sequential reference passed all 11 checks covering golden fixtures, metadata, Python-oracle parity, determinism and invalid input handling.

On the deterministic smoke graph with seed 42, seven time steps and 2,000 nodes, the reference and OpenMP configured for four threads agreed on all 2,000 rows. The maximum absolute PageRank difference was zero. Both output CSVs had SHA-256 `d4e10a1890b3ecd67c58da1c5bc7667a2c4e1673834c65459b9451ce0761397a`. The logs record the comparison conditions and inputs.

The [Role 2 laptop metadata](../results/role2/elliptic_laptop_run1.meta.json) reports 0.470916 s and 27.1 MiB for the full graph. The repository records the feature CSV's expected checksum. The full CSV was unavailable to verify. The independent checks cover fixtures and synthetic graphs. Full-dataset parity and MPI execution are outside those checks.

## Historical GNN measurements

Role 4 recorded three original-feature, four-layer GNN runs. The checker verified the [archive checksum and manifest](../role4_GNN_Training/evidence/SHA256SUMS), reconciled the CSV with each job's archived metrics JSON, and independently recomputed illicit precision, recall and F1 from the recorded confusion matrix. The epoch history corroborated the selected epoch and threshold for each run. Each job used seed 42.

| GPU layout | Slurm job | Epochs completed | Selected epoch | Illicit precision | Illicit recall | Illicit F1 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 35064 | 25 | 10 | 60.58% | 40.69% | 48.68% |
| 1+1 | 35065 | 44 | 29 | 65.53% | 37.75% | 47.90% |
| 2 | 35066 | 44 | 29 | 73.30% | 37.01% | 49.19% |

The figures `gnn_metrics.png` and `gnn_validation_f1.png` show the archived test metrics and validation curves. Diamonds in the validation figure mark the epochs used for test evaluation. The [Role 4 handoff](../role4_GNN_Training/README.md) documents differences in GPU models, sampling by world size, weighted-loss aggregation and epoch counts. These jobs provide a descriptive comparison at one seed. GPU scaling would require comparable workloads and hardware, and uncertainty would require repeated seeds. Role 6 checked the archived records and did not rerun training or establish the identity of the collected source snapshot with submission-time source.

## Outstanding evidence

- The Role 3 benchmark directory and its raw logs are unavailable in this checkout. CPU speedup and efficiency values remain pending. The smoke timings were collected for correctness testing.
- Role 5 integration is awaiting handoff. Assessing augmentation requires paired original-feature and augmented runs under the same split and comparable training settings.
- Full-dataset verification requires the original Elliptic inputs and a full reference and parallel comparison.

The [claims table](claims_to_evidence.csv) maps each result to its source and scope. The [reproduction guide](README.md) lists the commands and GitHub Actions artifact.
