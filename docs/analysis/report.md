# Parallel financial fraud detection

## Research questions

1. How much does parallel execution reduce graph feature computation time while preserving the sequential feature contract?
2. How do engineered graph features change illicit transaction detection in the recorded paired GNN experiment?

## Data and evaluation

The original Elliptic graph contains 203,769 transactions and 234,355 edges across 49 time steps. Role 6 downloaded the three raw CSVs from the public mirror and verified them against Role 1's SHA-256 declarations. The independent pipeline regenerated the canonical IDs, within-step edges, supervised masks, and chronological splits. It validated 4,545 illicit, 42,019 licit, and 157,205 unknown labels. Unknown labels are excluded from supervised scoring. Illicit is the positive class. [Role 1 manifest](../../data/manifest.json) · [Raw input checksums](../../results/analysis/evidence/elliptic_openmp_20261213/input-sha256.txt) · [Independent data validation](../../results/analysis/evidence/elliptic_openmp_20261213/check_data.json)

| Split | Time steps | Transactions | Labeled |
|---|---:|---:|---:|
| Train | 1–34 | 136,265 | 29,894 |
| Validation | 35–41 | 30,680 | 7,829 |
| Test | 42–49 | 36,824 | 8,841 |

The sequential C implementation defines the reference for 11 structural features, including degree statistics, two-hop reach, triangles, components, and PageRank. The comparison requires exact graph IDs, integer features and the specified exact float columns, with a PageRank absolute tolerance of `1e-9`. OpenMP parallelizes work over nodes. MPI uses whole time steps as units of work and replicates the graph across ranks. Hybrid execution adds OpenMP threads within each MPI rank. [Feature contract](../feature_spec.md) · [Parity comparator](../../tests/compare.py) · [Role 3 implementation guide](../../src/parallel/README.md)

## Role 3 CPU scaling on SciTech

### Method and verification

Laura's historical results are from Slurm job **45267** on `fortran`, an x86-64 AMD EPYC 9755 host. The recorded toolchain is GCC 12.3.0 and OpenRTE 4.1.5. The build transcript records `-O2 -std=c11 -Wall -Wextra -Wpedantic` and `-fopenmp` for parallel targets. The environment records core placement, close binding and oversubscription disabled. The checked-in job template requests one node and 16 CPU tasks. The handoff has no scheduler accounting or allocation dump to independently confirm the reservation, and it records neither the submission-time Git commit nor binary hashes. [Environment](../../results/parallel/bench_20261213_121657/environment.txt) · [Slurm transcript](../../results/parallel/bench_20261213_121657/slurm-role3-45267.out) · [Job template](../../slurm/benchmark.sbatch)

The bundle contains 15 configurations with three repetitions each, for **45 accepted runs**. Its mapping and edge hashes match the independently regenerated Elliptic inputs. Every raw run log records parity across **203,769 rows** with zero PageRank difference, and the Slurm transcript contains all 45 completion markers. Role 6 reconciled the raw metadata with every total and stage timing in the measurement table, then recalculated the medians, speedups and efficiencies. All 15 rows match Laura's scaling CSV to its nine-decimal precision. The benchmark feature CSVs, binaries and reference CSV were absent from the handoff, so historical parity was verified from the logs. [Run plan](../../results/parallel/bench_20261213_121657/configurations.csv) · [Measurements](../../results/parallel/bench_20261213_121657/measurements.csv) · [Raw logs and metadata](../../results/parallel/bench_20261213_121657/raw) · [Role 3 scaling table](../../results/parallel/bench_20261213_121657/scaling.csv)

Runtime is the median of the three end-to-end feature program totals, including graph setup and CSV output. Speedup is the same mode's one-CPU median divided by the target median. Efficiency is speedup divided by CPU count, where CPU count is ranks times threads. MPI uses one thread per rank. Hybrid uses two per rank beyond its one-CPU baseline. Compare absolute times across modes because each speedup has its own baseline.

| CPUs | OpenMP median (s) | OpenMP speedup | OpenMP efficiency | MPI median (s) | MPI speedup | MPI efficiency | Hybrid median (s) | Hybrid speedup | Hybrid efficiency |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.586745 | 1.000× | 100.00% | 0.412499 | 1.000× | 100.00% | 0.431580 | 1.000× | 100.00% |
| 2 | 0.497435 | 1.180× | 58.98% | 0.407566 | 1.012× | 50.61% | 0.425416 | 1.014× | 50.72% |
| 4 | 0.399947 | 1.467× | 36.68% | 0.387766 | 1.064× | 26.59% | 0.351473 | 1.228× | 30.70% |
| 8 | 0.367722 | 1.596× | 19.95% | 0.348976 | 1.182× | 14.78% | 0.331407 | 1.302× | 16.28% |
| 16 | 0.369956 | 1.586× | 9.91% | 0.330928 | 1.246× | 7.79% | 0.279883 | 1.542× | 9.64% |

[Median runtime and repetition ranges](../../results/figures/cpu_bench_20261213_121657_median_seconds.png) · [Speedup](../../results/figures/cpu_bench_20261213_121657_speedup.png) · [Parallel efficiency](../../results/figures/cpu_bench_20261213_121657_efficiency.png)

### Scaling behavior and bottlenecks

- **OpenMP** reached its best measured median at eight threads, **0.367722 s** and **1.596×**. At 16 threads the median was 0.369956 s. The repetition ranges overlap, so the data show a plateau at these settings. Median PageRank time fell from 0.387866 s at one thread to 0.156906 s at eight. At eight threads CSV writing still took 0.150565 s, nearly as long as PageRank. [One-thread raw metadata](../../results/parallel/bench_20261213_121657/raw/openmp_r1_t1) · [Eight-thread raw metadata](../../results/parallel/bench_20261213_121657/raw/openmp_r1_t8) · [16-thread raw metadata](../../results/parallel/bench_20261213_121657/raw/openmp_r1_t16)
- **MPI** improved from 0.412499 s to **0.330928 s** at 16 ranks, or **1.246×**. Median PageRank time fell from 0.139847 s to 0.014647 s. Combined graph loading and broadcast rose from 0.108667 s to 0.147626 s, and result reduction rose from 0.000122 s to 0.021142 s. CSV output still took 0.140392 s at 16 ranks. These measured stages explain why the end-to-end gain is smaller than the PageRank reduction. The setup timer combines file loading and broadcast, so the data cannot isolate broadcast time. [One-rank raw metadata](../../results/parallel/bench_20261213_121657/raw/mpi_r1_t1) · [16-rank raw metadata](../../results/parallel/bench_20261213_121657/raw/mpi_r16_t1)
- **Hybrid** had the lowest median at the tested 4-, 8- and 16-CPU configurations. Its fastest case, eight ranks with two threads each, reached **0.279883 s**, **1.542×** its baseline, and 9.64% efficiency. At 16 CPUs combined graph setup and CSV writing remained 0.117882 s and 0.121685 s, respectively, compared with 0.017644 s for PageRank and 0.014529 s for reduction. The stage medians summarize three samples independently and need not sum to the median total. [16-CPU hybrid metadata](../../results/parallel/bench_20261213_121657/raw/hybrid_r8_t2)

These measurements cover one graph on one host. Three repetitions describe observed runtime variation, and the study has no cross-node scaling series, rank imbalance trace, cache or bandwidth counters. The low efficiencies at 16 CPUs support diminishing returns for all three tested modes.

## Historical Role 4 GNN experiments

### Paired original and augmented results

Role 4 ran both arms of job **45170** on one NVIDIA RTX PRO 6000 Blackwell GPU on `fortran`. Both used seed 42, the same recorded trainer and input hashes, the same split and batch size of 384, and the same GPU placement. The original model had 165 inputs and 19,074 parameters. The augmented model added 11 structural features, giving 176 inputs and 19,778 parameters. Checkpoints and thresholds were selected from validation separately for each arm. The two test confusion matrices each cover 408 illicit and 8,433 licit transactions. [Paired evidence](../../results/graph_ml/ablation_45170/README.md) · [Original raw metrics](../../results/graph_ml/ablation_45170/runs/ablation_1_job_45170/original/metrics.json) · [Augmented raw metrics](../../results/graph_ml/ablation_45170/runs/ablation_1_job_45170/augmented/metrics.json)

| Metric | Original | Augmented | Change |
|---|---:|---:|---:|
| Illicit precision | 65.94% | 73.14% | +7.20 pp |
| Illicit recall | 37.01% | 31.37% | −5.64 pp |
| Illicit F1 | 47.41% | 43.91% | −3.50 pp |
| True positives | 151 | 128 | −23 |
| False positives | 78 | 47 | −31 |
| False negatives | 257 | 280 | +23 |
| True negatives | 8,355 | 8,386 | +31 |
| Selected epoch | 12 of 27 | 45 of 60 | |
| Selected threshold | 0.70 | 0.70 | |

Role 6 recalculated precision as TP/(TP+FP), recall as TP/(TP+FN), and F1 as 2TP/(2TP+FP+FN). All values match both raw metrics files and the reported CSV. The epoch histories match the training logs, including checkpoint selection from validation F1. The audit verified all 31 checksum entries, checked the original archive's supplied digest, matched 27 archived members to the tracked files, and corroborated job and step completion, image, placement, and source hashes. Both training logs contain a PMIx component warning. The epoch histories and successful Slurm step records show each arm completed. [Reported summary](../../results/graph_ml/ablation_45170/results.csv) · [Checksum manifest](../../results/graph_ml/ablation_45170/SHA256SUMS) · [Slurm accounting](../../results/graph_ml/ablation_45170/provenance/ablation_45170_job_status.txt)

Augmentation improved precision while reducing recall and F1 in this paired run. It yielded 31 fewer false alarms and detected 23 fewer illicit transactions. One seed cannot establish how stable the effect is, and the wider input changed parameter count. Role 6 inspected checksums and records, with GPU training and prediction regeneration outside this audit. The original `.npz` structural tensor and container image are external to Git. Their recorded hashes reconcile, and the structural source CSV hash matches the independent full-dataset CSV. Submission-time Git revision was unavailable. [Structural manifest](../../results/graph_ml/ablation_45170/features/structural.manifest.json) · [Metric comparison](../../results/figures/gnn_ablation_metrics.png) · [Validation F1](../../results/figures/gnn_ablation_validation_f1.png) · [Confusion matrices](../../results/figures/gnn_ablation_confusion.png)

### Original-feature GPU layouts

The separate historical GPU-layout jobs recorded illicit F1 of **48.68%**, **47.90%**, and **49.19%** on the `1`, `1+1`, and `2` GPU layouts. Their raw confusion counts and epochs reconcile with the summary. Hardware, sampling by world size, weighted-loss aggregation and epoch counts differ. These original-feature metrics describe model quality for the recorded jobs. Controlled workloads and repeated seeds are needed to compare GPU scaling or estimate uncertainty. [Role 4 handoff](../graph_ml/README.md) · [Layout metrics](../../results/figures/gnn_metrics.png) · [Layout validation curves](../../results/figures/gnn_validation_f1.png)

## Independent reproduction and historical Role 5 integration

Role 6 independently ran the full Elliptic pipeline with eight OpenMP threads on Ubuntu 24.04 under WSL2, using GCC 13.3.0, Python 3.12.3, and NumPy 2.2.6. Source revision `26b309d2163aa038147c39c34580aa2821a3afc4` integrates the Role 5 handoff at `08249f9e63d5c56c1c3881c52bc135a345fd5786`. OpenMP matched all **203,769 rows** in the fresh sequential reference with zero PageRank difference and a byte-identical feature CSV. All **52 contract checks** and **12 full local output hashes** passed. The float64 tensor was `(203769, 11)` and matched the feature CSV in node-ID order. [Environment](../../results/analysis/evidence/elliptic_openmp_20261213/environment.txt) · [Independent parity](../../results/analysis/evidence/elliptic_openmp_20261213/independent-parity.txt) · [Full manifest check](../../results/analysis/evidence/elliptic_openmp_20261213/run-manifest-check.log)

The Role 5 full-dataset manifests cover a container OpenMP run at eight threads, a container MPI run at four ranks with two threads each, SciTech job 45233 on one node at four ranks with four threads each, and job 45234 on two nodes at two ranks per node with four threads each. All four historical records show exact parity and the same `.npy` hash that Role 6 independently reproduced. The Role 5 container log records CPU forward and backward compatibility checks at both 165 and 176 inputs. Those MPI and model checks are historical. The Role 6 full-dataset reproduction used OpenMP. [Container OpenMP](../../results/pipeline/clean_run_b88a1fe1ca5c/elliptic_openmp/manifest.json) · [Container MPI](../../results/pipeline/clean_run_b88a1fe1ca5c/elliptic_mpi/manifest.json) · [One-node MPI](../../results/pipeline/scitech_20261213/job_45233_mpi/manifest.json) · [Two-node MPI](../../results/pipeline/scitech_20261213/job_45234_mpi/manifest.json) · [Container test log](../../results/pipeline/clean_run_b88a1fe1ca5c/clean_run.log)

The Role 5 release checker verified **206 of 206** entries against `role5-rc1` at its declared commit. On the newer checkout the direct checker matches 202 of 206 because four Role 4 files changed. The audit retains both results. The independent Linux reference hash also agrees with Role 5's recorded Linux GCC reference. Role 2's historical Apple Clang reference has a different hash, with Role 5 recording a maximum cross-platform PageRank difference of `6.040e-14`, within tolerance. [Role 5 release](../../src/pipeline/release/MANIFEST.json) · [Platform comparison](../../results/pipeline/elliptic_reference_platforms.txt)

The rerun of the four-thread synthetic OpenMP smoke test matched all 2,000 rows with zero PageRank difference and byte-identical CSVs. The final validation also passed 11 reference checks, 22 Role 1 and Role 5 unit tests, 7 Role 4 tensor handoff tests, 10 Role 6 audit tests, and the missing-provenance exercise. [Smoke test](../../src/analysis/smoke_test.sh) · [Audit regression suite](../../src/analysis/test_evidence.py)

## Conclusions and reproducibility limits

The audited SciTech CPU benchmark shows that parallel execution reduced end-to-end graph feature time while preserving recorded parity. Hybrid at 16 CPUs produced the lowest median, and OpenMP at eight threads produced the largest speedup relative to its own baseline. The MPI timings and OpenMP plateau show the importance of graph setup, communication, and CSV output once compute time falls. The independent WSL run demonstrates full-dataset OpenMP correctness on a separate environment.

Structural augmentation improved illicit precision and reduced recall and F1 in the recorded single-seed pair. The experiment demonstrates a precision–recall trade-off for this setup. Repeated paired seeds, uncertainty estimates, and decision thresholds chosen for explicit false-positive and false-negative costs would be needed to assess broader detection benefits.

The [reproduction guide](README.md) covers the evidence checker, figures and smoke test. The [claims table](claims_to_evidence.csv) links headline findings to artifacts. The [presentation](presentation.md) provides the slide content and live demonstration sequence.
