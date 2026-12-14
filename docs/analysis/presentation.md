# Parallel financial fraud detection

## 1. Research questions and evaluation

**On the slide**

- Can graph feature extraction run faster with parallel execution and preserve the sequential output?
- How does adding structural features change illicit transaction detection?
- Elliptic graph with 203,769 transactions, 234,355 edges and 49 time steps. Train 1–34, validate 35–41, test 42–49.

**Speaker notes**

The test set contains 8,841 labeled transactions, including 408 illicit positives. Unknown labels are excluded from supervised scoring. The feature extractor produces 11 structural variables. The evidence includes teammate experiments and an independent Role 6 OpenMP reproduction. [Data validation](../../results/analysis/evidence/elliptic_openmp_20261213/check_data.json)

## 2. Pipeline correctness from data to tensor

**On the slide**

- Sequential reference and feature contract
- OpenMP node parallelism, MPI time-step assignment, and hybrid execution
- Independent eight-thread Elliptic run with exact parity across 203,769 rows
- 52 contract checks and a `203769 × 11` float64 tensor

**Speaker notes**

Reference and OpenMP outputs had identical hashes on WSL. Role 5's prior container and two-node MPI runs reported exact parity and the same tensor hash. Identify those as historical Role 5 evidence. [Independent record](../../results/analysis/evidence/elliptic_openmp_20261213) · [Role 5 two-node job](../../results/pipeline/scitech_20261213/job_45234_mpi/manifest.json)

## 3. CPU scaling on SciTech

![CPU median runtime with repetition ranges](../../results/figures/cpu_bench_20261213_121657_median_seconds.png)

**Speaker notes**

Laura ran 15 configurations with three repetitions each on `fortran`. All 45 parity logs passed, and the recalculated summaries agree with the reported CSV. The minimum median was 0.279883 s for eight MPI ranks with two threads each. At eight threads OpenMP took 0.367722 s and reached 1.596× its baseline. [Scaling table](../../results/parallel/bench_20261213_121657/scaling.csv)

## 4. Diminishing returns and measured costs

**On the slide**

- [Speedup by CPU count](../../results/figures/cpu_bench_20261213_121657_speedup.png)
- [Parallel efficiency by CPU count](../../results/figures/cpu_bench_20261213_121657_efficiency.png)
- OpenMP plateaued between 8 and 16 threads.
- At 16 MPI ranks, setup and CSV output took about 0.148 s and 0.140 s, while PageRank took about 0.015 s.

**Speaker notes**

Mode-specific one-CPU baselines make relative speedup and absolute runtime answer different questions. MPI graph setup includes file loading and broadcast, and the separate reduction timer rose to about 0.021 s. Use the stage timers to explain the remaining runtime. The experiment covers one host and three repetitions at each configuration. [MPI metadata](../../results/parallel/bench_20261213_121657/raw/mpi_r16_t1)

## 5. Paired GNN experiment

![Original and augmented GNN test metrics](../../results/figures/gnn_ablation_metrics.png)

**Speaker notes**

Role 4 used one GPU and seed 42 for both arms. Augmentation raised illicit precision from 65.94% to 73.14%, lowered recall from 37.01% to 31.37%, and lowered F1 from 47.41% to 43.91%. It produced 31 fewer false positives and 23 more false negatives. The two arms selected checkpoints on validation and used the same test split. [Confusion matrices](../../results/figures/gnn_ablation_confusion.png) · [Validation curves](../../results/figures/gnn_ablation_validation_f1.png)

## 6. Conclusions and limitations

**On the slide**

- Hybrid delivered the fastest measured graph extraction on this host. Independent OpenMP reproduction preserved full-dataset correctness.
- The paired GNN showed a precision–recall trade-off at seed 42. The added features reduced illicit F1 in that run.
- Broader GNN conclusions need repeated matched seeds. General CPU scaling conclusions need additional workloads and environments.

**Speaker notes**

The Role 3 archive lacks benchmark feature CSVs, binaries and allocation accounting. The audit established recorded parity and recalculated timings from the logs. The Role 4 archive retains checksums, raw metrics, epochs and source snapshots, with the original tensor and image stored externally. Role 6 performed no independent GPU training or MPI scaling run. [Evidence claims and limitations](claims_to_evidence.csv)

## 7. Live demonstration

1. Run the evidence checker and show the accepted CPU run count and both GNN confusion matrices.
2. Regenerate the figures and compare absolute runtime with per-mode speedup.
3. Run the synthetic OpenMP smoke test and open the stored full Elliptic parity record.
4. Trigger the missing-host provenance check to show an expected failure.

The [demo guide](demo.md) contains the commands and the expected outputs.
