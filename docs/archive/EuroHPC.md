# EuroHPC scale-up plan

## Start with a larger workload

The current graph takes 0.280 s to process at the fastest measured median. A larger allocation for that graph alone would spend much of its time on setup, synchronization and output. We would first reproduce the original on one node, then generate 10x and 100x workloads by replicating disjoint temporal windows with unique IDs. At 100x the graph contains 20,376,900 vertices and 23,435,500 directed edges. Replication tests throughput and preserves a known answer. A second synthetic series would vary hub density and window sizes to expose load imbalance. Neither series supplies new fraud labels.

## Pilot allocation and memory budget

Request 1, 2, 4 and 8 CPU nodes with 64 physical cores and at least 128 GiB per node. Begin with 8 MPI ranks per node and 8 OpenMP threads per rank, then test 4 x 16 at the same core count. Reserve 30 minutes per size for each of the strong and weak scaling suites. That totals 15 node-hours or 960 core-hours if all allocations run to their limits. These are planning estimates, subject to the target partition and a one-node pilot.

At 100x, 176 float32 inputs per vertex require about 13.36 GiB for one dense matrix. Eight copies would consume about 107 GiB before adjacency, temporary buffers and runtime costs. The CPU extractor uses a smaller graph representation. Its current replication and per-thread scratch buffers still need separate peak-memory measurements. Partition the data before materializing the full training matrix on every worker.

## Distribute windows and reduce output costs

The current 49 time steps leave some of 64 ranks idle even before accounting for skew. Assign independent windows by estimated work and read only owned partitions. Split oversized windows only after measuring the imbalance. For splits within a window, exchange boundary values and validate PageRank convergence and component labels against the reference. Write node-ID indexed shards on the parallel filesystem, with a manifest and deterministic merge for parity checks. Compare shared CSV and sharded output including merge cost.

## Decide whether to expand

For strong scaling hold the 100x graph fixed. For weak scaling hold ten replicas per node. Run three timed repetitions after a warm-up, record the median and range, and capture maximum rank time, setup, computation, communication, I/O, RSS and Slurm accounting. Compare strong scaling with the one-node median. Stop increasing resources if efficiency falls below 50% or parity fails. Keep those decision thresholds separate from observed results.

Only after CPU parity, budget a separate 1, 2 and 4 GPU pilot for 30 minutes each (3.5 GPU-hours). Use identical accelerators and a fixed training step count. Control sampling, global batch and loss normalization across ranks. Compare host-staged MPI with device-aware collectives where supported. Track examples per second, transfer time, peak memory and validation F1 across matched seeds. Record the site modules, compiler, interconnect and container digest for each allocation.
