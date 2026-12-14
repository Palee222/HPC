# Paired original and enhanced GNN evidence — job 45170

Both runs completed successfully on one GPU on fortran. Each uses seed 42, Role 1 chronological splits, the same recorded trainer hash, and identical raw data hashes. The original model has 165 inputs and 19,074 parameters. The enhanced model adds 11 Role 2 structural features through the archived Role 4 adapter, for 176 inputs and 19,778 parameters.

| Model | Precision | Recall | Illicit F1 | Best epoch |
|---|---|---|---|---|
| Original | 65.94% | 37.01% | 47.41% | 12 |
| Enhanced | 73.14% | 31.37% | 43.91% | 45 |

Enhancement increased precision and reduced recall. Illicit F1 decreased by 3.50 percentage points in this single-seed experiment. Each test includes 408 illicit and 8,433 licit transactions. Validation selected the checkpoint and threshold separately under the same procedure. These results do not establish variability across seeds.

- `runs/` contains the unmodified model results, epoch histories, raw logs, hardware probe logs and checkpoints.
- `features/` contains the raw structural-feature manifest, reference metadata and image checksum.
- `source_snapshot/` preserves the cluster source collected with this run. Both metrics files record a trainer hash matching this snapshot. The current executable source includes later Role 5 format integration.
- `provenance/` contains the original archive, its supplied checksum and Slurm job status. The archive was SHA-256 verified before extraction. It includes the source and build recipe paths as collected on the cluster.
- `results.csv` is derived from the two metrics files. `SHA256SUMS` covers the extracted handoff and original archive.

Checkpoints were preserved as opaque files. Reload testing occurred in the cluster trainer. The raw structural tensor and SIF remain separately stored artifacts identified by the manifests and logs. The original archive omits those large artifacts.

Regenerate checksum verification from this directory with `sha256sum -c SHA256SUMS`.
