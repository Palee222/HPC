# Submission review

The application snapshot is [d6d82ec2](https://github.com/Palee222/HPC/tree/d6d82ec2773ebf5741f0b48b9c2e81e569872cf1), which includes main at a01e6f6. The packaged README and REPRODUCE replace the earlier instructions. Source paths, documentation and launchers have moved. Archived run records retain their original contents. The full audit JSON describes the pinned checkout before the documentation edits.

| Requirement | Evidence |
|---|---|
| A. Source, fixtures, build and data access | README.md, REPRODUCE.md, Makefile, env/, fixtures/, tests/, data/checksums.json |
| B. Cluster application | results/pipeline/scitech_20261213/sacct.txt and job_45234_mpi/parity.txt, plus results/graph_ml/ |
| C1-2. Baseline and scaling | Report §4.1, results/parallel/bench_20261213_121657/ including raw logs and 45 measurements |
| C3. Sensitivity | Fixed 16-CPU decomposition in §5.1 and paired 165 vs 176 inputs in §4.2 |
| C4. Measured optimization | Job 45233 sequential vs threaded MPI, then repeated fixed-resource comparison in 45267 |
| C5-6. Metrics and profiling | Report §§4-5, results/figures, MPI_Wtime and monotonic phase timers |
| C7. Slurm | slurm/, slurm/benchmark.sbatch, slurm/graph_ml/, original job logs |
| C8. Reproducibility | Report §7, REPRODUCE.md, docs/check_results.py, src/analysis/evidence.py |
| EuroHPC and conclusions | Report §§8-9 in docs/report/ |

## Before delivery

1. Use the reorganized tree at the repository root. Preserve the archived evidence revision in Git history. Do not copy only the new documentation onto the old application layout. Read REPRODUCE.md before running the full audit and preserve the original audit JSON.
2. Confirm graders can access the repository and give them the final commit or tag. If the branch is deleted, preserve the evidence revision in Git history. The package's small checker works offline.
3. For the talk, use slide 4 to contrast 16 x 1 and 8 x 2. Explain that CSV variation contributes to the difference. On slide 6 describe the proposed 1-8 node pilot from §8. The seven original slides include a live demo. Check the demo environment before presenting.
4. Retain the report caveats. Missing submission commits and allocation records cannot be reconstructed from current HEAD. If original accounting is available, attach it. No new Slurm benchmarking or GPU training was performed for this package.
