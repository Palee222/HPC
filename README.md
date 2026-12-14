# Parallel Financial Fraud Detection

**IE University · High Performance Computing · Group 7**

[Technical report](docs/report/HPC_Final_Report_Required_Structure.pdf) · [LaTeX source](docs/report/HPC_Final_Report_Required_Structure.tex) · [Presentation](docs/Presentation.html) · [Run instructions](REPRODUCE.md) · [File map](docs/file_map.csv)

The fastest measured CPU configuration used eight MPI ranks and two threads per rank (0.279883 s median). Adding 11 structural inputs raised precision but reduced illicit F1 from 47.41% to 43.91% in one paired GPU experiment. Check the archived measurements with `python3 docs/check_results.py`.

The application combines parallel graph analysis with classification on the [Elliptic Bitcoin Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set). The paired run used the sequential extractor’s NPZ. The integrated loader also accepts the pipeline NPY.

1. **Graph analytics in C**: structural features for every transaction
   (degrees, two-hop reach, triangles, PageRank and more). There is a
   sequential reference, plus OpenMP and MPI versions that must give the same
   numbers.
2. **A graph neural network (GNN)**: it classifies transactions as illicit or
   licit, first with the original features and then with the graph features
   added.

We measure both sides: runtime, speedup and scaling for the HPC part, and
precision, recall and F1 for detection. All heavy runs go through Slurm on the
SciTech cluster.

## Where to start

| Purpose | Implementation | Contributor |
|---|---|---|
| Data preparation and scoring | [Data](data/README.md) | Zaid |
| Sequential feature extraction | [Reference](src/reference/README.md) | Nikoloz |
| CPU parallelism and benchmarks | [Parallel kernels](src/parallel/README.md) | Laura |
| Graph machine learning | [Training and model evaluation](docs/graph_ml/README.md) | Sergio |
| Pipeline integration | [Validation, feature adapter and manifests](src/pipeline/README.md) | Owen |
| Experiment analysis | [Audit, plots and speaker notes](docs/analysis/README.md) | Hari |

The `src/` directory holds application code. Environment definitions live in `env/`, job scripts in `slurm/`, and recorded measurements in `results/`. Look under `graph_ml/` in each directory for GPU work. Tests use `tests/` and small inputs from `fixtures/`. The final LaTeX report is in `docs/report/`. Its EuroHPC proposal supersedes the earlier draft in `docs/archive/`.

## Quick start

Open docs/Presentation.html from the extracted directory, keeping the sibling results/figures folder in place. Use the arrow keys to advance and expand the speaker notes for sources. The original slide text is in docs/analysis/presentation.md.

The [reproduction guide](REPRODUCE.md) covers the synthetic job, raw data, CPU matrix, one- and two-node runs and GPU training. Raw Elliptic CSVs and container images stay outside Git. Compare platform-dependent PageRank values with tests/compare.py. Linux and macOS can produce different hashes within tolerance.

## Rules we follow

- **No future data.** Features use only edges inside a transaction's own time
  step, and labels are never used as inputs.
- **Unknown ≠ licit.** Unlabelled transactions are left out of training and
  scoring.
- **Parity before speed.** A parallel run only counts if it matches the
  reference (`tests/compare.py`).
- **Everything through Slurm** on the cluster, with raw logs kept.
