# Role 6 evidence and reproduction

Run these commands from the repository root with Python 3.11 or later. The reference tests and OpenMP smoke test need Linux, Bash, GNU Make, GCC with OpenMP, and `sha256sum`.

```bash
python3 -m pip install matplotlib==3.10.8
python3 ROLE6/evidence.py --out results/role6/audit.json
python3 ROLE6/figures.py results/role6/audit.json results/role6/figures
bash tests/run_tests.sh
bash ROLE6/smoke_test.sh
```

The checker returns exit code 1 when an audit fails. Without a local Role 3 benchmark directory, the CPU audit is pending. To audit a supplied run, add `--cpu PATH_TO_BENCHMARK`. Role 5 evidence is pending handoff. The output JSON records the source and scope of each audit.

The Role 4 checksums are byte-for-byte. For a fresh Git checkout on Windows, use `git clone --config core.autocrlf=false https://github.com/Palee222/HPC.git` so that Git preserves the mixed line endings in the evidence. The checker reads the tar archive in place and verifies its checksum before processing the archived run files.

The plotting script uses the passing GNN and CPU entries in the audit. It writes `gnn_metrics.png` and `gnn_validation_f1.png` from the historical Role 4 jobs. If a CPU run passes, the script also plots median time, speedup and efficiency. Use a fresh output directory for each audit if retaining figures from multiple runs.

The OpenMP smoke test creates a unique directory under `results/role6/` with the seed, revision, compiler and OpenMP configuration, input and output checksums, and feature comparison. The Makefiles build the binaries in `src/reference/` and `ROLE3/`.

## Negative provenance check

```bash
input=$(mktemp)
printf 'date: test\n' > "$input"
python3 ROLE6/evidence.py --env-only "$input"
rm -f "$input"
```

The checker should exit with code 1 and list `host` among the required fields missing from the test input.

## GitHub Actions

The [workflow](../.github/workflows/role6.yml) runs on pushes to `role6-evidence-report` and on relevant pull requests. The `role6-evidence` artifact contains the audit, figures, reference log, provenance check and smoke outputs in the run's summary.

The [technical report](report.md) and [claims table](claims_to_evidence.csv) document the observed results and missing artifacts.
