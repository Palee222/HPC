# Role 6 evidence and reproduction

Run these commands from the repository root with Python 3.11 or later. The reference tests and OpenMP smoke test need Linux, Bash, GNU Make, GCC with OpenMP, and `sha256sum`.

```bash
python3 -m pip install -r env/requirements.txt
python3 ROLE6/evidence.py --out results/role6/audit.json
python3 ROLE6/figures.py results/role6/audit.json results/role6/figures
python3 -m unittest ROLE6.test_evidence
make test
bash ROLE6/smoke_test.sh
```

The checker returns exit code 1 when an audit fails. Without a local Role 3 benchmark directory, the CPU audit is pending. To audit a supplied run, add `--cpu PATH_TO_BENCHMARK`. The Role 5 audit calls `ROLE5/release.py check` on the release manifest and records the release identity, source revision, clean-run log and number of verified entries. If later commits changed listed files, it preserves the checkout mismatch report and checks the manifest-pinned commit from Git history. Uncommitted changes to listed tracked files fail the audit.

The Role 4 and Role 5 checksums are byte-for-byte. For a fresh Git checkout on Windows, use `git clone --config core.autocrlf=false https://github.com/Palee222/HPC.git` so Git preserves the evidence files' line endings. The checker reads the Role 4 tar archive in place and verifies its checksum before processing the archived run files.

The plotting script writes `gnn_metrics.png` and `gnn_validation_f1.png` from the passing audit of the historical Role 4 jobs. If a Role 3 benchmark passes, the script also plots median time, speedup and efficiency. Use a fresh output directory to retain figures from multiple audits.

## Reproduce the full Elliptic OpenMP run

Download the raw CSVs and verify their checksums using the [no-login mirror instructions](../REPRODUCE.md). With `ELLIPTIC_DATA_DIR` pointing to those files, run the pipeline and check its run manifest while all outputs are locally available.

```bash
out="results/role6/elliptic_openmp_$(date -u +%Y%m%d_%H%M%S)"
OMP_DISPLAY_ENV=VERBOSE OMP_DISPLAY_AFFINITY=TRUE OMP_THREAD_LIMIT=8 \
  bash ROLE5/pipeline.sh --raw "$ELLIPTIC_DATA_DIR" --elliptic --mode openmp --threads 8 --out "$out"
python3 ROLE5/release.py check "$out/manifest.json"
python3 tests/compare.py "$out/reference.csv" "$out/features.csv"
```

The [independent run record](evidence/elliptic_openmp_20261213/) retains the checksums, environment, manifest, and logs from the full-dataset run. The raw dataset, generated feature CSVs, and tensor stay outside Git. Verify the committed record with the following commands.

```bash
(cd ROLE6/evidence/elliptic_openmp_20261213 && sha256sum -c SHA256SUMS)
python3 ROLE5/release.py check ROLE6/evidence/elliptic_openmp_20261213/manifest.json
```

The OpenMP smoke test separately creates a unique directory under `results/role6/` with the seed, revision, compiler and OpenMP configuration, input and output checksums, and synthetic feature comparison.

## Negative provenance check

```bash
input=$(mktemp)
printf 'date: test\n' > "$input"
python3 ROLE6/evidence.py --env-only "$input"
rm -f "$input"
```

The checker should exit with code 1 and list `host` among the required fields missing from the test input.

## GitHub Actions

The [workflow](../.github/workflows/role6.yml) runs on pushes to `role6-evidence-report` and on relevant pull requests. The `role6-evidence` artifact contains the audit, figures, reference log, provenance check and synthetic smoke outputs in the run's summary.

The [technical report](report.md) and [claims table](claims_to_evidence.csv) document the observed results and missing artifacts.
