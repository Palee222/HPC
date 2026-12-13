# Role 6 evidence and reproduction

Start with the [technical report](report.md), [claims-to-evidence table](claims_to_evidence.csv), or [presentation](presentation.md). The [committed figures](plots/) are generated from the audit.

## Audit and regenerate

Run from the repository root. Python 3.11 or later and Git are required. The C tests and OpenMP smoke test need Linux, Bash, GNU Make, GCC with OpenMP, and `sha256sum`.

```bash
python3 -m pip install -r env/requirements.txt
python3 ROLE6/evidence.py --out results/role6/audit.json
python3 ROLE6/figures.py results/role6/audit.json results/role6/figures
python3 -m unittest ROLE6.test_evidence
make test
python3 -m pytest -q role4_GNN_Training/tests/test_structural_features.py
bash ROLE6/smoke_test.sh
```

The checker returns exit code 1 when an audit fails. Its JSON records checked sources, verified quantities, and remaining evidence gaps. Use `--cpu PATH_TO_BENCHMARK` to select a benchmark directory. With no Role 3 benchmark directory present, the CPU entry is pending. The figures come from passing entries. Use a fresh output directory to keep the figures tied to one audit.

- **Role 3.** The [benchmark directory](../results/role3/bench_20261213_121657/) preserves the 99 files supplied in `role3_results.zip`. The original ZIP SHA-256 is `4b495ec626dc3c2989fe988fcc5ef8159de250bd6d3e44c945a102446359ee11`. The added `SHA256SUMS` records the transferred file hashes. The checker reconciles the plan, raw timings, parity, Slurm transcript and scaling table. The original ZIP and large feature outputs stay outside Git.
- **Role 4.** The [layout](../role4_GNN_Training/evidence/) and [paired augmentation](../role4_GNN_Training/evidence/ablation_45170/) audits verify archive and file hashes, confusion counts, epochs and provenance. The paired plots cover test metrics, validation F1 and confusion matrices. The layout plots have their own captions and data.
- **Role 5.** The audit calls `ROLE5/release.py check` on the release manifest. If later commits changed listed files, it records the checkout mismatches and verifies the manifest-pinned commit from Git history. Uncommitted changes to listed tracked files fail the audit.

For byte-for-byte evidence checks on Windows, use `git clone --config core.autocrlf=false https://github.com/Palee222/HPC.git`. The Role 4 archives are checked and read in place. Git history is needed for validating the pinned Role 5 snapshot.

## Independently reproduce Elliptic with OpenMP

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

The separate smoke test writes its seed, revision, compiler, OpenMP settings, and parity result under `results/role6/`.

## Negative provenance check

```bash
input=$(mktemp)
printf 'date: test\n' > "$input"
python3 ROLE6/evidence.py --env-only "$input"
rm -f "$input"
```

The checker exits with code 1 and lists `host` among the required fields missing from this test input.

## GitHub Actions

The [workflow](../.github/workflows/role6.yml) runs on pushes to `role6-evidence-report` and on relevant pull requests. The `role6-evidence` artifact includes the audit JSON, regenerated figures, provenance exercise, test logs and synthetic smoke outputs.
