# Live demonstration

Use a Linux checkout, WSL, or the project container. Install `env/requirements.txt` before the presentation. Keep the [presentation](presentation.md) and [committed figures](../../results/figures) open for the results discussion.

## 1. Audit the evidence

```bash
mkdir -p results/analysis
python3 src/analysis/evidence.py --out results/analysis/new_audit.json > results/analysis/audit.stdout
python3 - <<'PY'
import json
with open("results/analysis/new_audit.json", encoding="utf-8") as file:
    report = json.load(file)
for name, entry in report.items():
    print(name, entry["status"], entry.get("scope", ""))
PY
```

Open the CPU entry and show 45 accepted runs, an input hash match and scaling reconciliation. Open the paired GNN entry and point out 31 verified entries and the original and augmented confusion counts. Show the pinned Role 5 snapshot result and the separately reported checkout mismatch.

## 2. Regenerate and explain the figures

```bash
python3 src/analysis/figures.py results/analysis/new_audit.json results/analysis/figures
```

Show CPU median runtime with repetition ranges, then speedup and efficiency. Explain why eight-thread OpenMP has the highest relative speedup while 16-CPU hybrid has the lowest absolute time. Show the paired metric plot and confusion matrices. Trace the decline in recall to 23 additional missed illicit transactions and identify the experiment as one seed.

## 3. Demonstrate independent parity

```bash
bash src/analysis/smoke_test.sh
```

Show the new four-thread synthetic parity result, seed and output hashes. Then open the previously recorded [eight-thread full Elliptic parity result](../../results/analysis/evidence/elliptic_openmp_20261213/independent-parity.txt) and [pipeline environment](../../results/analysis/evidence/elliptic_openmp_20261213/environment.txt).

## 4. Demonstrate rejection of bad provenance

```bash
input=$(mktemp)
printf 'date: test\n' > "$input"
python3 src/analysis/evidence.py --env-only "$input"
printf 'Checker exit status %s\n' "$?"
rm -f "$input"
```

Point out the missing host and the expected nonzero status. Close with the verified conclusions and limitations from the [report](report.md).
