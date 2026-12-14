"""Regression tests for the Role 5 release audit."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.analysis.evidence import ROOT, audit, cpu, dataset, gnn_ablation, independent_record, role5_release, sha256


class Role5ReleaseTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.path = self.root / "src/pipeline/release/MANIFEST.json"
        self.path.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "src/pipeline/release.py", self.root / "src/pipeline/release.py")
        (self.root / "example.txt").write_text("release input\n", encoding="utf-8")
        clean_run = self.root / "results/clean_run"
        clean_run.mkdir(parents=True)
        log = clean_run / "clean_run.log"
        log.write_text("CLEAN RUN PASSED\n", encoding="utf-8")
        self.release = {
            "kind": "role5-release",
            "release": "test",
            "generated_from_commit": "a" * 40,
            "clean_run": {
                "dir": "results/clean_run",
                "log_sha256": sha256(log),
                "passed": True,
            },
            "files": {"example.txt": sha256(self.root / "example.txt")},
        }

    def check_release(self):
        self.path.write_text(json.dumps(self.release), encoding="utf-8")
        return audit(role5_release, self.path, self.root, self.root)

    def test_verifies_files_and_clean_run_log(self):
        report = self.check_release()
        self.assertEqual(report["status"], "pass", report)
        self.assertEqual(report["verified_entries"], 2)

    def test_reports_failure_from_role5_checker(self):
        (self.root / "example.txt").write_text("changed\n", encoding="utf-8")
        report = self.check_release()
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["checker_exit_code"], 1)
        self.assertTrue(any("changed example.txt" in error for error in report["errors"]))

    def test_rejects_out_of_tree_manifest_entries(self):
        self.release["files"]["../example.txt"] = "0" * 64
        report = self.check_release()
        self.assertEqual(report["status"], "fail")
        self.assertIn("unsafe Role 5 release path: ../example.txt", report["errors"])


    def git(self, *args):
        return subprocess.run(
            ["git", "-c", "user.name=Role 6 test", "-c", "user.email=role6@example.invalid",
             "-c", "commit.gpgsign=false", *args],
            cwd=self.root, check=True, capture_output=True, text=True,
        ).stdout.strip()

    def advance_checkout(self):
        self.git("init", "--quiet")
        self.git("config", "core.autocrlf", "false")
        self.git("add", "--", "src/pipeline/release.py", "example.txt", "results/clean_run/clean_run.log")
        self.git("commit", "--quiet", "-m", "Record release")
        self.release["generated_from_commit"] = self.git("rev-parse", "HEAD")
        (self.root / "example.txt").write_text("new version\n", encoding="utf-8")
        self.git("commit", "--quiet", "-am", "Advance checkout")

    def test_verifies_the_pinned_release_after_a_committed_change(self):
        self.advance_checkout()
        report = self.check_release()
        self.assertEqual(report["status"], "pass", report)
        self.assertEqual(report["verification_source"], "manifest commit")
        self.assertEqual(report["verified_entries"], 2)
        self.assertTrue(any("changed example.txt" in line for line in report["checkout_checker_output"]))

    def test_local_changes_cannot_fall_back_to_the_pinned_release(self):
        self.advance_checkout()
        (self.root / "example.txt").write_text("uncommitted edit\n", encoding="utf-8")
        report = self.check_release()
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["verification_source"], "checkout")


class ExperimentEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dict(dataset(ROOT / "data"), status="pass")
        cls.reproduction = independent_record(ROOT / "results/analysis/evidence/elliptic_openmp_20261213")["manifest"]
        cls.benchmark = ROOT / "results/parallel/bench_20261213_121657"
        cls.ablation = ROOT / "results/graph_ml/ablation_45170"

    def copy_artifacts(self, source):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        return shutil.copytree(source, Path(workspace.name) / source.name)

    def test_cpu_reconciles_every_accepted_run(self):
        report = cpu(self.benchmark, self.data, self.reproduction)
        self.assertEqual(report["parity_runs"], 45)
        self.assertEqual(len(report["rows"]), 15)
        self.assertTrue(report["input_hashes_match_independent_run"])
        self.assertTrue(report["slurm_transcript_verified"])
        self.assertTrue(report["reported_scaling_verified"])
        self.assertEqual(max(row["max_pagerank_diff"] for row in report["rows"]), 0)

    def test_cpu_rejects_missing_parity(self):
        benchmark = self.copy_artifacts(self.benchmark)
        log = benchmark / "raw/openmp_r1_t1/run1.log"
        text = log.read_text(encoding="utf-8").replace("PASS: 203769", "FAIL: 203769")
        log.write_text(text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing or invalid parity pass"):
            cpu(benchmark, self.data, self.reproduction)

    def test_cpu_rejects_incorrect_reported_scaling(self):
        benchmark = self.copy_artifacts(self.benchmark)
        table = benchmark / "scaling.csv"
        header, first, *rows = table.read_text(encoding="utf-8").splitlines()
        values = first.split(",")
        values[6] = "2"
        table.write_text("\n".join([header, ",".join(values), *rows]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reported speedup differs"):
            cpu(benchmark, self.data, self.reproduction)

    def test_ablation_reconciles_the_original_and_augmented_artifacts(self):
        report = gnn_ablation(self.ablation, self.data, self.reproduction)
        original, augmented = report["rows"]
        self.assertEqual(report["job_id"], "45170")
        self.assertEqual(report["archive_members_verified"], 27)
        self.assertEqual((original["best_epoch"], augmented["best_epoch"]), (12, 45))
        self.assertGreater(augmented["precision"], original["precision"])
        self.assertLess(augmented["recall"], original["recall"])
        self.assertLess(augmented["f1"], original["f1"])

    def test_ablation_rejects_a_checksum_valid_but_incorrect_summary(self):
        ablation = self.copy_artifacts(self.ablation)
        table = ablation / "results.csv"
        old = sha256(table)
        header, original, augmented = table.read_text(encoding="utf-8").splitlines()
        values = original.split(",")
        values[4] = "0.5"
        table.write_text("\n".join([header, ",".join(values), augmented]) + "\n", encoding="utf-8")
        manifest = ablation / "SHA256SUMS"
        manifest.write_text(manifest.read_text(encoding="utf-8").replace(old, sha256(table)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "precision mismatch"):
            gnn_ablation(ablation, self.data, self.reproduction)


if __name__ == "__main__":
    unittest.main()
