"""Regression tests for the Role 5 release audit."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from ROLE6.evidence import ROOT, audit, role5_release, sha256


class Role5ReleaseTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.path = self.root / "ROLE5/release/MANIFEST.json"
        self.path.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "ROLE5/release.py", self.root / "ROLE5/release.py")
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


if __name__ == "__main__":
    unittest.main()
