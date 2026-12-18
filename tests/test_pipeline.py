import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
import fetch_structure
from run_pipeline import run_full_pipeline


class TestRunPipeline(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out_dir = pathlib.Path(self._tmp.name)

    def test_pipeline_synth01(self):
        report = run_full_pipeline("SYNTH01", output_dir=self.out_dir, mock=True)

        self.assertEqual(report["protein_metadata"]["uniprot_accession"], "SYNTH01")
        self.assertEqual(report["pae_analysis"]["domain_count"], 2)
        self.assertTrue(pathlib.Path(report["generated_artifacts"]["dashboard_html"]).exists())
        self.assertTrue(pathlib.Path(report["generated_artifacts"]["metadata_json"]).exists())
        self.assertTrue(pathlib.Path(report["generated_artifacts"]["pae_json"]).exists())

    def test_pipeline_synth02(self):
        report = run_full_pipeline("SYNTH02", output_dir=self.out_dir, mock=True)

        self.assertEqual(report["protein_metadata"]["uniprot_accession"], "SYNTH02")
        self.assertEqual(report["plddt_analysis"]["classification"], "Highly Intrinsically Disordered")
        self.assertEqual(report["pae_analysis"]["domain_count"], 0)
        self.assertGreater(len(report["warnings"]), 0)
        self.assertIn("not recommended", report["downstream_guidance"])

    def test_pipeline_cif_only_embeds_cif_into_dashboard(self):
        report = run_full_pipeline("SYNTH01", output_dir=self.out_dir, file_format="cif", mock=True)
        self.assertIsNone(report["generated_artifacts"]["pdb_structure"])
        self.assertIsNotNone(report["generated_artifacts"]["cif_structure"])

        html_text = pathlib.Path(report["generated_artifacts"]["dashboard_html"]).read_text(encoding="utf-8")
        pdb_match = re.search(r'<script type="application/json" id="structure-pdb">(.*?)</script>', html_text, re.S)
        data_match = re.search(r'<script type="application/json" id="alphafold-data">(.*?)</script>', html_text, re.S)
        self.assertIsNotNone(pdb_match)
        self.assertIsNotNone(data_match)
        self.assertIn("data_AF_SYNTH01_F1", json.loads(pdb_match.group(1)))
        self.assertEqual(json.loads(data_match.group(1))["structure_format"], "cif")

    def test_pipeline_missing_pae_succeeds_without_placeholder_crash(self):
        orig_meta, orig_files = fetch_structure.load_mock_prediction("SYNTH01")
        files_without_pae = {k: v for k, v in orig_files.items() if k != "pae"}
        with mock.patch.object(fetch_structure, "load_mock_prediction", return_value=(orig_meta, files_without_pae)):
            report = run_full_pipeline("SYNTH01", output_dir=self.out_dir, mock=True)
            self.assertIsNone(report["generated_artifacts"]["pae_json"])
            self.assertEqual(report["pae_analysis"]["overall_pae_status"], "PAE Data Unavailable")
            self.assertIn("PAE matrix is unavailable", report["downstream_guidance"])
            self.assertTrue(pathlib.Path(report["generated_artifacts"]["dashboard_html"]).exists())

    def test_cli_ascii_cp1252_and_fail_closed_flags(self):
        script = str(SCRIPTS_DIR / "run_pipeline.py")

        for encoding in ("ascii", "cp1252"):
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = encoding
            run_dir = self.out_dir / f"enc_{encoding}"
            proc = subprocess.run(
                [sys.executable, script, "SYNTH01", "-o", str(run_dir), "--mock"],
                capture_output=True,
                env=env,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))

        for bad_args in (
            ["SYNTH01", "-o", "", "--mock"],
            ["SYNTH01", "-o", str(self.out_dir / "bad"), "--mock", "--timeout", "0"],
            ["SYNTH01", "-o", str(self.out_dir / "bad"), "--mock", "--json-out", ""],
        ):
            with self.subTest(bad_args=bad_args):
                proc = subprocess.run([sys.executable, script, *bad_args], capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0)

        nested_report = self.out_dir / "reports" / "nested" / "report.json"
        ok = subprocess.run(
            [sys.executable, script, "SYNTH01", "-o", str(self.out_dir / "ok"), "--mock", "--json-out", str(nested_report)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertTrue(nested_report.is_file())

    def test_pipeline_rejects_invalid_file_format_and_non_finite_timeout(self):
        with self.assertRaises(ValueError):
            run_full_pipeline("SYNTH01", output_dir=self.out_dir, file_format="invalid", mock=True)
        for bad_timeout in (float("nan"), float("inf"), True):
            with self.subTest(bad_timeout=bad_timeout):
                with self.assertRaises(ValueError):
                    run_full_pipeline("SYNTH01", output_dir=self.out_dir, mock=True, timeout=bad_timeout)


if __name__ == "__main__":
    unittest.main()
