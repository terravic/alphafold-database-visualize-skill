import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from analyze_pae import (
    analyze_pae_matrix,
    detect_domain_boundaries,
    parse_flattened_pae_dict,
    parse_flattened_pae_list,
    parse_pae_file,
)


class TestAnalyzePae(unittest.TestCase):
    def setUp(self):
        self.sample_dir = REPO_ROOT / "sample_data"
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = pathlib.Path(self._tmp.name)

    def test_parse_v4_matrix(self):
        pae_path = self.sample_dir / "AF-SYNTH01-F1-predicted_aligned_error_v4.json"
        matrix, max_pae = parse_pae_file(pae_path)
        self.assertEqual(len(matrix), 180)
        self.assertEqual(len(matrix[0]), 180)
        self.assertEqual(max_pae, 31.75)

    def test_parse_flattened_format(self):
        flat_data = {
            "residue1": [1, 1, 2, 2],
            "residue2": [1, 2, 1, 2],
            "distance": [0.5, 3.2, 3.1, 0.4],
            "max_predicted_aligned_error": 31.75
        }
        matrix, max_p = parse_flattened_pae_dict(flat_data)
        self.assertEqual(len(matrix), 2)
        self.assertEqual(matrix[0][0], 0.5)
        self.assertEqual(matrix[0][1], 3.2)
        self.assertEqual(max_p, 31.75)

    def test_parse_afdb_v1_v2_list_wrapped_parallel_arrays(self):
        pae_path = self.tmp_dir / "afdb_v1_pae.json"
        payload = [{
            "residue1": [1, 1, 2, 2],
            "residue2": [1, 2, 1, 2],
            "distance": [0.2, 4.5, 4.1, 0.3],
            "max_predicted_aligned_error": None,
        }]
        pae_path.write_text(json.dumps(payload), encoding="utf-8")
        matrix, max_p = parse_pae_file(pae_path)
        self.assertEqual(matrix, [[0.2, 4.5], [4.1, 0.3]])
        self.assertEqual(max_p, 4.5)

    def test_rejects_non_positive_residue_indices_and_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            parse_flattened_pae_dict({"residue1": [0, 1], "residue2": [1, 1], "distance": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            parse_flattened_pae_dict({"residue1": [1, 2], "residue2": [1], "distance": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            parse_flattened_pae_list([{"residue1": 0, "residue2": 1, "distance": 1.0}])

    def test_rejects_malformed_empty_jagged_or_null_pae_files(self):
        bad_payloads = [
            [{"predicted_aligned_error": [[]]}],
            [{"predicted_aligned_error": [[1.0, 2.0], [3.0]]}],
            [None],
            [{"predicted_aligned_error": [[float("nan")]]}],
        ]
        for idx, payload in enumerate(bad_payloads):
            p = self.tmp_dir / f"bad_{idx}.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            with self.subTest(idx=idx):
                with self.assertRaises(ValueError):
                    parse_pae_file(p)

    def test_null_max_pae_and_utf8_bom_supported(self):
        pae_path = self.tmp_dir / "bom_pae.json"
        payload = [{"predicted_aligned_error": [[0.5, 2.0], [2.0, 0.5]], "max_predicted_aligned_error": None}]
        pae_path.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8"))
        matrix, max_pae = parse_pae_file(pae_path)
        self.assertEqual(len(matrix), 2)
        self.assertEqual(max_pae, 31.75)

    def test_domain_detection_synth01(self):
        pae_path = self.sample_dir / "AF-SYNTH01-F1-predicted_aligned_error_v4.json"
        res = analyze_pae_matrix(pae_path)

        self.assertEqual(res["domain_count"], 2)
        domains = res["detected_domains"]
        self.assertEqual(domains[0]["domain_id"], "D1")
        self.assertEqual(domains[0]["start_res"], 1)
        self.assertEqual(domains[0]["end_res"], 80)

        self.assertEqual(domains[1]["domain_id"], "D2")
        self.assertEqual(domains[1]["start_res"], 101)
        self.assertEqual(domains[1]["end_res"], 180)

        self.assertEqual(len(res["inter_domain_flexibility"]), 1)
        self.assertIn("Flexible", res["inter_domain_flexibility"][0]["flexibility_status"])

    def test_domain_detection_disordered(self):
        pae_path = self.sample_dir / "AF-SYNTH02-F1-predicted_aligned_error_v4.json"
        res = analyze_pae_matrix(pae_path)

        self.assertEqual(res["domain_count"], 0)
        self.assertIn("Unstructured", res["overall_pae_status"])
        self.assertGreater(len(res["warnings"]), 0)

    def test_cli_ascii_and_cp1252_stdio_and_fail_closed_flags(self):
        script = str(SCRIPTS_DIR / "analyze_pae.py")
        pae_path = str(self.sample_dir / "AF-SYNTH01-F1-predicted_aligned_error_v4.json")

        for encoding in ("ascii", "cp1252"):
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = encoding
            proc = subprocess.run([sys.executable, script, pae_path], capture_output=True, env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))

        bad = subprocess.run([sys.executable, script, pae_path, "--json-out", ""], capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)

        nested_out = self.tmp_dir / "nested" / "pae.json"
        ok = subprocess.run([sys.executable, script, pae_path, "--json-out", str(nested_out)], capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertTrue(nested_out.is_file())

    def test_rejects_missing_distance_in_triplet_list_and_non_positive_max_pae(self):
        with self.assertRaises(ValueError):
            parse_flattened_pae_list([{"residue1": 1, "residue2": 1}])

        for bad_max in (0, -5.0, False):
            with self.subTest(bad_max=bad_max):
                pae_path = self.tmp_dir / f"bad_max_{bad_max}.json"
                payload = [{"predicted_aligned_error": [[0.5, 2.0], [2.0, 0.5]], "max_predicted_aligned_error": bad_max}]
                pae_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    parse_pae_file(pae_path)


if __name__ == "__main__":
    unittest.main()
