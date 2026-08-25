import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from analyze_pae import (
    analyze_pae_matrix,
    detect_domain_boundaries,
    parse_flattened_pae_dict,
    parse_pae_file,
)


class TestAnalyzePae(unittest.TestCase):
    def setUp(self):
        self.sample_dir = pathlib.Path(__file__).resolve().parent.parent / "sample_data"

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


if __name__ == "__main__":
    unittest.main()
