import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from analyze_plddt import (
    analyze_plddt_scores,
    extract_plddt,
    find_segments,
    parse_plddt_from_cif,
    parse_plddt_from_pdb,
)


class TestAnalyzePlddt(unittest.TestCase):
    def setUp(self):
        self.sample_dir = pathlib.Path(__file__).resolve().parent.parent / "sample_data"

    def test_extract_plddt_from_pdb(self):
        pdb_path = self.sample_dir / "AF-SYNTH01-F1-model_v4.pdb"
        res = parse_plddt_from_pdb(pdb_path)
        self.assertEqual(len(res), 180)
        self.assertEqual(res[0][0], 1)
        self.assertGreater(res[0][2], 80.0)

    def test_extract_plddt_from_cif(self):
        cif_path = self.sample_dir / "AF-SYNTH01-F1-model_v4.cif"
        res = parse_plddt_from_cif(cif_path)
        self.assertEqual(len(res), 180)
        self.assertEqual(res[0][0], 1)

    def test_analyze_plddt_scores_structured(self):
        meta_path = self.sample_dir / "AF-SYNTH01-F1-metadata.json"
        scores, meta = extract_plddt(meta_path)
        res = analyze_plddt_scores(scores, meta)

        self.assertEqual(res["sequence_length"], 180)
        self.assertGreater(res["mean_plddt"], 80.0)
        self.assertEqual(res["classification"], "Well-Folded / Highly Structured")
        self.assertEqual(len(res["disordered_regions"]), 1)
        self.assertEqual(res["disordered_regions"][0]["start_res"], 81)
        self.assertEqual(res["disordered_regions"][0]["end_res"], 100)

    def test_analyze_plddt_scores_disordered(self):
        meta_path = self.sample_dir / "AF-SYNTH02-F1-metadata.json"
        scores, meta = extract_plddt(meta_path)
        res = analyze_plddt_scores(scores, meta)

        self.assertEqual(res["classification"], "Highly Intrinsically Disordered")
        self.assertGreater(len(res["warnings"]), 0)
        self.assertIn("EXPLICIT DISORDER WARNING", res["warnings"][0])

    def test_find_segments(self):
        vals = [90, 95, 92, 40, 35, 30, 32, 38, 90, 91]
        idrs = find_segments(vals, lambda x: x < 50, min_length=4)
        self.assertEqual(len(idrs), 1)
        self.assertEqual(idrs[0]["start_res"], 4)
        self.assertEqual(idrs[0]["end_res"], 8)
        self.assertEqual(idrs[0]["length"], 5)


if __name__ == "__main__":
    unittest.main()
