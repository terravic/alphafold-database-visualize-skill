import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from fetch_structure import fetch_alphafold_data, load_mock_prediction


class TestFetchStructure(unittest.TestCase):
    def setUp(self):
        self.output_dir = pathlib.Path(__file__).resolve().parent.parent / "test_output" / "test_fetch_tmp"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def test_load_mock_prediction_synth01(self):
        meta, files = load_mock_prediction("SYNTH01")
        self.assertIsInstance(meta, list)
        self.assertEqual(meta[0]["uniprotAccession"], "SYNTH01")
        self.assertIn("pdb", files)
        self.assertIn("cif", files)
        self.assertIn("pae", files)

    def test_fetch_alphafold_data_mock(self):
        summary = fetch_alphafold_data("SYNTH01", output_dir=self.output_dir, mock=True)
        self.assertEqual(summary["entry_id"], "AF-SYNTH01-F1")
        self.assertEqual(summary["sequence_length"], 180)
        self.assertIn("metadata", summary["files"])
        self.assertTrue(pathlib.Path(summary["files"]["metadata"]).exists())

    def test_fetch_nonexistent_mock(self):
        with self.assertRaises(FileNotFoundError):
            load_mock_prediction("NONEXISTENT_999")


if __name__ == "__main__":
    unittest.main()
