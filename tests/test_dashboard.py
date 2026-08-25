import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from generate_dashboard import generate_dashboard


class TestGenerateDashboard(unittest.TestCase):
    def setUp(self):
        self.sample_dir = pathlib.Path(__file__).resolve().parent.parent / "sample_data"
        self.out_dir = pathlib.Path(__file__).resolve().parent.parent / "test_output" / "test_dash_tmp"
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def test_generate_dashboard_synth01(self):
        pdb_p = self.sample_dir / "AF-SYNTH01-F1-model_v4.pdb"
        meta_p = self.sample_dir / "AF-SYNTH01-F1-metadata.json"
        pae_p = self.sample_dir / "AF-SYNTH01-F1-predicted_aligned_error_v4.json"
        out_html = self.out_dir / "dashboard_test.html"

        result_path = generate_dashboard(
            pdb_path=pdb_p,
            cif_path=None,
            metadata_path=meta_p,
            pae_path=pae_p,
            output_html_path=out_html
        )

        self.assertTrue(result_path.exists())
        content = result_path.read_text(encoding="utf-8")
        self.assertIn("<!DOCTYPE html>", content)
        self.assertIn("3Dmol", content)
        self.assertIn("pae-canvas", content)
        self.assertIn("plddt-canvas", content)
        self.assertIn("SYNTH01", content)
        self.assertIn("SYNK1", content)


if __name__ == "__main__":
    unittest.main()
