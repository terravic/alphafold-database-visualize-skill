import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from run_pipeline import run_full_pipeline


class TestRunPipeline(unittest.TestCase):
    def setUp(self):
        self.out_dir = pathlib.Path(__file__).resolve().parent.parent / "test_output" / "test_pipe_tmp"
        self.out_dir.mkdir(parents=True, exist_ok=True)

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


if __name__ == "__main__":
    unittest.main()
