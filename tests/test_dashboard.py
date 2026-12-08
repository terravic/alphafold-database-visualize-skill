import json
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from generate_dashboard import build_downstream_recommendation, generate_dashboard


class TestGenerateDashboard(unittest.TestCase):
    def setUp(self):
        self.sample_dir = REPO_ROOT / "sample_data"
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out_dir = pathlib.Path(self._tmp.name)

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
        self.assertIn("typeof $3Dmol === 'undefined'", content)

    def test_xss_script_breakout_and_token_collision_escaped(self):
        meta_p = self.out_dir / "xss-metadata.json"
        meta_p.write_text(json.dumps([{
            "entryId": "AF-XSS01-F1",
            "gene": "GENE_TOKEN_TARGET",
            "uniprotDescription": '<img src=x onerror=alert(1)> __GENE__ </script><script>alert(1)</script>',
            "organismScientificName": "<b>Org</b>",
            "plddtScores": [92.0, 91.0, 90.0],
        }]), encoding="utf-8")
        pdb_p = self.out_dir / "xss.pdb"
        pdb_p.write_text(
            "REMARK </script><script>alert(2)</script>\n"
            "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 92.00           C\n",
            encoding="utf-8",
        )
        out_html = self.out_dir / "xss.html"
        generate_dashboard(pdb_path=pdb_p, cif_path=None, metadata_path=meta_p, pae_path=None, output_html_path=out_html)
        html_text = out_html.read_text(encoding="utf-8")

        self.assertNotIn("<img src=x onerror=alert(1)>", html_text)
        self.assertNotIn("<script>alert(1)</script>", html_text)
        self.assertNotIn("<script>alert(2)</script>", html_text)
        # __GENE__ inside protein_name must NOT be expanded to GENE_TOKEN_TARGET
        self.assertIn("&lt;img src=x onerror=alert(1)&gt; __GENE__", html_text)

        # Embedded script JSON must parse back verbatim without corruption
        pdb_match = re.search(r'<script type="application/json" id="structure-pdb">(.*?)</script>', html_text, re.S)
        data_match = re.search(r'<script type="application/json" id="alphafold-data">(.*?)</script>', html_text, re.S)
        self.assertIsNotNone(pdb_match)
        self.assertIsNotNone(data_match)
        parsed_pdb = json.loads(pdb_match.group(1))
        parsed_data = json.loads(data_match.group(1))
        self.assertIn("</script><script>alert(2)</script>", parsed_pdb)
        self.assertIn("__GENE__", parsed_data["protein_name"])

    def test_cif_embedding_and_missing_pae_support(self):
        cif_p = self.sample_dir / "AF-SYNTH01-F1-model_v4.cif"
        meta_p = self.sample_dir / "AF-SYNTH01-F1-metadata.json"
        out_html = self.out_dir / "cif_no_pae.html"

        generate_dashboard(pdb_path=None, cif_path=cif_p, metadata_path=meta_p, pae_path=None, output_html_path=out_html)
        html_text = out_html.read_text(encoding="utf-8")

        pdb_match = re.search(r'<script type="application/json" id="structure-pdb">(.*?)</script>', html_text, re.S)
        data_match = re.search(r'<script type="application/json" id="alphafold-data">(.*?)</script>', html_text, re.S)
        self.assertIsNotNone(pdb_match)
        self.assertIsNotNone(data_match)
        embedded_cif = json.loads(pdb_match.group(1))
        payload = json.loads(data_match.group(1))

        self.assertIn("data_AF_SYNTH01_F1", embedded_cif)
        self.assertEqual(payload["structure_format"], "cif")
        self.assertEqual(payload["overall_pae_status"], "PAE Data Unavailable")
        self.assertEqual(payload["pae_matrix"], [])

    def test_null_metadata_fields_and_large_pae_downsampling(self):
        meta_p = self.out_dir / "null-metadata.json"
        meta_p.write_text(json.dumps([{
            "entryId": None,
            "gene": None,
            "uniprotDescription": None,
            "organismScientificName": None,
            "uniprotStart": None,
            "plddtScores": [90.0] * 500,
        }]), encoding="utf-8")
        pae_res = {
            "sequence_length": 500,
            "max_pae_scale": 31.75,
            "detected_domains": [],
            "domain_count": 0,
            "inter_domain_flexibility": [],
            "overall_pae_status": "Unstructured / Disordered (No Rigid Domains Detected)",
            "conclusion": "No rigid domains.",
            "warnings": [],
            "matrix": [[20.0] * 500 for _ in range(500)],
        }
        out_html = self.out_dir / "null_large.html"
        generate_dashboard(pdb_path=None, cif_path=None, metadata_path=meta_p, pae_path=None, output_html_path=out_html, pae_res=pae_res)
        html_text = out_html.read_text(encoding="utf-8")
        data_match = re.search(r'<script type="application/json" id="alphafold-data">(.*?)</script>', html_text, re.S)
        payload = json.loads(data_match.group(1))
        self.assertEqual(payload["gene"], "N/A")
        self.assertEqual(len(payload["pae_matrix"]), 400)
        self.assertEqual(payload["pae_orig_length"], 500)

    def test_downstream_recommendation_never_contradicts_zero_domains_or_missing_pae(self):
        mixed_plddt = {"classification": "Mixed Architecture (Structured Domains with Flexible/Disordered Linkers)"}
        zero_dom_pae = {"domain_count": 0, "overall_pae_status": "Unstructured / Disordered (No Rigid Domains Detected)"}
        rec_zero = build_downstream_recommendation(mixed_plddt, zero_dom_pae)
        self.assertIn("not recommended", rec_zero)

        missing_pae = {"domain_count": 0, "overall_pae_status": "PAE Data Unavailable"}
        rec_missing = build_downstream_recommendation({"classification": "Well-Folded / Highly Structured"}, missing_pae)
        self.assertIn("PAE matrix is unavailable", rec_missing)

    def test_cli_optional_pae_and_fail_closed_flags(self):
        script = str(SCRIPTS_DIR / "generate_dashboard.py")
        meta_p = str(self.sample_dir / "AF-SYNTH01-F1-metadata.json")
        cif_p = str(self.sample_dir / "AF-SYNTH01-F1-model_v4.cif")
        out_html = str(self.out_dir / "cli_dash.html")

        ok = subprocess.run([sys.executable, script, "-m", meta_p, "--cif", cif_p, "-o", out_html], capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertTrue(pathlib.Path(out_html).is_file())

        bad = subprocess.run([sys.executable, script, "-m", meta_p, "-p", "", "-o", out_html], capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
