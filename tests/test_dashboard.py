import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from generate_dashboard import build_downstream_recommendation, extract_secondary_structure, generate_dashboard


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

    def test_design_spec_tokens_typography_and_icon_only_theme_selector(self):
        pdb_p = self.sample_dir / "AF-SYNTH01-F1-model_v4.pdb"
        meta_p = self.sample_dir / "AF-SYNTH01-F1-metadata.json"
        pae_p = self.sample_dir / "AF-SYNTH01-F1-predicted_aligned_error_v4.json"
        out_html = self.out_dir / "design_check.html"

        generate_dashboard(pdb_path=pdb_p, cif_path=None, metadata_path=meta_p, pae_path=pae_p, output_html_path=out_html)
        html_text = out_html.read_text(encoding="utf-8")

        # Typography per DESIGN.md (no Inter/Roboto)
        for font in ("DM Sans", "Instrument Serif", "IBM Plex Mono", "tabular-nums"):
            self.assertIn(font, html_text)
        self.assertNotIn("Roboto", html_text)

        # Light, Dark, and Semantic Data Visualization Hex Tokens
        for token in (
            "#FAFAF9", "#FFFFFF", "#E7E5E4", "#1C1917", "#787774",
            "#0D0E11", "#16171D", "#292A30", "#ECE8E2", "#9A9895",
            "#0D9488", "#D97706", "#4F46E5", "#059669", "#E11D48",
        ):
            self.assertIn(token, html_text)

        # Three icon-only theme buttons (zero visible text inside each button)
        for mode in ("light", "dark", "system"):
            pattern = rf'<button[^>]*id="theme-btn-{mode}"[^>]*>(.*?)</button>'
            match = re.search(pattern, html_text, re.S)
            self.assertIsNotNone(match, f"Missing theme button for {mode}")
            inner = match.group(1)
            self.assertIn("<svg", inner)
            visible_text = re.sub(r"<[^>]+>", "", inner).strip()
            self.assertEqual(visible_text, "", f"Theme button {mode} must contain icon only, got {visible_text!r}")

        # Real-time OS theme tracking + embedded system_theme fallback
        self.assertIn("prefers-color-scheme: dark", html_text)
        data_match = re.search(r'<script type="application/json" id="alphafold-data">(.*?)</script>', html_text, re.S)
        payload = json.loads(data_match.group(1))
        self.assertIn(payload["system_theme"], ("light", "dark"))

        # 3D camera controls (Spin, Zoom In, Zoom Out, Reset View) and detail toggles
        for control_id in (
            'id="spin-btn"',
            'id="zoom-in-btn"',
            'id="zoom-out-btn"',
            'id="reset-view-btn"',
            'id="focus-select"',
            'id="detail-sidechains-chk"',
            'id="detail-surface-chk"',
            'id="detail-labels-chk"',
            'id="detail-dim-idr-chk"',
            'id="pae-zoom-in-btn"',
            'id="pae-zoom-out-btn"',
            'id="pae-zoom-reset-btn"',
            'id="overlay-pae-grid-chk"',
        ):
            self.assertIn(control_id, html_text)

        # Rich 3D style & chemistry color options and 2D quantitative axis labels
        for marker in ("cartoon_sidechains", "ball_stick", "chemistry", "Aligned Residue", "Scored Residue", "Residue Position"):
            self.assertIn(marker, html_text)

        # Secondary structure payload embedded & applied to 3Dmol + shaded 3D Canvas
        self.assertIn("secondary_structure", payload)
        self.assertEqual(len(payload["secondary_structure"]), payload["sequence_length"])
        self.assertIn("applySecondaryStructureToModel", html_text)
        self.assertIn("drawShadedSphere", html_text)

    def test_extract_secondary_structure_from_cif_struct_conf(self):
        sample_cif = (
            "loop_\n"
            "_struct_conf.conf_type_id\n"
            "_struct_conf.beg_label_seq_id\n"
            "_struct_conf.end_label_seq_id\n"
            "HELX_P 2 5\n"
            "STRN 7 9\n"
            "#\n"
        )
        ss = extract_secondary_structure("", sample_cif, seq_len=10, residue_start=1)
        self.assertEqual(ss, "chhhhcsssc")

    def test_sse_rejects_cross_origin_and_opaque_origin_urls(self):
        pdb_p = self.sample_dir / "AF-SYNTH01-F1-model_v4.pdb"
        meta_p = self.sample_dir / "AF-SYNTH01-F1-metadata.json"
        out_html = self.out_dir / "sse_check.html"
        generate_dashboard(pdb_path=pdb_p, cif_path=None, metadata_path=meta_p, pae_path=None, output_html_path=out_html)
        html_text = out_html.read_text(encoding="utf-8")

        self.assertIn("new URL(sseUrl, window.location.href)", html_text)
        self.assertIn("resolved.origin !== window.location.origin", html_text)
        self.assertIn("window.location.origin === 'null'", html_text)

        node_bin = shutil.which("node")
        if node_bin:
            fn_match = re.search(r"function initOptionalSse\(\)\s*\{.*?\n    \}", html_text, re.S)
            self.assertIsNotNone(fn_match)
            probe_js = (
                fn_match.group(0)
                + "\n"
                + """
const assert = require('assert');
function runCase(loc, query) {
  const opened = [];
  global.window = {
    location: Object.assign({ protocol: 'https:', origin: 'https://trusted.example', href: 'https://trusted.example/dashboard.html' + query, search: query }, loc),
    applyDashboardState() {}
  };
  global.EventSource = function(u) { opened.push(u); };
  initOptionalSse();
  return opened;
}
assert.deepStrictEqual(runCase({}, '?sse=https://evil.example/stream'), []);
assert.deepStrictEqual(runCase({}, '?sse=//evil.example/stream'), []);
assert.deepStrictEqual(runCase({}, '?sse=javascript:alert(1)'), []);
assert.deepStrictEqual(runCase({ origin: 'null' }, '?sse=/events'), []);
assert.deepStrictEqual(runCase({}, '?sse=/events'), ['https://trusted.example/events']);
"""
            )
            proc = subprocess.run([node_bin, "-e", probe_js], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_committed_dashboard_in_sync_for_idr_fields_and_sse_guard(self):
        committed = REPO_ROOT / "dashboard.html"
        self.assertTrue(committed.is_file())
        html_text = committed.read_text(encoding="utf-8")
        self.assertIn("seg.start_res", html_text)
        self.assertIn("seg.end_res", html_text)
        self.assertNotIn("seg.start - 1", html_text)
        self.assertNotIn("seg.end - 1", html_text)
        self.assertIn("resolved.origin !== window.location.origin", html_text)
        self.assertIn("focus-visible", html_text)
        self.assertIn('role="img"', html_text)
        self.assertIn("tr.tabIndex = 0;", html_text)
        self.assertIn("aria-selected", html_text)

    def test_explicit_missing_pdb_or_cif_fails_closed(self):
        pdb_p = self.sample_dir / "AF-SYNTH01-F1-model_v4.pdb"
        meta_p = self.sample_dir / "AF-SYNTH01-F1-metadata.json"
        out_html = self.out_dir / "fail_closed.html"

        with self.assertRaises(FileNotFoundError):
            generate_dashboard(
                pdb_path=pdb_p,
                cif_path=self.out_dir / "nonexistent.cif",
                metadata_path=meta_p,
                pae_path=None,
                output_html_path=out_html,
            )

        precomputed_plddt = {
            "sequence_length": 2,
            "mean_plddt": 90.0,
            "median_plddt": 90.0,
            "min_plddt": 90.0,
            "max_plddt": 90.0,
            "std_plddt": 0.0,
            "distribution": {
                "very_high_gt_90": {"count": 2, "percentage": 100.0},
                "confident_70_90": {"count": 0, "percentage": 0.0},
                "low_50_70": {"count": 0, "percentage": 0.0},
                "very_low_lt_50": {"count": 0, "percentage": 0.0},
                "total_structured_ge_70": {"count": 2, "percentage": 100.0},
            },
            "classification": "Well-Folded / Highly Structured",
            "conclusion": "Well folded.",
            "disordered_regions": [],
            "short_flexible_loops": [],
            "structured_blocks": [],
            "warnings": [],
            "per_residue_plddt": [90.0, 90.0],
        }
        with self.assertRaises(FileNotFoundError):
            generate_dashboard(
                pdb_path=self.out_dir / "nonexistent.pdb",
                cif_path=None,
                metadata_path=meta_p,
                pae_path=None,
                output_html_path=out_html,
                plddt_res=precomputed_plddt,
            )

    def test_single_row_cif_secondary_structure_and_utf8_bom_pdb(self):
        single_row_cif = (
            "_struct_conf.conf_type_id HELX_P\n"
            "_struct_conf.beg_auth_seq_id 3\n"
            "_struct_conf.end_auth_seq_id 6\n"
            "#\n"
        )
        self.assertEqual(extract_secondary_structure("", single_row_cif, seq_len=8, residue_start=1), "cchhhhcc")

        bom_pdb = self.out_dir / "bom.pdb"
        bom_pdb.write_bytes(
            b"\xef\xbb\xbf"
            + b"ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 92.00           C\n"
        )
        meta_p = self.out_dir / "bom-metadata.json"
        meta_p.write_text(json.dumps([{"entryId": "AF-BOM1-F1", "plddtScores": [92.0]}]), encoding="utf-8")
        out_html = self.out_dir / "bom.html"
        generate_dashboard(pdb_path=bom_pdb, cif_path=None, metadata_path=meta_p, pae_path=None, output_html_path=out_html)
        html_text = out_html.read_text(encoding="utf-8")
        pdb_match = re.search(r'<script type="application/json" id="structure-pdb">(.*?)</script>', html_text, re.S)
        self.assertIsNotNone(pdb_match)
        embedded_pdb = json.loads(pdb_match.group(1))
        self.assertTrue(embedded_pdb.startswith("ATOM  "))

    def test_js_cif_fallback_coordinate_sync_and_live_state_updates(self):
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node not available")
        pdb_p = self.sample_dir / "AF-SYNTH01-F1-model_v4.pdb"
        meta_p = self.sample_dir / "AF-SYNTH01-F1-metadata.json"
        out_html = self.out_dir / "js_runtime.html"
        generate_dashboard(pdb_path=pdb_p, cif_path=None, metadata_path=meta_p, pae_path=None, output_html_path=out_html)
        html_text = out_html.read_text(encoding="utf-8")

        def extract_fn(name):
            m = re.search(rf"function {name}\([^)]*\)\s*\{{.*?\n    \}}", html_text, re.S)
            self.assertIsNotNone(m, f"Missing JS function {name}")
            return m.group(0)

        probe_js = "\n".join([
            "const assert = require('assert');",
            "let AF_DATA = { residue_start: 201, secondary_structure: 'hcs', domains: [{ domain_id: 'D1', start_res: 1, end_res: 2 }] };",
            extract_fn("residueToRelIndex"),
            extract_fn("relIndexToResidue"),
            extract_fn("getDomainIndexForResidue"),
            extract_fn("parseBackboneCoords"),
            extract_fn("plddtBadgeClass"),
            """
// Coordinate-space parity when residue_start > 1
assert.strictEqual(residueToRelIndex(201), 1);
assert.strictEqual(relIndexToResidue(1), 201);
assert.strictEqual(getDomainIndexForResidue(201), 0);
assert.strictEqual(getDomainIndexForResidue(202), 0);
assert.strictEqual(getDomainIndexForResidue(203), -1);

// CIF fallback without group_PDB, using auth_* columns, and filtering altloc B
const cif = [
  'loop_',
  '_atom_site.label_alt_id',
  '_atom_site.auth_atom_id',
  '_atom_site.auth_comp_id',
  '_atom_site.auth_seq_id',
  '_atom_site.Cartn_x',
  '_atom_site.Cartn_y',
  '_atom_site.Cartn_z',
  '_atom_site.B_iso_or_equiv',
  'A CA ALA 201 1.0 2.0 3.0 95.0',
  'B CA ALA 201 9.0 9.0 9.0 10.0',
  'A CB ALA 201 2.0 2.0 3.0 95.0',
  'A CG ALA 201 5.0 2.0 3.0 95.0',
].join('\\n');
const pts = parseBackboneCoords(cif, 'cif');
assert.strictEqual(pts.length, 1);
assert.strictEqual(pts[0].resi, 201);
assert.strictEqual(pts[0].x, 1.0);
assert.strictEqual(pts[0].b, 95.0);
assert.strictEqual(pts[0].ss, 'h');
assert.strictEqual(pts[0].sc.x, 5.0);
assert.strictEqual(plddtBadgeClass(95), 'badge-plddt-high');
assert.strictEqual(plddtBadgeClass(40), 'badge-plddt-vlow');
""",
        ])
        proc = subprocess.run([node_bin, "-e", probe_js], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
