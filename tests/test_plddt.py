import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
from analyze_plddt import (
    analyze_plddt_scores,
    extract_plddt,
    find_segments,
    iter_cif_loop_rows,
    parse_plddt_from_cif,
    parse_plddt_from_pdb,
)


class TestAnalyzePlddt(unittest.TestCase):
    def setUp(self):
        self.sample_dir = REPO_ROOT / "sample_data"
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = pathlib.Path(self._tmp.name)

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

    def test_extract_plddt_real_afdb_metadata_finds_model_v4(self):
        # Real AFDB metadata lacks synthetic plddtScores; must find *-model_v4.pdb
        meta_data = json.loads((self.sample_dir / "AF-SYNTH01-F1-metadata.json").read_text(encoding="utf-8"))
        meta_data[0].pop("plddtScores", None)
        meta_path = self.tmp_dir / "AF-SYNTH01-F1-metadata.json"
        meta_path.write_text(json.dumps(meta_data), encoding="utf-8")
        shutil.copy(
            self.sample_dir / "AF-SYNTH01-F1-model_v4.pdb",
            self.tmp_dir / "AF-SYNTH01-F1-model_v4.pdb",
        )
        scores, _ = extract_plddt(meta_path)
        self.assertEqual(len(scores), 180)

    def test_extract_plddt_fails_closed_without_companion_model(self):
        # Must NOT collapse to bogus 1-residue [globalMetricValue]
        meta_path = self.tmp_dir / "AF-REAL01-F1-metadata.json"
        meta_path.write_text(json.dumps([{"entryId": "AF-REAL01-F1", "globalMetricValue": 85.0}]), encoding="utf-8")
        with self.assertRaises(ValueError):
            extract_plddt(meta_path)

    def test_parse_pdb_ignores_hetatm_calcium_and_altloc_b(self):
        pdb_text = "\n".join([
            "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 91.50           C",
            "ATOM      2  CA BALA A   2       1.000   2.000   3.000  0.50 40.00           C",
            "ATOM      3  CA AALA A   2       1.000   2.000   3.000  0.50 88.00           C",
            "HETATM    4 CA    CA A 301       5.000   6.000   7.000  1.00 10.00          CA",
        ]) + "\n"
        pdb_path = self.tmp_dir / "hetatm.pdb"
        pdb_path.write_text(pdb_text, encoding="utf-8")
        res = parse_plddt_from_pdb(pdb_path)
        self.assertEqual(res, [(1, "ALA", 91.5), (2, "ALA", 88.0)])

    def test_parse_cif_ignores_hetatm_and_exits_at_next_category(self):
        cif_text = "\n".join([
            "data_TEST",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_seq_id",
            "_atom_site.B_iso_or_equiv",
            "ATOM CA . ALA 1 92.0",
            "HETATM CA . CA 301 12.0",
            "_other_cat.col1 val1",
            "ATOM CA . GLY 2 50.0",
        ]) + "\n"
        cif_path = self.tmp_dir / "hetatm.cif"
        cif_path.write_text(cif_text, encoding="utf-8")
        res = parse_plddt_from_cif(cif_path)
        self.assertEqual(res, [(1, "ALA", 92.0)])

    def test_utf8_bom_json_and_nan_rejection(self):
        bom_path = self.tmp_dir / "bom-metadata.json"
        bom_path.write_bytes(b"\xef\xbb\xbf" + json.dumps([{"entryId": "AF-B1-F1", "plddtScores": [90.0, 80.0]}]).encode("utf-8"))
        scores, _ = extract_plddt(bom_path)
        self.assertEqual(scores, [90.0, 80.0])

        with self.assertRaises(ValueError):
            analyze_plddt_scores([90.0, float("nan")])
        with self.assertRaises(ValueError):
            analyze_plddt_scores([90.0, float("inf")])

    def test_cli_json_out_fail_closed_and_nested_parent(self):
        script = str(SCRIPTS_DIR / "analyze_plddt.py")
        meta_path = str(self.sample_dir / "AF-SYNTH01-F1-metadata.json")
        bad = subprocess.run([sys.executable, script, meta_path, "--json-out", ""], capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)

        nested_out = self.tmp_dir / "deep" / "plddt.json"
        ok = subprocess.run([sys.executable, script, meta_path, "--json-out", str(nested_out)], capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertTrue(nested_out.is_file())

    def test_extract_plddt_rejects_bool_and_null_in_json_scores(self):
        for bad_scores in ([90.0, True], [90.0, None], [90.0, "bad"]):
            with self.subTest(bad_scores=bad_scores):
                p = self.tmp_dir / "bad_scores-metadata.json"
                p.write_text(json.dumps([{"entryId": "AF-BAD1-F1", "plddtScores": bad_scores}]), encoding="utf-8")
                with self.assertRaises(ValueError):
                    extract_plddt(p)

    def test_utf8_bom_pdb_and_cif_preserve_first_residue(self):
        pdb_text = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 91.50           C\n"
        pdb_path = self.tmp_dir / "bom.pdb"
        pdb_path.write_bytes(b"\xef\xbb\xbf" + pdb_text.encode("utf-8"))
        self.assertEqual(parse_plddt_from_pdb(pdb_path), [(1, "ALA", 91.5)])

        cif_text = (
            "loop_\n"
            "_atom_site.group_PDB\n"
            "_atom_site.label_atom_id\n"
            "_atom_site.label_comp_id\n"
            "_atom_site.label_seq_id\n"
            "_atom_site.B_iso_or_equiv\n"
            "ATOM CA ALA 1 92.5\n"
        )
        cif_path = self.tmp_dir / "bom.cif"
        cif_path.write_bytes(b"\xef\xbb\xbf" + cif_text.encode("utf-8"))
        self.assertEqual(parse_plddt_from_cif(cif_path), [(1, "ALA", 92.5)])

    def test_companion_model_version_numeric_sort_prefers_v10_over_v4(self):
        meta_path = self.tmp_dir / "AF-VTEST-F1-metadata.json"
        meta_path.write_text(json.dumps([{"entryId": "AF-VTEST-F1"}]), encoding="utf-8")
        (self.tmp_dir / "AF-VTEST-F1-model_v4.pdb").write_text(
            "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 50.00           C\n",
            encoding="utf-8",
        )
        (self.tmp_dir / "AF-VTEST-F1-model_v10.pdb").write_text(
            "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 95.00           C\n",
            encoding="utf-8",
        )
        scores, _ = extract_plddt(meta_path)
        self.assertEqual(scores, [95.0])

    def test_iter_cif_loop_rows_supports_single_row_key_value_block(self):
        lines = [
            "data_TEST",
            "_struct_conf.conf_type_id HELX_P",
            "_struct_conf.beg_label_seq_id 2",
            "_struct_conf.end_label_seq_id 5",
            "#",
        ]
        rows = list(iter_cif_loop_rows(lines, "_struct_conf."))
        self.assertEqual(len(rows), 1)
        cols, parts = rows[0]
        self.assertEqual(parts[cols["_struct_conf.conf_type_id"]], "HELX_P")
        self.assertEqual(parts[cols["_struct_conf.beg_label_seq_id"]], "2")
        self.assertEqual(parts[cols["_struct_conf.end_label_seq_id"]], "5")


if __name__ == "__main__":
    unittest.main()
