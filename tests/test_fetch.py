import gzip
import http.client
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
import fetch_structure
from fetch_structure import fetch_alphafold_data, load_mock_prediction, make_request


class TestFetchStructure(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.output_dir = pathlib.Path(self._tmp.name)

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

    def test_rejects_invalid_uniprot_id_and_glob_injection(self):
        for bad_id in ("", "*", "../../evil", "P00520?x=1#y", "a/b/c", "AB"):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(ValueError):
                    load_mock_prediction(bad_id)
                with self.assertRaises(ValueError):
                    fetch_alphafold_data(bad_id, output_dir=self.output_dir, mock=True)

    def test_make_request_rejects_non_https_and_bad_timeout(self):
        for bad_url in ("file:///etc/passwd", "http://alphafold.ebi.ac.uk/api/prediction/P00520", "ftp://example.com/a", ""):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(ValueError):
                    make_request(bad_url)
        with self.assertRaises(ValueError):
            make_request("https://alphafold.ebi.ac.uk/api/prediction/P00520", timeout=0)
        with self.assertRaises(ValueError):
            make_request("https://alphafold.ebi.ac.uk/api/prediction/P00520", timeout=-5)

    def test_make_request_retries_timeout_and_incomplete_read(self):
        class _FakeResp:
            def __init__(self, payload):
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                if isinstance(self._payload, Exception):
                    raise self._payload
                return self._payload

        responses = [
            _FakeResp(TimeoutError("read timed out")),
            _FakeResp(http.client.IncompleteRead(b"part")),
            _FakeResp(b'[{"entryId":"AF-P00520-F1"}]'),
        ]
        with mock.patch("urllib.request.urlopen", side_effect=responses) as mocked_open, \
             mock.patch("time.sleep") as mocked_sleep:
            data = make_request("https://alphafold.ebi.ac.uk/api/prediction/P00520", timeout=5, max_retries=3)
            self.assertEqual(data, b'[{"entryId":"AF-P00520-F1"}]')
            self.assertEqual(mocked_open.call_count, 3)
            self.assertEqual(mocked_sleep.call_count, 2)

    def test_make_request_respects_retry_after_on_429(self):
        headers = http.client.HTTPMessage()
        headers["Retry-After"] = "2.5"
        err_429 = urllib.error.HTTPError(
            "https://alphafold.ebi.ac.uk/api/prediction/P00520",
            429,
            "Too Many Requests",
            headers,
            io.BytesIO(b""),
        )

        class _OkResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"ok"

        with mock.patch("urllib.request.urlopen", side_effect=[err_429, _OkResp()]), \
             mock.patch("time.sleep") as mocked_sleep:
            data = make_request("https://alphafold.ebi.ac.uk/api/prediction/P00520", max_retries=2)
            self.assertEqual(data, b"ok")
            mocked_sleep.assert_called_once_with(2.5)

    def test_entry_id_path_traversal_rejected(self):
        malicious_meta = [{
            "entryId": "../../escaped_pwn",
            "uniprotAccession": "P00520",
            "gene": "ABL1",
        }]
        with mock.patch.object(fetch_structure, "load_mock_prediction", return_value=(malicious_meta, {})):
            with self.assertRaises(ValueError):
                fetch_alphafold_data("P00520", output_dir=self.output_dir, mock=True)

    def test_null_metadata_fields_handled_safely(self):
        null_meta = [{
            "entryId": "AF-NULL01-F1",
            "uniprotAccession": None,
            "gene": None,
            "uniprotDescription": None,
            "organismScientificName": None,
            "uniprotStart": None,
            "uniprotEnd": None,
            "uniprotSequence": None,
            "globalMetricValue": None,
        }]
        with mock.patch.object(fetch_structure, "load_mock_prediction", return_value=(null_meta, {})):
            summary = fetch_alphafold_data("NULL01", output_dir=self.output_dir, mock=True)
            self.assertEqual(summary["entry_id"], "AF-NULL01-F1")
            self.assertEqual(summary["uniprot_accession"], "NULL01")
            self.assertEqual(summary["gene"], "Unknown")
            self.assertEqual(summary["protein_name"], "Unknown protein")
            self.assertEqual(summary["organism"], "Unknown organism")
            self.assertEqual(summary["sequence_length"], 0)

    def test_mock_true_never_falls_through_to_live_network(self):
        meta_with_urls = [{
            "entryId": "AF-SYNTH99-F1",
            "uniprotAccession": "SYNTH99",
            "gene": "MOCKG",
            "cifUrl": "https://alphafold.ebi.ac.uk/files/live.cif",
            "pdbUrl": "https://alphafold.ebi.ac.uk/files/live.pdb",
            "paeDocUrl": "https://alphafold.ebi.ac.uk/files/live_pae.json",
        }]
        # Empty/0-byte pdb mock and missing cif/pae mock must NOT trigger make_request
        with mock.patch.object(fetch_structure, "load_mock_prediction", return_value=(meta_with_urls, {"pdb": b""})), \
             mock.patch.object(fetch_structure, "make_request", side_effect=AssertionError("Network call in mock mode!")):
            summary = fetch_alphafold_data("SYNTH99", output_dir=self.output_dir, mock=True)
            self.assertIn("pdb", summary["files"])
            self.assertNotIn("cif", summary["files"])
            self.assertNotIn("pae", summary["files"])
            self.assertTrue(any("PAE" in w for w in summary["warnings"]))

    def test_lowercase_synth_uses_mock_without_network(self):
        with mock.patch.object(fetch_structure, "make_request", side_effect=AssertionError("Should use mock!")):
            summary = fetch_alphafold_data("synth01", output_dir=self.output_dir, mock=False)
            self.assertEqual(summary["entry_id"], "AF-SYNTH01-F1")

    def test_cli_fail_closed_flags_and_nested_json_out(self):
        script = str(SCRIPTS_DIR / "fetch_structure.py")
        for bad_args in (
            ["SYNTH01", "-o", "", "--mock"],
            ["SYNTH01", "-o", str(self.output_dir), "--mock", "--timeout", "0"],
            ["SYNTH01", "-o", str(self.output_dir), "--mock", "--timeout", "-5"],
            ["SYNTH01", "-o", str(self.output_dir), "--mock", "--json-out", ""],
        ):
            with self.subTest(bad_args=bad_args):
                proc = subprocess.run([sys.executable, script, *bad_args], capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0)

        nested_json = self.output_dir / "nested" / "sub" / "summary.json"
        proc = subprocess.run(
            [sys.executable, script, "SYNTH01", "-o", str(self.output_dir / "out"), "--mock", "--json-out", str(nested_json)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(nested_json.is_file())
        parsed = json.loads(nested_json.read_text(encoding="utf-8"))
        self.assertEqual(parsed["entry_id"], "AF-SYNTH01-F1")

    def test_rejects_invalid_file_format_and_non_finite_timeout(self):
        with self.assertRaises(ValueError):
            fetch_alphafold_data("SYNTH01", output_dir=self.output_dir, file_format="invalid", mock=True)
        for bad_timeout in (float("nan"), float("inf"), float("-inf"), True, "30"):
            with self.subTest(bad_timeout=bad_timeout):
                with self.assertRaises(ValueError):
                    make_request("https://alphafold.ebi.ac.uk/api/prediction/P00520", timeout=bad_timeout)
                with self.assertRaises(ValueError):
                    fetch_alphafold_data("SYNTH01", output_dir=self.output_dir, mock=True, timeout=bad_timeout)

    def test_make_request_retries_truncated_gzip_payload(self):
        gz_headers = http.client.HTTPMessage()
        gz_headers["Content-Encoding"] = "gzip"
        valid_gz = gzip.compress(b"ok-gzip")
        truncated_gz = valid_gz[:12]

        class _GzResp:
            def __init__(self, payload):
                self._payload = payload
                self.headers = gz_headers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return self._payload

        with mock.patch("urllib.request.urlopen", side_effect=[_GzResp(truncated_gz), _GzResp(valid_gz)]), \
             mock.patch("time.sleep") as mocked_sleep:
            data = make_request("https://alphafold.ebi.ac.uk/api/prediction/P00520", max_retries=2)
            self.assertEqual(data, b"ok-gzip")
            mocked_sleep.assert_called_once()

    def test_parallel_live_download_leaves_no_partial_model_files_on_failure(self):
        live_meta = [{
            "entryId": "AF-LIVE01-F1",
            "uniprotAccession": "LIVE01",
            "gene": "LIVEG",
            "cifUrl": "https://alphafold.ebi.ac.uk/files/live.cif",
            "pdbUrl": "https://alphafold.ebi.ac.uk/files/live.pdb",
            "paeDocUrl": None,
        }]

        def fake_request(url, timeout=30, max_retries=3):
            if url.endswith(".cif"):
                return b"data_LIVE01\n"
            raise RuntimeError("simulated pdb download failure")

        with mock.patch.object(fetch_structure, "_fetch_metadata_list", return_value=(live_meta, {})), \
             mock.patch.object(fetch_structure, "make_request", side_effect=fake_request):
            with self.assertRaises(RuntimeError):
                fetch_alphafold_data("LIVE01", output_dir=self.output_dir, file_format="both", mock=False)
            self.assertFalse((self.output_dir / "AF-LIVE01-F1-model.cif").exists())
            self.assertFalse((self.output_dir / "AF-LIVE01-F1-model.pdb").exists())
            self.assertEqual(list(self.output_dir.glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
