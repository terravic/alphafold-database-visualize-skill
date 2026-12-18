#!/usr/bin/env python3
"""
fetch_structure.py

Retrieves AlphaFold predicted structure files (mmCIF, PDB), Predicted Aligned Error
(PAE) matrices, and API metadata for a specified UniProt Accession ID from the
AlphaFold Protein Structure Database (https://alphafold.ebi.ac.uk).
"""

import argparse
import concurrent.futures
import datetime
import email.utils
import gzip
import http.client
import json
import math
import os
import pathlib
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any, Dict, List, Optional, Tuple

AFDB_API_BASE = "https://alphafold.ebi.ac.uk/api/prediction"
USER_AGENT = "AlphaFoldDatabaseVisualizeSkill/1.0 (Biological Agent Workflow; standard-python)"
UNIPROT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,20}$")
SAFE_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
VALID_FORMATS = frozenset({"cif", "pdb", "both"})
RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_AFTER_STATUSES = frozenset({429, 503})


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on ASCII or legacy Windows console encodings."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_timeout(timeout: Any) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")
    return float(timeout)


def _atomic_write_bytes(dest: pathlib.Path, data: bytes) -> None:
    """Write bytes atomically via temp file + os.replace (safe on POSIX and Windows)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(str(tmp_path), str(dest))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_text(dest: pathlib.Path, text: str) -> None:
    _atomic_write_bytes(dest, text.encode("utf-8"))


def _validate_uniprot_id(uniprot_id: str) -> str:
    clean_id = uniprot_id.strip()
    if not UNIPROT_ID_RE.match(clean_id):
        raise ValueError(
            f"Invalid UniProt ID {uniprot_id!r}. Expected 4-20 alphanumeric, '_', or '-' characters."
        )
    return clean_id


def _validate_entry_id(entry_id: str) -> str:
    clean_entry = entry_id.strip()
    if (
        not clean_entry
        or not SAFE_ENTRY_ID_RE.match(clean_entry)
        or ".." in clean_entry
        or clean_entry.startswith(".")
    ):
        raise ValueError(f"Unsafe or invalid AlphaFold entryId: {entry_id!r}")
    return clean_entry


def _safe_output_path(output_dir: pathlib.Path, filename: str) -> pathlib.Path:
    base = output_dir.resolve()
    dest = (base / filename).resolve()
    if os.path.commonpath([str(base), str(dest)]) != str(base) or dest == base:
        raise ValueError(f"Refusing to write outside output directory: {filename!r}")
    return dest


def _parse_retry_after(err: urllib.error.HTTPError, default_delay: float) -> float:
    if not err.headers:
        return default_delay
    raw = err.headers.get("Retry-After")
    if raw is None:
        return default_delay
    text = raw.strip()
    try:
        seconds = float(text)
        if math.isfinite(seconds):
            return max(0.0, min(60.0, seconds))
        return default_delay
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        delta = (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        return max(0.0, min(60.0, delta))
    except (TypeError, ValueError):
        return default_delay


def make_request(url: str, timeout: int = 30, max_retries: int = 3) -> bytes:
    """Execute HTTPS GET request with exponential backoff and rate-limit handling."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Unsupported or unsafe URL (HTTPS required): {url!r}")
    timeout = _validate_timeout(timeout)
    if not _is_int(max_retries) or max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries!r}")

    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "*/*", "Accept-Encoding": "gzip"},
    )
    delay = 1.0
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                payload = response.read()
                headers = getattr(response, "headers", None)
                encoding = headers.get("Content-Encoding", "") if headers else ""
                if "gzip" in encoding.lower():
                    return gzip.decompress(payload)
                return payload
        except urllib.error.HTTPError as err:
            try:
                if err.code == 404:
                    raise FileNotFoundError(f"Resource not found at {url} (HTTP 404).") from err
                if err.code in RETRYABLE_HTTP_STATUSES and attempt < max_retries - 1:
                    sleep_time = _parse_retry_after(err, delay) if err.code in RETRY_AFTER_STATUSES else delay
                    err.close()
                    time.sleep(sleep_time)
                    delay *= 2.0
                    continue
                raise RuntimeError(f"HTTP request failed with status {err.code}: {err.reason}") from err
            finally:
                err.close()
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError, EOFError, zlib.error) as err:
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise RuntimeError(f"Network connection error: {getattr(err, 'reason', err)}") from err
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts.")


def _resolve_mock_metadata_path(sample_dir: pathlib.Path, clean_id: str, raw_id: str) -> pathlib.Path:
    direct = sample_dir / f"AF-{clean_id}-F1-metadata.json"
    if direct.is_file():
        return direct
    if sample_dir.is_dir():
        # Exact token match without glob wildcards to prevent glob injection
        needle = f"-{clean_id}-"
        candidates = sorted(
            p for p in sample_dir.iterdir()
            if p.name.endswith("-metadata.json") and needle in p.name.upper() and p.is_file()
        )
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"No synthetic mock data found for ID '{raw_id}' in {sample_dir}")


def load_mock_prediction(uniprot_id: str, sample_dir: Optional[pathlib.Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, bytes]]:
    """Load synthetic fixture data for testing without internet access."""
    if sample_dir is None:
        sample_dir = pathlib.Path(__file__).resolve().parent.parent / "sample_data"

    clean_id = _validate_uniprot_id(uniprot_id).upper()
    meta_path = _resolve_mock_metadata_path(sample_dir, clean_id, uniprot_id)

    meta_data = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    if not isinstance(meta_data, list) or not meta_data or not isinstance(meta_data[0], dict):
        raise ValueError(f"Malformed synthetic metadata in {meta_path}")
    entry_id = _validate_entry_id(str(meta_data[0].get("entryId") or f"AF-{clean_id}-F1"))

    file_bytes: Dict[str, bytes] = {}
    for key, filename in (
        ("pdb", f"{entry_id}-model_v4.pdb"),
        ("cif", f"{entry_id}-model_v4.cif"),
        ("pae", f"{entry_id}-predicted_aligned_error_v4.json"),
    ):
        artifact_path = sample_dir / filename
        if artifact_path.is_file():
            file_bytes[key] = artifact_path.read_bytes()

    return meta_data, file_bytes


def _fetch_metadata_list(
    clean_id: str,
    *,
    is_mock: bool,
    timeout: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, bytes]]:
    if is_mock:
        return load_mock_prediction(clean_id)
    api_url = f"{AFDB_API_BASE}/{urllib.parse.quote(clean_id, safe='')}"
    try:
        raw_json = make_request(api_url, timeout=timeout)
        return json.loads(raw_json.decode("utf-8-sig")), {}
    except FileNotFoundError:
        raise ValueError(
            f"UniProt ID '{clean_id}' was not found in the AlphaFold Database. "
            f"Please verify that this is a valid UniProt accession at https://www.uniprot.org/uniprotkb/{clean_id}."
        )
    except Exception as err:
        raise RuntimeError(f"Failed to query AlphaFold API for '{clean_id}': {err}") from err


def _resolve_sequence_length(primary_entry: Dict[str, Any]) -> int:
    seq_start = primary_entry.get("uniprotStart")
    seq_end = primary_entry.get("uniprotEnd")
    if _is_int(seq_start) and _is_int(seq_end) and seq_end >= seq_start:
        return seq_end - seq_start + 1
    seq_raw = primary_entry.get("uniprotSequence")
    return len(seq_raw) if isinstance(seq_raw, str) else 0


def fetch_alphafold_data(
    uniprot_id: str,
    output_dir: pathlib.Path,
    file_format: str = "both",
    mock: bool = False,
    timeout: int = 30
) -> Dict[str, Any]:
    """
    Fetch metadata, structure file, and PAE matrix for a given UniProt ID.
    """
    clean_id = _validate_uniprot_id(uniprot_id)
    if not str(output_dir).strip():
        raise ValueError("output_dir must be a non-empty directory path.")
    if file_format not in VALID_FORMATS:
        raise ValueError(f"Unsupported file_format {file_format!r}. Expected one of: {', '.join(sorted(VALID_FORMATS))}.")
    timeout = _validate_timeout(timeout)

    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    warnings_list: List[str] = []
    is_mock = bool(mock) or clean_id.upper().startswith("SYNTH")
    metadata_list, mock_files = _fetch_metadata_list(clean_id, is_mock=is_mock, timeout=timeout)

    if not metadata_list or not isinstance(metadata_list, list):
        raise ValueError(f"No AlphaFold predictions available for UniProt ID '{clean_id}'.")

    primary_entry = metadata_list[0]
    if not isinstance(primary_entry, dict):
        raise ValueError(f"Malformed AlphaFold metadata entry for '{clean_id}': expected JSON object.")

    entry_id = _validate_entry_id(str(primary_entry.get("entryId") or f"AF-{clean_id}-F1"))
    uniprot_accession = str(primary_entry.get("uniprotAccession") or clean_id)
    gene = str(primary_entry.get("gene") or "Unknown")
    protein_name = str(primary_entry.get("uniprotDescription") or "Unknown protein")
    organism = str(primary_entry.get("organismScientificName") or "Unknown organism")
    seq_len = _resolve_sequence_length(primary_entry)

    if len(metadata_list) > 1:
        frag_ids = [
            str(e.get("entryId") or "unknown")
            for e in metadata_list
            if isinstance(e, dict)
        ]
        warnings_list.append(
            f"[!] WARNING: Large protein (>2700 residues or fragmented). Found {len(metadata_list)} "
            f"fragments ({', '.join(frag_ids)}). Processing primary fragment '{entry_id}'."
        )

    if clean_id.upper() != uniprot_accession.upper():
        warnings_list.append(
            f"[!] WARNING: Query identifier '{clean_id}' resolved to canonical accession '{uniprot_accession}'."
        )

    metadata_path = _safe_output_path(output_dir, f"{entry_id}-metadata.json")
    _atomic_write_text(metadata_path, json.dumps(metadata_list, indent=2))

    downloaded_files: Dict[str, str] = {"metadata": str(metadata_path)}
    artifact_specs = [
        ("cif", f"{entry_id}-model.cif", primary_entry.get("cifUrl"), ("cif", "both"), None, None),
        ("pdb", f"{entry_id}-model.pdb", primary_entry.get("pdbUrl"), ("pdb", "both"), None, None),
        (
            "pae",
            f"{entry_id}-predicted_aligned_error.json",
            primary_entry.get("paeDocUrl"),
            ("cif", "pdb", "both"),
            "[!] WARNING: No mock PAE file available for this entry.",
            "[!] WARNING: No PAE document URL provided in AlphaFold metadata.",
        ),
    ]

    if is_mock:
        for key, filename, _url, allowed_formats, missing_mock_warn, _missing_live_warn in artifact_specs:
            if file_format not in allowed_formats:
                continue
            if key in mock_files:
                dest = _safe_output_path(output_dir, filename)
                _atomic_write_bytes(dest, mock_files[key])
                downloaded_files[key] = str(dest)
            elif missing_mock_warn:
                warnings_list.append(missing_mock_warn)
    else:
        live_targets: List[Tuple[str, pathlib.Path, str]] = []
        for key, filename, url, allowed_formats, _missing_mock_warn, missing_live_warn in artifact_specs:
            if file_format not in allowed_formats:
                continue
            if isinstance(url, str) and url:
                live_targets.append((key, _safe_output_path(output_dir, filename), url))
            elif missing_live_warn:
                warnings_list.append(missing_live_warn)

        if len(live_targets) == 1:
            key, dest, url = live_targets[0]
            _atomic_write_bytes(dest, make_request(url, timeout=timeout))
            downloaded_files[key] = str(dest)
        elif len(live_targets) > 1:
            downloaded_payloads: List[Tuple[str, pathlib.Path, bytes]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(live_targets)) as pool:
                futures = [
                    (key, dest, pool.submit(make_request, url, timeout=timeout))
                    for key, dest, url in live_targets
                ]
                try:
                    for key, dest, future in futures:
                        downloaded_payloads.append((key, dest, future.result()))
                except BaseException:
                    for _, _, fut in futures:
                        fut.cancel()
                    raise
            for key, dest, payload in downloaded_payloads:
                _atomic_write_bytes(dest, payload)
                downloaded_files[key] = str(dest)

    return {
        "entry_id": entry_id,
        "uniprot_accession": uniprot_accession,
        "gene": gene,
        "protein_name": protein_name,
        "organism": organism,
        "sequence_length": seq_len,
        "global_metric_value": primary_entry.get("globalMetricValue"),
        "files": downloaded_files,
        "warnings": warnings_list
    }


def _print_fetch_summary(summary: Dict[str, Any]) -> None:
    print("=" * 72)
    print("AlphaFold Database Retrieval Summary")
    print("=" * 72)
    print(f"Entry ID:           {summary['entry_id']}")
    print(f"UniProt Accession:  {summary['uniprot_accession']}")
    print(f"Gene Symbol:        {summary['gene']}")
    print(f"Protein Name:       {summary['protein_name']}")
    print(f"Organism:           {summary['organism']}")
    print(f"Sequence Length:    {summary['sequence_length']} residues")
    global_metric = summary["global_metric_value"]
    if isinstance(global_metric, (int, float)) and not isinstance(global_metric, bool) and math.isfinite(global_metric):
        print(f"Global Mean pLDDT:  {global_metric:.2f}")
    print("-" * 72)
    print("Downloaded Files:")
    for key, path_str in summary["files"].items():
        print(f"  - {key.upper():<10}: {path_str}")

    if summary["warnings"]:
        print("-" * 72)
        print("Warnings:")
        for warning in summary["warnings"]:
            print(f"  {warning}")
    print("=" * 72)


def main():
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Download AlphaFold structure models, PAE matrices, and metadata for a UniProt ID."
    )
    parser.add_argument("uniprot_id", type=str, help="UniProt Accession ID (e.g. P00520, P04637, SYNTH01)")
    parser.add_argument("-o", "--output-dir", type=str, required=True, help="Output directory for downloaded files")
    parser.add_argument("--format", choices=["cif", "pdb", "both"], default="both", help="Structure format")
    parser.add_argument("--mock", action="store_true", help="Use local synthetic mock data instead of live network")
    parser.add_argument("--timeout", type=int, default=30, help="Network timeout in seconds")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write execution summary JSON")

    args = parser.parse_args()

    if not args.output_dir.strip():
        parser.error("--output-dir must be a non-empty directory path.")
    if args.timeout <= 0:
        parser.error("--timeout must be a positive integer.")
    if args.json_out is not None and not args.json_out.strip():
        parser.error("--json-out must be a non-empty file path when specified.")

    try:
        summary = fetch_alphafold_data(
            uniprot_id=args.uniprot_id,
            output_dir=pathlib.Path(args.output_dir),
            file_format=args.format,
            mock=args.mock,
            timeout=args.timeout
        )
        _print_fetch_summary(summary)

        if args.json_out is not None:
            _atomic_write_text(pathlib.Path(args.json_out), json.dumps(summary, indent=2, allow_nan=False))

    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
