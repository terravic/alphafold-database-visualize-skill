#!/usr/bin/env python3
"""
fetch_structure.py

Retrieves AlphaFold predicted structure files (mmCIF, PDB), Predicted Aligned Error
(PAE) matrices, and API metadata for a specified UniProt Accession ID from the
AlphaFold Protein Structure Database (https://alphafold.ebi.ac.uk).
"""

import argparse
import http.client
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

AFDB_API_BASE = "https://alphafold.ebi.ac.uk/api/prediction"
USER_AGENT = "AlphaFoldDatabaseVisualizeSkill/1.0 (Biological Agent Workflow; standard-python)"
UNIPROT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,20}$")
SAFE_ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on ASCII or legacy Windows console encodings."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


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
    try:
        return max(0.0, min(60.0, float(raw.strip())))
    except ValueError:
        return default_delay


def make_request(url: str, timeout: int = 30, max_retries: int = 3) -> bytes:
    """Execute HTTPS GET request with exponential backoff and rate-limit handling."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Unsupported or unsafe URL (HTTPS required): {url!r}")
    if isinstance(timeout, bool) or timeout <= 0:
        raise ValueError(f"timeout must be a positive number, got {timeout!r}")
    if isinstance(max_retries, bool) or max_retries < 1:
        raise ValueError(f"max_retries must be >= 1, got {max_retries!r}")

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    delay = 1.0
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as err:
            if err.code == 404:
                raise FileNotFoundError(f"Resource not found at {url} (HTTP 404).") from err
            if err.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                sleep_time = _parse_retry_after(err, delay) if err.code in (429, 503) else delay
                time.sleep(sleep_time)
                delay *= 2.0
                continue
            raise RuntimeError(f"HTTP request failed with status {err.code}: {err.reason}") from err
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as err:
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise RuntimeError(f"Network connection error: {getattr(err, 'reason', err)}") from err
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts.")


def load_mock_prediction(uniprot_id: str, sample_dir: Optional[pathlib.Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, bytes]]:
    """Load synthetic fixture data for testing without internet access."""
    if sample_dir is None:
        sample_dir = pathlib.Path(__file__).resolve().parent.parent / "sample_data"

    clean_id = _validate_uniprot_id(uniprot_id).upper()
    meta_path = sample_dir / f"AF-{clean_id}-F1-metadata.json"
    if not meta_path.exists():
        # Exact token match without glob wildcards to prevent glob injection
        needle = f"-{clean_id}-"
        candidates = sorted(
            p for p in sample_dir.iterdir()
            if p.is_file() and p.name.endswith("-metadata.json") and needle in p.name.upper()
        ) if sample_dir.is_dir() else []
        if candidates:
            meta_path = candidates[0]
        else:
            raise FileNotFoundError(f"No synthetic mock data found for ID '{uniprot_id}' in {sample_dir}")

    meta_data = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    if not isinstance(meta_data, list) or not meta_data or not isinstance(meta_data[0], dict):
        raise ValueError(f"Malformed synthetic metadata in {meta_path}")
    entry_id = _validate_entry_id(str(meta_data[0].get("entryId") or f"AF-{clean_id}-F1"))

    file_bytes: Dict[str, bytes] = {}
    pdb_path = sample_dir / f"{entry_id}-model_v4.pdb"
    if pdb_path.exists():
        file_bytes["pdb"] = pdb_path.read_bytes()
    cif_path = sample_dir / f"{entry_id}-model_v4.cif"
    if cif_path.exists():
        file_bytes["cif"] = cif_path.read_bytes()
    pae_path = sample_dir / f"{entry_id}-predicted_aligned_error_v4.json"
    if pae_path.exists():
        file_bytes["pae"] = pae_path.read_bytes()

    return meta_data, file_bytes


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
    if isinstance(timeout, bool) or timeout <= 0:
        raise ValueError(f"timeout must be a positive integer, got {timeout!r}")

    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    warnings_list: List[str] = []
    is_mock = bool(mock) or clean_id.upper().startswith("SYNTH")

    if is_mock:
        metadata_list, mock_files = load_mock_prediction(clean_id)
    else:
        api_url = f"{AFDB_API_BASE}/{urllib.parse.quote(clean_id, safe='')}"
        try:
            raw_json = make_request(api_url, timeout=timeout)
            metadata_list = json.loads(raw_json.decode("utf-8-sig"))
        except FileNotFoundError:
            raise ValueError(
                f"UniProt ID '{clean_id}' was not found in the AlphaFold Database. "
                f"Please verify that this is a valid UniProt accession at https://www.uniprot.org/uniprotkb/{clean_id}."
            )
        except Exception as err:
            raise RuntimeError(f"Failed to query AlphaFold API for '{clean_id}': {err}") from err
        mock_files = {}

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
    seq_raw = primary_entry.get("uniprotSequence")
    seq_str = seq_raw if isinstance(seq_raw, str) else ""
    seq_start = primary_entry.get("uniprotStart")
    seq_end = primary_entry.get("uniprotEnd")
    if (
        isinstance(seq_start, int) and not isinstance(seq_start, bool)
        and isinstance(seq_end, int) and not isinstance(seq_end, bool)
        and seq_end >= seq_start
    ):
        seq_len = seq_end - seq_start + 1
    else:
        seq_len = len(seq_str)

    # Multi-fragment check
    if len(metadata_list) > 1:
        frag_ids = [
            str(e.get("entryId") or "unknown")
            for e in metadata_list
            if isinstance(e, dict)
        ]
        warn_msg = (
            f"[!] WARNING: Large protein (>2700 residues or fragmented). Found {len(metadata_list)} "
            f"fragments ({', '.join(frag_ids)}). Processing primary fragment '{entry_id}'."
        )
        warnings_list.append(warn_msg)

    # Isoform check
    if clean_id.upper() != uniprot_accession.upper():
        warn_msg = (
            f"[!] WARNING: Query identifier '{clean_id}' resolved to canonical accession '{uniprot_accession}'."
        )
        warnings_list.append(warn_msg)

    # Save metadata JSON
    metadata_path = _safe_output_path(output_dir, f"{entry_id}-metadata.json")
    metadata_path.write_text(json.dumps(metadata_list, indent=2), encoding="utf-8")

    downloaded_files: Dict[str, str] = {"metadata": str(metadata_path)}

    # Download structure file(s)
    cif_url = primary_entry.get("cifUrl")
    pdb_url = primary_entry.get("pdbUrl")
    pae_url = primary_entry.get("paeDocUrl")

    # 1. mmCIF
    if file_format in ("cif", "both"):
        if is_mock:
            if "cif" in mock_files:
                cif_dest = _safe_output_path(output_dir, f"{entry_id}-model.cif")
                cif_dest.write_bytes(mock_files["cif"])
                downloaded_files["cif"] = str(cif_dest)
        elif isinstance(cif_url, str) and cif_url:
            cif_dest = _safe_output_path(output_dir, f"{entry_id}-model.cif")
            cif_data = make_request(cif_url, timeout=timeout)
            cif_dest.write_bytes(cif_data)
            downloaded_files["cif"] = str(cif_dest)

    # 2. PDB
    if file_format in ("pdb", "both"):
        if is_mock:
            if "pdb" in mock_files:
                pdb_dest = _safe_output_path(output_dir, f"{entry_id}-model.pdb")
                pdb_dest.write_bytes(mock_files["pdb"])
                downloaded_files["pdb"] = str(pdb_dest)
        elif isinstance(pdb_url, str) and pdb_url:
            pdb_dest = _safe_output_path(output_dir, f"{entry_id}-model.pdb")
            pdb_data = make_request(pdb_url, timeout=timeout)
            pdb_dest.write_bytes(pdb_data)
            downloaded_files["pdb"] = str(pdb_dest)

    # 3. PAE JSON
    if is_mock:
        if "pae" in mock_files:
            pae_dest = _safe_output_path(output_dir, f"{entry_id}-predicted_aligned_error.json")
            pae_dest.write_bytes(mock_files["pae"])
            downloaded_files["pae"] = str(pae_dest)
        else:
            warnings_list.append("[!] WARNING: No mock PAE file available for this entry.")
    elif isinstance(pae_url, str) and pae_url:
        pae_dest = _safe_output_path(output_dir, f"{entry_id}-predicted_aligned_error.json")
        pae_data = make_request(pae_url, timeout=timeout)
        pae_dest.write_bytes(pae_data)
        downloaded_files["pae"] = str(pae_dest)
    else:
        warnings_list.append("[!] WARNING: No PAE document URL provided in AlphaFold metadata.")

    summary = {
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
    return summary


def main():
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Download AlphaFold structure models, PAE matrices, and metadata for a UniProt ID."
    )
    parser.add_argument("uniprot_id", type=str, help="UniProt Accession ID (e.g. P00520, P04637, SYNTH01)")
    parser.add_argument("-o", "--output-dir", type=str, required=True, help="Output directory for downloaded files")
    parser.add_argument("--format", choices=["cif", "pdb", "both"], default="both", help="Structure file format")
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

        print("=" * 72)
        print("AlphaFold Database Retrieval Summary")
        print("=" * 72)
        print(f"Entry ID:           {summary['entry_id']}")
        print(f"UniProt Accession:  {summary['uniprot_accession']}")
        print(f"Gene Symbol:        {summary['gene']}")
        print(f"Protein Name:       {summary['protein_name']}")
        print(f"Organism:           {summary['organism']}")
        print(f"Sequence Length:    {summary['sequence_length']} residues")
        gmv = summary["global_metric_value"]
        if isinstance(gmv, (int, float)) and not isinstance(gmv, bool):
            print(f"Global Mean pLDDT:  {gmv:.2f}")
        print("-" * 72)
        print("Downloaded Files:")
        for key, path_str in summary["files"].items():
            print(f"  - {key.upper():<10}: {path_str}")

        if summary["warnings"]:
            print("-" * 72)
            print("Warnings:")
            for w in summary["warnings"]:
                print(f"  {w}")
        print("=" * 72)

        if args.json_out is not None:
            json_out_path = pathlib.Path(args.json_out)
            json_out_path.parent.mkdir(parents=True, exist_ok=True)
            json_out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
