#!/usr/bin/env python3
"""
fetch_structure.py

Retrieves AlphaFold predicted structure files (mmCIF, PDB), Predicted Aligned Error
(PAE) matrices, and API metadata for a specified UniProt Accession ID from the
AlphaFold Protein Structure Database (https://alphafold.ebi.ac.uk).
"""

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

AFDB_API_BASE = "https://alphafold.ebi.ac.uk/api/prediction"
USER_AGENT = "AlphaFoldDatabaseVisualizeSkill/1.0 (Biological Agent Workflow; standard-python)"


def make_request(url: str, timeout: int = 30, max_retries: int = 3) -> bytes:
    """Execute HTTP GET request with exponential backoff and rate-limit handling."""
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
                time.sleep(delay)
                delay *= 2.0
                continue
            raise RuntimeError(f"HTTP request failed with status {err.code}: {err.reason}") from err
        except urllib.error.URLError as err:
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2.0
                continue
            raise RuntimeError(f"Network connection error: {err.reason}") from err
    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts.")


def load_mock_prediction(uniprot_id: str, sample_dir: Optional[pathlib.Path] = None) -> Tuple[List[Dict[str, Any]], Dict[str, bytes]]:
    """Load synthetic fixture data for testing without internet access."""
    if sample_dir is None:
        sample_dir = pathlib.Path(__file__).resolve().parent.parent / "sample_data"
    
    clean_id = uniprot_id.upper().strip()
    meta_path = sample_dir / f"AF-{clean_id}-F1-metadata.json"
    if not meta_path.exists():
        candidates = list(sample_dir.glob(f"*{clean_id}*metadata.json"))
        if candidates:
            meta_path = candidates[0]
        else:
            raise FileNotFoundError(f"No synthetic mock data found for ID '{uniprot_id}' in {sample_dir}")
            
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    entry_id = meta_data[0]["entryId"]
    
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
    clean_id = uniprot_id.strip()
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    warnings_list: List[str] = []
    
    if mock or clean_id.startswith("SYNTH"):
        metadata_list, mock_files = load_mock_prediction(clean_id)
    else:
        api_url = f"{AFDB_API_BASE}/{clean_id}"
        try:
            raw_json = make_request(api_url, timeout=timeout)
            metadata_list = json.loads(raw_json.decode("utf-8"))
        except FileNotFoundError:
            raise ValueError(
                f"UniProt ID '{clean_id}' was not found in the AlphaFold Database. "
                f"Please verify that this is a valid UniProt accession at https://www.uniprot.org/uniprotkb/{clean_id}."
            )
        except Exception as err:
            raise RuntimeError(f"Failed to query AlphaFold API for '{clean_id}': {err}")
        mock_files = {}

    if not metadata_list or not isinstance(metadata_list, list):
        raise ValueError(f"No AlphaFold predictions available for UniProt ID '{clean_id}'.")

    primary_entry = metadata_list[0]
    entry_id = primary_entry.get("entryId", f"AF-{clean_id}-F1")
    uniprot_accession = primary_entry.get("uniprotAccession", clean_id)
    gene = primary_entry.get("gene", "Unknown")
    protein_name = primary_entry.get("uniprotDescription", "Unknown protein")
    organism = primary_entry.get("organismScientificName", "Unknown organism")
    seq_start = primary_entry.get("uniprotStart", 1)
    seq_end = primary_entry.get("uniprotEnd", len(primary_entry.get("uniprotSequence", "")))
    seq_len = seq_end - seq_start + 1 if seq_end else len(primary_entry.get("uniprotSequence", ""))

    # Multi-fragment check
    if len(metadata_list) > 1:
        frag_ids = [e.get("entryId", "") for e in metadata_list]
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
    metadata_filename = f"{entry_id}-metadata.json"
    metadata_path = output_dir / metadata_filename
    metadata_path.write_text(json.dumps(metadata_list, indent=2), encoding="utf-8")

    downloaded_files: Dict[str, str] = {"metadata": str(metadata_path)}

    # Download structure file(s)
    cif_url = primary_entry.get("cifUrl")
    pdb_url = primary_entry.get("pdbUrl")
    pae_url = primary_entry.get("paeDocUrl")

    # 1. mmCIF
    if file_format in ("cif", "both"):
        cif_dest = output_dir / f"{entry_id}-model.cif"
        if mock_files.get("cif"):
            cif_dest.write_bytes(mock_files["cif"])
            downloaded_files["cif"] = str(cif_dest)
        elif cif_url:
            cif_data = make_request(cif_url, timeout=timeout)
            cif_dest.write_bytes(cif_data)
            downloaded_files["cif"] = str(cif_dest)

    # 2. PDB
    if file_format in ("pdb", "both"):
        pdb_dest = output_dir / f"{entry_id}-model.pdb"
        if mock_files.get("pdb"):
            pdb_dest.write_bytes(mock_files["pdb"])
            downloaded_files["pdb"] = str(pdb_dest)
        elif pdb_url:
            pdb_data = make_request(pdb_url, timeout=timeout)
            pdb_dest.write_bytes(pdb_data)
            downloaded_files["pdb"] = str(pdb_dest)

    # 3. PAE JSON
    pae_dest = output_dir / f"{entry_id}-predicted_aligned_error.json"
    if mock_files.get("pae"):
        pae_dest.write_bytes(mock_files["pae"])
        downloaded_files["pae"] = str(pae_dest)
    elif pae_url:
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
        if summary['global_metric_value'] is not None:
            print(f"Global Mean pLDDT:  {summary['global_metric_value']:.2f}")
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

        if args.json_out:
            pathlib.Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
