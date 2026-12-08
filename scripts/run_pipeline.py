#!/usr/bin/env python3
"""
run_pipeline.py

Unified execution pipeline for the AlphaFold database visualization skill.
Orchestrates structure retrieval, pLDDT confidence assessment, PAE domain boundary
analysis, and interactive Canvas UI dashboard generation in a single command.
"""

import argparse
import json
import pathlib
import sys
from typing import Any, Dict

try:
    from fetch_structure import fetch_alphafold_data
    from analyze_plddt import extract_plddt, analyze_plddt_scores
    from analyze_pae import analyze_pae_matrix
    from generate_dashboard import build_downstream_recommendation, generate_dashboard
except ImportError:
    script_dir = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))
    from fetch_structure import fetch_alphafold_data
    from analyze_plddt import extract_plddt, analyze_plddt_scores
    from analyze_pae import analyze_pae_matrix
    from generate_dashboard import build_downstream_recommendation, generate_dashboard


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on ASCII or legacy Windows console encodings."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def run_full_pipeline(
    uniprot_id: str,
    output_dir: pathlib.Path,
    file_format: str = "both",
    mock: bool = False,
    timeout: int = 30
) -> Dict[str, Any]:
    """Execute full end-to-end AlphaFold database retrieval, analysis, and visualization."""
    if not str(output_dir).strip():
        raise ValueError("output_dir must be a non-empty directory path.")
    if isinstance(timeout, bool) or timeout <= 0:
        raise ValueError(f"timeout must be a positive integer, got {timeout!r}")

    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch
    fetch_summary = fetch_alphafold_data(
        uniprot_id=uniprot_id,
        output_dir=output_dir,
        file_format=file_format,
        mock=mock,
        timeout=timeout
    )
    files = fetch_summary["files"]

    meta_path = pathlib.Path(files["metadata"])
    pae_path = pathlib.Path(files["pae"]) if "pae" in files else None
    pdb_path = pathlib.Path(files["pdb"]) if "pdb" in files else None
    cif_path = pathlib.Path(files["cif"]) if "cif" in files else None

    # 2. Analyze pLDDT
    plddt_source = pdb_path or cif_path or meta_path
    scores, meta = extract_plddt(plddt_source)
    plddt_res = analyze_plddt_scores(scores, meta)

    # 3. Analyze PAE
    if pae_path and pae_path.exists():
        pae_res = analyze_pae_matrix(pae_path)
    else:
        pae_res = {
            "sequence_length": len(scores),
            "max_pae_scale": 31.75,
            "detected_domains": [],
            "domain_count": 0,
            "inter_domain_flexibility": [],
            "overall_pae_status": "PAE Data Unavailable",
            "conclusion": "No PAE matrix was available for domain analysis.",
            "warnings": ["[!] WARNING: PAE matrix was not retrieved."],
            "matrix": []
        }

    # 4. Generate Dashboard (reuse computed analysis results; allow missing PAE)
    dashboard_path = output_dir / "dashboard.html"
    generate_dashboard(
        pdb_path=pdb_path,
        cif_path=cif_path,
        metadata_path=meta_path,
        pae_path=pae_path,
        output_html_path=dashboard_path,
        plddt_res=plddt_res,
        pae_res=pae_res,
    )

    # Compile Consolidated Warnings
    all_warnings = fetch_summary["warnings"] + plddt_res["warnings"] + pae_res["warnings"]

    # Downstream Guidance
    downstream_rec = build_downstream_recommendation(plddt_res, pae_res)

    # Return Consolidated Report
    return {
        "protein_metadata": {
            "entry_id": fetch_summary["entry_id"],
            "uniprot_accession": fetch_summary["uniprot_accession"],
            "gene": fetch_summary["gene"],
            "protein_name": fetch_summary["protein_name"],
            "organism": fetch_summary["organism"],
            "sequence_length": plddt_res["sequence_length"],
            "global_plddt": plddt_res["mean_plddt"]
        },
        "plddt_analysis": {
            "mean": plddt_res["mean_plddt"],
            "median": plddt_res["median_plddt"],
            "distribution": plddt_res["distribution"],
            "classification": plddt_res["classification"],
            "conclusion": plddt_res["conclusion"],
            "disordered_regions": plddt_res["disordered_regions"],
            "structured_blocks": plddt_res["structured_blocks"]
        },
        "pae_analysis": {
            "domain_count": pae_res["domain_count"],
            "detected_domains": pae_res["detected_domains"],
            "inter_domain_flexibility": pae_res["inter_domain_flexibility"],
            "overall_pae_status": pae_res["overall_pae_status"],
            "conclusion": pae_res["conclusion"]
        },
        "downstream_guidance": downstream_rec,
        "warnings": all_warnings,
        "generated_artifacts": {
            "dashboard_html": str(dashboard_path),
            "metadata_json": str(meta_path),
            "pae_json": str(pae_path) if pae_path else None,
            "pdb_structure": str(pdb_path) if pdb_path else None,
            "cif_structure": str(cif_path) if cif_path else None
        }
    }


def print_formatted_report(report: Dict[str, Any]):
    """Print clean, structured text output for human and agent review."""
    meta = report["protein_metadata"]
    plddt = report["plddt_analysis"]
    pae = report["pae_analysis"]
    dist = plddt["distribution"]

    print("=" * 72)
    print("AlphaFold Structure Analysis & Visualization Report")
    print("=" * 72)
    print(f"Target:           {meta['protein_name']} ({meta['gene']})")
    print(f"UniProt ID:       {meta['uniprot_accession']} (Entry: {meta['entry_id']})")
    print(f"Organism:         {meta['organism']}")
    print(f"Sequence Length:  {meta['sequence_length']} residues")
    print(f"Global pLDDT:     {meta['global_plddt']:.2f} [{plddt['classification']}]")
    print(f"Architecture:     {pae['overall_pae_status']}")
    print("-" * 72)

    print("Confidence Distribution:")
    print(f"  - Very High (>=90)   : {dist['very_high_gt_90']['count']:4d} aa ({dist['very_high_gt_90']['percentage']:5.1f}%)")
    print(f"  - Confident (70-90)  : {dist['confident_70_90']['count']:4d} aa ({dist['confident_70_90']['percentage']:5.1f}%)")
    print(f"  - Low (50-70)        : {dist['low_50_70']['count']:4d} aa ({dist['low_50_70']['percentage']:5.1f}%)")
    print(f"  - Very Low (<50/IDR) : {dist['very_low_lt_50']['count']:4d} aa ({dist['very_low_lt_50']['percentage']:5.1f}%)")
    print(f"  * Total Folded (>=70): {dist['total_structured_ge_70']['count']:4d} aa ({dist['total_structured_ge_70']['percentage']:5.1f}%)")
    print("-" * 72)

    print("Rigid Domain Breakdown:")
    if pae["detected_domains"]:
        for d in pae["detected_domains"]:
            print(f"  [{d['domain_id']}] Residues {d['start_res']:4d} - {d['end_res']:4d} ({d['length']:3d} aa) | Mean Intra-PAE: {d['mean_intra_pae']:4.1f} A | {d['status']}")
    else:
        print("  No rigid domains detected (unstructured or continuous disorder).")

    if pae["inter_domain_flexibility"]:
        print("-" * 72)
        print("Inter-Domain Flexibility:")
        for f in pae["inter_domain_flexibility"]:
            print(f"  - {f['domain_pair']} {f['residue_spans']}: Mean PAE {f['mean_inter_pae']:.1f} A -> {f['flexibility_status']}")

    if plddt["disordered_regions"]:
        print("-" * 72)
        print("Intrinsically Disordered Regions (pLDDT < 50):")
        for idr in plddt["disordered_regions"]:
            print(f"  - Residues {idr['start_res']:4d} to {idr['end_res']:4d} (Length: {idr['length']} aa, Mean pLDDT: {idr['mean_plddt']:.1f})")

    print("-" * 72)
    print("Synthesis & Recommendations:")
    print(f"  - Structural Overview: {plddt['conclusion']}")
    print(f"  - PAE Assessment:      {pae['conclusion']}")
    print(f"  - Modeling Guidance:   {report['downstream_guidance']}")

    if report["warnings"]:
        print("-" * 72)
        print("Warnings:")
        for w in report["warnings"]:
            print(f"  {w}")

    print("-" * 72)
    print("Generated Artifacts:")
    for name, p_str in report["generated_artifacts"].items():
        if p_str:
            print(f"  - {name:<16}: {p_str}")
    print("=" * 72)


def main():
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Run end-to-end AlphaFold database retrieval, analysis, and Canvas dashboard generation."
    )
    parser.add_argument("uniprot_id", type=str, help="UniProt Accession ID (e.g. P00520, P04637, SYNTH01)")
    parser.add_argument("-o", "--output-dir", type=str, required=True, help="Directory to store outputs and dashboard")
    parser.add_argument("--format", choices=["cif", "pdb", "both"], default="both", help="Structure format to download")
    parser.add_argument("--mock", action="store_true", help="Use local synthetic fixture data")
    parser.add_argument("--timeout", type=int, default=30, help="Download timeout in seconds")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write full execution report JSON")

    args = parser.parse_args()

    if not args.output_dir.strip():
        parser.error("--output-dir must be a non-empty directory path.")
    if args.timeout <= 0:
        parser.error("--timeout must be a positive integer.")
    if args.json_out is not None and not args.json_out.strip():
        parser.error("--json-out must be a non-empty file path when specified.")

    try:
        report = run_full_pipeline(
            uniprot_id=args.uniprot_id,
            output_dir=pathlib.Path(args.output_dir),
            file_format=args.format,
            mock=args.mock,
            timeout=args.timeout
        )

        print_formatted_report(report)

        if args.json_out is not None:
            json_out_path = pathlib.Path(args.json_out)
            json_out_path.parent.mkdir(parents=True, exist_ok=True)
            json_out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    except Exception as err:
        print(f"Error in pipeline: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
