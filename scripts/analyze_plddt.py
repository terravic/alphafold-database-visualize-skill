#!/usr/bin/env python3
"""
analyze_plddt.py

Performs heuristic structural confidence analysis on AlphaFold pLDDT scores.
Extracts per-residue confidence from AFDB metadata JSON or PDB/mmCIF B-factor columns,
computes confidence bin distributions, detects intrinsically disordered regions (IDRs),
and emits synthesized structural conclusions and warnings.
"""

import argparse
import json
import math
import os
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Tuple


def parse_plddt_from_pdb(pdb_path: pathlib.Path) -> List[Tuple[int, str, float]]:
    """Extract per-residue (residue_index, residue_name, plddt) from PDB CA atoms."""
    residues: List[Tuple[int, str, float]] = []
    seen_res = set()
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM") or line.startswith("HETATM"):
            atom_name = line[12:16].strip()
            if atom_name == "CA":
                try:
                    res_seq = int(line[22:26].strip())
                    res_name = line[17:20].strip()
                    b_factor = float(line[60:66].strip())
                    if res_seq not in seen_res:
                        seen_res.add(res_seq)
                        residues.append((res_seq, res_name, b_factor))
                except (ValueError, IndexError):
                    continue
    return residues


def parse_plddt_from_cif(cif_path: pathlib.Path) -> List[Tuple[int, str, float]]:
    """Extract per-residue (residue_index, residue_name, plddt) from mmCIF atom_site loop."""
    residues: List[Tuple[int, str, float]] = []
    seen_res = set()
    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    
    in_atom_site = False
    headers: List[str] = []
    
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("loop_"):
            in_atom_site = False
            headers = []
            continue
        if stripped.startswith("_atom_site."):
            in_atom_site = True
            headers.append(stripped)
            continue
        if in_atom_site:
            if not stripped or stripped.startswith("#") or stripped.startswith("data_"):
                in_atom_site = False
                continue
            parts = stripped.split()
            if len(parts) >= len(headers):
                try:
                    col_map = {h: parts[idx] for idx, h in enumerate(headers)}
                    atom_id = col_map.get("_atom_site.label_atom_id", col_map.get("_atom_site.auth_atom_id", ""))
                    if atom_id == "CA":
                        seq_str = col_map.get("_atom_site.label_seq_id", col_map.get("_atom_site.auth_seq_id", ""))
                        comp_id = col_map.get("_atom_site.label_comp_id", col_map.get("_atom_site.auth_comp_id", "UNK"))
                        b_str = col_map.get("_atom_site.B_iso_or_equiv", "0.0")
                        res_seq = int(seq_str)
                        b_factor = float(b_str)
                        if res_seq not in seen_res:
                            seen_res.add(res_seq)
                            residues.append((res_seq, comp_id, b_factor))
                except (ValueError, KeyError, IndexError):
                    continue
    return residues


def extract_plddt(input_path: pathlib.Path) -> Tuple[List[float], Dict[str, Any]]:
    """Extract pLDDT score list and available metadata from JSON, PDB, or CIF file."""
    input_path = pathlib.Path(input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    metadata: Dict[str, Any] = {}
    scores: List[float] = []

    suffix = input_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(input_path.read_text(encoding="utf-8"))
        entry = data[0] if isinstance(data, list) and len(data) > 0 else data
        metadata["entryId"] = entry.get("entryId", "Unknown")
        metadata["uniprotAccession"] = entry.get("uniprotAccession", "Unknown")
        metadata["gene"] = entry.get("gene", "Unknown")
        metadata["uniprotDescription"] = entry.get("uniprotDescription", "Unknown")
        metadata["globalMetricValue"] = entry.get("globalMetricValue")
        
        if "plddtScores" in entry and isinstance(entry["plddtScores"], list):
            scores = [float(x) for x in entry["plddtScores"]]
        else:
            # Look for companion pdb or cif in the same directory
            base_name = entry.get("entryId", input_path.stem.replace("-metadata", ""))
            parent_dir = input_path.parent
            pdb_cand = parent_dir / f"{base_name}-model.pdb"
            cif_cand = parent_dir / f"{base_name}-model.cif"
            if pdb_cand.exists():
                pdb_res = parse_plddt_from_pdb(pdb_cand)
                scores = [r[2] for r in pdb_res]
            elif cif_cand.exists():
                cif_res = parse_plddt_from_cif(cif_cand)
                scores = [r[2] for r in cif_res]
    elif suffix == ".pdb":
        pdb_res = parse_plddt_from_pdb(input_path)
        scores = [r[2] for r in pdb_res]
        metadata["entryId"] = input_path.stem
    elif suffix in (".cif", ".mmcif"):
        cif_res = parse_plddt_from_cif(input_path)
        scores = [r[2] for r in cif_res]
        metadata["entryId"] = input_path.stem
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Expected .json, .pdb, or .cif")

    if not scores and metadata.get("globalMetricValue") is not None:
        # Fallback if only global mean is present
        scores = [float(metadata["globalMetricValue"])]

    if not scores:
        raise ValueError(f"Could not extract pLDDT confidence scores from {input_path}")

    return scores, metadata


def find_segments(scores: List[float], condition_fn, min_length: int = 5) -> List[Dict[str, Any]]:
    """Find contiguous spans of residues satisfying condition_fn."""
    segments: List[Dict[str, Any]] = []
    start_idx = None
    
    for idx, val in enumerate(scores):
        if condition_fn(val):
            if start_idx is None:
                start_idx = idx
        else:
            if start_idx is not None:
                span_len = idx - start_idx
                if span_len >= min_length:
                    seg_scores = scores[start_idx:idx]
                    segments.append({
                        "start_res": start_idx + 1,
                        "end_res": idx,
                        "length": span_len,
                        "mean_plddt": round(sum(seg_scores) / span_len, 2)
                    })
                start_idx = None
                
    if start_idx is not None:
        span_len = len(scores) - start_idx
        if span_len >= min_length:
            seg_scores = scores[start_idx:]
            segments.append({
                "start_res": start_idx + 1,
                "end_res": len(scores),
                "length": span_len,
                "mean_plddt": round(sum(seg_scores) / span_len, 2)
            })
    return segments


def analyze_plddt_scores(scores: List[float], metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Perform comprehensive heuristic statistical and disorder analysis on pLDDT scores."""
    total_res = len(scores)
    if total_res == 0:
        raise ValueError("Empty score list provided.")

    mean_plddt = sum(scores) / total_res
    sorted_scores = sorted(scores)
    median_plddt = sorted_scores[total_res // 2] if total_res % 2 != 0 else (sorted_scores[total_res // 2 - 1] + sorted_scores[total_res // 2]) / 2.0
    min_plddt = min(scores)
    max_plddt = max(scores)
    variance = sum((x - mean_plddt) ** 2 for x in scores) / total_res
    std_plddt = math.sqrt(variance)

    # Binning
    vhigh = [x for x in scores if x >= 90.0]
    conf = [x for x in scores if 70.0 <= x < 90.0]
    low = [x for x in scores if 50.0 <= x < 70.0]
    vlow = [x for x in scores if x < 50.0]

    pct_vhigh = (len(vhigh) / total_res) * 100.0
    pct_conf = (len(conf) / total_res) * 100.0
    pct_low = (len(low) / total_res) * 100.0
    pct_vlow = (len(vlow) / total_res) * 100.0
    pct_structured = pct_vhigh + pct_conf

    # Detect IDRs (Intrinsically Disordered Regions, pLDDT < 50, len >= 10)
    idrs = find_segments(scores, lambda s: s < 50.0, min_length=10)
    # Detect short flexible loops (pLDDT < 50, len 4-9)
    short_loops = find_segments(scores, lambda s: s < 50.0, min_length=4)
    short_loops = [s for s in short_loops if s["length"] < 10]
    # Detect structured core blocks (pLDDT >= 70, len >= 15)
    structured_blocks = find_segments(scores, lambda s: s >= 70.0, min_length=15)

    # Overall Structural Classification
    warnings_list: List[str] = []
    if pct_vlow >= 40.0 or mean_plddt < 55.0:
        classification = "Highly Intrinsically Disordered"
        conclusion = (
            "The protein exhibits widespread low confidence (pLDDT < 50) and is predicted to be "
            "intrinsically disordered or largely unstructured in isolation."
        )
        warnings_list.append(
            "[!] EXPLICIT DISORDER WARNING: High fraction of disordered residues (pLDDT < 50). "
            "Do NOT perform whole-protein docking or global structural alignment. Restrict any "
            "downstream structural analysis strictly to verified rigid domain boundaries if present."
        )
    elif pct_structured >= 70.0 and pct_vlow < 15.0:
        classification = "Well-Folded / Highly Structured"
        conclusion = (
            "The protein is predominantly well-folded with reliable backbone coordinates across "
            "most of its sequence."
        )
    else:
        classification = "Mixed Architecture (Structured Domains with Flexible/Disordered Linkers)"
        conclusion = (
            "The protein contains well-defined folded domains interspersed with flexible linkers "
            "or disordered terminal/loop segments."
        )

    return {
        "sequence_length": total_res,
        "mean_plddt": round(mean_plddt, 2),
        "median_plddt": round(median_plddt, 2),
        "min_plddt": round(min_plddt, 2),
        "max_plddt": round(max_plddt, 2),
        "std_plddt": round(std_plddt, 2),
        "distribution": {
            "very_high_gt_90": {"count": len(vhigh), "percentage": round(pct_vhigh, 2)},
            "confident_70_90": {"count": len(conf), "percentage": round(pct_conf, 2)},
            "low_50_70": {"count": len(low), "percentage": round(pct_low, 2)},
            "very_low_lt_50": {"count": len(vlow), "percentage": round(pct_vlow, 2)},
            "total_structured_ge_70": {"count": len(vhigh) + len(conf), "percentage": round(pct_structured, 2)}
        },
        "classification": classification,
        "conclusion": conclusion,
        "disordered_regions": idrs,
        "short_flexible_loops": short_loops,
        "structured_blocks": structured_blocks,
        "warnings": warnings_list,
        "per_residue_plddt": scores
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze AlphaFold pLDDT structural confidence and disorder heuristics."
    )
    parser.add_argument("input_file", type=str, help="Path to AFDB metadata JSON, PDB, or mmCIF structure file")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save analysis results JSON")

    args = parser.parse_args()

    try:
        input_path = pathlib.Path(args.input_file)
        scores, meta = extract_plddt(input_path)
        res = analyze_plddt_scores(scores, meta)

        print("=" * 72)
        print("AlphaFold pLDDT Structural Confidence Analysis")
        print("=" * 72)
        print(f"Sequence Length:        {res['sequence_length']} residues")
        print(f"Global Mean pLDDT:      {res['mean_plddt']:.2f} (Median: {res['median_plddt']:.2f}, Std: {res['std_plddt']:.2f})")
        print(f"pLDDT Range:            {res['min_plddt']:.2f} - {res['max_plddt']:.2f}")
        print(f"Structural Assessment:  {res['classification']}")
        print("-" * 72)
        print("Confidence Score Breakdown:")
        d = res["distribution"]
        print(f"  - Very High (pLDDT > 90) : {d['very_high_gt_90']['count']:4d} residues ({d['very_high_gt_90']['percentage']:5.1f}%)")
        print(f"  - Confident (70-90)      : {d['confident_70_90']['count']:4d} residues ({d['confident_70_90']['percentage']:5.1f}%)")
        print(f"  - Low       (50-70)      : {d['low_50_70']['count']:4d} residues ({d['low_50_70']['percentage']:5.1f}%)")
        print(f"  - Very Low  (pLDDT < 50) : {d['very_low_lt_50']['count']:4d} residues ({d['very_low_lt_50']['percentage']:5.1f}%)")
        print(f"  * Total Structured (>=70): {d['total_structured_ge_70']['count']:4d} residues ({d['total_structured_ge_70']['percentage']:5.1f}%)")
        
        print("-" * 72)
        print("Intrinsically Disordered Regions (IDRs, pLDDT < 50, len >= 10 aa):")
        if res["disordered_regions"]:
            for idr in res["disordered_regions"]:
                print(f"  - Residues {idr['start_res']:4d} to {idr['end_res']:4d} (Length: {idr['length']:3d} aa, Mean pLDDT: {idr['mean_plddt']:.1f})")
        else:
            print("  None detected (no contiguous disordered stretches >= 10 residues).")

        print("-" * 72)
        print("Structured Core Blocks (pLDDT >= 70, len >= 15 aa):")
        if res["structured_blocks"]:
            for blk in res["structured_blocks"]:
                print(f"  - Residues {blk['start_res']:4d} to {blk['end_res']:4d} (Length: {blk['length']:3d} aa, Mean pLDDT: {blk['mean_plddt']:.1f})")
        else:
            print("  None detected.")

        print("-" * 72)
        print(f"pLDDT Conclusion: {res['conclusion']}")

        if res["warnings"]:
            print("-" * 72)
            for w in res["warnings"]:
                print(w)
        print("=" * 72)

        if args.json_out:
            pathlib.Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")

    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
