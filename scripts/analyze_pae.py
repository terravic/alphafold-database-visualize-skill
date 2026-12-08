#!/usr/bin/env python3
"""
analyze_pae.py

Analyzes Predicted Aligned Error (PAE) matrices from the AlphaFold Database.
Detects rigid domain boundaries, calculates intra-domain confidence, evaluates
inter-domain flexibility, and provides structural conclusions for downstream modeling.
"""

import argparse
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on ASCII or legacy Windows console encodings."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _is_positive_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val >= 1


def _parse_max_pae(raw: Any, default: float = 31.75) -> float:
    if raw is None:
        return default
    if not _is_finite_number(raw):
        raise ValueError(f"Invalid max_predicted_aligned_error value: {raw!r}")
    return float(raw)


def _validate_pae_matrix(matrix: Any, source: Any) -> List[List[float]]:
    if not isinstance(matrix, list) or len(matrix) == 0:
        raise ValueError(f"PAE matrix must be a non-empty 2D list in {source}")
    n = len(matrix)
    validated: List[List[float]] = []
    for row_idx, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != n:
            raise ValueError(
                f"PAE matrix must be a square {n}x{n} list in {source} (row {row_idx} invalid)"
            )
        out_row: List[float] = []
        for val in row:
            if not _is_finite_number(val):
                raise ValueError(f"Non-finite PAE value {val!r} in {source}")
            out_row.append(float(val))
        validated.append(out_row)
    return validated


def parse_pae_file(pae_path: pathlib.Path) -> Tuple[List[List[float]], float]:
    """
    Parse PAE JSON in either v4 2D matrix format or v1/v2 residue-distance format.
    Returns (matrix, max_pae).
    """
    pae_path = pathlib.Path(pae_path).resolve()
    if not pae_path.exists():
        raise FileNotFoundError(f"PAE file not found: {pae_path}")

    data = json.loads(pae_path.read_text(encoding="utf-8-sig"))

    # Format 1: list of dicts (AFDB v4 standard or list-wrapped v1/v2)
    if isinstance(data, list) and len(data) > 0:
        item = data[0]
        if not isinstance(item, dict):
            raise ValueError(f"Expected PAE JSON object in {pae_path}, got {type(item).__name__}")
        if "predicted_aligned_error" in item:
            matrix = _validate_pae_matrix(item["predicted_aligned_error"], pae_path)
            max_pae = _parse_max_pae(item.get("max_predicted_aligned_error"))
            return matrix, max_pae
        if (
            isinstance(item.get("residue1"), list)
            and isinstance(item.get("residue2"), list)
            and isinstance(item.get("distance"), list)
        ):
            return parse_flattened_pae_dict(item)
        if "distance" in item or ("residue1" in item and "residue2" in item):
            return parse_flattened_pae_list(data)

    # Format 2: single dict
    if isinstance(data, dict):
        if "predicted_aligned_error" in data:
            matrix = _validate_pae_matrix(data["predicted_aligned_error"], pae_path)
            max_pae = _parse_max_pae(data.get("max_predicted_aligned_error"))
            return matrix, max_pae
        if "residue1" in data and "residue2" in data and "distance" in data:
            return parse_flattened_pae_dict(data)

    raise ValueError(f"Unrecognized PAE JSON schema in {pae_path}")


def parse_flattened_pae_dict(data: Dict[str, Any]) -> Tuple[List[List[float]], float]:
    """Parse flattened dictionary with parallel arrays residue1, residue2, distance."""
    r1 = data.get("residue1")
    r2 = data.get("residue2")
    dist = data.get("distance")
    if not (isinstance(r1, list) and isinstance(r2, list) and isinstance(dist, list)):
        raise ValueError("Flattened PAE dict requires list fields 'residue1', 'residue2', and 'distance'.")
    if not r1 or len(r1) != len(r2) or len(r1) != len(dist):
        raise ValueError("Flattened PAE arrays 'residue1', 'residue2', and 'distance' must be non-empty and equal length.")

    max_r = 0
    max_dist = 0.0
    for i, j, d in zip(r1, r2, dist):
        if not (_is_positive_int(i) and _is_positive_int(j)):
            raise ValueError(f"PAE residue indices must be integers >= 1, got ({i!r}, {j!r}).")
        if not _is_finite_number(d):
            raise ValueError(f"PAE distance must be a finite number, got {d!r}.")
        if i > max_r:
            max_r = i
        if j > max_r:
            max_r = j
        if float(d) > max_dist:
            max_dist = float(d)

    matrix = [[0.0] * max_r for _ in range(max_r)]
    for i, j, d in zip(r1, r2, dist):
        matrix[i - 1][j - 1] = float(d)

    default_max = max_dist if max_dist > 0 else 31.75
    max_pae = _parse_max_pae(data.get("max_predicted_aligned_error"), default=default_max)
    return matrix, max_pae


def parse_flattened_pae_list(data: List[Dict[str, Any]]) -> Tuple[List[List[float]], float]:
    """Parse list of dictionaries with residue1, residue2, distance keys."""
    if not data:
        raise ValueError("Empty PAE triplet list provided.")
    max_r = 0
    triplets: List[Tuple[int, int, float]] = []
    max_dist = 0.0
    for item in data:
        if not isinstance(item, dict):
            raise ValueError(f"Expected dict entry in PAE triplet list, got {type(item).__name__}")
        r1 = item.get("residue1")
        r2 = item.get("residue2")
        d = item.get("distance", 0.0)
        if not (_is_positive_int(r1) and _is_positive_int(r2)):
            raise ValueError(f"PAE residue indices must be integers >= 1, got ({r1!r}, {r2!r}).")
        if not _is_finite_number(d):
            raise ValueError(f"PAE distance must be a finite number, got {d!r}.")
        df = float(d)
        triplets.append((r1, r2, df))
        if r1 > max_r:
            max_r = r1
        if r2 > max_r:
            max_r = r2
        if df > max_dist:
            max_dist = df

    matrix = [[0.0] * max_r for _ in range(max_r)]
    for r1, r2, df in triplets:
        matrix[r1 - 1][r2 - 1] = df
    return matrix, max_dist if max_dist > 0 else 31.75


def detect_domain_boundaries(
    matrix: List[List[float]],
    min_domain_size: int = 20,
    intra_threshold: float = 6.5,
    inter_threshold: float = 14.0
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Segment sequence into rigid domains using sliding-window diagonal PAE heuristic.
    """
    n = len(matrix)
    if n == 0:
        return [], []
    if n < min_domain_size:
        # Too short for multi-domain segmentation
        mean_intra = sum(sum(row) for row in matrix) / (n * n) if n > 0 else 0.0
        if mean_intra <= intra_threshold:
            return [{
                "domain_id": "D1",
                "start_res": 1,
                "end_res": n,
                "length": n,
                "mean_intra_pae": round(mean_intra, 2),
                "status": "Rigid Domain"
            }], []
        else:
            return [], []

    # Symmetrized matrix
    sym = [[(matrix[i][j] + matrix[j][i]) / 2.0 for j in range(n)] for i in range(n)]

    # Compute boundary score along diagonal
    window = min(20, max(8, n // 10))
    boundary_scores = [0.0] * n
    
    for i in range(window, n - window):
        # Block before: [i - window : i, i - window : i]
        # Block after:  [i : i + window, i : i + window]
        # Cross block:  [i - window : i, i : i + window]
        intra1 = sum(sym[r1][r2] for r1 in range(i - window, i) for r2 in range(i - window, i)) / (window * window)
        intra2 = sum(sym[r1][r2] for r1 in range(i, i + window) for r2 in range(i, i + window)) / (window * window)
        cross = sum(sym[r1][r2] for r1 in range(i - window, i) for r2 in range(i, i + window)) / (window * window)
        # Score is high when intra is low and cross is high
        boundary_scores[i] = cross - (intra1 + intra2) / 2.0

    # Find peaks in boundary scores
    candidate_splits: List[int] = []
    threshold = 7.0
    for i in range(window, n - window):
        if boundary_scores[i] > threshold:
            if boundary_scores[i] == max(boundary_scores[max(0, i - window // 2) : min(n, i + window // 2 + 1)]):
                candidate_splits.append(i)

    # Convert split points to segments
    split_points = [0] + candidate_splits + [n]
    raw_segments: List[Tuple[int, int]] = []
    for s_idx in range(len(split_points) - 1):
        s_start = split_points[s_idx]
        s_end = split_points[s_idx + 1]
        if s_end - s_start >= min_domain_size:
            raw_segments.append((s_start, s_end))

    # Evaluate each segment for internal rigidity
    domains: List[Dict[str, Any]] = []
    d_count = 1
    for s_start, s_end in raw_segments:
        seg_len = s_end - s_start
        intra_vals = [sym[r1][r2] for r1 in range(s_start, s_end) for r2 in range(s_start, s_end)]
        mean_intra = sum(intra_vals) / len(intra_vals) if intra_vals else 0.0
        
        if mean_intra <= intra_threshold:
            domains.append({
                "domain_id": f"D{d_count}",
                "start_res": s_start + 1,
                "end_res": s_end,
                "length": seg_len,
                "mean_intra_pae": round(mean_intra, 2),
                "status": "Rigid Core Domain"
            })
            d_count += 1
        elif mean_intra <= intra_threshold + 3.0:
            domains.append({
                "domain_id": f"D{d_count}",
                "start_res": s_start + 1,
                "end_res": s_end,
                "length": seg_len,
                "mean_intra_pae": round(mean_intra, 2),
                "status": "Semi-Flexible Domain"
            })
            d_count += 1

    # If no split domains passed, check if whole protein is a single rigid domain
    if not domains:
        total_intra = sum(sum(row) for row in sym) / (n * n)
        if total_intra <= intra_threshold + 2.0:
            domains.append({
                "domain_id": "D1",
                "start_res": 1,
                "end_res": n,
                "length": n,
                "mean_intra_pae": round(total_intra, 2),
                "status": "Single Global Rigid Domain"
            })

    # Evaluate pairwise inter-domain flexibility
    inter_flexibility: List[Dict[str, Any]] = []
    for i in range(len(domains)):
        for j in range(i + 1, len(domains)):
            d1 = domains[i]
            d2 = domains[j]
            d1_range = range(d1["start_res"] - 1, d1["end_res"])
            d2_range = range(d2["start_res"] - 1, d2["end_res"])
            
            cross_vals = [sym[r1][r2] for r1 in d1_range for r2 in d2_range]
            mean_cross = sum(cross_vals) / len(cross_vals) if cross_vals else 31.75
            
            if mean_cross >= inter_threshold:
                flex_status = "Highly Flexible / Dynamic (Independent Orientation)"
                recommendation = "Model each domain independently; relative orientation is uncertain."
            elif mean_cross <= 8.0:
                flex_status = "Rigidly Packed / Fixed Relative Orientation"
                recommendation = "Domains form a rigid quaternary-like interface."
            else:
                flex_status = "Moderately Flexible / Intermediate Coupling"
                recommendation = "Partial interface contact with possible hinge mobility."
                
            inter_flexibility.append({
                "domain_pair": f"{d1['domain_id']} - {d2['domain_id']}",
                "residue_spans": f"({d1['start_res']}-{d1['end_res']}) vs ({d2['start_res']}-{d2['end_res']})",
                "mean_inter_pae": round(mean_cross, 2),
                "flexibility_status": flex_status,
                "recommendation": recommendation
            })

    return domains, inter_flexibility


def analyze_pae_matrix(pae_path: pathlib.Path) -> Dict[str, Any]:
    """Analyze PAE matrix file and produce structured domain & flexibility metrics."""
    matrix, max_pae = parse_pae_file(pae_path)
    seq_len = len(matrix)
    if seq_len == 0:
        raise ValueError("Empty PAE matrix provided.")

    domains, inter_flex = detect_domain_boundaries(matrix)

    # Formulate overall conclusion
    warnings_list: List[str] = []
    if not domains:
        overall_status = "Unstructured / Disordered (No Rigid Domains Detected)"
        conclusion = (
            "No well-defined rigid domains were detected in the PAE matrix. The structure exhibits "
            "high positional uncertainty across residues, indicative of intrinsic disorder."
        )
        warnings_list.append(
            "[!] EXPLICIT PAE WARNING: Lack of rigid domain structure. Downstream alignment, "
            "domain searching, and docking are not recommended."
        )
    elif len(domains) == 1:
        overall_status = "Single Compact Monolithic Domain"
        d = domains[0]
        conclusion = (
            f"The protein behaves as a single coherent rigid unit spanning residues {d['start_res']}-{d['end_res']} "
            f"with high internal alignment certainty (mean intra-domain PAE: {d['mean_intra_pae']:.1f} A)."
        )
    else:
        flexible_pairs = [p for p in inter_flex if "Flexible" in p["flexibility_status"]]
        if flexible_pairs:
            overall_status = f"Multi-Domain Architecture ({len(domains)} Domains) with Flexible Inter-Domain Linkers"
            conclusion = (
                f"The structure partitions into {len(domains)} distinct rigid domains connected by flexible linkers. "
                f"While individual domains have confident internal geometry, their relative global orientation is variable."
            )
        else:
            overall_status = f"Rigid Multi-Domain Assembly ({len(domains)} Domains)"
            conclusion = (
                f"The structure consists of {len(domains)} tightly coupled domains with fixed relative orientation "
                f"and well-defined inter-domain interfaces."
            )

    return {
        "sequence_length": seq_len,
        "max_pae_scale": max_pae,
        "detected_domains": domains,
        "domain_count": len(domains),
        "inter_domain_flexibility": inter_flex,
        "overall_pae_status": overall_status,
        "conclusion": conclusion,
        "warnings": warnings_list,
        "matrix": matrix
    }


def main():
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Analyze AlphaFold Predicted Aligned Error (PAE) matrix and domain boundaries."
    )
    parser.add_argument("pae_file", type=str, help="Path to downloaded PAE JSON file")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to write analysis JSON")

    args = parser.parse_args()
    if not args.pae_file.strip():
        parser.error("pae_file must be a non-empty file path.")
    if args.json_out is not None and not args.json_out.strip():
        parser.error("--json-out must be a non-empty file path when specified.")

    try:
        pae_path = pathlib.Path(args.pae_file)
        res = analyze_pae_matrix(pae_path)

        print("=" * 72)
        print("AlphaFold Predicted Aligned Error (PAE) & Domain Analysis")
        print("=" * 72)
        print(f"Sequence Length:       {res['sequence_length']} residues")
        print(f"Detected Domains:      {res['domain_count']}")
        print(f"Overall Architecture:  {res['overall_pae_status']}")
        print("-" * 72)
        print("Rigid Domain Breakdown:")
        if res["detected_domains"]:
            for d in res["detected_domains"]:
                print(
                    f"  [{d['domain_id']}] Residues {d['start_res']:4d} - {d['end_res']:4d} "
                    f"({d['length']:3d} aa) | Mean Intra-PAE: {d['mean_intra_pae']:4.1f} A | {d['status']}"
                )
        else:
            print("  None detected (no rigid domain blocks found).")

        if res["inter_domain_flexibility"]:
            print("-" * 72)
            print("Inter-Domain Flexibility Analysis:")
            for f in res["inter_domain_flexibility"]:
                print(f"  - Pair {f['domain_pair']} {f['residue_spans']}: Mean PAE = {f['mean_inter_pae']:4.1f} A")
                print(f"    Assessment:     {f['flexibility_status']}")
                print(f"    Recommendation: {f['recommendation']}")

        print("-" * 72)
        print(f"PAE Structural Conclusion: {res['conclusion']}")

        if res["warnings"]:
            print("-" * 72)
            for w in res["warnings"]:
                print(w)
        print("=" * 72)

        if args.json_out is not None:
            # Exclude full NxN matrix from summary JSON to keep it lightweight
            summary_dict = {k: v for k, v in res.items() if k != "matrix"}
            json_out_path = pathlib.Path(args.json_out)
            json_out_path.parent.mkdir(parents=True, exist_ok=True)
            json_out_path.write_text(json.dumps(summary_dict, indent=2), encoding="utf-8")

    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
