#!/usr/bin/env python3
"""
analyze_pae.py

Analyzes Predicted Aligned Error (PAE) matrices from the AlphaFold Database.
Detects rigid domain boundaries, calculates intra-domain confidence, evaluates
inter-domain flexibility, and provides structural conclusions for downstream modeling.
"""

import argparse
import itertools
import json
import math
import os
import pathlib
import sys
import tempfile
from typing import Any, Dict, List, Tuple

# AlphaFold's standard PAE scale cap in Angstroms when max_predicted_aligned_error is omitted.
DEFAULT_MAX_PAE = 31.75
PAE_UNAVAILABLE_STATUS = "PAE Data Unavailable"


def make_unavailable_pae_result(sequence_length: int) -> Dict[str, Any]:
    """Return canonical PAE analysis payload when no PAE matrix was retrieved."""
    return {
        "sequence_length": sequence_length,
        "max_pae_scale": DEFAULT_MAX_PAE,
        "detected_domains": [],
        "domain_count": 0,
        "inter_domain_flexibility": [],
        "overall_pae_status": PAE_UNAVAILABLE_STATUS,
        "conclusion": "No PAE matrix was available for domain analysis.",
        "warnings": ["[!] WARNING: PAE matrix was not retrieved."],
        "matrix": [],
    }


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


def _atomic_write_text(dest: pathlib.Path, text: str) -> None:
    """Write UTF-8 text atomically via temp file + os.replace (safe on POSIX and Windows)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))
        os.replace(str(tmp_path), str(dest))
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _parse_max_pae(raw: Any, default: float = DEFAULT_MAX_PAE) -> float:
    if raw is None:
        return default
    if not _is_finite_number(raw) or float(raw) <= 0.0:
        raise ValueError(f"Invalid max_predicted_aligned_error value: {raw!r}")
    return float(raw)


def _validate_pae_matrix(matrix: Any, source: Any) -> List[List[float]]:
    if not isinstance(matrix, list) or len(matrix) == 0:
        raise ValueError(f"PAE matrix must be a non-empty 2D list in {source}")
    n = len(matrix)
    isfinite = math.isfinite
    for row_idx, row in enumerate(matrix):
        if not isinstance(row, list) or len(row) != n:
            raise ValueError(
                f"PAE matrix must be a square {n}x{n} list in {source} (row {row_idx} invalid)"
            )
        for col_idx, val in enumerate(row):
            if type(val) is float:
                if not isfinite(val):
                    raise ValueError(f"Non-finite PAE value {val!r} in {source}")
            elif type(val) is int:
                row[col_idx] = float(val)
            elif not isinstance(val, bool) and isinstance(val, (int, float)) and isfinite(val):
                row[col_idx] = float(val)
            else:
                raise ValueError(f"Non-finite PAE value {val!r} in {source}")
    return matrix


def _parse_pae_object(entry: Dict[str, Any], source: pathlib.Path) -> Tuple[List[List[float]], float]:
    """Parse a PAE dict in either 2D matrix format or parallel-array flattened format."""
    if "predicted_aligned_error" in entry:
        matrix = _validate_pae_matrix(entry["predicted_aligned_error"], source)
        max_pae = _parse_max_pae(entry.get("max_predicted_aligned_error"))
        return matrix, max_pae
    if "residue1" in entry and "residue2" in entry and "distance" in entry:
        return parse_flattened_pae_dict(entry)
    raise ValueError(f"Unrecognized PAE JSON schema in {source}")


def parse_pae_file(pae_path: pathlib.Path) -> Tuple[List[List[float]], float]:
    """
    Parse PAE JSON in either v4 2D matrix format or v1/v2 residue-distance format.
    Returns (matrix, max_pae).
    """
    pae_path = pathlib.Path(pae_path).resolve()
    try:
        with pae_path.open("r", encoding="utf-8-sig") as f:
            payload = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"PAE file not found: {pae_path}")

    if isinstance(payload, list) and payload:
        first = payload[0]
        if not isinstance(first, dict):
            raise ValueError(f"Expected PAE JSON object in {pae_path}, got {type(first).__name__}")
        if "predicted_aligned_error" in first or (
            isinstance(first.get("residue1"), list)
            and isinstance(first.get("residue2"), list)
            and isinstance(first.get("distance"), list)
        ):
            return _parse_pae_object(first, pae_path)
        if "distance" in first or ("residue1" in first and "residue2" in first):
            return parse_flattened_pae_list(payload)
        raise ValueError(f"Unrecognized PAE JSON schema in {pae_path}")

    if isinstance(payload, dict):
        return _parse_pae_object(payload, pae_path)

    raise ValueError(f"Unrecognized PAE JSON schema in {pae_path}")


def parse_flattened_pae_dict(data: Dict[str, Any]) -> Tuple[List[List[float]], float]:
    """Parse flattened dictionary with parallel arrays residue1, residue2, distance."""
    residue1_list = data.get("residue1")
    residue2_list = data.get("residue2")
    distances = data.get("distance")
    if not (isinstance(residue1_list, list) and isinstance(residue2_list, list) and isinstance(distances, list)):
        raise ValueError("Flattened PAE dict requires list fields 'residue1', 'residue2', and 'distance'.")
    if not residue1_list or len(residue1_list) != len(residue2_list) or len(residue1_list) != len(distances):
        raise ValueError("Flattened PAE arrays 'residue1', 'residue2', and 'distance' must be non-empty and equal length.")

    max_r = 0
    max_dist = 0.0
    for res1, res2, dist in zip(residue1_list, residue2_list, distances):
        if not (_is_positive_int(res1) and _is_positive_int(res2)):
            raise ValueError(f"PAE residue indices must be integers >= 1, got ({res1!r}, {res2!r}).")
        if not _is_finite_number(dist):
            raise ValueError(f"PAE distance must be a finite number, got {dist!r}.")
        dist_val = float(dist)
        max_r = max(max_r, res1, res2)
        if dist_val > max_dist:
            max_dist = dist_val

    matrix = [[0.0] * max_r for _ in range(max_r)]
    for res1, res2, dist in zip(residue1_list, residue2_list, distances):
        matrix[res1 - 1][res2 - 1] = float(dist)

    default_max = max_dist if max_dist > 0 else DEFAULT_MAX_PAE
    max_pae = _parse_max_pae(data.get("max_predicted_aligned_error"), default=default_max)
    return matrix, max_pae


def parse_flattened_pae_list(data: List[Dict[str, Any]]) -> Tuple[List[List[float]], float]:
    """Parse list of dictionaries with residue1, residue2, distance keys."""
    if not data:
        raise ValueError("Empty PAE triplet list provided.")
    max_r = 0
    max_dist = 0.0
    for item in data:
        if not isinstance(item, dict):
            raise ValueError(f"Expected dict entry in PAE triplet list, got {type(item).__name__}")
        res1 = item.get("residue1")
        res2 = item.get("residue2")
        dist = item.get("distance")
        if not (_is_positive_int(res1) and _is_positive_int(res2)):
            raise ValueError(f"PAE residue indices must be integers >= 1, got ({res1!r}, {res2!r}).")
        if not _is_finite_number(dist):
            raise ValueError(f"PAE distance must be a finite number, got {dist!r}.")
        dist_val = float(dist)
        max_r = max(max_r, res1, res2)
        if dist_val > max_dist:
            max_dist = dist_val

    matrix = [[0.0] * max_r for _ in range(max_r)]
    for item in data:
        matrix[item["residue1"] - 1][item["residue2"] - 1] = float(item["distance"])
    return matrix, max_dist if max_dist > 0 else DEFAULT_MAX_PAE


def _block_sum(matrix: List[List[float]], r_start: int, r_end: int, c_start: int, c_end: int) -> float:
    return sum(sum(row[c_start:c_end]) for row in matrix[r_start:r_end])


def _sym_block_mean(matrix: List[List[float]], r_start: int, r_end: int, c_start: int, c_end: int) -> float:
    """Mean of the symmetrized PAE submatrix without allocating a duplicate NxN matrix."""
    area = (r_end - r_start) * (c_end - c_start)
    if r_start == c_start and r_end == c_end:
        return _block_sum(matrix, r_start, r_end, r_start, r_end) / area
    total = _block_sum(matrix, r_start, r_end, c_start, c_end) + _block_sum(matrix, c_start, c_end, r_start, r_end)
    return 0.5 * total / area


def _make_domain(domain_id: str, start_res: int, end_res: int, mean_intra: float, status: str) -> Dict[str, Any]:
    return {
        "domain_id": domain_id,
        "start_res": start_res,
        "end_res": end_res,
        "length": end_res - start_res + 1,
        "mean_intra_pae": round(mean_intra, 2),
        "status": status,
    }


def _find_boundary_peaks(scores: List[float], window: int, threshold: float = 7.0) -> List[int]:
    n = len(scores)
    half_win = window // 2
    peaks: List[int] = []
    for i in range(window, n - window):
        if scores[i] <= threshold:
            continue
        if scores[i] == max(scores[max(0, i - half_win) : min(n, i + half_win + 1)]):
            peaks.append(i)
    return peaks


def _classify_inter_domain_pae(mean_cross: float, inter_threshold: float) -> Tuple[str, str]:
    if mean_cross >= inter_threshold:
        return (
            "Highly Flexible / Dynamic (Independent Orientation)",
            "Model each domain independently; relative orientation is uncertain.",
        )
    if mean_cross <= 8.0:
        return (
            "Rigidly Packed / Fixed Relative Orientation",
            "Domains form a rigid quaternary-like interface.",
        )
    return (
        "Moderately Flexible / Intermediate Coupling",
        "Partial interface contact with possible hinge mobility.",
    )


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
        mean_intra = sum(sum(row) for row in matrix) / (n * n)
        if mean_intra <= intra_threshold:
            return [_make_domain("D1", 1, n, mean_intra, "Rigid Domain")], []
        return [], []

    window = min(20, max(8, n // 10))
    window_area = window * window
    diag_means = [
        _block_sum(matrix, k, k + window, k, k + window) / window_area
        for k in range(n - window + 1)
    ]

    boundary_scores = [0.0] * n
    for i in range(window, n - window):
        intra1 = diag_means[i - window]
        intra2 = diag_means[i]
        cross = _sym_block_mean(matrix, i - window, i, i, i + window)
        # Score is high when intra is low and cross is high
        boundary_scores[i] = cross - (intra1 + intra2) / 2.0

    split_points = [0] + _find_boundary_peaks(boundary_scores, window) + [n]
    raw_segments = [
        (s_start, s_end)
        for s_start, s_end in zip(split_points, split_points[1:])
        if s_end - s_start >= min_domain_size
    ]

    domains: List[Dict[str, Any]] = []
    for s_start, s_end in raw_segments:
        mean_intra = _sym_block_mean(matrix, s_start, s_end, s_start, s_end)
        if mean_intra <= intra_threshold:
            status = "Rigid Core Domain"
        elif mean_intra <= intra_threshold + 3.0:
            status = "Semi-Flexible Domain"
        else:
            continue
        domains.append(_make_domain(f"D{len(domains) + 1}", s_start + 1, s_end, mean_intra, status))

    if not domains:
        total_intra = sum(sum(row) for row in matrix) / (n * n)
        if total_intra <= intra_threshold + 2.0:
            domains.append(_make_domain("D1", 1, n, total_intra, "Single Global Rigid Domain"))

    inter_flexibility: List[Dict[str, Any]] = []
    for d1, d2 in itertools.combinations(domains, 2):
        mean_cross = _sym_block_mean(matrix, d1["start_res"] - 1, d1["end_res"], d2["start_res"] - 1, d2["end_res"])
        flex_status, recommendation = _classify_inter_domain_pae(mean_cross, inter_threshold)
        inter_flexibility.append({
            "domain_pair": f"{d1['domain_id']} - {d2['domain_id']}",
            "residue_spans": f"({d1['start_res']}-{d1['end_res']}) vs ({d2['start_res']}-{d2['end_res']})",
            "mean_inter_pae": round(mean_cross, 2),
            "flexibility_status": flex_status,
            "recommendation": recommendation,
        })

    return domains, inter_flexibility


def _summarize_pae_architecture(
    domains: List[Dict[str, Any]],
    inter_flex: List[Dict[str, Any]],
) -> Tuple[str, str, List[str]]:
    if not domains:
        return (
            "Unstructured / Disordered (No Rigid Domains Detected)",
            "No well-defined rigid domains were detected in the PAE matrix. The structure exhibits "
            "high positional uncertainty across residues, indicative of intrinsic disorder.",
            [
                "[!] EXPLICIT PAE WARNING: Lack of rigid domain structure. Downstream alignment, "
                "domain searching, and docking are not recommended."
            ],
        )
    if len(domains) == 1:
        domain = domains[0]
        return (
            "Single Compact Monolithic Domain",
            f"The protein behaves as a single coherent rigid unit spanning residues {domain['start_res']}-{domain['end_res']} "
            f"with high internal alignment certainty (mean intra-domain PAE: {domain['mean_intra_pae']:.1f} A).",
            [],
        )
    if any("Flexible" in pair["flexibility_status"] for pair in inter_flex):
        return (
            f"Multi-Domain Architecture ({len(domains)} Domains) with Flexible Inter-Domain Linkers",
            f"The structure partitions into {len(domains)} distinct rigid domains connected by flexible linkers. "
            f"While individual domains have confident internal geometry, their relative global orientation is variable.",
            [],
        )
    return (
        f"Rigid Multi-Domain Assembly ({len(domains)} Domains)",
        f"The structure consists of {len(domains)} tightly coupled domains with fixed relative orientation "
        f"and well-defined inter-domain interfaces.",
        [],
    )


def analyze_pae_matrix(pae_path: pathlib.Path) -> Dict[str, Any]:
    """Analyze PAE matrix file and produce structured domain & flexibility metrics."""
    matrix, max_pae = parse_pae_file(pae_path)
    domains, inter_flex = detect_domain_boundaries(matrix)
    overall_status, conclusion, warnings_list = _summarize_pae_architecture(domains, inter_flex)

    return {
        "sequence_length": len(matrix),
        "max_pae_scale": max_pae,
        "detected_domains": domains,
        "domain_count": len(domains),
        "inter_domain_flexibility": inter_flex,
        "overall_pae_status": overall_status,
        "conclusion": conclusion,
        "warnings": warnings_list,
        "matrix": matrix
    }


def _print_pae_report(analysis: Dict[str, Any]) -> None:
    print("=" * 72)
    print("AlphaFold Predicted Aligned Error (PAE) & Domain Analysis")
    print("=" * 72)
    print(f"Sequence Length:       {analysis['sequence_length']} residues")
    print(f"Detected Domains:      {analysis['domain_count']}")
    print(f"Overall Architecture:  {analysis['overall_pae_status']}")
    print("-" * 72)
    print("Rigid Domain Breakdown:")
    if analysis["detected_domains"]:
        for domain in analysis["detected_domains"]:
            print(
                f"  [{domain['domain_id']}] Residues {domain['start_res']:4d} - {domain['end_res']:4d} "
                f"({domain['length']:3d} aa) | Mean Intra-PAE: {domain['mean_intra_pae']:4.1f} A | {domain['status']}"
            )
    else:
        print("  None detected (no rigid domain blocks found).")

    if analysis["inter_domain_flexibility"]:
        print("-" * 72)
        print("Inter-Domain Flexibility Analysis:")
        for pair in analysis["inter_domain_flexibility"]:
            print(f"  - Pair {pair['domain_pair']} {pair['residue_spans']}: Mean PAE = {pair['mean_inter_pae']:4.1f} A")
            print(f"    Assessment:     {pair['flexibility_status']}")
            print(f"    Recommendation: {pair['recommendation']}")

    print("-" * 72)
    print(f"PAE Structural Conclusion: {analysis['conclusion']}")

    if analysis["warnings"]:
        print("-" * 72)
        for warning in analysis["warnings"]:
            print(warning)
    print("=" * 72)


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
        analysis = analyze_pae_matrix(pathlib.Path(args.pae_file))
        _print_pae_report(analysis)

        if args.json_out is not None:
            # Exclude full NxN matrix from summary JSON to keep it lightweight
            summary_dict = {k: v for k, v in analysis.items() if k != "matrix"}
            _atomic_write_text(pathlib.Path(args.json_out), json.dumps(summary_dict, indent=2, allow_nan=False))

    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
