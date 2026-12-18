#!/usr/bin/env python3
"""
analyze_plddt.py

Performs heuristic structural confidence analysis on AlphaFold pLDDT scores.
Extracts per-residue confidence from AFDB metadata JSON or PDB/mmCIF B-factor columns,
computes confidence bin distributions, detects intrinsically disordered regions (IDRs),
and emits synthesized structural conclusions and warnings.
"""

import argparse
import itertools
import json
import math
import os
import pathlib
import re
import statistics
import sys
import tempfile
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

_CIF_TOKEN_RE = re.compile(r"""(?<!\S)(?:'([^']*)'|"([^"]*)"|(\S+))""")
_MODEL_VERSION_RE = re.compile(r"-model_v(\d+)\.(?:pdb|cif)$", re.IGNORECASE)

CLASSIFICATION_DISORDERED = "Highly Intrinsically Disordered"
CLASSIFICATION_WELL_FOLDED = "Well-Folded / Highly Structured"
CLASSIFICATION_MIXED = "Mixed Architecture (Structured Domains with Flexible/Disordered Linkers)"


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on ASCII or legacy Windows console encodings."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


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


def _tokenize_cif_row(line: str) -> List[str]:
    if "'" not in line and '"' not in line:
        return line.split()
    return [next(g for g in match.groups() if g is not None) for match in _CIF_TOKEN_RE.finditer(line)]


def iter_cif_loop_rows(
    lines: Iterable[str],
    category_prefix: str,
) -> Iterator[Tuple[Dict[str, int], List[str]]]:
    """Yield (col_index_map, tokens) for mmCIF loop tables or single-row key-value blocks matching category_prefix."""
    in_loop = False
    in_category = False
    seen_data_row = False
    headers: List[str] = []
    col_indices: Dict[str, int] = {}
    kv_headers: List[str] = []
    kv_values: List[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped == "loop_" or stripped.startswith(("loop_ ", "loop_\t")):
            if kv_headers:
                yield {h: idx for idx, h in enumerate(kv_headers)}, kv_values
                return
            in_loop = True
            in_category = False
            seen_data_row = False
            headers = []
            col_indices = {}
            continue
        if stripped.startswith(category_prefix) and not seen_data_row:
            parts = _tokenize_cif_row(stripped)
            if in_loop:
                in_category = True
                headers.append(parts[0])
                continue
            if len(parts) >= 2:
                kv_headers.append(parts[0])
                kv_values.append(parts[1])
                continue
        if kv_headers:
            yield {h: idx for idx, h in enumerate(kv_headers)}, kv_values
            return
        if not in_category:
            if (
                not stripped
                or stripped.startswith("#")
                or stripped.startswith(("data_", "save_", "stop_", "global_"))
            ):
                in_loop = False
            continue
        if (
            not stripped
            or stripped.startswith("#")
            or stripped.startswith("_")
            or stripped.startswith(("data_", "save_", "stop_", "global_"))
        ):
            if seen_data_row:
                return
            in_loop = False
            in_category = False
            headers = []
            col_indices = {}
            continue

        if not seen_data_row:
            col_indices = {h: idx for idx, h in enumerate(headers)}
            seen_data_row = True

        parts = _tokenize_cif_row(stripped)
        if len(parts) >= len(col_indices):
            yield col_indices, parts

    if kv_headers:
        yield {h: idx for idx, h in enumerate(kv_headers)}, kv_values


def load_metadata_entry(metadata_path: pathlib.Path) -> Dict[str, Any]:
    """Read an AlphaFold metadata JSON file (with BOM support) and return the primary entry dict."""
    with metadata_path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if isinstance(payload, list):
        if not payload or not isinstance(payload[0], dict):
            raise ValueError(f"Malformed AlphaFold metadata JSON in {metadata_path}")
        return payload[0]
    if isinstance(payload, dict):
        return payload
    raise ValueError(f"Malformed AlphaFold metadata JSON in {metadata_path}")


def parse_plddt_from_pdb(pdb_path: pathlib.Path) -> List[Tuple[int, str, float]]:
    """Extract per-residue (residue_index, residue_name, plddt) from PDB ATOM CA records."""
    residues: List[Tuple[int, str, float]] = []
    seen_res = set()
    with pdb_path.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            if not line.startswith("ATOM  "):
                continue
            if len(line) > 16 and line[16] not in (" ", "A"):
                continue
            if line[12:16].strip() != "CA":
                continue
            try:
                res_seq = int(line[22:26].strip())
                res_name = line[17:20].strip()
                b_factor = float(line[60:66].strip())
            except ValueError:
                continue
            if not math.isfinite(b_factor) or res_seq in seen_res:
                continue
            seen_res.add(res_seq)
            residues.append((res_seq, res_name, b_factor))
    return residues


def parse_plddt_from_cif(cif_path: pathlib.Path) -> List[Tuple[int, str, float]]:
    """Extract per-residue (residue_index, residue_name, plddt) from mmCIF atom_site loop."""
    residues: List[Tuple[int, str, float]] = []
    seen_res = set()
    cached_cols: Optional[Dict[str, int]] = None
    group_idx: Optional[int] = None
    alt_idx: Optional[int] = None
    atom_idx: Optional[int] = None
    seq_idx: Optional[int] = None
    comp_idx: Optional[int] = None
    b_idx: Optional[int] = None

    with cif_path.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for col_indices, parts in iter_cif_loop_rows(f, "_atom_site."):
            if col_indices is not cached_cols:
                cached_cols = col_indices
                group_idx = col_indices.get("_atom_site.group_PDB")
                alt_idx = col_indices.get("_atom_site.label_alt_id")
                atom_idx = col_indices.get("_atom_site.label_atom_id", col_indices.get("_atom_site.auth_atom_id"))
                seq_idx = col_indices.get("_atom_site.label_seq_id", col_indices.get("_atom_site.auth_seq_id"))
                comp_idx = col_indices.get("_atom_site.label_comp_id", col_indices.get("_atom_site.auth_comp_id"))
                b_idx = col_indices.get("_atom_site.B_iso_or_equiv")

            if atom_idx is None or seq_idx is None or b_idx is None:
                continue
            if group_idx is not None and parts[group_idx] != "ATOM":
                continue
            if alt_idx is not None and parts[alt_idx] not in (".", "?", "A"):
                continue
            if parts[atom_idx] != "CA":
                continue
            try:
                res_seq = int(parts[seq_idx])
                b_factor = float(parts[b_idx])
            except ValueError:
                continue
            if not math.isfinite(b_factor) or res_seq in seen_res:
                continue
            comp_id = parts[comp_idx] if comp_idx is not None else "UNK"
            seen_res.add(res_seq)
            residues.append((res_seq, comp_id, b_factor))
    return residues


def _version_sort_key(path: pathlib.Path) -> Tuple[int, str]:
    match = _MODEL_VERSION_RE.search(path.name)
    return (int(match.group(1)) if match else -1, path.name)


def _find_companion_structure_files(parent_dir: pathlib.Path, base_name: str) -> List[pathlib.Path]:
    """Return candidate companion PDB/CIF paths (including AFDB versioned *-model_vN files)."""
    safe_base = pathlib.Path(base_name).name
    if not safe_base or safe_base in (".", ".."):
        return []

    version_prefix = f"{safe_base}-model_v"
    versioned_pdb: List[pathlib.Path] = []
    versioned_cif: List[pathlib.Path] = []
    for entry in parent_dir.iterdir():
        name = entry.name
        if not name.startswith(version_prefix):
            continue
        if name.endswith(".pdb") and entry.is_file():
            versioned_pdb.append(entry)
        elif name.endswith(".cif") and entry.is_file():
            versioned_cif.append(entry)

    candidates: List[pathlib.Path] = []
    exact_pdb = parent_dir / f"{safe_base}-model.pdb"
    if exact_pdb.is_file():
        candidates.append(exact_pdb)
    candidates.extend(sorted(versioned_pdb, key=_version_sort_key, reverse=True))

    exact_cif = parent_dir / f"{safe_base}-model.cif"
    if exact_cif.is_file():
        candidates.append(exact_cif)
    candidates.extend(sorted(versioned_cif, key=_version_sort_key, reverse=True))
    return candidates


def _extract_plddt_from_json(input_path: pathlib.Path) -> Tuple[List[float], Dict[str, Any]]:
    entry = load_metadata_entry(input_path)
    metadata: Dict[str, Any] = {
        "entryId": str(entry.get("entryId") or "Unknown"),
        "uniprotAccession": str(entry.get("uniprotAccession") or "Unknown"),
        "gene": str(entry.get("gene") or "Unknown"),
        "uniprotDescription": str(entry.get("uniprotDescription") or "Unknown"),
        "globalMetricValue": entry.get("globalMetricValue"),
    }

    raw_scores = entry.get("plddtScores")
    if isinstance(raw_scores, list) and raw_scores:
        parsed_scores: List[float] = []
        for x in raw_scores:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise ValueError(f"Invalid pLDDT score in {input_path}: {x!r}")
            parsed_scores.append(float(x))
        return parsed_scores, metadata

    base_name = str(entry.get("entryId") or input_path.stem.replace("-metadata", ""))
    for cand in _find_companion_structure_files(input_path.parent, base_name):
        parsed = (
            parse_plddt_from_pdb(cand)
            if cand.suffix.lower() == ".pdb"
            else parse_plddt_from_cif(cand)
        )
        if parsed:
            return [r[2] for r in parsed], metadata
    return [], metadata


def extract_plddt(input_path: pathlib.Path) -> Tuple[List[float], Dict[str, Any]]:
    """Extract pLDDT score list and available metadata from JSON, PDB, or CIF file."""
    input_path = pathlib.Path(input_path).resolve()
    suffix = input_path.suffix.lower()

    try:
        if suffix == ".json":
            scores, metadata = _extract_plddt_from_json(input_path)
        elif suffix == ".pdb":
            scores = [r[2] for r in parse_plddt_from_pdb(input_path)]
            metadata = {"entryId": input_path.stem}
        elif suffix in (".cif", ".mmcif"):
            scores = [r[2] for r in parse_plddt_from_cif(input_path)]
            metadata = {"entryId": input_path.stem}
        else:
            if not input_path.exists():
                raise FileNotFoundError(f"Input file not found: {input_path}")
            raise ValueError(f"Unsupported file format '{suffix}'. Expected .json, .pdb, or .cif")
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if not scores:
        raise ValueError(
            f"Could not extract per-residue pLDDT confidence scores from {input_path}. "
            "Pass a .pdb/.cif structure file or place a companion model file beside the metadata JSON."
        )

    return scores, metadata


def find_segments(scores: List[float], condition_fn, min_length: int = 5) -> List[Dict[str, Any]]:
    """Find contiguous spans of residues satisfying condition_fn."""
    segments: List[Dict[str, Any]] = []
    pos = 0
    for matches, group in itertools.groupby(scores, key=condition_fn):
        run = list(group)
        span_len = len(run)
        if matches and span_len >= min_length:
            segments.append({
                "start_res": pos + 1,
                "end_res": pos + span_len,
                "length": span_len,
                "mean_plddt": round(sum(run) / span_len, 2),
            })
        pos += span_len
    return segments


def _classify_plddt_profile(
    mean_plddt: float,
    pct_structured: float,
    pct_vlow: float,
) -> Tuple[str, str, List[str]]:
    if pct_vlow >= 40.0 or mean_plddt < 55.0:
        return (
            CLASSIFICATION_DISORDERED,
            "The protein exhibits widespread low confidence (pLDDT < 50) and is predicted to be "
            "intrinsically disordered or largely unstructured in isolation.",
            [
                "[!] EXPLICIT DISORDER WARNING: High fraction of disordered residues (pLDDT < 50). "
                "Do NOT perform whole-protein docking or global structural alignment. Restrict any "
                "downstream structural analysis strictly to verified rigid domain boundaries if present."
            ],
        )
    if pct_structured >= 70.0 and pct_vlow < 15.0:
        return (
            CLASSIFICATION_WELL_FOLDED,
            "The protein is predominantly well-folded with reliable backbone coordinates across "
            "most of its sequence.",
            [],
        )
    return (
        CLASSIFICATION_MIXED,
        "The protein contains well-defined folded domains interspersed with flexible linkers "
        "or disordered terminal/loop segments.",
        [],
    )


def analyze_plddt_scores(scores: List[float], metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Perform comprehensive heuristic statistical and disorder analysis on pLDDT scores."""
    total_res = len(scores)
    if total_res == 0:
        raise ValueError("Empty score list provided.")

    validated: List[float] = []
    score_sum = 0.0
    min_plddt = math.inf
    max_plddt = -math.inf
    n_vhigh = 0
    n_conf = 0
    n_low = 0
    n_vlow = 0

    for x in scores:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f"Invalid non-finite pLDDT score: {x!r}")
        val = float(x)
        validated.append(val)
        score_sum += val
        if val < min_plddt:
            min_plddt = val
        if val > max_plddt:
            max_plddt = val
        if val >= 90.0:
            n_vhigh += 1
        elif val >= 70.0:
            n_conf += 1
        elif val >= 50.0:
            n_low += 1
        else:
            n_vlow += 1
    scores = validated

    mean_plddt = score_sum / total_res
    median_plddt = statistics.median(scores)
    variance = sum((x - mean_plddt) ** 2 for x in scores) / total_res
    std_plddt = math.sqrt(variance)

    pct_vhigh = (n_vhigh / total_res) * 100.0
    pct_conf = (n_conf / total_res) * 100.0
    pct_low = (n_low / total_res) * 100.0
    pct_vlow = (n_vlow / total_res) * 100.0
    pct_structured = pct_vhigh + pct_conf

    # Partition low-confidence runs (pLDDT < 50) into IDRs (len >= 10) and short loops (len 4-9)
    low_conf_runs = find_segments(scores, lambda s: s < 50.0, min_length=4)
    idrs = [seg for seg in low_conf_runs if seg["length"] >= 10]
    short_loops = [seg for seg in low_conf_runs if seg["length"] < 10]
    structured_blocks = find_segments(scores, lambda s: s >= 70.0, min_length=15)

    classification, conclusion, warnings_list = _classify_plddt_profile(mean_plddt, pct_structured, pct_vlow)

    return {
        "sequence_length": total_res,
        "mean_plddt": round(mean_plddt, 2),
        "median_plddt": round(median_plddt, 2),
        "min_plddt": round(min_plddt, 2),
        "max_plddt": round(max_plddt, 2),
        "std_plddt": round(std_plddt, 2),
        "distribution": {
            "very_high_gt_90": {"count": n_vhigh, "percentage": round(pct_vhigh, 2)},
            "confident_70_90": {"count": n_conf, "percentage": round(pct_conf, 2)},
            "low_50_70": {"count": n_low, "percentage": round(pct_low, 2)},
            "very_low_lt_50": {"count": n_vlow, "percentage": round(pct_vlow, 2)},
            "total_structured_ge_70": {"count": n_vhigh + n_conf, "percentage": round(pct_structured, 2)}
        },
        "classification": classification,
        "conclusion": conclusion,
        "disordered_regions": idrs,
        "short_flexible_loops": short_loops,
        "structured_blocks": structured_blocks,
        "warnings": warnings_list,
        "per_residue_plddt": scores
    }


def _print_plddt_report(analysis: Dict[str, Any]) -> None:
    print("=" * 72)
    print("AlphaFold pLDDT Structural Confidence Analysis")
    print("=" * 72)
    print(f"Sequence Length:        {analysis['sequence_length']} residues")
    print(f"Global Mean pLDDT:      {analysis['mean_plddt']:.2f} (Median: {analysis['median_plddt']:.2f}, Std: {analysis['std_plddt']:.2f})")
    print(f"pLDDT Range:            {analysis['min_plddt']:.2f} - {analysis['max_plddt']:.2f}")
    print(f"Structural Assessment:  {analysis['classification']}")
    print("-" * 72)
    print("Confidence Score Breakdown:")
    dist = analysis["distribution"]
    for label, key in (
        ("  - Very High (pLDDT >= 90):", "very_high_gt_90"),
        ("  - Confident (70-90)      :", "confident_70_90"),
        ("  - Low       (50-70)      :", "low_50_70"),
        ("  - Very Low  (pLDDT < 50) :", "very_low_lt_50"),
        ("  * Total Structured (>=70):", "total_structured_ge_70"),
    ):
        bucket = dist[key]
        print(f"{label} {bucket['count']:4d} residues ({bucket['percentage']:5.1f}%)")

    print("-" * 72)
    print("Intrinsically Disordered Regions (IDRs, pLDDT < 50, len >= 10 aa):")
    if analysis["disordered_regions"]:
        for idr in analysis["disordered_regions"]:
            print(f"  - Residues {idr['start_res']:4d} to {idr['end_res']:4d} (Length: {idr['length']:3d} aa, Mean pLDDT: {idr['mean_plddt']:.1f})")
    else:
        print("  None detected (no contiguous disordered stretches >= 10 residues).")

    print("-" * 72)
    print("Structured Core Blocks (pLDDT >= 70, len >= 15 aa):")
    if analysis["structured_blocks"]:
        for block in analysis["structured_blocks"]:
            print(f"  - Residues {block['start_res']:4d} to {block['end_res']:4d} (Length: {block['length']:3d} aa, Mean pLDDT: {block['mean_plddt']:.1f})")
    else:
        print("  None detected.")

    print("-" * 72)
    print(f"pLDDT Conclusion: {analysis['conclusion']}")

    if analysis["warnings"]:
        print("-" * 72)
        for warning in analysis["warnings"]:
            print(warning)
    print("=" * 72)


def main():
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Analyze AlphaFold pLDDT structural confidence and disorder heuristics."
    )
    parser.add_argument("input_file", type=str, help="Path to AFDB metadata JSON, PDB, or mmCIF structure file")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save analysis results JSON")

    args = parser.parse_args()
    if not args.input_file.strip():
        parser.error("input_file must be a non-empty file path.")
    if args.json_out is not None and not args.json_out.strip():
        parser.error("--json-out must be a non-empty file path when specified.")

    try:
        scores, meta = extract_plddt(pathlib.Path(args.input_file))
        analysis = analyze_plddt_scores(scores, meta)
        _print_plddt_report(analysis)

        if args.json_out is not None:
            _atomic_write_text(pathlib.Path(args.json_out), json.dumps(analysis, indent=2, allow_nan=False))

    except Exception as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
