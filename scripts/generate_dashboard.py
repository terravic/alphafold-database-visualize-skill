#!/usr/bin/env python3
"""
generate_dashboard.py

Generates an interactive, self-contained HTML/Canvas dashboard for AlphaFold
predicted structures following DESIGN.md visual, theme, and visualization
specifications. Integrates detailed 3Dmol.js WebGL 3D molecular visualization
(with offline C-alpha software projection fallback), an interactive quantitative
2D PAE matrix with axes/crosshairs/zoom, a tier-colored per-residue pLDDT
profile with domain and IDR tracks, domain breakdown, and downstream guidance.
"""

import argparse
import configparser
import html
import json
import math
import os
import pathlib
import platform
import re
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

# Import local analysis helpers
if __package__:
    from .analyze_plddt import (
        CLASSIFICATION_DISORDERED,
        CLASSIFICATION_WELL_FOLDED,
        _atomic_write_text,
        analyze_plddt_scores,
        extract_plddt,
        iter_cif_loop_rows,
        load_metadata_entry,
    )
    from .analyze_pae import (
        DEFAULT_MAX_PAE,
        PAE_UNAVAILABLE_STATUS,
        analyze_pae_matrix,
        make_unavailable_pae_result,
    )
else:
    script_dir = str(pathlib.Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from analyze_plddt import (
        CLASSIFICATION_DISORDERED,
        CLASSIFICATION_WELL_FOLDED,
        _atomic_write_text,
        analyze_plddt_scores,
        extract_plddt,
        iter_cif_loop_rows,
        load_metadata_entry,
    )
    from analyze_pae import (
        DEFAULT_MAX_PAE,
        PAE_UNAVAILABLE_STATUS,
        analyze_pae_matrix,
        make_unavailable_pae_result,
    )

MAX_PAE_DISPLAY_DIM = 400
_KABSCH_SANDER_FACTOR = 27.888
_HBOND_ENERGY_CUTOFF = -0.5
_CA_DISTANCE_CUTOFF = 9.0
_CA_DISTANCE_CUTOFF_SQ = _CA_DISTANCE_CUTOFF * _CA_DISTANCE_CUTOFF
_TEMPLATE_TOKENS = (
    "__DEFAULT_THEME__",
    "__PROTEIN_NAME__",
    "__GENE__",
    "__ORGANISM__",
    "__ENTRY_ID__",
    "__SEQ_LEN__",
    "__GLOBAL_PLDDT__",
    "__PLDDT_BADGE_CLASS__",
    "__ARCHITECTURE_STATUS__",
    "__PCT_VHIGH__",
    "__PCT_CONF__",
    "__PCT_LOW__",
    "__PCT_VLOW__",
    "__DOMAIN_COUNT__",
    "__WARNINGS_HTML__",
    "__DOWNSTREAM_REC__",
    "__PROVENANCE_TEXT__",
    "__PDB_DATA__",
    "__DATA_JSON__",
)
_TEMPLATE_TOKEN_RE = re.compile("|".join(re.escape(k) for k in _TEMPLATE_TOKENS))


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on ASCII or legacy Windows console encodings."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _detect_macos_theme() -> str:
    proc = subprocess.run(
        ["defaults", "read", "-g", "AppleInterfaceStyle"],
        capture_output=True,
        text=True,
        timeout=1,
    )
    return "dark" if proc.returncode == 0 and "dark" in proc.stdout.lower() else "light"


def _detect_windows_theme() -> str:
    import winreg  # type: ignore[import-not-found]

    with winreg.OpenKey(
        winreg.HKEY_CURRENT_USER,
        r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize",
    ) as key:
        value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
        return "dark" if value == 0 else "light"


def _detect_linux_theme() -> str:
    if "dark" in os.environ.get("GTK_THEME", "").lower():
        return "dark"
    try:
        proc = subprocess.run(
            ["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"],
            capture_output=True,
            text=True,
            timeout=1,
        )
        if proc.returncode == 0 and "dark" in proc.stdout.lower():
            return "dark"
    except (OSError, subprocess.SubprocessError):
        pass
    kdeglobals = pathlib.Path.home() / ".config" / "kdeglobals"
    if kdeglobals.is_file():
        cfg = configparser.ConfigParser(interpolation=None, strict=False)
        cfg.read(kdeglobals, encoding="utf-8")
        if "dark" in cfg.get("General", "ColorScheme", fallback="").lower():
            return "dark"
    return "light"


def detect_system_theme() -> str:
    """Detect host OS light/dark preference as fallback for restricted webviews."""
    detectors = {
        "Darwin": _detect_macos_theme,
        "Windows": _detect_windows_theme,
        "Linux": _detect_linux_theme,
    }
    detector = detectors.get(platform.system())
    if detector is None:
        return "light"
    try:
        return detector()
    except Exception:
        return "light"


def _escape_json_for_script(value: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> tag."""
    return (
        json.dumps(value, separators=(",", ":"), allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _downsample_pae_matrix(matrix: List[List[float]], max_dim: int = MAX_PAE_DISPLAY_DIM) -> List[List[float]]:
    """Downsample oversized NxN PAE matrices to keep standalone HTML responsive."""
    n = len(matrix)
    if n <= max_dim or n == 0:
        return matrix
    indices = [int(i * n / max_dim) for i in range(max_dim)]
    return [[round(matrix[r][c], 2) for c in indices] for r in indices]


def build_downstream_recommendation(plddt_res: Dict[str, Any], pae_res: Dict[str, Any]) -> str:
    """Synthesize consistent downstream modeling guidance from pLDDT and PAE results."""
    pae_unavailable = pae_res.get("overall_pae_status") == PAE_UNAVAILABLE_STATUS
    if plddt_res["classification"] == CLASSIFICATION_DISORDERED or (
        pae_res["domain_count"] == 0 and not pae_unavailable
    ):
        return (
            "The protein lacks confirmed rigid domain packing or is largely disordered. "
            "Whole-protein structural alignment (Foldseek) and global docking are not recommended. "
            "Restrict any downstream analysis strictly to verified rigid domain spans if present."
        )
    if pae_unavailable:
        return (
            "PAE matrix is unavailable; assess domain packing cautiously using per-residue pLDDT "
            "confidence profiles before running whole-protein Foldseek alignment or molecular docking."
        )
    if pae_res["domain_count"] > 1 and "Flexible" in pae_res["overall_pae_status"]:
        return (
            f"Multi-domain structure with {pae_res['domain_count']} rigid domains separated by flexible linkers. "
            "Perform Foldseek searches and binding site docking on individual domains independently, as their "
            "relative orientation is dynamic."
        )
    if plddt_res["classification"] != CLASSIFICATION_WELL_FOLDED:
        return (
            "Mixed architecture containing structured core(s) alongside flexible or disordered regions. "
            "Restrict Foldseek searches and ligand docking to confirmed rigid domain spans."
        )
    return (
        "Well-folded structure with confident rigid packing. Suitable for full-length "
        "Foldseek homolog searches, pocket detection, and molecular docking."
    )


def _fill_ss_span(ss: List[str], beg: int, end: int, residue_start: int, code: str) -> None:
    lo = max(0, beg - residue_start)
    hi = min(len(ss), end - residue_start + 1)
    if lo < hi:
        ss[lo:hi] = [code] * (hi - lo)


def _cif_conf_code(conf_type: str) -> str:
    upper = conf_type.upper()
    if "HELX" in upper:
        return "h"
    if "STRN" in upper:
        return "s"
    return "c"


def _parse_cif_secondary_structure_lines(
    lines: Iterable[str],
    seq_len: int,
    residue_start: int = 1,
) -> Optional[str]:
    if seq_len <= 0:
        return None
    ss = ["c"] * seq_len
    found_any = False
    cached_cols: Optional[Dict[str, int]] = None
    t_idx: Optional[int] = None
    b_idx: Optional[int] = None
    e_idx: Optional[int] = None

    for col_indices, parts in iter_cif_loop_rows(lines, "_struct_conf."):
        if col_indices is not cached_cols:
            cached_cols = col_indices
            t_idx = col_indices.get("_struct_conf.conf_type_id")
            b_idx = col_indices.get("_struct_conf.beg_label_seq_id", col_indices.get("_struct_conf.beg_auth_seq_id"))
            e_idx = col_indices.get("_struct_conf.end_label_seq_id", col_indices.get("_struct_conf.end_auth_seq_id"))
        if t_idx is None or b_idx is None or e_idx is None:
            continue
        try:
            beg = int(parts[b_idx])
            end = int(parts[e_idx])
        except ValueError:
            continue
        code = _cif_conf_code(parts[t_idx])
        if code != "c":
            found_any = True
            _fill_ss_span(ss, beg, end, residue_start, code)
    return "".join(ss) if found_any else None


def _parse_cif_secondary_structure(cif_text: str, seq_len: int, residue_start: int = 1) -> Optional[str]:
    """Extract per-residue secondary structure ('h', 's', 'c') from mmCIF _struct_conf."""
    if not cif_text or seq_len <= 0 or "_struct_conf." not in cif_text:
        return None
    return _parse_cif_secondary_structure_lines(cif_text.splitlines(), seq_len, residue_start)


def _parse_pdb_helix_sheet_records(pdb_text: str, seq_len: int, residue_start: int) -> Optional[str]:
    if "HELIX " not in pdb_text and "SHEET " not in pdb_text:
        return None
    ss = ["c"] * seq_len
    has_records = False
    for line in pdb_text.splitlines():
        if len(line) < 37:
            continue
        if line.startswith("HELIX "):
            start_col, code = 21, "h"
        elif line.startswith("SHEET "):
            start_col, code = 22, "s"
        else:
            continue
        try:
            beg = int(line[start_col : start_col + 4])
            end = int(line[33:37])
        except ValueError:
            continue
        has_records = True
        _fill_ss_span(ss, beg, end, residue_start, code)
    return "".join(ss) if has_records else None


def _extract_backbone_atoms(
    pdb_text: str,
) -> Tuple[
    List[int],
    List[str],
    List[Optional[Tuple[float, float, float]]],
    List[Optional[Tuple[float, float, float]]],
    List[Optional[Tuple[float, float, float]]],
    List[Optional[Tuple[float, float, float]]],
]:
    order: List[int] = []
    resnames: List[str] = []
    n_coords: List[Optional[Tuple[float, float, float]]] = []
    ca_coords: List[Optional[Tuple[float, float, float]]] = []
    c_coords: List[Optional[Tuple[float, float, float]]] = []
    o_coords: List[Optional[Tuple[float, float, float]]] = []
    res_to_idx: Dict[int, int] = {}
    atom_slots = {"N": n_coords, "CA": ca_coords, "C": c_coords, "O": o_coords}

    for line in pdb_text.splitlines():
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        if line[16] not in (" ", "A"):
            continue
        target_list = atom_slots.get(line[12:16].strip())
        if target_list is None:
            continue
        try:
            resi = int(line[22:26])
            coord = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        idx = res_to_idx.get(resi)
        if idx is None:
            idx = len(order)
            res_to_idx[resi] = idx
            order.append(resi)
            resnames.append(line[17:20].strip())
            n_coords.append(None)
            ca_coords.append(None)
            c_coords.append(None)
            o_coords.append(None)
        target_list[idx] = coord
    return order, resnames, n_coords, ca_coords, c_coords, o_coords


def _detect_backbone_hbonds(
    resnames: List[str],
    n_coords: List[Optional[Tuple[float, float, float]]],
    ca_coords: List[Optional[Tuple[float, float, float]]],
    c_coords: List[Optional[Tuple[float, float, float]]],
    o_coords: List[Optional[Tuple[float, float, float]]],
) -> set:
    n = len(resnames)
    amide_h: List[Optional[Tuple[float, float, float]]] = [None] * n
    for i in range(1, n):
        c_prev, o_prev, n_cur = c_coords[i - 1], o_coords[i - 1], n_coords[i]
        if resnames[i] == "PRO" or c_prev is None or o_prev is None or n_cur is None:
            continue
        vx, vy, vz = c_prev[0] - o_prev[0], c_prev[1] - o_prev[1], c_prev[2] - o_prev[2]
        vl = math.hypot(vx, vy, vz)
        if vl > 1e-6:
            amide_h[i] = (n_cur[0] + vx / vl, n_cur[1] + vy / vl, n_cur[2] + vz / vl)

    # Spatial hash grid of acceptor-capable residues with cell width = CA cutoff (9.0 A)
    inv_cell = 1.0 / _CA_DISTANCE_CUTOFF
    grid: Dict[Tuple[int, int, int], List[int]] = {}
    for j in range(n):
        ca_j = ca_coords[j]
        if amide_h[j] is None or ca_j is None:
            continue
        cell = (
            math.floor(ca_j[0] * inv_cell),
            math.floor(ca_j[1] * inv_cell),
            math.floor(ca_j[2] * inv_cell),
        )
        grid.setdefault(cell, []).append(j)

    hbonds = set()
    dist = math.dist
    for i in range(n):
        ca_i, c_i, o_i = ca_coords[i], c_coords[i], o_coords[i]
        if ca_i is None or c_i is None or o_i is None:
            continue
        cx = math.floor(ca_i[0] * inv_cell)
        cy = math.floor(ca_i[1] * inv_cell)
        cz = math.floor(ca_i[2] * inv_cell)
        ca_ix, ca_iy, ca_iz = ca_i

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    bucket = grid.get((cx + dx, cy + dy, cz + dz))
                    if not bucket:
                        continue
                    for j in bucket:
                        if abs(i - j) < 3:
                            continue
                        ca_j = ca_coords[j]
                        ddx = ca_ix - ca_j[0]
                        ddy = ca_iy - ca_j[1]
                        ddz = ca_iz - ca_j[2]
                        if ddx * ddx + ddy * ddy + ddz * ddz > _CA_DISTANCE_CUTOFF_SQ:
                            continue
                        n_j = n_coords[j]
                        h_j = amide_h[j]
                        r_on = dist(o_i, n_j)
                        r_ch = dist(c_i, h_j)
                        r_oh = dist(o_i, h_j)
                        r_cn = dist(c_i, n_j)
                        if min(r_on, r_ch, r_oh, r_cn) < 0.5:
                            continue
                        if _KABSCH_SANDER_FACTOR * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn) < _HBOND_ENERGY_CUTOFF:
                            hbonds.add((i, j))
    return hbonds


def _assign_dssp_secondary_structure(n: int, hbonds: set) -> List[str]:
    local_ss = ["c"] * n
    limit = n - 1
    for a, b in hbonds:
        # Antiparallel bridge 1: (i, j) & (j, i)
        if 1 <= a < limit and a + 3 <= b < limit and (b, a) in hbonds:
            local_ss[a] = "s"
            local_ss[b] = "s"
        # Antiparallel bridge 2: (i - 1, j + 1) & (j - 1, i + 1)
        i2, j2 = a + 1, b - 1
        if 1 <= i2 < limit and i2 + 3 <= j2 < limit and (j2 - 1, i2 + 1) in hbonds:
            local_ss[i2] = "s"
            local_ss[j2] = "s"
        # Parallel bridge 1: (i - 1, j) & (j, i + 1)
        i3, j3 = a + 1, b
        if 1 <= i3 < limit and i3 + 3 <= j3 < limit and (j3, i3 + 1) in hbonds:
            local_ss[i3] = "s"
            local_ss[j3] = "s"
        # Parallel bridge 2: (j - 1, i) & (i, j + 1)
        i4, j4 = b, a + 1
        if 1 <= i4 < limit and i4 + 3 <= j4 < limit and (i4, j4 + 1) in hbonds:
            local_ss[i4] = "s"
            local_ss[j4] = "s"

    for i in range(1, limit):
        if local_ss[i] == "c" and local_ss[i - 1] == "s" and local_ss[i + 1] == "s":
            local_ss[i] = "s"
    for i in range(n - 5):
        if (i, i + 4) in hbonds and (i + 1, i + 5) in hbonds:
            local_ss[i + 1 : i + 5] = ["h"] * 4
    for i in range(n - 4):
        if (i, i + 3) in hbonds and (i + 1, i + 4) in hbonds:
            for k in range(i + 1, i + 4):
                if local_ss[k] == "c":
                    local_ss[k] = "h"
    return local_ss


def _compute_pdb_secondary_structure(pdb_text: str, seq_len: int, residue_start: int = 1) -> str:
    """Infer secondary structure ('h', 's', 'c') from PDB HELIX/SHEET records or backbone H-bonds."""
    if not pdb_text or seq_len <= 0:
        return "c" * max(0, seq_len)

    record_ss = _parse_pdb_helix_sheet_records(pdb_text, seq_len, residue_start)
    if record_ss is not None:
        return record_ss

    # Kabsch-Sander backbone H-bond DSSP fallback (AlphaFold PDBs omit HELIX/SHEET)
    order, resnames, n_coords, ca_coords, c_coords, o_coords = _extract_backbone_atoms(pdb_text)
    n = len(order)
    if n < 5:
        return "c" * seq_len

    hbonds = _detect_backbone_hbonds(resnames, n_coords, ca_coords, c_coords, o_coords)
    local_ss = _assign_dssp_secondary_structure(n, hbonds)

    ss = ["c"] * seq_len
    for i, res_no in enumerate(order):
        idx = res_no - residue_start
        if 0 <= idx < seq_len:
            ss[idx] = local_ss[i]
    return "".join(ss)


def extract_secondary_structure(
    pdb_text: str,
    cif_text: str,
    seq_len: int,
    residue_start: int = 1,
) -> str:
    """Return per-residue secondary structure string ('h', 's', 'c') of length seq_len."""
    cif_ss = _parse_cif_secondary_structure(cif_text, seq_len, residue_start)
    if cif_ss is not None:
        return cif_ss
    return _compute_pdb_secondary_structure(pdb_text, seq_len, residue_start)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="__DEFAULT_THEME__" data-theme-mode="system">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AlphaFold Structure Dashboard - __PROTEIN_NAME__ (__ENTRY_ID__)</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap" />
  <script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.4.2/3Dmol-min.js" crossorigin="anonymous" referrerpolicy="no-referrer"></script>
  <style>
    :root,
    :root[data-theme="light"] {
      --bg-main: #FAFAF9;
      --bg-surface: #FFFFFF;
      --bg-subtle: #F5F5F4;
      --border-color: #E7E5E4;
      --text-primary: #1C1917;
      --text-secondary: #787774;

      --viz-teal: #0D9488;
      --viz-amber: #D97706;
      --viz-indigo: #4F46E5;
      --viz-emerald: #059669;
      --viz-rose: #E11D48;

      --tint-teal: rgba(13, 148, 136, 0.10);
      --tint-amber: rgba(217, 119, 6, 0.12);
      --tint-rose: rgba(225, 29, 72, 0.11);
      --tint-emerald: rgba(5, 150, 105, 0.10);

      --font-display: "Instrument Serif", Georgia, "Times New Roman", serif;
      --font-sans: "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
      --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --radius: 8px;
      --radius-sm: 6px;
    }

    :root[data-theme="dark"] {
      --bg-main: #0D0E11;
      --bg-surface: #16171D;
      --bg-subtle: #1E2028;
      --border-color: #292A30;
      --text-primary: #ECE8E2;
      --text-secondary: #9A9895;

      --tint-teal: rgba(13, 148, 136, 0.16);
      --tint-amber: rgba(217, 119, 6, 0.18);
      --tint-rose: rgba(225, 29, 72, 0.18);
      --tint-emerald: rgba(5, 150, 105, 0.16);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      background-color: var(--bg-main);
      color: var(--text-primary);
      font-family: var(--font-sans);
      line-height: 1.5;
      padding: 20px;
      -webkit-font-smoothing: antialiased;
    }

    .dashboard-shell {
      max-width: 1520px;
      margin: 0 auto;
    }

    /* Top Navigation Bar */
    .header {
      background-color: var(--bg-surface);
      border: 1px solid var(--border-color);
      border-radius: var(--radius);
      padding: 18px 22px;
      margin-bottom: 16px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }

    .header-title h1 {
      font-family: var(--font-display);
      font-size: 2rem;
      font-weight: 400;
      line-height: 1.15;
      letter-spacing: -0.01em;
      color: var(--text-primary);
      margin-bottom: 6px;
    }

    .header-title .subtitle {
      font-family: var(--font-mono);
      font-size: 0.78rem;
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
      display: flex;
      flex-wrap: wrap;
      gap: 6px 14px;
    }

    .header-title .subtitle strong {
      color: var(--text-primary);
      font-weight: 500;
    }

    .nav-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }

    .badge-group {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }

    .badge {
      font-family: var(--font-mono);
      font-size: 0.74rem;
      font-weight: 500;
      font-variant-numeric: tabular-nums;
      padding: 5px 10px;
      border-radius: var(--radius-sm);
      background-color: var(--bg-subtle);
      color: var(--text-secondary);
      border: 1px solid var(--border-color);
    }

    .badge-plddt-high {
      background-color: var(--tint-emerald);
      color: var(--viz-emerald);
      border-color: var(--viz-emerald);
    }
    .badge-plddt-conf {
      background-color: var(--tint-teal);
      color: var(--viz-teal);
      border-color: var(--viz-teal);
    }
    .badge-plddt-low {
      background-color: var(--tint-amber);
      color: var(--viz-amber);
      border-color: var(--viz-amber);
    }
    .badge-plddt-vlow {
      background-color: var(--tint-rose);
      color: var(--viz-rose);
      border-color: var(--viz-rose);
    }

    /* Three-Icon Theme Selector (Icons Only, No Text) */
    .theme-segmented-control {
      display: inline-flex;
      align-items: center;
      background-color: var(--bg-subtle);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      padding: 2px;
      gap: 2px;
    }

    .theme-icon-btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 30px;
      height: 28px;
      padding: 0;
      border: 1px solid transparent;
      border-radius: 4px;
      background-color: transparent;
      color: var(--text-secondary);
      cursor: pointer;
      transition: background-color 120ms ease, color 120ms ease, border-color 120ms ease;
    }

    .theme-icon-btn:hover {
      color: var(--text-primary);
      background-color: var(--bg-surface);
    }

    .theme-icon-btn.active {
      background-color: var(--bg-surface);
      color: var(--text-primary);
      border-color: var(--border-color);
    }

    .theme-icon-btn svg {
      width: 15px;
      height: 15px;
      fill: none;
      stroke: currentColor;
      stroke-width: 1.8;
      stroke-linecap: round;
      stroke-linejoin: round;
    }

    /* Single-Level Bento Grid */
    .grid-container {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(490px, 1fr));
      gap: 16px;
      margin-bottom: 16px;
    }

    .card {
      background-color: var(--bg-surface);
      border: 1px solid var(--border-color);
      border-radius: var(--radius);
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }

    .card-header {
      padding: 12px 18px;
      border-bottom: 1px solid var(--border-color);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }

    .card-title {
      font-size: 0.88rem;
      font-weight: 600;
      letter-spacing: -0.01em;
      color: var(--text-primary);
    }

    .header-readout {
      font-family: var(--font-mono);
      font-size: 0.74rem;
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }

    .card-body {
      padding: 16px 18px;
      flex: 1;
      display: flex;
      flex-direction: column;
    }

    /* 3D Structural Data Diagram */
    .viewer-stage {
      position: relative;
      width: 100%;
      height: 450px;
      background-color: var(--bg-surface);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      overflow: hidden;
    }

    #viewer-container {
      position: relative;
      width: 100%;
      height: 100%;
    }

    .viewer-camera-controls {
      position: absolute;
      top: 10px;
      right: 10px;
      z-index: 10;
      display: inline-flex;
      align-items: center;
      gap: 4px;
      background-color: var(--bg-surface);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      padding: 3px;
    }

    .cam-btn {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 4px 8px;
      border: 1px solid transparent;
      border-radius: 4px;
      background-color: transparent;
      color: var(--text-primary);
      font-family: var(--font-mono);
      font-size: 0.71rem;
      font-weight: 500;
      cursor: pointer;
    }

    .cam-btn:hover {
      background-color: var(--bg-subtle);
      border-color: var(--border-color);
    }

    .cam-btn[aria-pressed="true"] {
      background-color: var(--tint-teal);
      color: var(--viz-teal);
      border-color: var(--viz-teal);
    }

    .viewer-hud {
      position: absolute;
      left: 10px;
      bottom: 8px;
      z-index: 10;
      pointer-events: none;
      font-family: var(--font-mono);
      font-size: 0.7rem;
      color: var(--text-secondary);
      background-color: var(--bg-surface);
      border: 1px solid var(--border-color);
      border-radius: 4px;
      padding: 2px 7px;
      opacity: 0.92;
    }

    .toolbar-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px 12px;
      margin-top: 12px;
      align-items: center;
    }

    .toolbar-row + .toolbar-row {
      margin-top: 8px;
      padding-top: 8px;
      border-top: 1px solid var(--border-color);
    }

    .control-group {
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }

    .control-label {
      font-family: var(--font-mono);
      font-size: 0.69rem;
      color: var(--text-secondary);
      font-weight: 500;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    select {
      background-color: var(--bg-surface);
      color: var(--text-primary);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      padding: 4px 9px;
      font-family: var(--font-sans);
      font-size: 0.77rem;
      font-weight: 500;
      cursor: pointer;
    }

    select:hover {
      background-color: var(--bg-subtle);
    }

    .theme-icon-btn:focus-visible,
    .cam-btn:focus-visible,
    .pae-zoom-btn:focus-visible,
    select:focus-visible,
    tbody tr.domain-row:focus-visible {
      outline: 2px solid var(--viz-teal);
      outline-offset: 2px;
    }

    .toggle-control {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      font-size: 0.75rem;
      color: var(--text-secondary);
      cursor: pointer;
      user-select: none;
    }

    .toggle-control input {
      accent-color: var(--viz-teal);
      cursor: pointer;
    }

    /* PAE Heatmap */
    .pae-header-controls {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }

    .pae-zoom-group {
      display: inline-flex;
      align-items: center;
      gap: 3px;
    }

    .pae-zoom-btn {
      padding: 3px 7px;
      font-family: var(--font-mono);
      font-size: 0.71rem;
      background-color: var(--bg-surface);
      color: var(--text-primary);
      border: 1px solid var(--border-color);
      border-radius: 4px;
      cursor: pointer;
    }

    .pae-zoom-btn:hover {
      background-color: var(--bg-subtle);
    }

    .heatmap-wrapper {
      position: relative;
      width: 100%;
      display: flex;
      flex-direction: column;
      align-items: center;
    }

    #pae-canvas {
      width: 100%;
      max-width: 470px;
      aspect-ratio: 1 / 1;
      background-color: var(--bg-surface);
      border: 1px solid var(--border-color);
      border-radius: var(--radius-sm);
      cursor: crosshair;
      display: block;
    }

    .heatmap-tooltip {
      margin-top: 10px;
      font-family: var(--font-mono);
      font-size: 0.74rem;
      font-variant-numeric: tabular-nums;
      color: var(--text-secondary);
      min-height: 1.25rem;
      text-align: center;
    }

    .pae-scale-wrap {
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 4px;
      margin-top: 8px;
      width: 100%;
    }

    .pae-scale-bar {
      width: 240px;
      height: 10px;
      border-radius: 2px;
      border: 1px solid var(--border-color);
    }

    .pae-scale-ticks {
      width: 240px;
      display: flex;
      justify-content: space-between;
      font-family: var(--font-mono);
      font-size: 0.68rem;
      color: var(--text-secondary);
      font-variant-numeric: tabular-nums;
    }

    /* pLDDT Profile Chart & Flat Metric Strip */
    #plddt-canvas {
      width: 100%;
      height: 215px;
      background-color: transparent;
      cursor: crosshair;
      display: block;
    }

    .metrics-strip {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      margin-top: 10px;
      border-top: 1px solid var(--border-color);
    }

    .metric-cell {
      padding: 12px 10px 4px;
      text-align: center;
    }

    .metric-cell + .metric-cell {
      border-left: 1px solid var(--border-color);
    }

    .metric-val {
      font-family: var(--font-mono);
      font-size: 1.05rem;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      color: var(--text-primary);
    }

    .metric-val.tier-vhigh { color: var(--viz-indigo); }
    .metric-val.tier-conf  { color: var(--viz-teal); }
    .metric-val.tier-low   { color: var(--viz-amber); }
    .metric-val.tier-vlow  { color: var(--viz-rose); }

    .metric-lbl {
      margin-top: 3px;
      font-size: 0.7rem;
      color: var(--text-secondary);
      text-transform: uppercase;
      letter-spacing: 0.03em;
    }

    /* Tabular Monospaced Domain Table */
    .table-wrap {
      width: 100%;
      overflow-x: auto;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-family: var(--font-mono);
      font-size: 0.78rem;
      font-variant-numeric: tabular-nums;
    }

    th,
    td {
      padding: 9px 10px;
      text-align: left;
      border-bottom: 1px solid var(--border-color);
    }

    th {
      color: var(--text-secondary);
      font-weight: 500;
      text-transform: uppercase;
      font-size: 0.68rem;
      letter-spacing: 0.04em;
    }

    tbody tr.domain-row {
      cursor: pointer;
    }

    tbody tr:hover {
      background-color: var(--bg-subtle);
    }

    tbody tr.domain-row.selected-row {
      background-color: var(--tint-teal);
    }

    .domain-swatch {
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 2px;
      margin-right: 6px;
      vertical-align: middle;
    }

    .status-pill {
      display: inline-block;
      font-family: var(--font-mono);
      font-size: 0.7rem;
      padding: 2px 7px;
      border-radius: 4px;
      border: 1px solid var(--border-color);
      color: var(--text-secondary);
      background-color: var(--bg-subtle);
    }

    .status-pill.rigid {
      color: var(--viz-emerald);
      border-color: var(--viz-emerald);
      background-color: var(--tint-emerald);
    }

    .status-pill.flexible {
      color: var(--viz-amber);
      border-color: var(--viz-amber);
      background-color: var(--tint-amber);
    }

    /* High-Signal Guidance & Warnings */
    .alert-box {
      border-left: 3px solid var(--viz-indigo);
      background-color: var(--bg-subtle);
      padding: 10px 14px;
      font-size: 0.82rem;
      border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
      margin-top: 14px;
      color: var(--text-primary);
    }

    .alert-box strong {
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      font-family: var(--font-mono);
      color: var(--viz-indigo);
    }

    .alert-warning {
      border-left-color: var(--viz-amber);
      background-color: var(--tint-amber);
    }

    .alert-warning strong {
      color: var(--viz-amber);
    }

    .alert-box ul {
      margin-top: 4px;
      padding-left: 16px;
    }

    .legend-bar {
      display: flex;
      gap: 12px;
      font-size: 0.74rem;
      color: var(--text-secondary);
      margin-top: 10px;
      flex-wrap: wrap;
      align-items: center;
    }

    .legend-item {
      display: flex;
      align-items: center;
      gap: 5px;
      font-family: var(--font-mono);
      font-size: 0.71rem;
    }

    .legend-color {
      width: 10px;
      height: 10px;
      border-radius: 2px;
      flex-shrink: 0;
    }

    /* Provenance Footer */
    .provenance-footer {
      border-top: 1px solid var(--border-color);
      padding-top: 12px;
      margin-top: 4px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 8px 16px;
      font-family: var(--font-mono);
      font-size: 0.72rem;
      color: var(--text-secondary);
    }

    @media (max-width: 640px) {
      body { padding: 12px; }
      .grid-container { grid-template-columns: 1fr; }
      .metrics-strip { grid-template-columns: repeat(2, 1fr); }
      .metric-cell:nth-child(3) { border-left: none; border-top: 1px solid var(--border-color); }
      .metric-cell:nth-child(4) { border-top: 1px solid var(--border-color); }
    }
  </style>
</head>
<body>
  <div class="dashboard-shell">
    <!-- Top Header Bar -->
    <header class="header">
      <div class="header-title">
        <h1 id="protein-title">__PROTEIN_NAME__</h1>
        <div class="subtitle">
          <span>Gene: <strong>__GENE__</strong></span>
          <span>Organism: <strong>__ORGANISM__</strong></span>
          <span>Length: <strong>__SEQ_LEN__ aa</strong></span>
          <span>Entry: <strong>__ENTRY_ID__</strong></span>
        </div>
      </div>

      <div class="nav-actions">
        <div class="badge-group">
          <span class="badge __PLDDT_BADGE_CLASS__" id="global-plddt-badge">Global pLDDT: __GLOBAL_PLDDT__</span>
          <span class="badge" id="architecture-badge">__ARCHITECTURE_STATUS__</span>
        </div>

        <!-- Three-Icon Theme Selector (Light / Dark / System; Icons Only) -->
        <div class="theme-segmented-control" role="group" aria-label="Theme Mode Selector">
          <button type="button" class="theme-icon-btn" id="theme-btn-light" title="Light Theme" aria-label="Light Theme" data-theme-mode="light" aria-pressed="false" onclick="setThemeMode('light')">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="12" cy="12" r="4"></circle>
              <line x1="12" y1="2" x2="12" y2="4"></line>
              <line x1="12" y1="20" x2="12" y2="22"></line>
              <line x1="4.93" y1="4.93" x2="6.34" y2="6.34"></line>
              <line x1="17.66" y1="17.66" x2="19.07" y2="19.07"></line>
              <line x1="2" y1="12" x2="4" y2="12"></line>
              <line x1="20" y1="12" x2="22" y2="12"></line>
              <line x1="4.93" y1="19.07" x2="6.34" y2="17.66"></line>
              <line x1="17.66" y1="6.34" x2="19.07" y2="4.93"></line>
            </svg>
          </button>
          <button type="button" class="theme-icon-btn" id="theme-btn-dark" title="Dark Theme" aria-label="Dark Theme" data-theme-mode="dark" aria-pressed="false" onclick="setThemeMode('dark')">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
            </svg>
          </button>
          <button type="button" class="theme-icon-btn" id="theme-btn-system" title="System Theme" aria-label="System Theme" data-theme-mode="system" aria-pressed="false" onclick="setThemeMode('system')">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <rect x="2" y="3" width="20" height="14" rx="2" ry="2"></rect>
              <line x1="8" y1="21" x2="16" y2="21"></line>
              <line x1="12" y1="17" x2="12" y2="21"></line>
            </svg>
          </button>
        </div>
      </div>
    </header>

    <!-- Bento Grid Row 1: 3D Structure & 2D PAE Matrix -->
    <div class="grid-container">
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Structural Data Diagram (3D Model)</h2>
          <span id="hover-info" class="header-readout">Hover over residues</span>
        </div>
        <div class="card-body">
          <div class="viewer-stage">
            <div id="viewer-container"></div>
            <div class="viewer-camera-controls" role="group" aria-label="3D Camera Controls">
              <button type="button" class="cam-btn" id="spin-btn" aria-pressed="false" onclick="toggleSpin()" title="Toggle continuous rotation">Spin</button>
              <button type="button" class="cam-btn" id="zoom-in-btn" onclick="zoomViewer(1.25)" title="Zoom In">Zoom In</button>
              <button type="button" class="cam-btn" id="zoom-out-btn" onclick="zoomViewer(0.8)" title="Zoom Out">Zoom Out</button>
              <button type="button" class="cam-btn" id="reset-view-btn" onclick="resetView()" title="Reset 3D camera and focus">Reset View</button>
            </div>
            <div class="viewer-hud" id="viewer-hud">Drag to rotate &bull; Scroll to zoom</div>
          </div>

          <div class="toolbar-row">
            <div class="control-group">
              <span class="control-label">Color</span>
              <select id="color-select" aria-label="Color scheme" onchange="updateViewerStyle()">
                <option value="plddt">pLDDT Confidence</option>
                <option value="domain">Rigid Domains</option>
                <option value="ss">Secondary Structure</option>
                <option value="chemistry">Residue Chemistry</option>
                <option value="spectrum">Rainbow (N to C)</option>
              </select>
            </div>

            <div class="control-group">
              <span class="control-label">Style</span>
              <select id="style-select" aria-label="Molecular representation" onchange="updateViewerStyle()">
                <option value="cartoon">Cartoon Ribbon</option>
                <option value="cartoon_sidechains">Cartoon + Sidechains</option>
                <option value="surface">Cartoon + Surface</option>
                <option value="ball_stick">Ball &amp; Stick</option>
                <option value="stick">All-Atom Sticks</option>
                <option value="sphere">VDW Spheres</option>
              </select>
            </div>

            <div class="control-group">
              <span class="control-label">Focus</span>
              <select id="focus-select" aria-label="Focus structural region" onchange="focusSelectedDomain()">
                <option value="all">Full Protein</option>
              </select>
            </div>
          </div>

          <div class="toolbar-row">
            <span class="control-label">Details</span>
            <label class="toggle-control">
              <input type="checkbox" id="detail-sidechains-chk" onchange="updateViewerStyle()" />
              <span>Core Sidechains (&ge;90)</span>
            </label>
            <label class="toggle-control">
              <input type="checkbox" id="detail-surface-chk" onchange="updateViewerStyle()" />
              <span>Translucent Surface</span>
            </label>
            <label class="toggle-control">
              <input type="checkbox" id="detail-labels-chk" checked onchange="updateViewerStyle()" />
              <span>Domain Labels</span>
            </label>
            <label class="toggle-control">
              <input type="checkbox" id="detail-dim-idr-chk" onchange="updateViewerStyle()" />
              <span>Dim IDRs (&lt;50)</span>
            </label>
          </div>

          <div class="legend-bar" id="viewer-legend"></div>
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Predicted Aligned Error (PAE) Matrix</h2>
          <div class="pae-header-controls">
            <label class="toggle-control">
              <input type="checkbox" id="overlay-domains-chk" checked onchange="drawHeatmap()" />
              <span>Domains</span>
            </label>
            <label class="toggle-control">
              <input type="checkbox" id="overlay-pae-grid-chk" checked onchange="drawHeatmap()" />
              <span>Grid</span>
            </label>
            <div class="pae-zoom-group" role="group" aria-label="PAE Matrix Zoom Controls">
              <button type="button" class="pae-zoom-btn" id="pae-zoom-in-btn" onclick="zoomPaeMatrix(0.75)" title="Zoom into PAE matrix">+</button>
              <button type="button" class="pae-zoom-btn" id="pae-zoom-out-btn" onclick="zoomPaeMatrix(1.35)" title="Zoom out of PAE matrix">&minus;</button>
              <button type="button" class="pae-zoom-btn" id="pae-zoom-reset-btn" onclick="resetPaeZoom()" title="Reset PAE matrix zoom">Reset</button>
            </div>
          </div>
        </div>
        <div class="card-body">
          <div class="heatmap-wrapper">
            <canvas id="pae-canvas" width="470" height="470" role="img" aria-label="Predicted Aligned Error (PAE) matrix heatmap"></canvas>
            <div id="pae-info" class="heatmap-tooltip">Hover for crosshairs &bull; Drag to zoom region &bull; Click to inspect residue</div>
          </div>

          <div class="pae-scale-wrap">
            <div id="pae-scale-bar" class="pae-scale-bar"></div>
            <div class="pae-scale-ticks">
              <span>0 &Aring; (Rigid)</span>
              <span>10 &Aring;</span>
              <span>20 &Aring;</span>
              <span>30+ &Aring; (Uncertain)</span>
            </div>
          </div>
        </div>
      </section>
    </div>

    <!-- Bento Grid Row 2: Per-Residue pLDDT Profile & Domain Breakdown -->
    <div class="grid-container">
      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Per-Residue pLDDT Confidence Profile</h2>
          <span id="plddt-hover-text" class="header-readout">Residue: --</span>
        </div>
        <div class="card-body">
          <canvas id="plddt-canvas" height="215" role="img" aria-label="Per-residue pLDDT confidence profile chart"></canvas>

          <div class="metrics-strip">
            <div class="metric-cell">
              <div class="metric-val tier-vhigh" id="metric-vhigh">__PCT_VHIGH__%</div>
              <div class="metric-lbl">Very High (&ge;90)</div>
            </div>
            <div class="metric-cell">
              <div class="metric-val tier-conf" id="metric-conf">__PCT_CONF__%</div>
              <div class="metric-lbl">Confident (70-90)</div>
            </div>
            <div class="metric-cell">
              <div class="metric-val tier-low" id="metric-low">__PCT_LOW__%</div>
              <div class="metric-lbl">Low (50-70)</div>
            </div>
            <div class="metric-cell">
              <div class="metric-val tier-vlow" id="metric-vlow">__PCT_VLOW__%</div>
              <div class="metric-lbl">Very Low / IDR (&lt;50)</div>
            </div>
          </div>
        </div>
      </section>

      <section class="card">
        <div class="card-header">
          <h2 class="card-title">Domain Boundaries &amp; Downstream Guidance</h2>
          <span class="header-readout" id="domain-count-readout">__DOMAIN_COUNT__ domain(s)</span>
        </div>
        <div class="card-body">
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Domain</th>
                  <th>Residues</th>
                  <th>Length</th>
                  <th>Mean pLDDT</th>
                  <th>Intra-PAE</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody id="domains-table-body"></tbody>
            </table>
          </div>

          <div id="warnings-container">__WARNINGS_HTML__</div>

          <div class="alert-box">
            <strong>Downstream Analysis Guidance</strong>
            <p id="downstream-rec-text" style="margin-top:4px;">__DOWNSTREAM_REC__</p>
          </div>
        </div>
      </section>
    </div>

    <!-- Provenance Footer -->
    <footer class="provenance-footer">
      <span>Provenance: __PROVENANCE_TEXT__</span>
      <span>Citations: Jumper et al. (Nature 2021) &bull; Varadi et al. (NAR 2022) &bull; 3Dmol.js</span>
    </footer>
  </div>

  <!-- Embedded Data Payload -->
  <script type="application/json" id="structure-pdb">__PDB_DATA__</script>
  <script type="application/json" id="alphafold-data">__DATA_JSON__</script>

  <!-- Client-Side Dashboard Logic -->
  <script>
    let AF_DATA = JSON.parse(document.getElementById('alphafold-data').textContent);
    const STRUCTURE_TEXT = (JSON.parse(document.getElementById('structure-pdb').textContent) || '').trim();

    const THEME_STORAGE_KEY = 'alphafold_dashboard_theme_mode';
    const PALETTE = {
      teal: '#0D9488',
      amber: '#D97706',
      indigo: '#4F46E5',
      emerald: '#059669',
      rose: '#E11D48'
    };
    const DOMAIN_COLORS = [PALETTE.teal, PALETTE.indigo, PALETTE.amber, PALETTE.emerald, PALETTE.rose];

    const CHEM_COLORS = {
      hydrophobic: PALETTE.amber,
      polar: PALETTE.teal,
      positive: PALETTE.indigo,
      negative: PALETTE.rose,
      special: PALETTE.emerald
    };
    const HYDROPHOBIC_RES = { ALA: 1, VAL: 1, ILE: 1, LEU: 1, MET: 1, PHE: 1, TRP: 1, PRO: 1 };
    const POSITIVE_RES = { ARG: 1, LYS: 1, HIS: 1 };
    const NEGATIVE_RES = { ASP: 1, GLU: 1 };
    const SPECIAL_RES = { CYS: 1, GLY: 1 };

    let glViewer = null;
    let softwareProjState = null;
    let spinRafId = null;
    let isSpinning = false;
    let currentThemeMode = 'system';
    let selectedDomainIdx = -1;
    let highlightedResidue = null;

    // 2D PAE viewport & hover state (1-based residue coordinates)
    const paeState = {
      start: 1,
      end: Math.max(1, AF_DATA.pae_orig_length || AF_DATA.sequence_length || 1),
      hoverX: null,
      hoverY: null,
      dragStart: null,
      dragCurrent: null,
      cachedImage: null,
      cachedKey: ''
    };

    // 2D pLDDT hover state (0-based index)
    let plddtHoverIdx = null;

    const mediaQueryDark = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;

    function getActiveTheme() {
      return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
    }

    function getThemeTokens() {
      const dark = getActiveTheme() === 'dark';
      return {
        surface: dark ? '#16171D' : '#FFFFFF',
        surfaceRgb: dark ? [22, 23, 29] : [255, 255, 255],
        border: dark ? '#292A30' : '#E7E5E4',
        textPrimary: dark ? '#ECE8E2' : '#1C1917',
        textSecondary: dark ? '#9A9895' : '#787774'
      };
    }

    function resolveEffectiveTheme(mode) {
      if (mode === 'light' || mode === 'dark') return mode;
      if (mediaQueryDark && typeof mediaQueryDark.matches === 'boolean') {
        return mediaQueryDark.matches ? 'dark' : 'light';
      }
      return AF_DATA.system_theme === 'dark' ? 'dark' : 'light';
    }

    function updatePaeLegendBar() {
      const bar = document.getElementById('pae-scale-bar');
      if (!bar) return;
      const surface = getThemeTokens().surface;
      bar.style.background =
        'linear-gradient(to right, ' + PALETTE.teal + ' 0%, ' + PALETTE.indigo + ' 33%, ' + PALETTE.rose + ' 66%, ' + surface + ' 100%)';
    }

    function updateViewerLegend() {
      const el = document.getElementById('viewer-legend');
      if (!el) return;
      const scheme = document.getElementById('color-select').value;
      el.textContent = '';
      let items = [];
      if (scheme === 'plddt') {
        items = [
          { color: PALETTE.indigo, label: 'Very High (>=90)' },
          { color: PALETTE.teal, label: 'Confident (70-90)' },
          { color: PALETTE.amber, label: 'Low (50-70)' },
          { color: PALETTE.rose, label: 'Very Low (<50 / IDR)' }
        ];
      } else if (scheme === 'domain') {
        if (AF_DATA.domains && AF_DATA.domains.length > 0) {
          AF_DATA.domains.forEach(function(d, idx) {
            items.push({
              color: DOMAIN_COLORS[idx % DOMAIN_COLORS.length],
              label: d.domain_id + ' (' + d.start_res + '-' + d.end_res + ')'
            });
          });
        }
        items.push({ color: getThemeTokens().textSecondary, label: 'Linker / Disordered' });
      } else if (scheme === 'ss') {
        items = [
          { color: PALETTE.rose, label: 'Alpha Helix' },
          { color: PALETTE.indigo, label: 'Beta Sheet' },
          { color: PALETTE.teal, label: 'Loop / Coil' }
        ];
      } else if (scheme === 'chemistry') {
        items = [
          { color: CHEM_COLORS.hydrophobic, label: 'Hydrophobic' },
          { color: CHEM_COLORS.polar, label: 'Polar' },
          { color: CHEM_COLORS.positive, label: 'Positive (+)' },
          { color: CHEM_COLORS.negative, label: 'Negative (-)' },
          { color: CHEM_COLORS.special, label: 'Cys / Gly' }
        ];
      } else {
        items = [
          { color: PALETTE.indigo, label: 'N-Terminus' },
          { color: PALETTE.teal, label: 'Core' },
          { color: PALETTE.amber, label: 'C-Mid' },
          { color: PALETTE.rose, label: 'C-Terminus' }
        ];
      }
      items.forEach(function(it) {
        const wrap = document.createElement('div');
        wrap.className = 'legend-item';
        const sw = document.createElement('div');
        sw.className = 'legend-color';
        sw.style.backgroundColor = it.color;
        wrap.appendChild(sw);
        wrap.appendChild(document.createTextNode(it.label));
        el.appendChild(wrap);
      });
    }

    function setThemeMode(mode, persist) {
      if (mode !== 'light' && mode !== 'dark' && mode !== 'system') mode = 'system';
      currentThemeMode = mode;
      const effective = resolveEffectiveTheme(mode);
      document.documentElement.setAttribute('data-theme', effective);
      document.documentElement.setAttribute('data-theme-mode', mode);

      if (persist !== false) {
        try {
          localStorage.setItem(THEME_STORAGE_KEY, mode);
        } catch (_) {}
      }

      const buttons = {
        light: 'theme-btn-light',
        dark: 'theme-btn-dark',
        system: 'theme-btn-system'
      };
      Object.keys(buttons).forEach(function(key) {
        const el = document.getElementById(buttons[key]);
        if (!el) return;
        const active = key === mode;
        el.classList.toggle('active', active);
        el.setAttribute('aria-pressed', active ? 'true' : 'false');
      });

      paeState.cachedKey = '';
      const tokens = getThemeTokens();
      if (glViewer && typeof glViewer.setBackgroundColor === 'function') {
        glViewer.setBackgroundColor(tokens.surface);
        updateViewerStyle();
      } else if (softwareProjState) {
        renderSoftwareProjection();
      }
      updateViewerLegend();
      updatePaeLegendBar();
      drawHeatmap();
      drawPlddtChart();
    }

    function initTheme() {
      let saved = 'system';
      try {
        const stored = localStorage.getItem(THEME_STORAGE_KEY);
        if (stored === 'light' || stored === 'dark' || stored === 'system') {
          saved = stored;
        }
      } catch (_) {}
      setThemeMode(saved, false);

      if (mediaQueryDark) {
        const onChange = function() {
          if (currentThemeMode === 'system') {
            setThemeMode('system', false);
          }
        };
        if (typeof mediaQueryDark.addEventListener === 'function') {
          mediaQueryDark.addEventListener('change', onChange);
        } else if (typeof mediaQueryDark.addListener === 'function') {
          mediaQueryDark.addListener(onChange);
        }
      }
    }

    function colorForPlddt(score) {
      if (score >= 90) return PALETTE.indigo;
      if (score >= 70) return PALETTE.teal;
      if (score >= 50) return PALETTE.amber;
      return PALETTE.rose;
    }

    function tierLabelForPlddt(score) {
      if (score >= 90) return 'Very High';
      if (score >= 70) return 'Confident';
      if (score >= 50) return 'Low';
      return 'Very Low / IDR';
    }

    function colorForChemistry(resn) {
      const r = String(resn || '').toUpperCase();
      if (HYDROPHOBIC_RES[r]) return CHEM_COLORS.hydrophobic;
      if (POSITIVE_RES[r]) return CHEM_COLORS.positive;
      if (NEGATIVE_RES[r]) return CHEM_COLORS.negative;
      if (SPECIAL_RES[r]) return CHEM_COLORS.special;
      return CHEM_COLORS.polar;
    }

    function colorForSecondaryStructure(ss) {
      if (ss === 'h') return PALETTE.rose;
      if (ss === 's') return PALETTE.indigo;
      return PALETTE.teal;
    }

    function residueToRelIndex(resNo) {
      return resNo - (AF_DATA.residue_start || 1) + 1;
    }

    function relIndexToResidue(relIdx) {
      return relIdx + (AF_DATA.residue_start || 1) - 1;
    }

    function getDomainIndexForResidue(resNo) {
      if (!AF_DATA.domains) return -1;
      const relRes = residueToRelIndex(resNo);
      for (let i = 0; i < AF_DATA.domains.length; i++) {
        const d = AF_DATA.domains[i];
        if (relRes >= d.start_res && relRes <= d.end_res) return i;
      }
      return -1;
    }

    function getDomainForResidue(resNo) {
      const idx = getDomainIndexForResidue(resNo);
      if (idx >= 0) return AF_DATA.domains[idx].domain_id;
      return (!AF_DATA.domains || AF_DATA.domains.length === 0) ? 'None' : 'Linker / Disordered';
    }

    function populateFocusSelector() {
      const sel = document.getElementById('focus-select');
      if (!sel) return;
      sel.textContent = '';
      const allOpt = document.createElement('option');
      allOpt.value = 'all';
      allOpt.textContent = 'Full Protein (' + (AF_DATA.sequence_length || 0) + ' aa)';
      sel.appendChild(allOpt);
      if (AF_DATA.domains) {
        AF_DATA.domains.forEach(function(d, idx) {
          const opt = document.createElement('option');
          opt.value = String(idx);
          opt.textContent = d.domain_id + ' (' + d.start_res + '-' + d.end_res + ', ' + d.length + ' aa)';
          sel.appendChild(opt);
        });
      }
    }

    function selectDomain(idx) {
      selectedDomainIdx = idx;
      const sel = document.getElementById('focus-select');
      if (sel) sel.value = idx >= 0 ? String(idx) : 'all';

      // Sync table selection highlight
      const rows = document.querySelectorAll('#domains-table-body tr.domain-row');
      rows.forEach(function(row, i) {
        const active = i === idx;
        row.classList.toggle('selected-row', active);
        row.setAttribute('aria-selected', active ? 'true' : 'false');
      });

      // Sync 3D view focus & zoom
      updateViewerStyle();
      if (glViewer) {
        if (idx >= 0 && AF_DATA.domains && AF_DATA.domains[idx]) {
          const d = AF_DATA.domains[idx];
          const resRange = [];
          for (let r = d.start_res; r <= d.end_res; r++) resRange.push(relIndexToResidue(r));
          glViewer.zoomTo({ resi: resRange }, 400);
        } else {
          glViewer.zoomTo({}, 400);
        }
        glViewer.render();
      } else if (softwareProjState) {
        softwareProjState.zoom = idx >= 0 ? 1.45 : 1.0;
        renderSoftwareProjection();
      }

      // Sync PAE zoom and pLDDT highlight
      if (idx >= 0 && AF_DATA.domains && AF_DATA.domains[idx]) {
        const d = AF_DATA.domains[idx];
        const origLen = AF_DATA.pae_orig_length || AF_DATA.sequence_length || 1;
        const pad = Math.max(8, Math.round(d.length * 0.12));
        paeState.start = Math.max(1, d.start_res - pad);
        paeState.end = Math.min(origLen, d.end_res + pad);
      } else {
        paeState.start = 1;
        paeState.end = Math.max(1, AF_DATA.pae_orig_length || AF_DATA.sequence_length || 1);
      }
      paeState.cachedKey = '';
      drawHeatmap();
      drawPlddtChart();
    }

    function focusSelectedDomain() {
      const val = document.getElementById('focus-select').value;
      selectDomain(val === 'all' ? -1 : parseInt(val, 10));
    }

    function highlightSingleResidue(resNo) {
      highlightedResidue = resNo;
      updateViewerStyle();
      drawPlddtChart();
      drawHeatmap();
    }

    /* Parse CA backbone + farthest sidechain heavy atom for shaded 3D Canvas renderer */
    function parseBackboneCoords(text, fmt) {
      const resMap = {};
      const order = [];
      if (!text) return [];
      const lines = text.split(/\\r?\\n/);
      const isBackbone = { N: 1, CA: 1, C: 1, O: 1, OXT: 1 };

      if (fmt === 'cif') {
        const headers = [];
        let inAtomLoop = false;
        let seenAtomRow = false;
        let iGrp = -1, iAlt = -1, iAtom = -1, iX = -1, iY = -1, iZ = -1, iB = -1, iSeq = -1, iComp = -1;
        for (let i = 0; i < lines.length; i++) {
          const line = lines[i].trim();
          if (line === 'loop_' || line.startsWith('loop_ ') || line.startsWith('loop_\\t')) {
            headers.length = 0;
            inAtomLoop = false;
            seenAtomRow = false;
            continue;
          }
          if (line.startsWith('_atom_site.') && !seenAtomRow) {
            headers.push(line.split(/\\s+/)[0]);
            inAtomLoop = true;
            continue;
          }
          if (inAtomLoop) {
            if (
              !line ||
              line.startsWith('#') ||
              line.startsWith('_') ||
              line.startsWith('data_') ||
              line.startsWith('save_') ||
              line.startsWith('stop_') ||
              line.startsWith('global_')
            ) {
              if (seenAtomRow) break;
              inAtomLoop = false;
              headers.length = 0;
              continue;
            }
            const parts = line.split(/\\s+/);
            if (parts.length < headers.length) continue;
            if (!seenAtomRow) {
              seenAtomRow = true;
              iGrp = headers.indexOf('_atom_site.group_PDB');
              iAlt = headers.indexOf('_atom_site.label_alt_id');
              iAtom = headers.indexOf('_atom_site.label_atom_id');
              if (iAtom < 0) iAtom = headers.indexOf('_atom_site.auth_atom_id');
              iX = headers.indexOf('_atom_site.Cartn_x');
              iY = headers.indexOf('_atom_site.Cartn_y');
              iZ = headers.indexOf('_atom_site.Cartn_z');
              iB = headers.indexOf('_atom_site.B_iso_or_equiv');
              iSeq = headers.indexOf('_atom_site.label_seq_id');
              if (iSeq < 0) iSeq = headers.indexOf('_atom_site.auth_seq_id');
              iComp = headers.indexOf('_atom_site.label_comp_id');
              if (iComp < 0) iComp = headers.indexOf('_atom_site.auth_comp_id');
            }
            if (iAtom < 0 || iX < 0 || iY < 0 || iZ < 0 || iSeq < 0) continue;
            if (iGrp >= 0 && parts[iGrp] !== 'ATOM') continue;
            if (iAlt >= 0 && parts[iAlt] !== '.' && parts[iAlt] !== '?' && parts[iAlt] !== 'A') continue;
            const atomId = parts[iAtom];
            if (!atomId || atomId.charAt(0) === 'H') continue;
            const x = parseFloat(parts[iX]);
            const y = parseFloat(parts[iY]);
            const z = parseFloat(parts[iZ]);
            const b = iB >= 0 ? parseFloat(parts[iB]) : 70;
            const resi = parseInt(parts[iSeq], 10);
            const resn = (iComp >= 0 && parts[iComp]) ? parts[iComp] : 'ALA';
            if (Number.isNaN(x) || Number.isNaN(y) || Number.isNaN(z) || Number.isNaN(resi)) continue;
            if (!resMap[resi]) {
              resMap[resi] = { resi: resi, resn: resn, b: Number.isNaN(b) ? 70 : b, ca: null, sc: null, scDist: -1 };
              order.push(resi);
            }
            const rec = resMap[resi];
            if (atomId === 'CA') {
              rec.ca = { x: x, y: y, z: z };
              if (!Number.isNaN(b)) rec.b = b;
              if (rec.sc && rec.scDist < 0) {
                rec.scDist = (rec.sc.x - x) * (rec.sc.x - x) + (rec.sc.y - y) * (rec.sc.y - y) + (rec.sc.z - z) * (rec.sc.z - z);
              }
            } else if (!isBackbone[atomId]) {
              if (!rec.sc) {
                rec.sc = { x: x, y: y, z: z };
                if (rec.ca) {
                  rec.scDist = (x - rec.ca.x) * (x - rec.ca.x) + (y - rec.ca.y) * (y - rec.ca.y) + (z - rec.ca.z) * (z - rec.ca.z);
                }
              } else if (rec.ca) {
                const d2 = (x - rec.ca.x) * (x - rec.ca.x) + (y - rec.ca.y) * (y - rec.ca.y) + (z - rec.ca.z) * (z - rec.ca.z);
                if (d2 > rec.scDist) {
                  rec.scDist = d2;
                  rec.sc = { x: x, y: y, z: z };
                }
              }
            }
          }
        }
      } else {
        for (let i = 0; i < lines.length; i++) {
          const line = lines[i];
          if (!line.startsWith('ATOM  ')) continue;
          const alt = line.slice(16, 17);
          if (alt !== ' ' && alt !== 'A') continue;
          const atomId = line.slice(12, 16).trim();
          if (!atomId || atomId.charAt(0) === 'H') continue;
          const x = parseFloat(line.slice(30, 38));
          const y = parseFloat(line.slice(38, 46));
          const z = parseFloat(line.slice(46, 54));
          const b = parseFloat(line.slice(60, 66));
          const resi = parseInt(line.slice(22, 26), 10);
          const resn = line.slice(17, 20).trim() || 'ALA';
          if (Number.isNaN(x) || Number.isNaN(y) || Number.isNaN(z) || Number.isNaN(resi)) continue;
          if (!resMap[resi]) {
            resMap[resi] = { resi: resi, resn: resn, b: Number.isNaN(b) ? 70 : b, ca: null, sc: null, scDist: -1 };
            order.push(resi);
          }
          const rec = resMap[resi];
          if (atomId === 'CA') {
            rec.ca = { x: x, y: y, z: z };
            if (!Number.isNaN(b)) rec.b = b;
            if (rec.sc && rec.scDist < 0) {
              rec.scDist = (rec.sc.x - x) * (rec.sc.x - x) + (rec.sc.y - y) * (rec.sc.y - y) + (rec.sc.z - z) * (rec.sc.z - z);
            }
          } else if (!isBackbone[atomId]) {
            if (!rec.sc) {
              rec.sc = { x: x, y: y, z: z };
              if (rec.ca) {
                rec.scDist = (x - rec.ca.x) * (x - rec.ca.x) + (y - rec.ca.y) * (y - rec.ca.y) + (z - rec.ca.z) * (z - rec.ca.z);
              }
            } else if (rec.ca) {
              const d2 = (x - rec.ca.x) * (x - rec.ca.x) + (y - rec.ca.y) * (y - rec.ca.y) + (z - rec.ca.z) * (z - rec.ca.z);
              if (d2 > rec.scDist) {
                rec.scDist = d2;
                rec.sc = { x: x, y: y, z: z };
              }
            }
          }
        }
      }

      const ssStr = AF_DATA.secondary_structure || '';
      const resStart = AF_DATA.residue_start || 1;
      const pts = [];
      for (let i = 0; i < order.length; i++) {
        const rec = resMap[order[i]];
        if (!rec || !rec.ca) continue;
        const ssIdx = rec.resi - resStart;
        const ssChar = (ssIdx >= 0 && ssIdx < ssStr.length) ? ssStr.charAt(ssIdx) : 'c';
        pts.push({
          x: rec.ca.x,
          y: rec.ca.y,
          z: rec.ca.z,
          sc: rec.sc,
          b: rec.b,
          resi: rec.resi,
          resn: rec.resn,
          ss: ssChar
        });
      }
      return pts;
    }

    function hexToRgbArr(hex) {
      const m = /^#?([a-f\\d]{2})([a-f\\d]{2})([a-f\\d]{2})$/i.exec(String(hex || ''));
      if (!m) return [13, 148, 136];
      return [parseInt(m[1], 16), parseInt(m[2], 16), parseInt(m[3], 16)];
    }

    function shadeRgb(rgb, factor, specBoost, fogRgb, fogAmt) {
      const r = Math.min(255, Math.max(0, Math.round(rgb[0] * factor + 255 * specBoost)));
      const g = Math.min(255, Math.max(0, Math.round(rgb[1] * factor + 255 * specBoost)));
      const b = Math.min(255, Math.max(0, Math.round(rgb[2] * factor + 255 * specBoost)));
      const fr = Math.round(r * (1 - fogAmt) + fogRgb[0] * fogAmt);
      const fg = Math.round(g * (1 - fogAmt) + fogRgb[1] * fogAmt);
      const fb = Math.round(b * (1 - fogAmt) + fogRgb[2] * fogAmt);
      return 'rgb(' + fr + ',' + fg + ',' + fb + ')';
    }

    function catmullRom3(p0, p1, p2, p3, t) {
      const t2 = t * t, t3 = t2 * t;
      return {
        x: 0.5 * ((2 * p1.x) + (-p0.x + p2.x) * t + (2 * p0.x - 5 * p1.x + 4 * p2.x - p3.x) * t2 + (-p0.x + 3 * p1.x - 3 * p2.x + p3.x) * t3),
        y: 0.5 * ((2 * p1.y) + (-p0.y + p2.y) * t + (2 * p0.y - 5 * p1.y + 4 * p2.y - p3.y) * t2 + (-p0.y + 3 * p1.y - 3 * p2.y + p3.y) * t3),
        z: 0.5 * ((2 * p1.z) + (-p0.z + p2.z) * t + (2 * p0.z - 5 * p1.z + 4 * p2.z - p3.z) * t2 + (-p0.z + 3 * p1.z - 3 * p2.z + p3.z) * t3)
      };
    }

    function initSoftwareProjection(reason) {
      const container = document.getElementById('viewer-container');
      const coords = parseBackboneCoords(STRUCTURE_TEXT, AF_DATA.structure_format || 'pdb');
      container.textContent = '';
      if (coords.length === 0) {
        const msg = document.createElement('div');
        msg.style.padding = '20px';
        msg.style.color = 'var(--text-secondary)';
        msg.style.fontSize = '0.84rem';
        msg.textContent = reason;
        container.appendChild(msg);
        return;
      }

      let cx = 0, cy = 0, cz = 0;
      coords.forEach(function(p) { cx += p.x; cy += p.y; cz += p.z; });
      cx /= coords.length; cy /= coords.length; cz /= coords.length;
      let maxR = 1;
      const centered = coords.map(function(p) {
        const dx = p.x - cx, dy = p.y - cy, dz = p.z - cz;
        maxR = Math.max(maxR, Math.hypot(dx, dy, dz));
        const sc = p.sc ? { x: p.sc.x - cx, y: p.sc.y - cy, z: p.sc.z - cz } : null;
        return { x: dx, y: dy, z: dz, sc: sc, b: p.b, resi: p.resi, resn: p.resn, ss: p.ss };
      });

      const canvas = document.createElement('canvas');
      canvas.style.width = '100%';
      canvas.style.height = '100%';
      canvas.style.display = 'block';
      canvas.style.cursor = 'grab';
      container.appendChild(canvas);

      const hud = document.getElementById('viewer-hud');
      if (hud) hud.textContent = '3D Shaded Canvas • Drag to rotate • Scroll to zoom';

      function buildSplineKnots(pts) {
        const subSteps = 3;
        const knots = [];
        for (let i = 0; i < pts.length - 1; i++) {
          const p0 = pts[Math.max(0, i - 1)];
          const p1 = pts[i];
          const p2 = pts[i + 1];
          const p3 = pts[Math.min(pts.length - 1, i + 2)];
          const isStrandEnd = p1.ss === 's' && p2.ss !== 's';
          for (let s = 0; s < subSteps; s++) {
            const t = s / subSteps;
            const c3 = catmullRom3(p0, p1, p2, p3, t);
            knots.push({
              x: c3.x, y: c3.y, z: c3.z,
              resIdx: i, ss: p1.ss,
              arrowTaper: isStrandEnd ? (1 - t) : null
            });
          }
        }
        return knots;
      }

      // Precompute static 3D Catmull-Rom ribbon knots once so spin/drag only projects them
      const spline3d = buildSplineKnots(centered);

      softwareProjState = {
        canvas: canvas,
        points: centered,
        spline3d: spline3d,
        rebuildSpline: function() {
          this.spline3d = buildSplineKnots(this.points);
        },
        maxR: maxR,
        rotX: 0.32,
        rotY: 0.48,
        zoom: 1.05,
        dragging: false,
        lastX: 0,
        lastY: 0,
        lastProjected: []
      };

      canvas.addEventListener('mousedown', function(e) {
        if (e.button !== 0) return;
        softwareProjState.dragging = true;
        softwareProjState.lastX = e.clientX;
        softwareProjState.lastY = e.clientY;
        canvas.style.cursor = 'grabbing';
      });
      window.addEventListener('mouseup', function() {
        if (!softwareProjState) return;
        softwareProjState.dragging = false;
        canvas.style.cursor = 'grab';
      });
      window.addEventListener('mousemove', function(e) {
        if (!softwareProjState || !softwareProjState.dragging) return;
        softwareProjState.rotY += (e.clientX - softwareProjState.lastX) * 0.011;
        softwareProjState.rotX += (e.clientY - softwareProjState.lastY) * 0.011;
        softwareProjState.lastX = e.clientX;
        softwareProjState.lastY = e.clientY;
        renderSoftwareProjection();
      });
      canvas.addEventListener('mousemove', function(e) {
        if (!softwareProjState || softwareProjState.dragging) return;
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        let best = null, bestScore = 1e9;
        for (let i = 0; i < softwareProjState.lastProjected.length; i++) {
          const pt = softwareProjState.lastProjected[i];
          const d = Math.hypot(pt.sx - mx, pt.sy - my);
          if (d < 14 && (d - pt.zNorm * 3) < bestScore) {
            bestScore = d - pt.zNorm * 3;
            best = pt;
          }
        }
        if (best) {
          document.getElementById('hover-info').textContent =
            best.resn + ' ' + best.resi + ' | pLDDT ' + Number(best.b).toFixed(1) + ' (' + tierLabelForPlddt(best.b) + ') | ' + getDomainForResidue(best.resi);
        }
      });
      canvas.addEventListener('mouseleave', function() {
        document.getElementById('hover-info').textContent = 'Hover over residues';
      });
      canvas.addEventListener('wheel', function(e) {
        if (!softwareProjState) return;
        e.preventDefault();
        softwareProjState.zoom = Math.min(3.5, Math.max(0.4, softwareProjState.zoom * (e.deltaY > 0 ? 0.9 : 1.1)));
        renderSoftwareProjection();
      }, { passive: false });

      renderSoftwareProjection();
    }

    function drawShadedSphere(ctx, x, y, r, rgb, fogRgb, fogAmt, alpha) {
      if (r < 0.8) return;
      ctx.save();
      ctx.globalAlpha = alpha;
      const grad = ctx.createRadialGradient(x - r * 0.34, y - r * 0.34, r * 0.08, x, y, r);
      grad.addColorStop(0, shadeRgb(rgb, 1.15, 0.42, fogRgb, fogAmt * 0.5));
      grad.addColorStop(0.55, shadeRgb(rgb, 0.95, 0.0, fogRgb, fogAmt));
      grad.addColorStop(1, shadeRgb(rgb, 0.45, 0.0, fogRgb, fogAmt));
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    function drawShadedCylinder(ctx, ax, ay, bx, by, width, rgb, fogRgb, fogAmt, alpha) {
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.lineCap = 'round';
      // Outer dark rim for 3D cylindrical volume
      ctx.strokeStyle = shadeRgb(rgb, 0.48, 0.0, fogRgb, fogAmt);
      ctx.lineWidth = width + 1.4;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      // Main body diffuse fill
      ctx.strokeStyle = shadeRgb(rgb, 0.96, 0.04, fogRgb, fogAmt);
      ctx.lineWidth = width;
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      // Specular center ridge
      if (width >= 3.0) {
        ctx.strokeStyle = shadeRgb(rgb, 1.18, 0.34, fogRgb, fogAmt * 0.5);
        ctx.lineWidth = Math.max(1.0, width * 0.28);
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      }
      ctx.restore();
    }

    function renderSoftwareProjection() {
      if (!softwareProjState) return;
      const st = softwareProjState;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = st.canvas.getBoundingClientRect();
      const cssW = Math.max(300, Math.round(rect.width || 480));
      const cssH = Math.max(300, Math.round(rect.height || 450));
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (st.canvas.width !== targetW || st.canvas.height !== targetH) {
        st.canvas.width = targetW;
        st.canvas.height = targetH;
      }
      const ctx = st.canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const tokens = getThemeTokens();
      ctx.fillStyle = tokens.surface;
      ctx.fillRect(0, 0, cssW, cssH);

      const cosY = Math.cos(st.rotY), sinY = Math.sin(st.rotY);
      const cosX = Math.cos(st.rotX), sinX = Math.sin(st.rotX);
      const baseScale = (Math.min(cssW, cssH) * 0.41 * st.zoom) / st.maxR;
      const fov = 3.2;

      const colorScheme = document.getElementById('color-select').value;
      const styleType = document.getElementById('style-select').value;
      const showCoreSidechains = document.getElementById('detail-sidechains-chk').checked;
      const showSurface = document.getElementById('detail-surface-chk').checked || styleType === 'surface';
      const showLabels = document.getElementById('detail-labels-chk').checked;
      const dimIdr = document.getElementById('detail-dim-idr-chk').checked;

      function project3D(x, y, z) {
        const x1 = x * cosY - z * sinY;
        const z1 = x * sinY + z * cosY;
        const y2 = y * cosX - z1 * sinX;
        const z2 = y * sinX + z1 * cosX;
        const zNorm = Math.max(-1.0, Math.min(1.0, z2 / st.maxR));
        const persp = fov / (fov - zNorm * 0.85);
        return {
          sx: cssW / 2 + x1 * baseScale * persp,
          sy: cssH / 2 - y2 * baseScale * persp,
          z: z2,
          zNorm: zNorm,
          persp: persp
        };
      }

      const spectrumStops = colorScheme === 'spectrum'
        ? [PALETTE.indigo, PALETTE.teal, PALETTE.emerald, PALETTE.amber, PALETTE.rose].map(hexToRgbArr)
        : null;

      function rgbForPoint(p, idx, total, domainIdx) {
        if (colorScheme === 'domain') {
          return hexToRgbArr(domainIdx >= 0 ? DOMAIN_COLORS[domainIdx % DOMAIN_COLORS.length] : tokens.textSecondary);
        }
        if (colorScheme === 'ss') return hexToRgbArr(colorForSecondaryStructure(p.ss));
        if (colorScheme === 'chemistry') return hexToRgbArr(colorForChemistry(p.resn));
        if (spectrumStops) {
          const t = total > 1 ? idx / (total - 1) : 0;
          const pos = t * (spectrumStops.length - 1);
          const lo = Math.floor(pos);
          const hi = Math.min(spectrumStops.length - 1, lo + 1);
          return lerpRgb(spectrumStops[lo], spectrumStops[hi], pos - lo);
        }
        return hexToRgbArr(colorForPlddt(p.b));
      }

      const n = st.points.length;
      const projected = st.points.map(function(p, idx) {
        const pr = project3D(p.x, p.y, p.z);
        const di = getDomainIndexForResidue(p.resi);
        const rgb = rgbForPoint(p, idx, n, di);
        const dimmed = (dimIdr && p.b < 50) || (selectedDomainIdx >= 0 && di !== selectedDomainIdx);
        const scProj = p.sc ? project3D(p.sc.x, p.sc.y, p.sc.z) : null;
        return {
          sx: pr.sx, sy: pr.sy, z: pr.z, zNorm: pr.zNorm, persp: pr.persp,
          sc: scProj,
          rgb: rgb, resi: p.resi, resn: p.resn, b: p.b, ss: p.ss,
          dimmed: dimmed
        };
      });
      st.lastProjected = projected;

      // Optional translucent molecular solvent surface envelope (drawn behind/around geometry)
      if (showSurface) {
        const surfOrder = projected.slice().sort(function(a, b) { return a.z - b.z; });
        ctx.save();
        surfOrder.forEach(function(pt) {
          if (pt.dimmed) return;
          const sr = Math.max(8, 17 * st.zoom * pt.persp);
          const g = ctx.createRadialGradient(pt.sx - sr * 0.25, pt.sy - sr * 0.25, sr * 0.1, pt.sx, pt.sy, sr);
          g.addColorStop(0, 'rgba(' + pt.rgb[0] + ',' + pt.rgb[1] + ',' + pt.rgb[2] + ',0.22)');
          g.addColorStop(0.65, 'rgba(' + pt.rgb[0] + ',' + pt.rgb[1] + ',' + pt.rgb[2] + ',0.11)');
          g.addColorStop(1, 'rgba(' + pt.rgb[0] + ',' + pt.rgb[1] + ',' + pt.rgb[2] + ',0.0)');
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(pt.sx, pt.sy, sr, 0, Math.PI * 2);
          ctx.fill();
        });
        ctx.restore();
      }

      // Build unified back-to-front draw list of 3D primitives
      const drawList = [];
      const isCartoon = (styleType === 'cartoon' || styleType === 'cartoon_sidechains' || styleType === 'surface');
      const wantSidechains = styleType === 'cartoon_sidechains';

      if (styleType === 'sphere') {
        projected.forEach(function(pt) {
          drawList.push({
            kind: 'sphere',
            z: pt.z,
            x: pt.sx,
            y: pt.sy,
            r: Math.max(4.5, (pt.dimmed ? 5.2 : 10.5) * st.zoom * pt.persp),
            rgb: pt.rgb,
            fog: Math.max(0, (1 - pt.zNorm) * 0.22),
            alpha: pt.dimmed ? 0.22 : 0.96
          });
          if (pt.sc && !pt.dimmed) {
            drawList.push({
              kind: 'sphere',
              z: pt.sc.z,
              x: pt.sc.sx,
              y: pt.sc.sy,
              r: Math.max(3.5, 7.2 * st.zoom * pt.sc.persp),
              rgb: pt.rgb,
              fog: Math.max(0, (1 - pt.sc.zNorm) * 0.22),
              alpha: 0.92
            });
          }
        });
      } else if (styleType === 'ball_stick' || styleType === 'stick') {
        const cylW = styleType === 'stick' ? 4.4 : 2.8;
        for (let i = 1; i < n; i++) {
          const a = projected[i - 1], b = projected[i];
          const midZ = (a.z + b.z) * 0.5;
          const zN = (a.zNorm + b.zNorm) * 0.5;
          drawList.push({
            kind: 'cyl',
            z: midZ,
            ax: a.sx, ay: a.sy, bx: b.sx, by: b.sy,
            w: Math.max(1.4, (b.dimmed ? cylW * 0.45 : cylW) * st.zoom * b.persp),
            rgb: b.rgb,
            fog: Math.max(0, (1 - zN) * 0.24),
            alpha: b.dimmed ? 0.2 : 0.96
          });
        }
        projected.forEach(function(pt) {
          if (pt.sc && !pt.dimmed) {
            drawList.push({
              kind: 'cyl',
              z: (pt.z + pt.sc.z) * 0.5,
              ax: pt.sx, ay: pt.sy, bx: pt.sc.sx, by: pt.sc.sy,
              w: Math.max(1.2, (cylW * 0.72) * st.zoom * pt.persp),
              rgb: pt.rgb,
              fog: Math.max(0, (1 - pt.sc.zNorm) * 0.24),
              alpha: 0.9
            });
          }
          if (styleType === 'ball_stick') {
            drawList.push({
              kind: 'sphere',
              z: pt.z + 0.05,
              x: pt.sx, y: pt.sy,
              r: Math.max(2.6, (pt.dimmed ? 2.4 : 4.6) * st.zoom * pt.persp),
              rgb: pt.rgb,
              fog: Math.max(0, (1 - pt.zNorm) * 0.22),
              alpha: pt.dimmed ? 0.24 : 0.98
            });
            if (pt.sc && !pt.dimmed) {
              drawList.push({
                kind: 'sphere',
                z: pt.sc.z + 0.05,
                x: pt.sc.sx, y: pt.sc.sy,
                r: Math.max(2.0, 3.4 * st.zoom * pt.sc.persp),
                rgb: pt.rgb,
                fog: Math.max(0, (1 - pt.sc.zNorm) * 0.22),
                alpha: 0.95
              });
            }
          }
        });
      } else if (isCartoon) {
        // Project precomputed 3D Catmull-Rom spline knots for sculpted helices, beta-sheet arrows & coils
        const spline = [];
        for (let i = 0; i < st.spline3d.length; i++) {
          const kn = st.spline3d[i];
          const meta = projected[kn.resIdx];
          const pr = project3D(kn.x, kn.y, kn.z);
          spline.push({
            sx: pr.sx, sy: pr.sy, z: pr.z, zNorm: pr.zNorm, persp: pr.persp,
            ss: kn.ss, rgb: meta.rgb, dimmed: meta.dimmed,
            arrowTaper: kn.arrowTaper
          });
        }
        if (n > 0) {
          const last = projected[n - 1];
          spline.push({
            sx: last.sx, sy: last.sy, z: last.z, zNorm: last.zNorm, persp: last.persp,
            ss: last.ss, rgb: last.rgb, dimmed: last.dimmed, arrowTaper: null
          });
        }

        for (let i = 1; i < spline.length; i++) {
          const a = spline[i - 1], b = spline[i];
          const midZ = (a.z + b.z) * 0.5;
          const zN = (a.zNorm + b.zNorm) * 0.5;
          const fog = Math.max(0, (1 - zN) * 0.25);
          const alpha = b.dimmed ? 0.22 : 0.98;
          if (!b.dimmed && (a.ss === 'h' || a.ss === 's')) {
            const dx = b.sx - a.sx, dy = b.sy - a.sy;
            const len = Math.hypot(dx, dy) || 1;
            const nx = -dy / len, ny = dx / len;
            let halfW = (a.ss === 'h' ? 5.2 : 4.8) * st.zoom * b.persp;
            let halfW2 = halfW;
            if (a.arrowTaper != null) {
              halfW = 7.4 * st.zoom * b.persp * Math.max(0.15, a.arrowTaper);
              halfW2 = 7.4 * st.zoom * b.persp * Math.max(0.05, a.arrowTaper - 0.33);
            }
            // Directional shading from screen-space tangent orientation
            const lightDot = Math.abs((nx * -0.55 + ny * 0.83));
            drawList.push({
              kind: 'ribbon',
              z: midZ,
              ax: a.sx, ay: a.sy, bx: b.sx, by: b.sy,
              nx: nx, ny: ny, w1: halfW, w2: halfW2,
              light: 0.72 + lightDot * 0.36,
              spec: lightDot > 0.65 ? 0.22 : 0.04,
              rgb: a.rgb, fog: fog, alpha: alpha
            });
          } else {
            drawList.push({
              kind: 'cyl',
              z: midZ,
              ax: a.sx, ay: a.sy, bx: b.sx, by: b.sy,
              w: Math.max(1.4, (b.dimmed ? 1.8 : 3.4) * st.zoom * b.persp),
              rgb: a.rgb, fog: fog, alpha: alpha
            });
          }
        }
      }

      // Optional sidechains overlay (for Cartoon+Sidechains or Core Sidechains >= 90 toggle)
      if (isCartoon && (wantSidechains || showCoreSidechains)) {
        projected.forEach(function(pt) {
          if (!pt.sc || pt.dimmed) return;
          if (!wantSidechains && pt.b < 90) return;
          drawList.push({
            kind: 'cyl',
            z: (pt.z + pt.sc.z) * 0.5,
            ax: pt.sx, ay: pt.sy, bx: pt.sc.sx, by: pt.sc.sy,
            w: Math.max(1.2, 2.0 * st.zoom * pt.persp),
            rgb: pt.rgb,
            fog: Math.max(0, (1 - pt.sc.zNorm) * 0.24),
            alpha: 0.86
          });
          drawList.push({
            kind: 'sphere',
            z: pt.sc.z + 0.02,
            x: pt.sc.sx, y: pt.sc.sy,
            r: Math.max(1.8, 2.6 * st.zoom * pt.sc.persp),
            rgb: pt.rgb,
            fog: Math.max(0, (1 - pt.sc.zNorm) * 0.22),
            alpha: 0.92
          });
        });
      }

      // Highlighted residue beacon
      if (highlightedResidue != null) {
        const hit = projected.find(function(pt) { return pt.resi === highlightedResidue; });
        if (hit) {
          drawList.push({
            kind: 'sphere',
            z: hit.z + 2.0,
            x: hit.sx, y: hit.sy,
            r: Math.max(5.5, 7.5 * st.zoom * hit.persp),
            rgb: hexToRgbArr(PALETTE.amber),
            fog: 0,
            alpha: 1.0
          });
        }
      }

      drawList.sort(function(u, v) { return u.z - v.z; });

      drawList.forEach(function(item) {
        if (item.kind === 'sphere') {
          drawShadedSphere(ctx, item.x, item.y, item.r, item.rgb, tokens.surfaceRgb, item.fog, item.alpha);
        } else if (item.kind === 'cyl') {
          drawShadedCylinder(ctx, item.ax, item.ay, item.bx, item.by, item.w, item.rgb, tokens.surfaceRgb, item.fog, item.alpha);
        } else if (item.kind === 'ribbon') {
          ctx.save();
          ctx.globalAlpha = item.alpha;
          ctx.beginPath();
          ctx.moveTo(item.ax + item.nx * item.w1, item.ay + item.ny * item.w1);
          ctx.lineTo(item.bx + item.nx * item.w2, item.by + item.ny * item.w2);
          ctx.lineTo(item.bx - item.nx * item.w2, item.by - item.ny * item.w2);
          ctx.lineTo(item.ax - item.nx * item.w1, item.ay - item.ny * item.w1);
          ctx.closePath();
          ctx.fillStyle = shadeRgb(item.rgb, item.light, item.spec, tokens.surfaceRgb, item.fog);
          ctx.fill();
          ctx.strokeStyle = shadeRgb(item.rgb, 0.48, 0.0, tokens.surfaceRgb, item.fog);
          ctx.lineWidth = 0.75;
          ctx.stroke();
          ctx.restore();
        }
      });

      if (showLabels && AF_DATA.domains && AF_DATA.domains.length > 0) {
        ctx.font = '600 11px "IBM Plex Mono", monospace';
        ctx.textAlign = 'center';
        AF_DATA.domains.forEach(function(d, idx) {
          let sx = 0, sy = 0, cnt = 0;
          const absStart = relIndexToResidue(d.start_res);
          const absEnd = relIndexToResidue(d.end_res);
          projected.forEach(function(pt) {
            if (pt.resi >= absStart && pt.resi <= absEnd) {
              sx += pt.sx; sy += pt.sy; cnt++;
            }
          });
          if (cnt > 0) {
            const lx = sx / cnt, ly = sy / cnt;
            const txt = d.domain_id + ' (' + d.start_res + '-' + d.end_res + ')';
            const tw = ctx.measureText(txt).width + 12;
            ctx.fillStyle = tokens.surface;
            ctx.strokeStyle = DOMAIN_COLORS[idx % DOMAIN_COLORS.length];
            ctx.lineWidth = 1.4;
            ctx.fillRect(lx - tw / 2, ly - 10, tw, 19);
            ctx.strokeRect(lx - tw / 2, ly - 10, tw, 19);
            ctx.fillStyle = tokens.textPrimary;
            ctx.fillText(txt, lx, ly + 3);
          }
        });
      }
    }

    function applySecondaryStructureToModel() {
      if (!glViewer) return;
      const model = glViewer.getModel();
      const ssStr = AF_DATA.secondary_structure || '';
      if (!model || !ssStr) return;
      const resStart = AF_DATA.residue_start || 1;
      const atoms = model.selectedAtoms({});
      for (let i = 0; i < atoms.length; i++) {
        const a = atoms[i];
        const idx = a.resi - resStart;
        a.ss = (idx >= 0 && idx < ssStr.length) ? ssStr.charAt(idx) : 'c';
      }
    }

    function initViewer() {
      const container = document.getElementById('viewer-container');
      if (typeof $3Dmol === 'undefined') {
        initSoftwareProjection('3D viewer unavailable offline (3Dmol.js failed to load).');
        return;
      }
      if (!STRUCTURE_TEXT) {
        initSoftwareProjection('No 3D structure coordinates were embedded for this entry.');
        return;
      }
      try {
        glViewer = $3Dmol.createViewer(container, { backgroundColor: getThemeTokens().surface });
        glViewer.addModel(STRUCTURE_TEXT, AF_DATA.structure_format || 'pdb');
        applySecondaryStructureToModel();
        updateViewerStyle();
        glViewer.zoomTo();
        glViewer.render();

        const hud = document.getElementById('viewer-hud');
        if (hud) hud.textContent = 'WebGL 3Dmol • Drag to rotate • Scroll to zoom';

        glViewer.setHoverable({}, true, function(atom) {
          if (!atom) return;
          const resNo = atom.resi;
          const resIdx = resNo - (AF_DATA.residue_start || 1);
          const scoreVal = (resIdx >= 0 && resIdx < AF_DATA.plddt_scores.length) ? AF_DATA.plddt_scores[resIdx] : undefined;
          const plddt = (typeof scoreVal === 'number') ? scoreVal : atom.b;
          const domain = getDomainForResidue(resNo);
          document.getElementById('hover-info').textContent =
            atom.resn + ' ' + resNo + ' | pLDDT ' + Number(plddt).toFixed(1) + ' (' + tierLabelForPlddt(plddt) + ') | ' + domain;
        }, function() {
          document.getElementById('hover-info').textContent = 'Hover over residues';
        });
      } catch (err) {
        glViewer = null;
        initSoftwareProjection('3D WebGL unavailable: ' + (err && err.message ? err.message : String(err)));
      }
    }

    function buildColorSpec(colorScheme, tokens) {
      if (colorScheme === 'plddt') {
        return { colorfunc: function(atom) { return colorForPlddt(atom.b); } };
      }
      if (colorScheme === 'domain') {
        return {
          colorfunc: function(atom) {
            const idx = getDomainIndexForResidue(atom.resi);
            return idx >= 0 ? DOMAIN_COLORS[idx % DOMAIN_COLORS.length] : tokens.textSecondary;
          }
        };
      }
      if (colorScheme === 'ss') {
        return { colorfunc: function(atom) { return colorForSecondaryStructure(atom.ss); } };
      }
      if (colorScheme === 'chemistry') {
        return { colorfunc: function(atom) { return colorForChemistry(atom.resn); } };
      }
      return { color: 'spectrum' };
    }

    function buildPrimaryStyle(styleType, colorSpec, opacity) {
      const alpha = typeof opacity === 'number' ? opacity : 1.0;
      if (styleType === 'stick') {
        return { stick: Object.assign({ radius: 0.22, opacity: alpha }, colorSpec) };
      }
      if (styleType === 'ball_stick') {
        return {
          stick: Object.assign({ radius: 0.14, opacity: alpha }, colorSpec),
          sphere: Object.assign({ scale: 0.28, opacity: alpha }, colorSpec)
        };
      }
      if (styleType === 'sphere') {
        return { sphere: Object.assign({ scale: 0.88, opacity: alpha }, colorSpec) };
      }
      return {
        cartoon: Object.assign({ style: 'oval', arrows: true, thickness: 0.45, opacity: alpha }, colorSpec)
      };
    }

    function addDomainLabels3D(tokens) {
      if (!glViewer || !AF_DATA.domains || AF_DATA.domains.length === 0) return;
      const model = glViewer.getModel();
      if (!model) return;
      AF_DATA.domains.forEach(function(d, idx) {
        try {
          const midRes = relIndexToResidue(Math.round((d.start_res + d.end_res) / 2));
          let atoms = model.selectedAtoms({ resi: midRes, atom: 'CA' });
          if (!atoms || atoms.length === 0) {
            const range = [];
            for (let r = d.start_res; r <= d.end_res; r++) range.push(relIndexToResidue(r));
            atoms = model.selectedAtoms({ resi: range, atom: 'CA' });
          }
          if (!atoms || atoms.length === 0) return;
          let x = 0, y = 0, z = 0;
          atoms.forEach(function(a) { x += a.x; y += a.y; z += a.z; });
          x /= atoms.length; y /= atoms.length; z /= atoms.length;
          glViewer.addLabel(d.domain_id + ' (' + d.start_res + '-' + d.end_res + ')', {
            position: { x: x, y: y, z: z },
            font: 'IBM Plex Mono',
            fontSize: 11,
            fontColor: tokens.textPrimary,
            backgroundColor: tokens.surface,
            backgroundOpacity: 0.88,
            borderColor: DOMAIN_COLORS[idx % DOMAIN_COLORS.length],
            borderThickness: 1.5,
            inFront: true,
            showBackground: true
          });
        } catch (_) {}
      });
    }

    function isSidechainAtom(a) {
      return a.atom !== 'N' && a.atom !== 'CA' && a.atom !== 'C' && a.atom !== 'O' && a.atom !== 'OXT';
    }

    function updateViewerStyle() {
      updateViewerLegend();
      if (softwareProjState) {
        renderSoftwareProjection();
        return;
      }
      if (!glViewer) return;

      const colorScheme = document.getElementById('color-select').value;
      const styleType = document.getElementById('style-select').value;
      const showCoreSidechains = document.getElementById('detail-sidechains-chk').checked;
      const showSurface = document.getElementById('detail-surface-chk').checked || styleType === 'surface';
      const showLabels = document.getElementById('detail-labels-chk').checked;
      const dimIdr = document.getElementById('detail-dim-idr-chk').checked;
      const tokens = getThemeTokens();
      const colorSpec = buildColorSpec(colorScheme, tokens);

      try { glViewer.removeAllSurfaces(); } catch (_) {}
      try { glViewer.removeAllLabels(); } catch (_) {}
      glViewer.setStyle({}, {});

      if (selectedDomainIdx >= 0 && AF_DATA.domains && AF_DATA.domains[selectedDomainIdx]) {
        const d = AF_DATA.domains[selectedDomainIdx];
        const focusRes = [];
        for (let r = d.start_res; r <= d.end_res; r++) focusRes.push(relIndexToResidue(r));
        glViewer.setStyle({}, { cartoon: { style: 'oval', color: tokens.textSecondary, opacity: 0.22, thickness: 0.25 } });
        glViewer.setStyle({ resi: focusRes }, buildPrimaryStyle(styleType, colorSpec, 1.0));
        if (styleType === 'cartoon_sidechains') {
          glViewer.addStyle({ resi: focusRes, predicate: isSidechainAtom }, { stick: Object.assign({ radius: 0.14 }, colorSpec) });
        } else if (showCoreSidechains) {
          glViewer.addStyle(
            { resi: focusRes, predicate: function(a) { return a.b >= 90 && isSidechainAtom(a); } },
            { stick: Object.assign({ radius: 0.14 }, colorSpec) }
          );
        }
        if (showSurface) {
          try {
            glViewer.addSurface($3Dmol.SurfaceType.SES, Object.assign({ opacity: 0.44 }, colorSpec), { resi: focusRes });
          } catch (_) {}
        }
      } else {
        glViewer.setStyle({}, buildPrimaryStyle(styleType, colorSpec, 1.0));
        if (styleType === 'cartoon_sidechains') {
          glViewer.addStyle({ predicate: isSidechainAtom }, { stick: Object.assign({ radius: 0.14 }, colorSpec) });
        }
        if (dimIdr) {
          glViewer.setStyle(
            { predicate: function(a) { return a.b < 50; } },
            { cartoon: { style: 'oval', color: PALETTE.rose, opacity: 0.24, thickness: 0.22 } }
          );
        }
        if (showCoreSidechains && styleType !== 'cartoon_sidechains') {
          glViewer.addStyle(
            { predicate: function(a) { return a.b >= 90 && isSidechainAtom(a); } },
            { stick: Object.assign({ radius: 0.13 }, colorSpec) }
          );
        }
        if (showSurface) {
          try {
            const surfSel = dimIdr ? { predicate: function(a) { return a.b >= 50; } } : {};
            glViewer.addSurface($3Dmol.SurfaceType.SES, Object.assign({ opacity: 0.42 }, colorSpec), surfSel);
          } catch (_) {}
        }
      }

      if (highlightedResidue != null) {
        glViewer.addStyle(
          { resi: highlightedResidue },
          { stick: { radius: 0.26, color: PALETTE.amber }, sphere: { scale: 0.38, color: PALETTE.amber } }
        );
      }

      if (showLabels) {
        addDomainLabels3D(tokens);
      }

      glViewer.render();
    }

    function zoomViewer(factor) {
      if (softwareProjState) {
        softwareProjState.zoom = Math.min(3.5, Math.max(0.4, softwareProjState.zoom * factor));
        renderSoftwareProjection();
        return;
      }
      if (!glViewer) return;
      glViewer.zoom(factor, 180);
      glViewer.render();
    }

    function toggleSpin() {
      isSpinning = !isSpinning;
      const btn = document.getElementById('spin-btn');
      btn.textContent = isSpinning ? 'Stop Spin' : 'Spin';
      btn.setAttribute('aria-pressed', isSpinning ? 'true' : 'false');

      if (glViewer) {
        glViewer.spin(isSpinning ? 'y' : false, 0.8);
      } else if (softwareProjState) {
        if (isSpinning) {
          const step = function() {
            if (!isSpinning || !softwareProjState) return;
            softwareProjState.rotY += 0.015;
            renderSoftwareProjection();
            spinRafId = requestAnimationFrame(step);
          };
          spinRafId = requestAnimationFrame(step);
        } else if (spinRafId) {
          cancelAnimationFrame(spinRafId);
          spinRafId = null;
        }
      }
    }

    function resetView() {
      highlightedResidue = null;
      selectedDomainIdx = -1;
      const sel = document.getElementById('focus-select');
      if (sel) sel.value = 'all';
      document.querySelectorAll('#domains-table-body tr.domain-row').forEach(function(row) {
        row.classList.remove('selected-row');
        row.setAttribute('aria-selected', 'false');
      });
      if (softwareProjState) {
        softwareProjState.rotX = 0.35;
        softwareProjState.rotY = 0.45;
        softwareProjState.zoom = 1.0;
        renderSoftwareProjection();
      } else if (glViewer) {
        updateViewerStyle();
        glViewer.zoomTo({}, 250);
        glViewer.render();
      }
      resetPaeZoom();
      drawPlddtChart();
    }

    /* 2D PAE Matrix with Quantitative Axes, Crosshairs, Domain/Inter-Domain Boxes & Zoom */
    function lerpRgb(a, b, t) {
      return [
        Math.round(a[0] + (b[0] - a[0]) * t),
        Math.round(a[1] + (b[1] - a[1]) * t),
        Math.round(a[2] + (b[2] - a[2]) * t)
      ];
    }

    function getPaePlotBox(cssSize) {
      const padL = 46, padT = 14, padR = 14, padB = 40;
      const plotSize = Math.max(120, cssSize - Math.max(padL + padR, padT + padB));
      return { x: padL, y: padT, size: plotSize };
    }

    function computeNiceTicks(start, end, maxTicks) {
      const span = Math.max(1, end - start);
      const rawStep = span / Math.max(2, maxTicks);
      const steps = [5, 10, 20, 25, 50, 100, 200, 250, 500, 1000];
      let step = steps[steps.length - 1];
      for (let i = 0; i < steps.length; i++) {
        if (steps[i] >= rawStep) { step = steps[i]; break; }
      }
      const ticks = [start];
      const first = Math.ceil(start / step) * step;
      for (let v = first; v < end; v += step) {
        if (v - start >= step * 0.35 && end - v >= step * 0.35) ticks.push(v);
      }
      if (end > start) ticks.push(end);
      return ticks;
    }

    function zoomPaeMatrix(factor) {
      const origLen = AF_DATA.pae_orig_length || AF_DATA.sequence_length || 1;
      const center = (paeState.start + paeState.end) / 2;
      const curSpan = paeState.end - paeState.start + 1;
      const nextSpan = Math.min(origLen, Math.max(20, Math.round(curSpan * factor)));
      let s = Math.round(center - nextSpan / 2);
      let e = s + nextSpan - 1;
      if (s < 1) { s = 1; e = Math.min(origLen, nextSpan); }
      if (e > origLen) { e = origLen; s = Math.max(1, origLen - nextSpan + 1); }
      paeState.start = s;
      paeState.end = e;
      paeState.cachedKey = '';
      drawHeatmap();
    }

    function resetPaeZoom() {
      paeState.start = 1;
      paeState.end = Math.max(1, AF_DATA.pae_orig_length || AF_DATA.sequence_length || 1);
      paeState.cachedKey = '';
      drawHeatmap();
    }

    function drawHeatmap() {
      const canvas = document.getElementById('pae-canvas');
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const cssSize = Math.max(300, Math.round(rect.width || 470));
      if (canvas.width !== Math.round(cssSize * dpr) || canvas.height !== Math.round(cssSize * dpr)) {
        canvas.width = Math.round(cssSize * dpr);
        canvas.height = Math.round(cssSize * dpr);
        paeState.cachedKey = '';
      }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const tokens = getThemeTokens();
      ctx.fillStyle = tokens.surface;
      ctx.fillRect(0, 0, cssSize, cssSize);

      const matrix = AF_DATA.pae_matrix;
      const box = getPaePlotBox(cssSize);
      if (!matrix || matrix.length === 0) {
        ctx.fillStyle = tokens.textSecondary;
        ctx.font = '13px "IBM Plex Mono", monospace';
        ctx.textAlign = 'center';
        ctx.fillText('PAE matrix unavailable', cssSize / 2, cssSize / 2);
        return;
      }

      const n = matrix.length;
      const origLen = AF_DATA.pae_orig_length || n;
      const maxPae = (typeof AF_DATA.max_pae_scale === 'number' && AF_DATA.max_pae_scale > 0) ? AF_DATA.max_pae_scale : 31.75;
      const vStart = Math.max(1, Math.min(origLen, paeState.start));
      const vEnd = Math.max(vStart, Math.min(origLen, paeState.end));
      const span = Math.max(1, vEnd - vStart + 1);
      const plotPx = Math.round(box.size);

      // Cache rendered heatmap pixel buffer for fast hover crosshairs
      const cacheKey = getActiveTheme() + ':' + vStart + ':' + vEnd + ':' + plotPx + ':' + n + ':' + maxPae;
      if (paeState.cachedKey !== cacheKey || !paeState.cachedImage) {
        const off = document.createElement('canvas');
        off.width = plotPx;
        off.height = plotPx;
        const octx = off.getContext('2d');
        const imgData = octx.createImageData(plotPx, plotPx);
        const pixels = imgData.data;

        const mjMap = new Int32Array(plotPx);
        for (let px = 0; px < plotPx; px++) {
          const resX = vStart - 1 + (px / plotPx) * span;
          mjMap[px] = Math.min(n - 1, Math.max(0, Math.floor((resX / origLen) * n)));
        }
        const sR = tokens.surfaceRgb[0], sG = tokens.surfaceRgb[1], sB = tokens.surfaceRgb[2];
        for (let py = 0; py < plotPx; py++) {
          const resY = vStart - 1 + (py / plotPx) * span;
          const mi = Math.min(n - 1, Math.max(0, Math.floor((resY / origLen) * n)));
          const row = matrix[mi];
          const rowOffset = py * plotPx * 4;
          for (let px = 0; px < plotPx; px++) {
            const val = row[mjMap[px]];
            const norm = (val < 0 ? 0 : (val > maxPae ? maxPae : val)) / maxPae;
            let r, g, b;
            if (norm <= 0.333) {
              const t = norm / 0.333;
              r = Math.round(13 + 66 * t);
              g = Math.round(148 - 78 * t);
              b = Math.round(136 + 93 * t);
            } else if (norm <= 0.666) {
              const t = (norm - 0.333) / 0.333;
              r = Math.round(79 + 146 * t);
              g = Math.round(70 - 41 * t);
              b = Math.round(229 - 157 * t);
            } else {
              const t = (norm - 0.666) / 0.334;
              r = Math.round(225 + (sR - 225) * t);
              g = Math.round(29 + (sG - 29) * t);
              b = Math.round(72 + (sB - 72) * t);
            }
            const idx = rowOffset + px * 4;
            pixels[idx] = r;
            pixels[idx + 1] = g;
            pixels[idx + 2] = b;
            pixels[idx + 3] = 255;
          }
        }
        octx.putImageData(imgData, 0, 0);
        paeState.cachedImage = off;
        paeState.cachedKey = cacheKey;
      }

      ctx.drawImage(paeState.cachedImage, box.x, box.y, box.size, box.size);

      const resToX = function(res) { return box.x + ((res - vStart) / span) * box.size; };
      const resToY = function(res) { return box.y + ((res - vStart) / span) * box.size; };
      const ticks = computeNiceTicks(vStart, vEnd, 5);

      // Optional subtle gridlines over matrix
      if (document.getElementById('overlay-pae-grid-chk').checked) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(box.x, box.y, box.size, box.size);
        ctx.clip();
        ctx.strokeStyle = getActiveTheme() === 'dark' ? 'rgba(255,255,255,0.12)' : 'rgba(28,25,23,0.10)';
        ctx.lineWidth = 1;
        ticks.forEach(function(t) {
          const gx = Math.round(resToX(t)) + 0.5;
          const gy = Math.round(resToY(t)) + 0.5;
          ctx.beginPath(); ctx.moveTo(gx, box.y); ctx.lineTo(gx, box.y + box.size); ctx.stroke();
          ctx.beginPath(); ctx.moveTo(box.x, gy); ctx.lineTo(box.x + box.size, gy); ctx.stroke();
        });
        ctx.restore();
      }

      // Domain boundary boxes & inter-domain coupling boxes
      if (document.getElementById('overlay-domains-chk').checked && AF_DATA.domains && AF_DATA.domains.length > 0) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(box.x, box.y, box.size, box.size);
        ctx.clip();

        // Off-diagonal inter-domain flexibility boxes (both upper & lower triangles)
        if (AF_DATA.inter_domain_flexibility) {
          ctx.setLineDash([4, 3]);
          ctx.lineWidth = 1.25;
          ctx.strokeStyle = PALETTE.amber;
          AF_DATA.inter_domain_flexibility.forEach(function(pair) {
            const parts = String(pair.domain_pair || '').split(' - ');
            if (parts.length !== 2) return;
            const d1 = AF_DATA.domains.find(function(d) { return d.domain_id === parts[0].trim(); });
            const d2 = AF_DATA.domains.find(function(d) { return d.domain_id === parts[1].trim(); });
            if (!d1 || !d2) return;
            const boxes = [
              { x: resToX(d2.start_res), y: resToY(d1.start_res), w: ((d2.end_res - d2.start_res + 1) / span) * box.size, h: ((d1.end_res - d1.start_res + 1) / span) * box.size },
              { x: resToX(d1.start_res), y: resToY(d2.start_res), w: ((d1.end_res - d1.start_res + 1) / span) * box.size, h: ((d2.end_res - d2.start_res + 1) / span) * box.size }
            ];
            boxes.forEach(function(b) {
              ctx.strokeRect(b.x, b.y, b.w, b.h);
              if (b.w > 46 && b.h > 18) {
                const label = Number(pair.mean_inter_pae).toFixed(1) + ' Å';
                ctx.fillStyle = tokens.surface;
                ctx.globalAlpha = 0.88;
                ctx.fillRect(b.x + 3, b.y + 3, 44, 14);
                ctx.globalAlpha = 1.0;
                ctx.fillStyle = PALETTE.amber;
                ctx.font = '600 9px "IBM Plex Mono", monospace';
                ctx.textAlign = 'left';
                ctx.fillText(label, b.x + 5, b.y + 13);
              }
            });
          });
          ctx.setLineDash([]);
        }

        // Diagonal rigid domain boxes with badges
        AF_DATA.domains.forEach(function(d, idx) {
          const x = resToX(d.start_res);
          const y = resToY(d.start_res);
          const bw = ((d.end_res - d.start_res + 1) / span) * box.size;
          const col = DOMAIN_COLORS[idx % DOMAIN_COLORS.length];
          ctx.lineWidth = idx === selectedDomainIdx ? 3 : 2;
          ctx.strokeStyle = col;
          ctx.strokeRect(x, y, bw, bw);
          if (bw >= 22) {
            ctx.fillStyle = col;
            ctx.fillRect(x, y, 22, 14);
            ctx.fillStyle = '#FFFFFF';
            ctx.font = '600 9px "IBM Plex Mono", monospace';
            ctx.textAlign = 'center';
            ctx.fillText(d.domain_id, x + 11, y + 10);
          }
        });
        ctx.restore();
      }

      // Highlighted residue marker on diagonal (from pLDDT hover or click)
      const diagRes = highlightedResidue != null
        ? residueToRelIndex(highlightedResidue)
        : (plddtHoverIdx != null ? plddtHoverIdx + 1 : null);
      if (diagRes != null && diagRes >= vStart && diagRes <= vEnd) {
        const dx = resToX(diagRes + 0.5);
        const dy = resToY(diagRes + 0.5);
        ctx.strokeStyle = PALETTE.amber;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(dx, dy, 4.5, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Live hover crosshairs
      if (paeState.hoverX != null && paeState.hoverY != null) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(box.x, box.y, box.size, box.size);
        ctx.clip();
        ctx.strokeStyle = tokens.textPrimary;
        ctx.globalAlpha = 0.7;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(paeState.hoverX, box.y);
        ctx.lineTo(paeState.hoverX, box.y + box.size);
        ctx.moveTo(box.x, paeState.hoverY);
        ctx.lineTo(box.x + box.size, paeState.hoverY);
        ctx.stroke();
        ctx.restore();
      }

      // Drag-to-zoom selection rectangle
      if (paeState.dragStart && paeState.dragCurrent) {
        const rx = Math.min(paeState.dragStart.x, paeState.dragCurrent.x);
        const ry = Math.min(paeState.dragStart.y, paeState.dragCurrent.y);
        const rw = Math.abs(paeState.dragCurrent.x - paeState.dragStart.x);
        const rh = Math.abs(paeState.dragCurrent.y - paeState.dragStart.y);
        ctx.fillStyle = 'rgba(13, 148, 136, 0.18)';
        ctx.strokeStyle = PALETTE.teal;
        ctx.lineWidth = 1.5;
        ctx.fillRect(rx, ry, rw, rh);
        ctx.strokeRect(rx, ry, rw, rh);
      }

      // Plot border & quantitative axes
      ctx.strokeStyle = tokens.border;
      ctx.lineWidth = 1;
      ctx.strokeRect(box.x - 0.5, box.y - 0.5, box.size + 1, box.size + 1);

      ctx.fillStyle = tokens.textSecondary;
      ctx.font = '10px "IBM Plex Mono", monospace';
      ticks.forEach(function(t) {
        const tx = resToX(t);
        const ty = resToY(t);
        // X-axis tick & label
        ctx.beginPath();
        ctx.moveTo(tx, box.y + box.size);
        ctx.lineTo(tx, box.y + box.size + 4);
        ctx.stroke();
        ctx.textAlign = 'center';
        ctx.fillText(String(t), tx, box.y + box.size + 15);
        // Y-axis tick & label
        ctx.beginPath();
        ctx.moveTo(box.x - 4, ty);
        ctx.lineTo(box.x, ty);
        ctx.stroke();
        ctx.textAlign = 'right';
        ctx.fillText(String(t), box.x - 7, ty + 3);
      });

      // Axis titles
      ctx.fillStyle = tokens.textSecondary;
      ctx.font = '500 10px "DM Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Aligned Residue', box.x + box.size / 2, box.y + box.size + 31);

      ctx.save();
      ctx.translate(12, box.y + box.size / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText('Scored Residue', 0, 0);
      ctx.restore();
    }

    const paeCanvas = document.getElementById('pae-canvas');
    function paeEventToCoords(e) {
      const rect = paeCanvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const cssSize = rect.width;
      const box = getPaePlotBox(cssSize);
      const px = e.clientX - rect.left;
      const py = e.clientY - rect.top;
      if (px < box.x || px > box.x + box.size || py < box.y || py > box.y + box.size) return null;
      const fracX = Math.min(0.999999, Math.max(0, (px - box.x) / box.size));
      const fracY = Math.min(0.999999, Math.max(0, (py - box.y) / box.size));
      const origLen = AF_DATA.pae_orig_length || (AF_DATA.pae_matrix ? AF_DATA.pae_matrix.length : 1);
      const span = Math.max(1, paeState.end - paeState.start + 1);
      const resX = Math.min(origLen, Math.max(1, Math.floor(paeState.start + fracX * span)));
      const resY = Math.min(origLen, Math.max(1, Math.floor(paeState.start + fracY * span)));
      return { px: px, py: py, resX: resX, resY: resY };
    }

    paeCanvas.addEventListener('mousedown', function(e) {
      if (e.button !== 0) return;
      const matrix = AF_DATA.pae_matrix;
      if (!matrix || matrix.length === 0) return;
      const hit = paeEventToCoords(e);
      if (!hit) return;
      paeState.dragStart = { x: hit.px, y: hit.py, resX: hit.resX, resY: hit.resY };
      paeState.dragCurrent = { x: hit.px, y: hit.py, resX: hit.resX, resY: hit.resY };
    });

    paeCanvas.addEventListener('mousemove', function(e) {
      const matrix = AF_DATA.pae_matrix;
      if (!matrix || matrix.length === 0) return;
      const hit = paeEventToCoords(e);
      if (!hit) {
        if (paeState.hoverX != null) {
          paeState.hoverX = null;
          paeState.hoverY = null;
          drawHeatmap();
        }
        return;
      }
      paeState.hoverX = hit.px;
      paeState.hoverY = hit.py;
      if (paeState.dragStart) {
        paeState.dragCurrent = { x: hit.px, y: hit.py, resX: hit.resX, resY: hit.resY };
      }
      const n = matrix.length;
      const origLen = AF_DATA.pae_orig_length || n;
      const matX = Math.min(n - 1, Math.floor(((hit.resX - 1) / origLen) * n));
      const matY = Math.min(n - 1, Math.floor(((hit.resY - 1) / origLen) * n));
      const err = matrix[matY][matX];
      const absY = relIndexToResidue(hit.resY);
      const absX = relIndexToResidue(hit.resX);
      const dY = getDomainForResidue(absY);
      const dX = getDomainForResidue(absX);
      document.getElementById('pae-info').textContent =
        'Scored ' + absY + ' (' + dY + ') vs Aligned ' + absX + ' (' + dX + ') | PAE = ' + err.toFixed(1) + ' Å';
      drawHeatmap();
    });

    window.addEventListener('mouseup', function() {
      if (!paeState.dragStart || !paeState.dragCurrent) return;
      const dx = Math.abs(paeState.dragCurrent.x - paeState.dragStart.x);
      const dy = Math.abs(paeState.dragCurrent.y - paeState.dragStart.y);
      const s = paeState.dragStart;
      const c = paeState.dragCurrent;
      paeState.dragStart = null;
      paeState.dragCurrent = null;
      if (dx > 14 && dy > 14) {
        const minR = Math.min(s.resX, c.resX, s.resY, c.resY);
        const maxR = Math.max(s.resX, c.resX, s.resY, c.resY);
        if (maxR - minR >= 10) {
          paeState.start = minR;
          paeState.end = maxR;
          paeState.cachedKey = '';
        }
        drawHeatmap();
      } else {
        highlightSingleResidue(relIndexToResidue(c.resY));
      }
    });

    paeCanvas.addEventListener('mouseleave', function() {
      paeState.hoverX = null;
      paeState.hoverY = null;
      document.getElementById('pae-info').textContent = 'Hover for crosshairs • Drag to zoom region • Click to inspect residue';
      drawHeatmap();
    });

    /* 2D Per-Residue pLDDT Profile with Tier-Colored Trace, Domain Track & IDR Track */
    function drawPlddtChart() {
      const canvas = document.getElementById('plddt-canvas');
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(300, Math.round(rect.width || 480));
      const h = Math.max(180, Math.round(rect.height || 215));
      const targetW = Math.round(w * dpr);
      const targetH = Math.round(h * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      const ctx = canvas.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const scores = AF_DATA.plddt_scores || [];
      const n = scores.length;
      const padL = 36, padR = 14, padT = 26, padB = 34;
      const plotW = w - padL - padR;
      const plotH = h - padT - padB;
      const tokens = getThemeTokens();
      const dark = getActiveTheme() === 'dark';

      ctx.clearRect(0, 0, w, h);

      const getY = function(val) {
        const clamped = Math.max(0, Math.min(100, val));
        return padT + (1.0 - clamped / 100.0) * plotH;
      };
      const getX = function(idx) { return n <= 1 ? padL + plotW / 2 : padL + (idx / (n - 1)) * plotW; };

      // Translucent confidence bands
      const alpha = dark ? 0.11 : 0.07;
      [
        { min: 90, max: 100, color: 'rgba(79, 70, 229, ' + alpha + ')' },
        { min: 70, max: 90, color: 'rgba(13, 148, 136, ' + alpha + ')' },
        { min: 50, max: 70, color: 'rgba(217, 119, 6, ' + alpha + ')' },
        { min: 0, max: 50, color: 'rgba(225, 29, 72, ' + alpha + ')' }
      ].forEach(function(b) {
        ctx.fillStyle = b.color;
        ctx.fillRect(padL, getY(b.max), plotW, getY(b.min) - getY(b.max));
      });

      // Domain annotation bars along top track
      if (AF_DATA.domains && n > 1) {
        AF_DATA.domains.forEach(function(d, idx) {
          const x1 = getX(Math.max(0, d.start_res - 1));
          const x2 = getX(Math.min(n - 1, d.end_res - 1));
          const bw = Math.max(4, x2 - x1);
          const col = DOMAIN_COLORS[idx % DOMAIN_COLORS.length];
          ctx.fillStyle = col;
          ctx.globalAlpha = idx === selectedDomainIdx ? 1.0 : 0.78;
          ctx.fillRect(x1, 7, bw, 11);
          ctx.globalAlpha = 1.0;
          if (bw >= 24) {
            ctx.fillStyle = '#FFFFFF';
            ctx.font = '600 9px "IBM Plex Mono", monospace';
            ctx.textAlign = 'center';
            ctx.fillText(d.domain_id, x1 + bw / 2, 16);
          }
          if (idx === selectedDomainIdx) {
            ctx.fillStyle = col;
            ctx.globalAlpha = 0.09;
            ctx.fillRect(x1, padT, bw, plotH);
            ctx.globalAlpha = 1.0;
          }
        });
      }

      // Horizontal axis gridlines & Y ticks
      ctx.strokeStyle = tokens.border;
      ctx.lineWidth = 1;
      ctx.fillStyle = tokens.textSecondary;
      ctx.font = '10px "IBM Plex Mono", monospace';
      ctx.textAlign = 'right';
      [0, 50, 70, 90, 100].forEach(function(val) {
        const y = Math.round(getY(val)) + 0.5;
        ctx.beginPath();
        if (val === 50 || val === 70 || val === 90) ctx.setLineDash([3, 3]);
        else ctx.setLineDash([]);
        ctx.moveTo(padL, y);
        ctx.lineTo(w - padR, y);
        ctx.stroke();
        ctx.fillText(String(val), padL - 6, y + 3);
      });
      ctx.setLineDash([]);

      // X-axis residue ticks & labels
      if (n > 0) {
        const resStart = AF_DATA.residue_start || 1;
        const resEnd = resStart + n - 1;
        const xTicks = computeNiceTicks(resStart, resEnd, 6);
        ctx.textAlign = 'center';
        xTicks.forEach(function(rVal) {
          const x = getX(rVal - resStart);
          ctx.strokeStyle = tokens.border;
          ctx.beginPath();
          ctx.moveTo(x, padT + plotH);
          ctx.lineTo(x, padT + plotH + 4);
          ctx.stroke();
          ctx.fillStyle = tokens.textSecondary;
          ctx.fillText(String(rVal), x, padT + plotH + 15);
        });
        ctx.font = '500 10px "DM Sans", sans-serif';
        ctx.fillText('Residue Position', padL + plotW / 2, h - 4);
      }

      if (n === 0) return;

      // IDR indicator ticks along bottom of plot
      const idrs = AF_DATA.plddt_analysis && AF_DATA.plddt_analysis.disordered_regions ? AF_DATA.plddt_analysis.disordered_regions : [];
      if (idrs.length > 0 && n > 1) {
        ctx.fillStyle = PALETTE.rose;
        idrs.forEach(function(seg) {
          const x1 = getX(Math.max(0, seg.start_res - 1));
          const x2 = getX(Math.min(n - 1, seg.end_res - 1));
          ctx.fillRect(x1, padT + plotH - 3, Math.max(2, x2 - x1), 3);
        });
      }

      if (n === 1) {
        ctx.fillStyle = colorForPlddt(scores[0]);
        ctx.beginPath();
        ctx.arc(getX(0), getY(scores[0]), 4, 0, Math.PI * 2);
        ctx.fill();
        return;
      }

      // Tier-colored per-residue pLDDT curve (batched by consecutive color run)
      ctx.lineWidth = 2;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      let runColor = colorForPlddt((scores[0] + scores[1]) * 0.5);
      ctx.strokeStyle = runColor;
      ctx.beginPath();
      ctx.moveTo(getX(0), getY(scores[0]));
      for (let i = 1; i < n; i++) {
        const segColor = colorForPlddt((scores[i - 1] + scores[i]) * 0.5);
        const xi = getX(i), yi = getY(scores[i]);
        if (segColor !== runColor) {
          ctx.stroke();
          runColor = segColor;
          ctx.strokeStyle = runColor;
          ctx.beginPath();
          ctx.moveTo(getX(i - 1), getY(scores[i - 1]));
        }
        ctx.lineTo(xi, yi);
      }
      ctx.stroke();

      // Interactive hover / selected residue crosshair & dot
      const activeIdx = plddtHoverIdx != null
        ? plddtHoverIdx
        : (highlightedResidue != null ? highlightedResidue - (AF_DATA.residue_start || 1) : null);
      if (activeIdx != null && activeIdx >= 0 && activeIdx < n) {
        const hx = getX(activeIdx);
        const hy = getY(scores[activeIdx]);
        ctx.strokeStyle = tokens.textSecondary;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, padT);
        ctx.lineTo(hx, padT + plotH);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = colorForPlddt(scores[activeIdx]);
        ctx.strokeStyle = tokens.surface;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(hx, hy, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    }

    const plddtCanvas = document.getElementById('plddt-canvas');
    function plddtEventToIdx(e) {
      const scores = AF_DATA.plddt_scores || [];
      const n = scores.length;
      if (n === 0) return null;
      const rect = plddtCanvas.getBoundingClientRect();
      if (rect.width <= 0) return null;
      const x = e.clientX - rect.left;
      const padL = 36, padR = 14;
      const plotW = rect.width - padL - padR;
      if (plotW <= 0 || x < padL || x > rect.width - padR) return null;
      return n === 1 ? 0 : Math.min(n - 1, Math.max(0, Math.round(((x - padL) / plotW) * (n - 1))));
    }

    plddtCanvas.addEventListener('mousemove', function(e) {
      const resIdx = plddtEventToIdx(e);
      if (resIdx == null || resIdx === plddtHoverIdx) return;
      plddtHoverIdx = resIdx;
      const resNo = resIdx + (AF_DATA.residue_start || 1);
      const val = AF_DATA.plddt_scores[resIdx];
      document.getElementById('plddt-hover-text').textContent =
        'Residue ' + resNo + ' | pLDDT ' + val.toFixed(1) + ' (' + tierLabelForPlddt(val) + ') | ' + getDomainForResidue(resNo);
      drawPlddtChart();
      drawHeatmap();
    });

    plddtCanvas.addEventListener('click', function(e) {
      const resIdx = plddtEventToIdx(e);
      if (resIdx == null) return;
      highlightSingleResidue(resIdx + (AF_DATA.residue_start || 1));
    });

    plddtCanvas.addEventListener('mouseleave', function() {
      plddtHoverIdx = null;
      document.getElementById('plddt-hover-text').textContent = 'Residue: --';
      drawPlddtChart();
      drawHeatmap();
    });

    function populateDomainsTable() {
      const tbody = document.getElementById('domains-table-body');
      tbody.textContent = '';
      const countEl = document.getElementById('domain-count-readout');
      const count = AF_DATA.domains ? AF_DATA.domains.length : 0;
      if (countEl) {
        countEl.textContent = count + (count === 1 ? ' domain' : ' domains');
      }

      if (count === 0) {
        const tr = document.createElement('tr');
        const td = document.createElement('td');
        td.colSpan = 6;
        td.style.textAlign = 'center';
        td.style.color = 'var(--text-secondary)';
        td.textContent = 'No rigid domain boundaries detected (unstructured or continuous disorder).';
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }

      AF_DATA.domains.forEach(function(d, idx) {
        const tr = document.createElement('tr');
        const active = idx === selectedDomainIdx;
        tr.className = 'domain-row' + (active ? ' selected-row' : '');
        tr.tabIndex = 0;
        tr.setAttribute('aria-selected', active ? 'true' : 'false');
        tr.title = 'Click or press Enter to focus ' + d.domain_id + ' in 3D and PAE views';
        tr.addEventListener('click', function() {
          selectDomain(selectedDomainIdx === idx ? -1 : idx);
        });
        tr.addEventListener('keydown', function(e) {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            selectDomain(selectedDomainIdx === idx ? -1 : idx);
          }
        });

        const tdId = document.createElement('td');
        const sw = document.createElement('span');
        sw.className = 'domain-swatch';
        sw.style.backgroundColor = DOMAIN_COLORS[idx % DOMAIN_COLORS.length];
        tdId.appendChild(sw);
        const strong = document.createElement('strong');
        strong.textContent = String(d.domain_id);
        tdId.appendChild(strong);
        tr.appendChild(tdId);

        const tdSpan = document.createElement('td');
        tdSpan.textContent = d.start_res + ' - ' + d.end_res;
        tr.appendChild(tdSpan);

        const tdLen = document.createElement('td');
        tdLen.textContent = d.length + ' aa';
        tr.appendChild(tdLen);

        const tdPlddt = document.createElement('td');
        tdPlddt.textContent = Number(d.mean_plddt).toFixed(1);
        tr.appendChild(tdPlddt);

        const tdPae = document.createElement('td');
        tdPae.textContent = Number(d.mean_intra_pae).toFixed(1) + ' Å';
        tr.appendChild(tdPae);

        const tdStatus = document.createElement('td');
        const pill = document.createElement('span');
        const stText = String(d.status || '');
        pill.className = 'status-pill ' + (stText.toLowerCase().indexOf('rigid') >= 0 ? 'rigid' : 'flexible');
        pill.textContent = stText;
        tdStatus.appendChild(pill);
        tr.appendChild(tdStatus);

        tbody.appendChild(tr);
      });
    }

    function plddtBadgeClass(score) {
      if (score >= 90) return 'badge-plddt-high';
      if (score >= 70) return 'badge-plddt-conf';
      if (score >= 50) return 'badge-plddt-low';
      return 'badge-plddt-vlow';
    }

    /* Incremental live state update hook without resetting viewport/camera */
    window.applyDashboardState = function(nextData) {
      if (!nextData || typeof nextData !== 'object' || Array.isArray(nextData)) return;
      const prevOrigLen = Math.max(1, AF_DATA.pae_orig_length || AF_DATA.sequence_length || 1);
      const wasFullPaeView = paeState.start <= 1 && paeState.end >= prevOrigLen;
      AF_DATA = Object.assign({}, AF_DATA, nextData);

      if (typeof AF_DATA.global_plddt === 'number' && Number.isFinite(AF_DATA.global_plddt)) {
        const badge = document.getElementById('global-plddt-badge');
        if (badge) {
          badge.textContent = 'Global pLDDT: ' + AF_DATA.global_plddt.toFixed(1);
          badge.className = 'badge ' + plddtBadgeClass(AF_DATA.global_plddt);
        }
      }
      if (AF_DATA.overall_pae_status) {
        const archBadge = document.getElementById('architecture-badge');
        if (archBadge) archBadge.textContent = String(AF_DATA.overall_pae_status);
      }
      const dist = AF_DATA.plddt_analysis && AF_DATA.plddt_analysis.distribution;
      if (dist) {
        const metricPairs = [
          ['metric-vhigh', dist.very_high_gt_90],
          ['metric-conf', dist.confident_70_90],
          ['metric-low', dist.low_50_70],
          ['metric-vlow', dist.very_low_lt_50]
        ];
        metricPairs.forEach(function(pair) {
          const el = document.getElementById(pair[0]);
          if (el && pair[1] && typeof pair[1].percentage === 'number') {
            el.textContent = pair[1].percentage.toFixed(1) + '%';
          }
        });
      }

      const domainCount = AF_DATA.domains ? AF_DATA.domains.length : 0;
      if (selectedDomainIdx >= domainCount) {
        selectedDomainIdx = -1;
      }

      const nextOrigLen = Math.max(1, AF_DATA.pae_orig_length || AF_DATA.sequence_length || 1);
      if (wasFullPaeView) {
        paeState.start = 1;
        paeState.end = nextOrigLen;
      } else {
        paeState.start = Math.max(1, Math.min(nextOrigLen, paeState.start));
        paeState.end = Math.max(paeState.start, Math.min(nextOrigLen, paeState.end));
      }

      if (nextData.secondary_structure) {
        applySecondaryStructureToModel();
        if (softwareProjState) {
          const ssStr = AF_DATA.secondary_structure || '';
          const resStart = AF_DATA.residue_start || 1;
          softwareProjState.points.forEach(function(p) {
            const idx = p.resi - resStart;
            p.ss = (idx >= 0 && idx < ssStr.length) ? ssStr.charAt(idx) : 'c';
          });
          if (typeof softwareProjState.rebuildSpline === 'function') {
            softwareProjState.rebuildSpline();
          }
        }
      }

      paeState.cachedKey = '';
      populateFocusSelector();
      const focusSel = document.getElementById('focus-select');
      if (focusSel) focusSel.value = selectedDomainIdx >= 0 ? String(selectedDomainIdx) : 'all';
      populateDomainsTable();
      if (nextData.domains || nextData.secondary_structure) {
        updateViewerStyle();
      }
      drawHeatmap();
      drawPlddtChart();
    };

    function initOptionalSse() {
      if (window.location.protocol !== 'http:' && window.location.protocol !== 'https:') return;
      const params = new URLSearchParams(window.location.search);
      const sseUrl = params.get('sse');
      if (!sseUrl || typeof EventSource === 'undefined') return;
      try {
        const resolved = new URL(sseUrl, window.location.href);
        if (
          (resolved.protocol !== 'http:' && resolved.protocol !== 'https:') ||
          window.location.origin === 'null' ||
          resolved.origin !== window.location.origin
        ) {
          return;
        }
        const es = new EventSource(resolved.href);
        es.onmessage = function(ev) {
          try {
            window.applyDashboardState(JSON.parse(ev.data));
          } catch (_) {}
        };
      } catch (_) {}
    }

    window.addEventListener('load', function() {
      populateFocusSelector();
      initTheme();
      initViewer();
      populateDomainsTable();
      initOptionalSse();
    });

    window.addEventListener('resize', function() {
      paeState.cachedKey = '';
      drawHeatmap();
      drawPlddtChart();
      if (softwareProjState) renderSoftwareProjection();
      if (glViewer) glViewer.render();
    });
  </script>
</body>
</html>
"""


def _plddt_badge_class(global_plddt: float) -> str:
    if global_plddt >= 90:
        return "badge-plddt-high"
    if global_plddt >= 70:
        return "badge-plddt-conf"
    if global_plddt >= 50:
        return "badge-plddt-low"
    return "badge-plddt-vlow"


def _build_domain_summaries(domains: List[Dict[str, Any]], scores: List[float]) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for domain in domains:
        start_res, end_res = domain["start_res"], domain["end_res"]
        domain_scores = scores[start_res - 1 : end_res]
        mean_plddt = sum(domain_scores) / len(domain_scores) if domain_scores else 0.0
        summaries.append({
            "domain_id": domain["domain_id"],
            "start_res": start_res,
            "end_res": end_res,
            "length": domain["length"],
            "mean_intra_pae": domain["mean_intra_pae"],
            "mean_plddt": round(mean_plddt, 1),
            "status": domain["status"],
        })
    return summaries


def _render_warnings_html(warnings: List[Any]) -> str:
    if not warnings:
        return ""
    warn_items = "".join(f"<li>{html.escape(str(w), quote=True)}</li>" for w in warnings)
    return f"<div class='alert-box alert-warning'><strong>Structural Warnings</strong><ul>{warn_items}</ul></div>"


def _read_structure_and_ss(
    pdb_path: Optional[pathlib.Path],
    cif_path: Optional[pathlib.Path],
    seq_len: int,
    residue_start: int,
) -> Tuple[str, str, str]:
    """Read 3D coordinates (preferring PDB) and extract secondary structure without unnecessary CIF reads."""
    pdb_text = ""
    if pdb_path is not None:
        pdb_resolved = pathlib.Path(pdb_path)
        if not pdb_resolved.is_file():
            raise FileNotFoundError(f"PDB structure file not found: {pdb_resolved}")
        pdb_text = pdb_resolved.read_text(encoding="utf-8-sig", errors="ignore")

    if pdb_text:
        cif_ss: Optional[str] = None
        if cif_path is not None:
            cif_resolved = pathlib.Path(cif_path)
            if not cif_resolved.is_file():
                raise FileNotFoundError(f"mmCIF structure file not found: {cif_resolved}")
            with cif_resolved.open("r", encoding="utf-8-sig", errors="ignore") as f:
                cif_ss = _parse_cif_secondary_structure_lines(f, seq_len, residue_start)
        secondary_structure = cif_ss if cif_ss is not None else _compute_pdb_secondary_structure(
            pdb_text, seq_len, residue_start
        )
        return pdb_text, "pdb", secondary_structure

    cif_text = ""
    if cif_path is not None:
        cif_resolved = pathlib.Path(cif_path)
        if not cif_resolved.is_file():
            raise FileNotFoundError(f"mmCIF structure file not found: {cif_resolved}")
        cif_text = cif_resolved.read_text(encoding="utf-8-sig", errors="ignore")
    if cif_text:
        return cif_text, "cif", extract_secondary_structure("", cif_text, seq_len, residue_start)
    return "", "pdb", "c" * max(0, seq_len)


def generate_dashboard(
    pdb_path: Optional[pathlib.Path],
    cif_path: Optional[pathlib.Path],
    metadata_path: pathlib.Path,
    pae_path: Optional[pathlib.Path],
    output_html_path: pathlib.Path,
    plddt_res: Optional[Dict[str, Any]] = None,
    pae_res: Optional[Dict[str, Any]] = None,
) -> pathlib.Path:
    """Synthesizes all structure data, metrics, and matrices into a standalone HTML dashboard."""
    output_html_path = pathlib.Path(output_html_path).resolve()
    output_html_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = pathlib.Path(metadata_path)

    if plddt_res is None:
        plddt_source = pdb_path or cif_path or metadata_path
        scores, meta = extract_plddt(plddt_source)
        plddt_res = analyze_plddt_scores(scores, meta)
    else:
        scores = plddt_res["per_residue_plddt"]

    if pae_res is None:
        pae_res = (
            analyze_pae_matrix(pathlib.Path(pae_path))
            if pae_path is not None
            else make_unavailable_pae_result(len(scores))
        )

    entry_meta = load_metadata_entry(metadata_path)
    protein_name = str(entry_meta.get("uniprotDescription") or "Protein Structure Model")
    gene = str(entry_meta.get("gene") or "N/A")
    organism = str(entry_meta.get("organismScientificName") or "Unknown")
    entry_id = str(entry_meta.get("entryId") or metadata_path.stem.replace("-metadata", ""))
    uniprot_acc = str(entry_meta.get("uniprotAccession") or "N/A")
    latest_version = entry_meta.get("latestVersion")
    created_date = entry_meta.get("modelCreatedDate")
    uniprot_start = entry_meta.get("uniprotStart")
    residue_start = (
        uniprot_start
        if isinstance(uniprot_start, int) and not isinstance(uniprot_start, bool) and uniprot_start >= 1
        else 1
    )
    seq_len = plddt_res["sequence_length"]
    global_plddt = plddt_res["mean_plddt"]

    structure_text, structure_format, secondary_structure = _read_structure_and_ss(
        pdb_path, cif_path, seq_len, residue_start
    )

    downstream_rec = build_downstream_recommendation(plddt_res, pae_res)
    system_theme = detect_system_theme()

    prov_parts = [f"AFDB {entry_id}", f"UniProt {uniprot_acc}"]
    if latest_version is not None and str(latest_version).strip():
        prov_parts.append(f"v{latest_version}")
    if created_date:
        prov_parts.append(f"Model {created_date}")
    provenance_text = " | ".join(prov_parts)

    domains_data = _build_domain_summaries(pae_res["detected_domains"], scores)
    raw_pae_matrix = pae_res.get("matrix") or []
    display_pae_matrix = _downsample_pae_matrix(raw_pae_matrix, max_dim=MAX_PAE_DISPLAY_DIM)
    raw_max_pae = pae_res.get("max_pae_scale", DEFAULT_MAX_PAE)
    max_pae_scale = (
        float(raw_max_pae)
        if isinstance(raw_max_pae, (int, float))
        and not isinstance(raw_max_pae, bool)
        and math.isfinite(raw_max_pae)
        and raw_max_pae > 0
        else DEFAULT_MAX_PAE
    )

    data_payload = {
        "entry_id": entry_id,
        "uniprot_accession": uniprot_acc,
        "protein_name": protein_name,
        "gene": gene,
        "organism": organism,
        "sequence_length": seq_len,
        "residue_start": residue_start,
        "structure_format": structure_format,
        "secondary_structure": secondary_structure,
        "system_theme": system_theme,
        "global_plddt": global_plddt,
        "plddt_scores": scores,
        "plddt_analysis": {
            "mean": plddt_res["mean_plddt"],
            "distribution": plddt_res["distribution"],
            "classification": plddt_res["classification"],
            "disordered_regions": plddt_res["disordered_regions"]
        },
        "pae_matrix": display_pae_matrix,
        "pae_orig_length": len(raw_pae_matrix) if raw_pae_matrix else seq_len,
        "max_pae_scale": max_pae_scale,
        "domains": domains_data,
        "inter_domain_flexibility": pae_res["inter_domain_flexibility"],
        "overall_pae_status": pae_res["overall_pae_status"]
    }

    warnings_html = _render_warnings_html(plddt_res["warnings"] + pae_res["warnings"])

    # Single-pass replacement prevents cross-token expansion and XSS injection
    replacements = {
        "__DEFAULT_THEME__": system_theme,
        "__PROTEIN_NAME__": html.escape(protein_name, quote=True),
        "__GENE__": html.escape(gene, quote=True),
        "__ORGANISM__": html.escape(organism, quote=True),
        "__ENTRY_ID__": html.escape(entry_id, quote=True),
        "__SEQ_LEN__": str(seq_len),
        "__GLOBAL_PLDDT__": f"{global_plddt:.1f}",
        "__PLDDT_BADGE_CLASS__": _plddt_badge_class(global_plddt),
        "__ARCHITECTURE_STATUS__": html.escape(str(pae_res["overall_pae_status"]), quote=True),
        "__PCT_VHIGH__": f"{plddt_res['distribution']['very_high_gt_90']['percentage']:.1f}",
        "__PCT_CONF__": f"{plddt_res['distribution']['confident_70_90']['percentage']:.1f}",
        "__PCT_LOW__": f"{plddt_res['distribution']['low_50_70']['percentage']:.1f}",
        "__PCT_VLOW__": f"{plddt_res['distribution']['very_low_lt_50']['percentage']:.1f}",
        "__DOMAIN_COUNT__": str(len(domains_data)),
        "__WARNINGS_HTML__": warnings_html,
        "__DOWNSTREAM_REC__": html.escape(downstream_rec, quote=True),
        "__PROVENANCE_TEXT__": html.escape(provenance_text, quote=True),
        "__PDB_DATA__": _escape_json_for_script(structure_text),
        "__DATA_JSON__": _escape_json_for_script(data_payload),
    }
    html_content = _TEMPLATE_TOKEN_RE.sub(lambda m: replacements[m.group(0)], HTML_TEMPLATE)

    _atomic_write_text(output_html_path, html_content)
    return output_html_path


def main():
    _configure_stdio()
    parser = argparse.ArgumentParser(
        description="Generate standalone HTML/Canvas visualization dashboard for AlphaFold structure."
    )
    parser.add_argument("-m", "--metadata", type=str, required=True, help="Path to AFDB metadata JSON")
    parser.add_argument("-p", "--pae", type=str, default=None, help="Optional path to AFDB PAE JSON")
    parser.add_argument("--pdb", type=str, default=None, help="Path to PDB structure file")
    parser.add_argument("--cif", type=str, default=None, help="Path to mmCIF structure file")
    parser.add_argument("-o", "--output-html", type=str, required=True, help="Target output path for dashboard.html")

    args = parser.parse_args()

    for flag, value, required in (
        ("--metadata", args.metadata, True),
        ("--output-html", args.output_html, True),
        ("--pae", args.pae, False),
        ("--pdb", args.pdb, False),
        ("--cif", args.cif, False),
    ):
        if required and not value.strip():
            parser.error(f"{flag} must be a non-empty file path.")
        if not required and value is not None and not value.strip():
            parser.error(f"{flag} must be a non-empty file path when specified.")

    try:
        pdb_path = pathlib.Path(args.pdb) if args.pdb is not None else None
        cif_path = pathlib.Path(args.cif) if args.cif is not None else None
        metadata_path = pathlib.Path(args.metadata)
        pae_path = pathlib.Path(args.pae) if args.pae is not None else None
        output_html_path = pathlib.Path(args.output_html)

        result_path = generate_dashboard(
            pdb_path=pdb_path,
            cif_path=cif_path,
            metadata_path=metadata_path,
            pae_path=pae_path,
            output_html_path=output_html_path
        )

        print("=" * 72)
        print("AlphaFold Canvas Dashboard Generated Successfully")
        print("=" * 72)
        print(f"Dashboard File:  {result_path}")
        print(f"File Size:       {result_path.stat().st_size / 1024:.1f} KB")
        print("-" * 72)
        print("Features Included in Dashboard:")
        print("  - Detailed 3Dmol.js WebGL Viewer (Spin, Zoom In/Out, Reset, Focus, Detail Overlays)")
        print("  - Three-Icon Light / Dark / System Theme Selector with OS tracking")
        print("  - Quantitative 2D PAE Matrix (Axes, Crosshairs, Domain/Inter-Domain Boxes, Zoom)")
        print("  - Tier-Colored Per-Residue pLDDT Profile with Domain & IDR Tracks")
        print("  - Rigid Domain Breakdown Table & Downstream Modeling Guidance")
        print("=" * 72)

    except Exception as err:
        print(f"Error generating dashboard: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
