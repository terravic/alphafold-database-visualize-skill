#!/usr/bin/env python3
"""
generate_dashboard.py

Generates an interactive, self-contained HTML/Canvas dashboard for AlphaFold
predicted structures. Integrates 3Dmol.js WebGL 3D molecular visualization,
an interactive 2D PAE heatmap, per-residue pLDDT profiles, domain breakdowns,
and downstream modeling recommendations.
"""

import argparse
import html
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional

# Import local analysis helpers
try:
    from analyze_plddt import extract_plddt, analyze_plddt_scores
    from analyze_pae import analyze_pae_matrix
except ImportError:
    script_dir = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(script_dir))
    from analyze_plddt import extract_plddt, analyze_plddt_scores
    from analyze_pae import analyze_pae_matrix

MAX_PAE_DISPLAY_DIM = 400


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on ASCII or legacy Windows console encodings."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _escape_json_for_script(value: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> tag."""
    return (
        json.dumps(value)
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
    pae_unavailable = pae_res.get("overall_pae_status") == "PAE Data Unavailable"
    if plddt_res["classification"] == "Highly Intrinsically Disordered" or (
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
    if plddt_res["classification"] != "Well-Folded / Highly Structured":
        return (
            "Mixed architecture containing structured core(s) alongside flexible or disordered regions. "
            "Restrict Foldseek searches and ligand docking to confirmed rigid domain spans."
        )
    return (
        "Well-folded structure with confident rigid packing. Suitable for full-length "
        "Foldseek homolog searches, pocket detection, and molecular docking."
    )


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AlphaFold Structure Dashboard - __PROTEIN_NAME__ (__ENTRY_ID__)</title>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.4.2/3Dmol-min.js" crossorigin="anonymous" referrerpolicy="no-referrer"></script>
  <style>
    :root {
      --bg-main: #0f172a;
      --bg-card: #1e293b;
      --bg-card-header: #334155;
      --text-main: #f8fafc;
      --text-muted: #94a3b8;
      --border-color: #334155;
      --color-vhigh: #0053d6;
      --color-conf: #65cbf3;
      --color-low: #ffdb13;
      --color-vlow: #ff7d45;
      --accent: #38bdf8;
      --font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }
    body {
      background-color: var(--bg-main);
      color: var(--text-main);
      font-family: var(--font-family);
      line-height: 1.5;
      padding: 16px;
    }
    .header {
      background-color: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 8px;
      padding: 16px 20px;
      margin-bottom: 16px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
    }
    .header-title h1 {
      font-size: 1.35rem;
      font-weight: 700;
      color: #ffffff;
      margin-bottom: 4px;
    }
    .header-title .subtitle {
      font-size: 0.85rem;
      color: var(--text-muted);
    }
    .badge-group {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .badge {
      font-size: 0.75rem;
      font-weight: 600;
      padding: 4px 10px;
      border-radius: 4px;
      background-color: #334155;
      color: #f1f5f9;
      border: 1px solid #475569;
    }
    .badge-plddt-high { background-color: #0369a1; color: #ffffff; border-color: #0284c7; }
    .badge-plddt-conf { background-color: #0284c7; color: #ffffff; border-color: #38bdf8; }
    .badge-plddt-low { background-color: #b45309; color: #ffffff; border-color: #d97706; }
    .badge-plddt-vlow { background-color: #b91c1c; color: #ffffff; border-color: #ef4444; }

    .grid-container {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
      gap: 16px;
      margin-bottom: 16px;
    }
    .card {
      background-color: var(--bg-card);
      border: 1px solid var(--border-color);
      border-radius: 8px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .card-header {
      background-color: var(--bg-card-header);
      padding: 10px 16px;
      font-size: 0.9rem;
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .card-body {
      padding: 14px 16px;
      flex: 1;
      display: flex;
      flex-direction: column;
    }

    #viewer-container {
      position: relative;
      width: 100%;
      height: 440px;
      background-color: #050811;
      border-radius: 4px;
      overflow: hidden;
    }
    .viewer-toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 10px;
      align-items: center;
    }
    .control-label {
      font-size: 0.75rem;
      color: var(--text-muted);
      font-weight: 600;
      text-transform: uppercase;
    }
    select, button {
      background-color: #334155;
      color: #f8fafc;
      border: 1px solid #475569;
      border-radius: 4px;
      padding: 5px 10px;
      font-size: 0.8rem;
      cursor: pointer;
      outline: none;
    }
    select:hover, button:hover {
      background-color: #475569;
    }
    button:active {
      background-color: #1e293b;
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
      max-width: 440px;
      aspect-ratio: 1 / 1;
      background-color: #000000;
      border: 1px solid var(--border-color);
      border-radius: 4px;
      cursor: crosshair;
    }
    .heatmap-tooltip {
      margin-top: 6px;
      font-size: 0.75rem;
      color: var(--text-muted);
      min-height: 1.2rem;
    }

    #plddt-canvas {
      width: 100%;
      height: 180px;
      background-color: #050811;
      border: 1px solid var(--border-color);
      border-radius: 4px;
      cursor: crosshair;
    }

    .metrics-row {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin-bottom: 12px;
    }
    .metric-box {
      background-color: #0f172a;
      border: 1px solid #334155;
      border-radius: 4px;
      padding: 8px 10px;
      text-align: center;
    }
    .metric-val {
      font-size: 1.1rem;
      font-weight: 700;
      color: #ffffff;
    }
    .metric-lbl {
      font-size: 0.68rem;
      color: var(--text-muted);
      text-transform: uppercase;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.8rem;
      margin-top: 8px;
    }
    th, td {
      padding: 6px 10px;
      text-align: left;
      border-bottom: 1px solid #334155;
    }
    th {
      background-color: #0f172a;
      color: var(--text-muted);
      font-weight: 600;
      text-transform: uppercase;
      font-size: 0.7rem;
    }
    tr:hover {
      background-color: #33415533;
    }

    .alert-box {
      background-color: #1e1b4b;
      border-left: 4px solid #6366f1;
      padding: 10px 12px;
      font-size: 0.8rem;
      border-radius: 0 4px 4px 0;
      margin-top: 10px;
      color: #e0e7ff;
    }
    .alert-warning {
      background-color: #451a03;
      border-left-color: #f59e0b;
      color: #fef3c7;
    }
    .alert-danger {
      background-color: #450a0a;
      border-left-color: #ef4444;
      color: #fee2e2;
    }

    .legend-bar {
      display: flex;
      gap: 12px;
      font-size: 0.75rem;
      margin-top: 8px;
      flex-wrap: wrap;
    }
    .legend-item {
      display: flex;
      align-items: center;
      gap: 4px;
    }
    .legend-color {
      width: 12px;
      height: 12px;
      border-radius: 2px;
    }
  </style>
</head>
<body>

  <!-- Top Header Bar -->
  <header class="header">
    <div class="header-title">
      <h1>__PROTEIN_NAME__</h1>
      <div class="subtitle">
        Gene: <strong>__GENE__</strong> &bull; Organism: <strong>__ORGANISM__</strong> &bull; Length: <strong>__SEQ_LEN__ aa</strong> &bull; Entry: <strong>__ENTRY_ID__</strong>
      </div>
    </div>
    <div class="badge-group">
      <span class="badge __PLDDT_BADGE_CLASS__">Global pLDDT: __GLOBAL_PLDDT__</span>
      <span class="badge">__ARCHITECTURE_STATUS__</span>
    </div>
  </header>

  <!-- Main Viewers Grid -->
  <div class="grid-container">

    <!-- Left Column: 3D Structure Viewer & Controls -->
    <div class="card">
      <div class="card-header">
        <span>3D Predicted Structure Model</span>
        <span id="hover-info" style="font-size:0.75rem; color:#94a3b8; font-weight:normal;">Hover over residues</span>
      </div>
      <div class="card-body">
        <div id="viewer-container"></div>
        
        <div class="viewer-toolbar">
          <span class="control-label">Color:</span>
          <select id="color-select" onchange="updateViewerStyle()">
            <option value="plddt">AlphaFold pLDDT Confidence</option>
            <option value="domain">Rigid Domains</option>
            <option value="spectrum">Rainbow (N to C)</option>
            <option value="ss">Secondary Structure</option>
          </select>

          <span class="control-label">Style:</span>
          <select id="style-select" onchange="updateViewerStyle()">
            <option value="cartoon">Cartoon</option>
            <option value="surface">Cartoon + Surface</option>
            <option value="stick">Sticks</option>
            <option value="sphere">Spheres</option>
          </select>

          <button onclick="toggleSpin()" id="spin-btn">Auto-Spin</button>
          <button onclick="resetView()">Reset View</button>
        </div>

        <div class="legend-bar">
          <div class="legend-item"><div class="legend-color" style="background:#0053d6;"></div> Very High (&ge;90)</div>
          <div class="legend-item"><div class="legend-color" style="background:#65cbf3;"></div> Confident (70-90)</div>
          <div class="legend-item"><div class="legend-color" style="background:#ffdb13;"></div> Low (50-70)</div>
          <div class="legend-item"><div class="legend-color" style="background:#ff7d45;"></div> Very Low (&lt;50 / IDR)</div>
        </div>
      </div>
    </div>

    <!-- Right Column: 2D PAE Heatmap & Domain Analysis -->
    <div class="card">
      <div class="card-header">
        <span>Predicted Aligned Error (PAE) Heatmap</span>
        <label style="font-size:0.75rem; font-weight:normal; cursor:pointer;">
          <input type="checkbox" id="overlay-domains-chk" checked onchange="drawHeatmap()" /> Show Domain Boxes
        </label>
      </div>
      <div class="card-body">
        <div class="heatmap-wrapper">
          <canvas id="pae-canvas" width="400" height="400"></canvas>
          <div id="pae-info" class="heatmap-tooltip">Hover over matrix to inspect residue alignment error</div>
        </div>

        <div class="legend-bar" style="justify-content:center; margin-top:8px;">
          <span>0 Å (High Certainty)</span>
          <div style="width:120px; height:10px; background:linear-gradient(to right, #005a32, #41ab5d, #a1d99b, #edf8e9, #ffffff); border-radius:2px;"></div>
          <span>30+ Å (Uncertain)</span>
        </div>
      </div>
    </div>

  </div>

  <!-- Lower Grid: pLDDT Profile & Structural Synthesis -->
  <div class="grid-container">

    <!-- Per-Residue pLDDT Profile -->
    <div class="card">
      <div class="card-header">
        <span>Per-Residue pLDDT Confidence Profile</span>
        <span id="plddt-hover-text" style="font-size:0.75rem; color:#94a3b8; font-weight:normal;">Residue: --</span>
      </div>
      <div class="card-body">
        <canvas id="plddt-canvas" height="160"></canvas>

        <div class="metrics-row" style="margin-top: 14px;">
          <div class="metric-box">
            <div class="metric-val">__PCT_VHIGH__%</div>
            <div class="metric-lbl">Very High (&ge;90)</div>
          </div>
          <div class="metric-box">
            <div class="metric-val">__PCT_CONF__%</div>
            <div class="metric-lbl">Confident (70-90)</div>
          </div>
          <div class="metric-box">
            <div class="metric-val">__PCT_LOW__%</div>
            <div class="metric-lbl">Low (50-70)</div>
          </div>
          <div class="metric-box">
            <div class="metric-val">__PCT_VLOW__%</div>
            <div class="metric-lbl">Very Low / IDR (&lt;50)</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Domain Breakdown & Downstream Recommendations -->
    <div class="card">
      <div class="card-header">
        <span>Domain Boundaries & Downstream Guidance</span>
      </div>
      <div class="card-body">
        <table>
          <thead>
            <tr>
              <th>Domain</th>
              <th>Residues</th>
              <th>Length</th>
              <th>Mean pLDDT</th>
              <th>Mean Intra-PAE</th>
              <th>Classification</th>
            </tr>
          </thead>
          <tbody id="domains-table-body">
            <!-- Generated via script -->
          </tbody>
        </table>

        __WARNINGS_HTML__

        <div class="alert-box">
          <strong>Downstream Analysis Recommendations:</strong>
          <p style="margin-top:4px;">__DOWNSTREAM_REC__</p>
        </div>
      </div>
    </div>

  </div>

  <!-- Embedded Data Payload -->
  <script type="application/json" id="structure-pdb">__PDB_DATA__</script>
  <script type="application/json" id="alphafold-data">__DATA_JSON__</script>

  <!-- Client-Side Dashboard Logic -->
  <script>
    const AF_DATA = JSON.parse(document.getElementById('alphafold-data').textContent);
    const STRUCTURE_TEXT = (JSON.parse(document.getElementById('structure-pdb').textContent) || '').trim();

    let glViewer = null;
    let isSpinning = false;
    const domainColors = ['#38bdf8', '#4ade80', '#c084fc', '#fb923c', '#f472b6', '#a3e635'];

    function showViewerFallback(message) {
      const container = document.getElementById('viewer-container');
      container.textContent = '';
      const msg = document.createElement('div');
      msg.style.padding = '20px';
      msg.style.color = '#94a3b8';
      msg.style.fontSize = '0.85rem';
      msg.textContent = message;
      container.appendChild(msg);
    }

    function initViewer() {
      const container = document.getElementById('viewer-container');
      if (typeof $3Dmol === 'undefined') {
        showViewerFallback('3D viewer unavailable offline (3Dmol.js failed to load). PAE heatmap, pLDDT profile, and domain table remain active.');
        return;
      }
      if (!STRUCTURE_TEXT) {
        showViewerFallback('No 3D structure coordinates were embedded for this entry.');
        return;
      }
      try {
        glViewer = $3Dmol.createViewer(container, { backgroundColor: '#050811' });
        glViewer.addModel(STRUCTURE_TEXT, AF_DATA.structure_format || 'pdb');
        updateViewerStyle();
        glViewer.zoomTo();
        glViewer.render();

        // Hover handling
        glViewer.setHoverable({}, true, function(atom, viewer, event, container) {
          if (!atom) return;
          const resNo = atom.resi;
          const resIdx = resNo - (AF_DATA.residue_start || 1);
          const scoreVal = (resIdx >= 0 && resIdx < AF_DATA.plddt_scores.length) ? AF_DATA.plddt_scores[resIdx] : undefined;
          const plddt = (typeof scoreVal === 'number') ? scoreVal : atom.b;
          const domain = getDomainForResidue(resNo);
          document.getElementById('hover-info').textContent = 'Residue ' + atom.resn + ' ' + resNo + ' | pLDDT: ' + Number(plddt).toFixed(1) + ' | Domain: ' + domain;
        }, function(atom, viewer) {
          document.getElementById('hover-info').textContent = 'Hover over residues';
        });
      } catch (err) {
        glViewer = null;
        showViewerFallback('3D viewer failed to initialize: ' + (err && err.message ? err.message : String(err)));
      }
    }

    function getDomainForResidue(resNo) {
      if (!AF_DATA.domains || AF_DATA.domains.length === 0) return 'None';
      for (let i = 0; i < AF_DATA.domains.length; i++) {
        const d = AF_DATA.domains[i];
        if (resNo >= d.start_res && resNo <= d.end_res) {
          return d.domain_id;
        }
      }
      return 'Linker / Disordered';
    }

    function buildStyleSpec(styleType, colorSpec) {
      if (styleType === 'stick') {
        return { stick: Object.assign({ radius: 0.25 }, colorSpec) };
      }
      if (styleType === 'sphere') {
        return { sphere: Object.assign({ radius: 0.8 }, colorSpec) };
      }
      return { cartoon: colorSpec };
    }

    function updateViewerStyle() {
      if (!glViewer) return;
      const colorScheme = document.getElementById('color-select').value;
      const styleType = document.getElementById('style-select').value;

      glViewer.removeAllSurfaces();
      glViewer.setStyle({}, {});

      if (colorScheme === 'plddt') {
        const colorByPlddt = function(atom) {
          const b = atom.b;
          if (b >= 90) return '#0053d6';
          if (b >= 70) return '#65cbf3';
          if (b >= 50) return '#ffdb13';
          return '#ff7d45';
        };
        const spec = { colorfunc: colorByPlddt };
        glViewer.setStyle({}, buildStyleSpec(styleType, spec));
        if (styleType === 'surface') {
          glViewer.addSurface($3Dmol.SurfaceType.MS, { opacity: 0.5, colorfunc: colorByPlddt });
        }
      } else if (colorScheme === 'domain') {
        glViewer.setStyle({}, buildStyleSpec(styleType, { color: '#64748b' }));
        if (AF_DATA.domains) {
          AF_DATA.domains.forEach(function(d, idx) {
            const col = domainColors[idx % domainColors.length];
            const resRange = [];
            for (let r = d.start_res; r <= d.end_res; r++) { resRange.push(r); }
            glViewer.setStyle({ resi: resRange }, buildStyleSpec(styleType, { color: col }));
          });
        }
        if (styleType === 'surface') {
          glViewer.addSurface($3Dmol.SurfaceType.MS, { opacity: 0.45, color: 'white' });
        }
      } else if (colorScheme === 'spectrum') {
        glViewer.setStyle({}, buildStyleSpec(styleType, { color: 'spectrum' }));
        if (styleType === 'surface') {
          glViewer.addSurface($3Dmol.SurfaceType.MS, { opacity: 0.45, color: 'spectrum' });
        }
      } else if (colorScheme === 'ss') {
        glViewer.setStyle({}, buildStyleSpec(styleType, { color: 'ssPyMol' }));
        if (styleType === 'surface') {
          glViewer.addSurface($3Dmol.SurfaceType.MS, { opacity: 0.45, color: 'ssPyMol' });
        }
      }

      glViewer.render();
    }

    function toggleSpin() {
      if (!glViewer) return;
      isSpinning = !isSpinning;
      glViewer.spin(isSpinning ? 'y' : false, 1.0);
      document.getElementById('spin-btn').textContent = isSpinning ? 'Stop Spin' : 'Auto-Spin';
    }

    function resetView() {
      if (!glViewer) return;
      glViewer.zoomTo();
      glViewer.render();
    }

    // Draw PAE Heatmap using ImageData for constant-time rendering on large proteins
    function drawHeatmap() {
      const canvas = document.getElementById('pae-canvas');
      const ctx = canvas.getContext('2d');
      const matrix = AF_DATA.pae_matrix;
      const size = canvas.width;
      ctx.clearRect(0, 0, size, size);

      if (!matrix || matrix.length === 0) {
        ctx.fillStyle = '#94a3b8';
        ctx.font = '14px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('PAE matrix unavailable', size / 2, size / 2);
        return;
      }

      const n = matrix.length;
      const imgData = ctx.createImageData(size, size);
      const pixels = imgData.data;

      for (let py = 0; py < size; py++) {
        const mi = Math.min(n - 1, Math.floor((py * n) / size));
        const row = matrix[mi];
        for (let px = 0; px < size; px++) {
          const mj = Math.min(n - 1, Math.floor((px * n) / size));
          const val = Math.min(31.75, Math.max(0.0, row[mj]));
          let r, g, b;
          if (val <= 15.0) {
            const t = val / 15.0;
            r = Math.round(161 * t);
            g = Math.round(90 + 127 * t);
            b = Math.round(50 + 105 * t);
          } else {
            const t = (val - 15.0) / 16.75;
            r = Math.round(161 + 94 * t);
            g = Math.round(217 + 38 * t);
            b = Math.round(155 + 100 * t);
          }
          const idx = (py * size + px) * 4;
          pixels[idx] = r;
          pixels[idx + 1] = g;
          pixels[idx + 2] = b;
          pixels[idx + 3] = 255;
        }
      }
      ctx.putImageData(imgData, 0, 0);

      const showBoxes = document.getElementById('overlay-domains-chk').checked;
      const origLen = AF_DATA.pae_orig_length || n;
      const boxStep = size / origLen;
      if (showBoxes && AF_DATA.domains) {
        ctx.lineWidth = 2;
        AF_DATA.domains.forEach(function(d, idx) {
          const x = (d.start_res - 1) * boxStep;
          const y = (d.start_res - 1) * boxStep;
          const w = (d.end_res - d.start_res + 1) * boxStep;
          ctx.strokeStyle = domainColors[idx % domainColors.length];
          ctx.strokeRect(x, y, w, w);
        });
      }
    }

    const paeCanvas = document.getElementById('pae-canvas');
    paeCanvas.addEventListener('mousemove', function(e) {
      const matrix = AF_DATA.pae_matrix;
      if (!matrix || matrix.length === 0) return;
      const rect = paeCanvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const fracX = Math.min(0.999999, Math.max(0, (e.clientX - rect.left) / rect.width));
      const fracY = Math.min(0.999999, Math.max(0, (e.clientY - rect.top) / rect.height));
      const n = matrix.length;
      const origLen = AF_DATA.pae_orig_length || n;

      const matX = Math.min(n - 1, Math.floor(fracX * n));
      const matY = Math.min(n - 1, Math.floor(fracY * n));
      const resX = Math.min(origLen, Math.floor(fracX * origLen) + 1);
      const resY = Math.min(origLen, Math.floor(fracY * origLen) + 1);
      const err = matrix[matY][matX];

      document.getElementById('pae-info').textContent =
        'Residue ' + resY + ' (Scored) vs Residue ' + resX + ' (Aligned): PAE = ' + err.toFixed(1) + ' Å';
    });

    paeCanvas.addEventListener('mouseleave', function() {
      document.getElementById('pae-info').textContent = 'Hover over matrix to inspect residue alignment error';
    });

    function drawPlddtChart() {
      const canvas = document.getElementById('plddt-canvas');
      const rect = canvas.getBoundingClientRect();
      canvas.width = rect.width || 480;
      const ctx = canvas.getContext('2d');
      const scores = AF_DATA.plddt_scores || [];
      const n = scores.length;
      const w = canvas.width;
      const h = canvas.height;
      const pad = 24;

      ctx.clearRect(0, 0, w, h);

      const getY = function(val) { return h - pad - (val / 100.0) * (h - 2 * pad); };
      const bandDefs = [
        { min: 90, max: 100, color: 'rgba(0, 83, 214, 0.25)' },
        { min: 70, max: 90, color: 'rgba(101, 203, 243, 0.2)' },
        { min: 50, max: 70, color: 'rgba(255, 219, 19, 0.15)' },
        { min: 0, max: 50, color: 'rgba(255, 125, 69, 0.2)' }
      ];
      bandDefs.forEach(function(b) {
        const yTop = getY(b.max);
        const yBot = getY(b.min);
        ctx.fillStyle = b.color;
        ctx.fillRect(pad, yTop, w - 2 * pad, yBot - yTop);
      });

      ctx.strokeStyle = '#475569';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad, pad);
      ctx.lineTo(pad, h - pad);
      ctx.lineTo(w - pad, h - pad);
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px sans-serif';
      [0, 50, 70, 90, 100].forEach(function(val) {
        const y = getY(val);
        ctx.fillText(String(val), 4, y + 3);
      });

      if (n === 0) return;
      if (n === 1) {
        const x = pad + (w - 2 * pad) / 2;
        const y = getY(scores[0]);
        ctx.fillStyle = '#38bdf8';
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
        return;
      }

      ctx.beginPath();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      for (let i = 0; i < n; i++) {
        const x = pad + (i / (n - 1)) * (w - 2 * pad);
        const y = getY(scores[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    const plddtCanvas = document.getElementById('plddt-canvas');
    plddtCanvas.addEventListener('mousemove', function(e) {
      const scores = AF_DATA.plddt_scores || [];
      const n = scores.length;
      if (n === 0) return;
      const rect = plddtCanvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      const x = (e.clientX - rect.left) * (plddtCanvas.width / rect.width);
      const pad = 24;
      const plotW = plddtCanvas.width - 2 * pad;

      if (plotW > 0 && x >= pad && x <= plddtCanvas.width - pad) {
        const resIdx = n === 1 ? 0 : Math.min(n - 1, Math.max(0, Math.round(((x - pad) / plotW) * (n - 1))));
        const resNo = resIdx + (AF_DATA.residue_start || 1);
        const val = scores[resIdx];
        document.getElementById('plddt-hover-text').textContent = 'Residue: ' + resNo + ' | pLDDT: ' + val.toFixed(1);
      }
    });

    plddtCanvas.addEventListener('mouseleave', function() {
      document.getElementById('plddt-hover-text').textContent = 'Residue: --';
    });

    function populateDomainsTable() {
      const tbody = document.getElementById('domains-table-body');
      tbody.textContent = '';
      if (!AF_DATA.domains || AF_DATA.domains.length === 0) {
        const tr = document.createElement('tr');
        const td = document.createElement('td');
        td.colSpan = 6;
        td.style.textAlign = 'center';
        td.style.color = '#94a3b8';
        td.textContent = 'No rigid domain boundaries detected (unstructured or continuous disorder).';
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }
      AF_DATA.domains.forEach(function(d) {
        const tr = document.createElement('tr');

        const tdId = document.createElement('td');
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
        const badge = document.createElement('span');
        badge.className = 'badge';
        badge.style.background = '#1e293b';
        badge.textContent = String(d.status);
        tdStatus.appendChild(badge);
        tr.appendChild(tdStatus);

        tbody.appendChild(tr);
      });
    }

    window.addEventListener('load', function() {
      initViewer();
      drawHeatmap();
      drawPlddtChart();
      populateDomainsTable();
    });

    window.addEventListener('resize', function() {
      drawPlddtChart();
      if (glViewer) glViewer.render();
    });
  </script>
</body>
</html>
"""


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

    # 1. Parse Metadata & pLDDT
    if plddt_res is None:
        plddt_source = pdb_path or cif_path or metadata_path
        scores, meta = extract_plddt(plddt_source)
        plddt_res = analyze_plddt_scores(scores, meta)
    else:
        scores = plddt_res["per_residue_plddt"]

    # 2. Parse PAE (optional when AFDB entry lacks paeDocUrl)
    if pae_res is None:
        if pae_path is not None:
            pae_res = analyze_pae_matrix(pathlib.Path(pae_path))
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

    # 3. Read 3D structure coordinates (PDB preferred, fallback to mmCIF)
    structure_text = ""
    structure_format = "pdb"
    if pdb_path and pathlib.Path(pdb_path).exists():
        structure_text = pathlib.Path(pdb_path).read_text(encoding="utf-8", errors="ignore")
        structure_format = "pdb"
    elif cif_path and pathlib.Path(cif_path).exists():
        structure_text = pathlib.Path(cif_path).read_text(encoding="utf-8", errors="ignore")
        structure_format = "cif"

    # Read Metadata info safely (handling UTF-8 BOM and explicit JSON nulls)
    meta_json = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    if isinstance(meta_json, list):
        if not meta_json or not isinstance(meta_json[0], dict):
            raise ValueError(f"Malformed AlphaFold metadata JSON in {metadata_path}")
        entry_meta = meta_json[0]
    elif isinstance(meta_json, dict):
        entry_meta = meta_json
    else:
        raise ValueError(f"Malformed AlphaFold metadata JSON in {metadata_path}")

    protein_name = str(entry_meta.get("uniprotDescription") or "Protein Structure Model")
    gene = str(entry_meta.get("gene") or "N/A")
    organism = str(entry_meta.get("organismScientificName") or "Unknown")
    entry_id = str(entry_meta.get("entryId") or metadata_path.stem.replace("-metadata", ""))
    uniprot_start = entry_meta.get("uniprotStart")
    residue_start = (
        uniprot_start
        if isinstance(uniprot_start, int) and not isinstance(uniprot_start, bool) and uniprot_start >= 1
        else 1
    )
    seq_len = plddt_res["sequence_length"]
    global_plddt = plddt_res["mean_plddt"]

    # pLDDT Badge class
    if global_plddt >= 90:
        plddt_badge = "badge-plddt-high"
    elif global_plddt >= 70:
        plddt_badge = "badge-plddt-conf"
    elif global_plddt >= 50:
        plddt_badge = "badge-plddt-low"
    else:
        plddt_badge = "badge-plddt-vlow"

    downstream_rec = build_downstream_recommendation(plddt_res, pae_res)

    # Combine domain pLDDT means
    domains_data = []
    for d in pae_res["detected_domains"]:
        s, e = d["start_res"], d["end_res"]
        d_scores = scores[s - 1 : e]
        d_mean_plddt = sum(d_scores) / len(d_scores) if d_scores else 0.0
        domains_data.append({
            "domain_id": d["domain_id"],
            "start_res": s,
            "end_res": e,
            "length": d["length"],
            "mean_intra_pae": d["mean_intra_pae"],
            "mean_plddt": round(d_mean_plddt, 1),
            "status": d["status"]
        })

    raw_pae_matrix = pae_res.get("matrix") or []
    display_pae_matrix = _downsample_pae_matrix(raw_pae_matrix, max_dim=MAX_PAE_DISPLAY_DIM)

    # Prepare Data Payload
    data_payload = {
        "entry_id": entry_id,
        "protein_name": protein_name,
        "gene": gene,
        "organism": organism,
        "sequence_length": seq_len,
        "residue_start": residue_start,
        "structure_format": structure_format,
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
        "domains": domains_data,
        "inter_domain_flexibility": pae_res["inter_domain_flexibility"],
        "overall_pae_status": pae_res["overall_pae_status"]
    }

    # Warnings HTML (escaped)
    all_warnings = plddt_res["warnings"] + pae_res["warnings"]
    warnings_html = ""
    if all_warnings:
        warn_items = "".join(
            f"<li style='margin-left:16px;'>{html.escape(str(w), quote=True)}</li>"
            for w in all_warnings
        )
        warnings_html = f"<div class='alert-box alert-warning'><strong>Structural Warnings:</strong><ul>{warn_items}</ul></div>"

    # Single-pass replacement prevents cross-token expansion and XSS injection
    replacements = {
        "__PROTEIN_NAME__": html.escape(protein_name, quote=True),
        "__GENE__": html.escape(gene, quote=True),
        "__ORGANISM__": html.escape(organism, quote=True),
        "__ENTRY_ID__": html.escape(entry_id, quote=True),
        "__SEQ_LEN__": str(seq_len),
        "__GLOBAL_PLDDT__": f"{global_plddt:.1f}",
        "__PLDDT_BADGE_CLASS__": plddt_badge,
        "__ARCHITECTURE_STATUS__": html.escape(str(pae_res["overall_pae_status"]), quote=True),
        "__PCT_VHIGH__": f"{plddt_res['distribution']['very_high_gt_90']['percentage']:.1f}",
        "__PCT_CONF__": f"{plddt_res['distribution']['confident_70_90']['percentage']:.1f}",
        "__PCT_LOW__": f"{plddt_res['distribution']['low_50_70']['percentage']:.1f}",
        "__PCT_VLOW__": f"{plddt_res['distribution']['very_low_lt_50']['percentage']:.1f}",
        "__WARNINGS_HTML__": warnings_html,
        "__DOWNSTREAM_REC__": html.escape(downstream_rec, quote=True),
        "__PDB_DATA__": _escape_json_for_script(structure_text),
        "__DATA_JSON__": _escape_json_for_script(data_payload),
    }
    token_re = re.compile("|".join(re.escape(k) for k in replacements))
    html_content = token_re.sub(lambda m: replacements[m.group(0)], HTML_TEMPLATE)

    output_html_path.write_text(html_content, encoding="utf-8")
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

    if not args.metadata.strip():
        parser.error("--metadata must be a non-empty file path.")
    if not args.output_html.strip():
        parser.error("--output-html must be a non-empty file path.")
    if args.pae is not None and not args.pae.strip():
        parser.error("--pae must be a non-empty file path when specified.")
    if args.pdb is not None and not args.pdb.strip():
        parser.error("--pdb must be a non-empty file path when specified.")
    if args.cif is not None and not args.cif.strip():
        parser.error("--cif must be a non-empty file path when specified.")

    try:
        pdb_p = pathlib.Path(args.pdb) if args.pdb is not None else None
        cif_p = pathlib.Path(args.cif) if args.cif is not None else None
        meta_p = pathlib.Path(args.metadata)
        pae_p = pathlib.Path(args.pae) if args.pae is not None else None
        out_p = pathlib.Path(args.output_html)

        result_path = generate_dashboard(
            pdb_path=pdb_p,
            cif_path=cif_p,
            metadata_path=meta_p,
            pae_path=pae_p,
            output_html_path=out_p
        )

        print("=" * 72)
        print("AlphaFold Canvas Dashboard Generated Successfully")
        print("=" * 72)
        print(f"Dashboard File:  {result_path}")
        print(f"File Size:       {result_path.stat().st_size / 1024:.1f} KB")
        print("-" * 72)
        print("Features Included in Dashboard:")
        print("  - Embedded 3Dmol.js WebGL 3D Molecular Viewer (pLDDT & Domain coloring)")
        print("  - Interactive 2D PAE Heatmap with Domain Box Overlays and Crosshairs")
        print("  - Interactive Per-Residue pLDDT Confidence Profile Plot")
        print("  - Rigid Domain Breakdown Table & Downstream Modeling Guidance")
        print("  - Sandboxed iframe and Canvas UI Compatibility for Agent Harnesses")
        print("=" * 72)

    except Exception as err:
        print(f"Error generating dashboard: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
