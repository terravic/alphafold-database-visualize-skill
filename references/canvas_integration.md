# Canvas UI Integration Guide

## Overview

Modern agent environments (including Gemini Enterprise App, Antigravity, and other agent platforms) provide Canvas surfaces that render custom HTML, CSS, and JavaScript in an isolated iframe. This enables agent skills to generate dynamic, interactive graphical interfaces alongside standard textual synthesis.

## Rendering Architecture

The AlphaFold database visualization skill produces a self-contained HTML document containing:

1. Embedded 3D Molecular Graphics: Utilizes 3Dmol.js (WebGL) to render cartoon, surface, and stick representations of protein structures directly from embedded PDB/CIF coordinate strings.
2. Interactive PAE Matrix: Implements an HTML5 Canvas-based 2D heatmap renderer supporting interactive residue hover, crosshair inspection, domain boundary overlay boxes, and zoom controls.
3. Per-Residue pLDDT Confidence Profile: Uses responsive SVG/HTML5 vector plotting to display per-residue confidence scores colored by AlphaFold threshold bands (Very High, Confident, Low, Very Low).
4. Structural Domain Breakdown: Tabular summaries of detected rigid domains with per-domain mean pLDDT, residue spans, and intra-domain flexibility indices.

## Iframe Constraints and Compatibility

To ensure seamless execution inside sandboxed iframe containers:

- Zero External Build Step: The generated dashboard is a single, self-contained HTML file requiring no Node.js compilation, bundling, or local server.
- Script Loading: External libraries (3Dmol.js) are loaded via standard CDN links with graceful fallback messaging if network access is restricted.
- Responsive Viewport: CSS layout uses flexible box and CSS grid layouts with dynamic viewport units (vh, vw, %), adapting automatically whether viewed in a narrow side panel or a full-width Canvas workspace.
- Standalone File Portability: All structural data, pLDDT metrics, and PAE matrices are serialized directly into client-side JavaScript JSON variables within the HTML document. The file can be viewed locally in any modern browser without a web server.

## Embedding in Agent Conversations

When the agent finishes executing the analysis pipeline, it outputs the path to the generated HTML dashboard file. The agent harness detects the generated HTML artifact and mounts it into the Canvas iframe workspace, enabling immediate user interaction.
