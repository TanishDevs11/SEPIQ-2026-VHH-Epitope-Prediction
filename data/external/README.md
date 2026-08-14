# data/external/ — Phase 7 feasibility audit inputs

Gitignored (see repo `.gitignore`: bare `data/external/` is not covered by the
existing `data/raw|interim|processed/` ignores, but everything here is a
regenerable external download — do not hand-edit).

## sabdab_nano_summary.csv

Source: SAbDab2 (the Oxford Protein Informatics Group's structural antibody
database, relaunched 2026), single-domain heavy-chain (nanobody) summary
export.

- Endpoint: `https://sabdab2.opig.stats.ox.ac.uk/api/download/all-sd-h-summary`
  (redirects to `https://sabdab.opig.stats.ox.ac.uk/...`, the live host).
  Old static download URL (`opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/summary/all/`)
  now serves the SAbDab2 SPA shell, not data — the working endpoint was
  recovered by pulling the SPA's JS bundle and grepping it for `/api/download/`
  routes (`all-sd-h-summary` = single-domain heavy = nanobody-only).
- Fetched: 2026-08-14. Server `last-modified: Thu, 06 Aug 2026` — this week's
  snapshot, so it is current, not stale.
- License: CC-BY 4.0 (confirmed in the SAbDab2 web app footer). Local storage
  and analysis is permitted; this file is gitignored anyway because it's a
  regenerable download, not because of a license restriction.
- Grain: one row per Hchain *instance* (chain copy within a PDB entry), not
  one row per PDB entry. 4508 rows, 2391 distinct PDB codes as of fetch time.
  `type` is `SD-H` for all rows (single-domain heavy / VHH) by construction
  of the endpoint. `antigen_chain` is NA for VHH-only (no antigen) entries.
- Re-derive with:
  ```
  curl -sSL "https://sabdab2.opig.stats.ox.ac.uk/api/download/all-sd-h-summary" \
    -o data/external/sabdab_nano_summary.csv
  ```
