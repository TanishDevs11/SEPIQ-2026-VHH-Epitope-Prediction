"""Phase 15E Task 1: HER2 residue contact graph.

Built from the HER2 structure Composite Prior v1 itself was built from -
1N8Z chain C (the trastuzumab co-crystal's HER2 ECD), already cached in
`data/reference/pdb/`. Nothing is re-fetched.

Numbering: nodes are P04626 FULL-LENGTH residue ids, obtained by applying
`src.priors.PDB_AUTHOR_TO_P04626_OFFSET` (+22, G2b-verified) to 1N8Z's
mature author numbering and intersecting with
`src.her2_numbering.get_residue_ids()`. Both of those modules are READ,
never modified.

Two edge definitions:
  - `ca8`   (primary):  CA-CA distance < 8 A
  - `heavy5` (robustness): any heavy-atom pair < 5 A

Sequence-adjacent residues are NOT special-cased - they appear as edges
only because they are genuinely close in 3-D, which they always are.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.her2_numbering import get_residue_ids  # noqa: E402  (read-only)
from src.priors import PDB_AUTHOR_TO_P04626_OFFSET, load_structure  # noqa: E402  (read-only)

OUT_DIR = Path(__file__).resolve().parent
GRAPH_PATH = OUT_DIR / "her2_contact_graph.pkl"

PDB_ID = "1N8Z"
HER2_CHAIN = "C"
CA_CUTOFF = 8.0
HEAVY_CUTOFF = 5.0


def her2_chain():
    structure = load_structure(PDB_ID)
    return structure[0][HER2_CHAIN]


def residue_geometry(chain):
    """Return (full_length_ids, ca_coords, heavy_atom_coords_per_residue).

    Only standard, CA-resolved residues whose remapped full-length id is in
    the officially scored residue set survive.
    """
    scored = set(get_residue_ids())
    ids, ca, heavy = [], [], []
    for residue in chain:
        if residue.id[0] != " " or "CA" not in residue:
            continue
        full_id = residue.id[1] + PDB_AUTHOR_TO_P04626_OFFSET
        if full_id not in scored:
            continue
        ids.append(full_id)
        ca.append(residue["CA"].get_coord())
        heavy.append(np.array([a.get_coord() for a in residue if a.element != "H"]))
    return ids, np.array(ca, dtype=float), heavy


def build_ca_graph(ids, ca_coords, cutoff: float = CA_CUTOFF) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(ids)
    tree = cKDTree(ca_coords)
    for i, j in tree.query_pairs(r=cutoff):
        g.add_edge(ids[i], ids[j], d=float(np.linalg.norm(ca_coords[i] - ca_coords[j])))
    return g


def build_heavy_graph(ids, heavy_coords, cutoff: float = HEAVY_CUTOFF) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(ids)
    all_atoms = np.vstack(heavy_coords)
    owner = np.concatenate([np.full(len(h), k) for k, h in enumerate(heavy_coords)])
    tree = cKDTree(all_atoms)
    for a, b in tree.query_pairs(r=cutoff):
        i, j = owner[a], owner[b]
        if i != j:
            g.add_edge(ids[i], ids[j])
    return g


def describe(g: nx.Graph, name: str) -> dict:
    degrees = np.array([d for _, d in g.degree()])
    comps = sorted((len(c) for c in nx.connected_components(g)), reverse=True)
    return {
        "graph": name,
        "n_nodes": g.number_of_nodes(),
        "n_edges": g.number_of_edges(),
        "n_components": len(comps),
        "largest_component": comps[0],
        "component_sizes": comps,
        "degree_min": int(degrees.min()),
        "degree_max": int(degrees.max()),
        "degree_mean": float(degrees.mean()),
        "degree_median": float(np.median(degrees)),
        "n_isolated": int((degrees == 0).sum()),
        "density": nx.density(g),
    }


def main() -> int:
    chain = her2_chain()
    ids, ca_coords, heavy_coords = residue_geometry(chain)

    ca8 = build_ca_graph(ids, ca_coords)
    heavy5 = build_heavy_graph(ids, heavy_coords)

    payload = {
        "source": {"pdb_id": PDB_ID, "chain": HER2_CHAIN, "numbering": "P04626_full_length",
                   "offset_applied": PDB_AUTHOR_TO_P04626_OFFSET},
        "node_ids": ids,
        "ca_coords": ca_coords,
        "graphs": {"ca8": ca8, "heavy5": heavy5},
        "cutoffs": {"ca8": CA_CUTOFF, "heavy5": HEAVY_CUTOFF},
    }
    with GRAPH_PATH.open("wb") as fh:
        pickle.dump(payload, fh)

    stats = [describe(ca8, "ca8"), describe(heavy5, "heavy5")]
    print(f"source: {PDB_ID} chain {HER2_CHAIN}, +{PDB_AUTHOR_TO_P04626_OFFSET} -> P04626 full-length")
    print(f"nodes kept: {len(ids)} (full-length id range {min(ids)}-{max(ids)})")
    for s in stats:
        print()
        print(f"[{s['graph']}] nodes={s['n_nodes']} edges={s['n_edges']} density={s['density']:.4f}")
        print(f"  components={s['n_components']} (largest {s['largest_component']}, sizes {s['component_sizes'][:8]})")
        print(f"  degree: min={s['degree_min']} median={s['degree_median']:.1f} "
              f"mean={s['degree_mean']:.2f} max={s['degree_max']} isolated={s['n_isolated']}")

    # degree histogram for the report
    for s, g in zip(stats, (ca8, heavy5)):
        degs = np.array([d for _, d in g.degree()])
        hist, edges = np.histogram(degs, bins=range(0, degs.max() + 3, 2))
        print(f"\n[{s['graph']}] degree histogram (bin width 2):")
        print("  " + " ".join(f"{int(e)}:{int(h)}" for e, h in zip(edges[:-1], hist) if h))

    import json
    (OUT_DIR / "task1_graph_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nwrote {GRAPH_PATH.name}, task1_graph_stats.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
