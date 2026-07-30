"""README illustration: a schematic (not a structure render) of the HER2
extracellular domain, its four subdomains, and the two known antibody
competition footprints (Trastuzumab/domain IV, Pertuzumab/domain II) plus
the still-unlocalized RabMAb signal.

Deliberately schematic, not a real structure render: no PDB coordinates
(1N8Z, 1S78) have been downloaded into this repo yet (README status board,
Phase 0A - "PDB contact-set extraction not yet done"). The domain
boundaries and footprint positions drawn here are illustrative proportions
matching the qualitative geometry described in README.md S2.1/S2.2, not
measured coordinates. Labeled as a schematic directly on the figure so it
is never mistaken for one.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "reports" / "figures" / "her2_domain_schematic.png"

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT_MUTED = "#52514e"
INK = "#1a1a1a"

DOMAINS = [
    ("Domain I\n(L1, leucine-rich)", "#dfe7f4"),
    ("Domain II\n(CR1, dimerisation arm)", "#cfe3ff"),
    ("Domain III\n(L2, leucine-rich)", "#dfe7f4"),
    ("Domain IV\n(CR2, juxtamembrane)", "#ffe3d4"),
]


def build_figure() -> Path:
    fig, ax = plt.subplots(figsize=(6.6, 8.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13.6)
    ax.axis("off")

    domain_w, domain_h, step, x0 = 3.4, 2.15, 2.3, 3.2
    y_top = 10.6  # top edge of Domain I
    domain_ys = [y_top - i * step for i in range(4)]

    for (label, color), y in zip(DOMAINS, domain_ys):
        box = FancyBboxPatch(
            (x0, y - domain_h), domain_w, domain_h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            linewidth=1.3, edgecolor=INK, facecolor=color, zorder=2,
        )
        ax.add_patch(box)
        ax.text(x0 + domain_w / 2, y - domain_h / 2, label, ha="center", va="center",
                 fontsize=9.5, color=INK, zorder=3)

    # membrane, directly under Domain IV
    membrane_y = domain_ys[-1] - domain_h - 0.55
    ax.plot([x0 + 0.15, x0 + domain_w - 0.15], [membrane_y, membrane_y],
            color="#c9a24b", linewidth=11, solid_capstyle="round", zorder=1)
    ax.text(x0 + domain_w / 2, membrane_y - 0.42, "plasma membrane",
            ha="center", fontsize=8, color=TEXT_MUTED)
    ax.plot([x0 + 0.4, x0 + domain_w - 0.4], [domain_ys[-1] - domain_h - 0.05] * 2,
            color=INK, linewidth=1.2, zorder=1)

    # Pertuzumab -> Domain II
    pert_y = domain_ys[1] - domain_h / 2
    ax.annotate(
        "Pertuzumab\n(PDB 1S78)",
        xy=(x0, pert_y), xytext=(x0 - 2.75, pert_y + 0.3),
        fontsize=9.5, color=BLUE, ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.7, shrinkA=2, shrinkB=6),
    )

    # Trastuzumab -> Domain IV
    tras_y = domain_ys[3] - domain_h / 2
    ax.annotate(
        "Trastuzumab\n(PDB 1N8Z)",
        xy=(x0 + domain_w, tras_y), xytext=(x0 + domain_w + 2.75, tras_y),
        fontsize=9.5, color=ORANGE, ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.7, shrinkA=2, shrinkB=6),
    )

    # RabMAb badge, well above Domain I with clear headroom below the title
    rab_x, rab_y = x0 + domain_w / 2, y_top + 1.85
    ax.add_patch(Ellipse((rab_x, rab_y), 4.0, 1.0, facecolor="#e8f7f0",
                          edgecolor=AQUA, linewidth=1.3, linestyle="--", zorder=3))
    ax.text(rab_x, rab_y, "RabMAb: epitope unlocalized\n(no known co-structure)",
            ha="center", va="center", fontsize=8.6, color="#0e7a52", zorder=4)
    ax.annotate("", xy=(rab_x, y_top + 0.08), xytext=(rab_x, rab_y - 0.55),
                arrowprops=dict(arrowstyle="-|>", color=AQUA, lw=1.5, linestyle="--"))

    ax.set_title(
        "HER2 extracellular domain: known antibody competition footprints",
        fontsize=12, color=INK, pad=18,
    )

    fig.text(
        0.5, 0.015,
        "Schematic only — illustrative domain layout and footprint positions, not a structure render\n"
        "(no PDB coordinates loaded into this repo yet). See README.md S2.2 and docs/biology_notes.md.",
        ha="center", va="bottom", fontsize=7.8, color=TEXT_MUTED, style="italic",
    )

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=170, facecolor="white")
    plt.close(fig)
    return OUT_PATH


if __name__ == "__main__":
    print(f"Wrote {build_figure()}")
