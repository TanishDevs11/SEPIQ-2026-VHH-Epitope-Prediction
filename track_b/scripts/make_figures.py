"""Render the Track B README figures from committed reports. Nothing is re-run.

    python scripts/make_figures.py            # write docs/figures/*.svg
    python scripts/make_figures.py --check    # exit 1 if a committed SVG is stale

Inputs, all aggregate and already in git:

* ``reports/split_comparison.md`` -- the two-split AUPRC table. The run behind
  the ``released_cluster`` column was never committed as JSON, so the generated
  Markdown table is the only committed record of it. The ``linkage`` column is
  cross-checked against ``reports/cv_metrics.json``, and any disagreement is an
  error rather than a figure.
* ``reports/esm2_results.json`` -- paired deltas and adjusted intervals.

The SVG is written by hand rather than by matplotlib so the output is small,
diffable, and byte-identical on every run. Backgrounds are transparent and
every colour clears 3:1 contrast on both GitHub themes (#ffffff, #0d1117).
Series differ by fill pattern or marker shape as well as by colour.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

TRACK_B_ROOT = Path(__file__).resolve().parents[1]
REPORTS = TRACK_B_ROOT / "reports"
FIGURES = TRACK_B_ROOT / "docs" / "figures"

BLUE = "#3987e5"
ORANGE = "#d95926"
INK = "#747c85"  # mid grey: about 4.2:1 on white and 4.5:1 on GitHub dark
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MINUS = "\u2212"

MODELS = (
    ("majority", "majority"),
    ("length_only", "length_only"),
    ("logistic_aac", "logistic_aac"),
    ("lightgbm", "lightgbm"),
    ("1-NN lookup (no fitting)", "1-NN lookup"),
)


class SourceError(RuntimeError):
    """The committed reports are missing a value or disagree with each other."""


def signed(value: float, places: int) -> str:
    return f"{'+' if value >= 0 else MINUS}{abs(value):.{places}f}"


def text(x: float, y: float, body: str, *, size: int = 14, anchor: str = "start", weight: int = 400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'text-anchor="{anchor}">{escape(body)}</text>'
    )


def line(x1: float, y1: float, x2: float, y2: float, *, width: float = 1, extra: str = "") -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{INK}" stroke-width="{width}"{extra}/>'
    )


def document(width: int, height: int, title: str, desc: str, body: list[str]) -> str:
    head = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-labelledby="t d" '
        f'font-family="{FONT}" fill="{INK}">',
        f'<title id="t">{escape(title)}</title>',
        f'<desc id="d">{escape(desc)}</desc>',
    ]
    return "\n".join(head + body + ["</svg>"]) + "\n"


# -- figure 1: the same models on two splits --------------------------------


def load_split_auprc() -> dict[str, tuple[float, float, str]]:
    """Model -> (released_cluster, linkage, change as printed in the report)."""
    markdown = (REPORTS / "split_comparison.md").read_text(encoding="utf-8")
    section = re.search(r"^### AUPRC\n(.*?)(?=^#|\Z)", markdown, re.MULTILINE | re.DOTALL)
    if section is None:
        raise SourceError("split_comparison.md has no AUPRC section")
    rows: dict[str, tuple[float, float, str]] = {}
    for raw in section.group(1).splitlines():
        cells = [c.strip().strip("*") for c in raw.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"\d\.\d{4}", cells[1]):
            rows[cells[0]] = (float(cells[1]), float(cells[2]), cells[3])
    missing = [name for name, _ in MODELS if name not in rows]
    if missing:
        raise SourceError(f"split_comparison.md AUPRC table lacks {missing}")

    cv = json.loads((REPORTS / "cv_metrics.json").read_text(encoding="utf-8"))
    if cv["grouping"] != "linkage" or cv["data_tag"] != "REAL":
        raise SourceError("cv_metrics.json is not the real-data linkage run")
    for name, _ in MODELS:
        if name.startswith("1-NN"):
            recorded = cv["nearest_neighbour_reference"]["auprc"]
        else:
            recorded = cv["models"][name]["overall"]["auprc"]
        if f"{recorded:.4f}" != f"{rows[name][1]:.4f}":
            raise SourceError(f"{name}: split_comparison.md and cv_metrics.json disagree")
    return rows


def split_comparison_svg() -> str:
    rows = load_split_auprc()
    floor = rows["majority"][1]
    width, height = 860, 452
    left, right, top, step, bar = 150, 690, 92, 62, 20
    bottom = top + step * len(MODELS)

    def x(value: float) -> float:
        return left + value * (right - left)

    out = [
        "<defs>",
        '<pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">',
        f'<line x1="0" y1="0" x2="0" y2="7" stroke="{ORANGE}" stroke-width="3"/>',
        "</pattern>",
        "</defs>",
        text(left, 24, "Pooled out-of-fold AUPRC, same models and features, two fold groupings", size=16, weight=600),
        f'<rect x="{left}" y="40" width="24" height="14" fill="url(#hatch)" stroke="{ORANGE}" stroke-width="1.5"/>',
        text(left + 32, 52, "released_cluster (leaky)"),
        f'<rect x="{left + 230}" y="40" width="24" height="14" fill="{BLUE}"/>',
        text(left + 262, 52, "linkage (leak-free)"),
        text(850, 82, "change", anchor="end", weight=600),
    ]
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        out.append(line(x(tick), top - 4, x(tick), bottom, extra=' stroke-opacity="0.25"'))
        out.append(text(x(tick), bottom + 20, f"{tick:.1f}", size=13, anchor="middle"))
    for i, (name, label) in enumerate(MODELS):
        leaky, clean, change = rows[name]
        y = top + i * step + 8
        bold = 600 if name == "lightgbm" or name.startswith("1-NN") else 400
        out.append(text(left - 12, y + bar + 6, label, anchor="end", weight=bold))
        out.append(
            f'<rect x="{left}" y="{y}" width="{x(leaky) - left:.1f}" height="{bar}" '
            f'fill="url(#hatch)" stroke="{ORANGE}" stroke-width="1.5"/>'
        )
        out.append(
            f'<rect x="{left}" y="{y + bar + 3}" width="{x(clean) - left:.1f}" height="{bar}" fill="{BLUE}"/>'
        )
        out.append(text(max(x(leaky), x(floor)) + 8, y + 15, f"{leaky:.4f}", size=13, weight=bold))
        out.append(text(max(x(clean), x(floor)) + 8, y + bar + 18, f"{clean:.4f}", size=13, weight=bold))
        out.append(text(850, y + bar + 6, change, anchor="end", weight=bold))
    out.append(line(x(floor), top - 4, x(floor), bottom + 4, width=2, extra=' stroke-dasharray="6 4"'))
    out.append(text(x(floor), bottom + 44, f"prevalence floor {floor:.4f}", anchor="middle", weight=600))
    return document(
        width,
        height,
        "1-NN lookup collapses on the leak-free split while LightGBM holds",
        f"AUPRC from released_cluster to linkage: 1-NN lookup {rows[MODELS[4][0]][0]:.4f} to "
        f"{rows[MODELS[4][0]][1]:.4f}; LightGBM {rows['lightgbm'][0]:.4f} to {rows['lightgbm'][1]:.4f}; "
        f"prevalence floor {floor:.4f}.",
        out,
    )


# -- figure 2: ESM-2 variants against the baseline --------------------------

VARIANT_LABELS = {
    "E1": "ESM-2 alone, logistic",
    "E2": "ESM-2 alone, LightGBM",
    "E3": "handcrafted + ESM-2",
    "E4": "rank-average with E1",
}


def esm2_variants_svg() -> str:
    data = json.loads((REPORTS / "esm2_results.json").read_text(encoding="utf-8"))
    if data["data_tag"] != "REAL" or set(data["variants"]) != set(VARIANT_LABELS):
        raise SourceError("esm2_results.json is not the four-variant real-data run")
    level = data["registered"]["paired_ci_level"]
    threshold = data["registered"]["min_delta_auprc"]
    width, height = 860, 372
    left, right, top, step = 205, 640, 100, 50
    low, high = -0.25, 0.05
    bottom = top + step * len(VARIANT_LABELS)

    def x(value: float) -> float:
        return left + (value - low) / (high - low) * (right - left)

    out = [
        text(20, 24, f"Change in AUPRC against the handcrafted baseline, paired {level * 100:.2f}% CI", size=16, weight=600),
        f'<rect x="21" y="41" width="12" height="12" fill="{ORANGE}"/>',
        text(42, 52, "interval excludes zero (worse)"),
        f'<circle cx="287" cy="47" r="6" fill="none" stroke="{BLUE}" stroke-width="3"/>',
        text(302, 52, "interval spans zero (indistinguishable)"),
    ]
    for tick in (-0.25, -0.20, -0.15, -0.10, -0.05, 0.05):
        out.append(line(x(tick), top - 8, x(tick), bottom, extra=' stroke-opacity="0.25"'))
    for tick in (-0.20, -0.10, 0.0):
        out.append(text(x(tick), bottom + 20, "0" if tick == 0 else signed(tick, 2), size=13, anchor="middle"))
    out.append(line(x(0), top - 8, x(0), bottom + 4, width=2.5))
    out.append(text(x(0), top - 14, "baseline", size=13, anchor="middle", weight=600))
    out.append(line(x(threshold), top - 8, x(threshold), bottom + 36, width=1.5, extra=' stroke-dasharray="2 4"'))
    out.append(
        text(x(threshold), bottom + 54, f"registered minimum gain {signed(threshold, 3)}", size=13, anchor="middle")
    )
    for i, (key, label) in enumerate(VARIANT_LABELS.items()):
        paired = data["variants"][key]["paired_delta_auprc"]
        if paired["level"] != level:
            raise SourceError(f"{key}: interval level differs from the registered one")
        delta, lo, hi = paired["delta"], paired["ci_low"], paired["ci_high"]
        y = top + i * step + step / 2 - 4
        colour = ORANGE if paired["excludes_zero"] else BLUE
        out.append(text(20, y + 5, key, weight=600))
        out.append(text(48, y + 5, label))
        out.append(
            f'<path d="M{x(lo):.1f} {y - 6:.1f}v12M{x(lo):.1f} {y:.1f}H{x(hi):.1f}M{x(hi):.1f} {y - 6:.1f}v12" '
            f'fill="none" stroke="{colour}" stroke-width="2"/>'
        )
        if paired["excludes_zero"]:
            out.append(f'<rect x="{x(delta) - 6:.1f}" y="{y - 6:.1f}" width="12" height="12" fill="{colour}"/>')
        else:
            out.append(f'<circle cx="{x(delta):.1f}" cy="{y:.1f}" r="6" fill="none" stroke="{colour}" stroke-width="3"/>')
        out.append(
            text(850, y + 5, f"{signed(delta, 4)}  [{signed(lo, 4)}, {signed(hi, 4)}]", size=13, anchor="end")
        )
    spans = [k for k in VARIANT_LABELS if not data["variants"][k]["paired_delta_auprc"]["excludes_zero"]]
    return document(
        width,
        height,
        "No frozen ESM-2 variant beats the handcrafted baseline",
        f"Paired {level * 100:.2f}% intervals span zero for {' and '.join(spans)}; the others lie wholly below zero.",
        out,
    )


FIGURE_BUILDERS = {
    "split_comparison.svg": split_comparison_svg,
    "esm2_variants.svg": esm2_variants_svg,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed files; write nothing")
    args = parser.parse_args()
    stale = []
    for name, build in FIGURE_BUILDERS.items():
        payload = build().encode("utf-8")
        target = FIGURES / name
        if args.check:
            if not target.is_file() or target.read_bytes() != payload:
                stale.append(name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        print(f"wrote {target.relative_to(TRACK_B_ROOT).as_posix()} ({len(payload):,} bytes)")
    if stale:
        print(f"stale: {', '.join(stale)}; run python scripts/make_figures.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
