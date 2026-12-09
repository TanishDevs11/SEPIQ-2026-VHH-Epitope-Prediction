"""Build single-linkage identity groups over the labelled corpus and report the
component-size distribution.

This script deliberately stops at the report. It writes the group ids to the
gitignored processed cache and the distribution to ``reports/``, and it prints a
verdict on whether the grouping is usable as a split. It does not re-run the
split or the baseline: whether single linkage is the right grouping is a
judgement that depends on the distribution this script measures, so the
measurement comes first and separately.

    python scripts/build_linkage_groups.py [--threshold 0.93]

Aggregate output only. No sequence is printed or written.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepiq_b import PROCESSED_DIR, REPORT_DIR, load_schema  # noqa: E402
from sepiq_b.io import LABELED_PARQUET  # noqa: E402
from sepiq_b.linkage import (  # noqa: E402
    component_size_report,
    single_linkage_components,
)

# A grouped k-fold split needs every group to fit inside a fold. With k folds a
# group larger than 1/k of the data cannot, so this is the usability line.
N_FOLDS = 5
MAX_USABLE_GIANT_FRACTION = 1.0 / N_FOLDS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.93)
    parser.add_argument(
        "--also",
        type=float,
        nargs="*",
        default=[],
        help="extra thresholds to report for comparison (no groups written)",
    )
    args = parser.parse_args()

    schema = load_schema()
    if not LABELED_PARQUET.exists():
        print(
            f"missing {LABELED_PARQUET}. Run the gates once on --data-source hf "
            "to build the processed cache.",
            file=sys.stderr,
        )
        return 2

    frame = pd.read_parquet(
        LABELED_PARQUET,
        columns=[schema.column("sequence"), schema.column("binary_label"), schema.column("cluster")],
    )
    sequences = frame[schema.column("sequence")].astype(str).to_numpy()
    labels = frame[schema.column("binary_label")].to_numpy().astype(int)
    released = frame[schema.column("cluster")].astype(str).to_numpy()
    print(f"labelled rows        {len(frame):,}")
    print(f"released clusters    {len(np.unique(released)):,}")
    print(f"class balance        {labels.mean():.4f} positive")

    payload: dict[str, object] = {
        "n_labeled_rows": int(len(frame)),
        "n_released_clusters": int(len(np.unique(released))),
        "positive_fraction": round(float(labels.mean()), 6),
        "n_folds_assumed": N_FOLDS,
        "max_usable_giant_fraction": MAX_USABLE_GIANT_FRACTION,
        "thresholds": {},
    }

    for threshold in [args.threshold, *args.also]:
        print(f"\n--- single linkage at identity >= {threshold:.2f} ---")
        start = time.time()
        result = single_linkage_components(sequences, threshold=threshold)
        elapsed = time.time() - start
        report = component_size_report(result)
        report["elapsed_seconds"] = round(elapsed, 1)
        report["pairs_examined"] = result.as_dict()["pairs_examined"]
        report["n_linking_pairs"] = result.n_edges

        print(f"  elapsed              {elapsed:.1f}s")
        print(f"  components           {report['n_components']:,}")
        print(f"  linking pairs        {result.n_edges:,}")
        print(f"  giant component      {report['giant_component_size']:,} rows "
              f"({report['giant_component_fraction'] * 100:.2f}% of the corpus)")
        print(f"  top 10 sizes         {report['top_10_sizes']}")
        print(f"  top 10 cumulative    {report['top_10_cumulative_fraction'] * 100:.2f}%")
        print(f"  singletons           {report['n_singletons']:,} "
              f"({report['singleton_fraction_of_sequences'] * 100:.2f}% of rows)")
        print(f"  median size          {report['median_size']}")
        print("  size histogram (components per bucket):")
        for bucket, count in report["size_histogram_components_per_bucket"].items():
            print(f"    {bucket:>8}  {count:,}")

        usable = report["giant_component_fraction"] <= MAX_USABLE_GIANT_FRACTION
        report["usable_as_grouped_split"] = bool(usable)
        if usable:
            print(f"  VERDICT              usable: the largest group fits inside a "
                  f"1/{N_FOLDS} fold.")
        else:
            print(f"  VERDICT              NOT usable as a {N_FOLDS}-fold grouped "
                  f"split: the largest group alone is "
                  f"{report['giant_component_fraction'] * 100:.2f}% of the corpus, "
                  f"over the {MAX_USABLE_GIANT_FRACTION * 100:.0f}% a fold can hold.")

        # class balance inside the giant component: decides whether a stratified
        # split is even definable once that component is pinned to one fold.
        giant = result.labels == 0
        if giant.any():
            report["giant_component_positive_fraction"] = round(
                float(labels[giant].mean()), 6
            )
            report["rest_positive_fraction"] = (
                round(float(labels[~giant].mean()), 6) if (~giant).any() else None
            )
            print(f"  giant pos. fraction  {report['giant_component_positive_fraction']:.4f} "
                  f"(rest: {report['rest_positive_fraction']})")

        # how much the released clustering disagrees with this one
        report["n_released_clusters_split_across_components"] = int(
            sum(
                1
                for _, group in pd.DataFrame(
                    {"released": released, "component": result.labels}
                ).groupby("released", observed=True)
                if group["component"].nunique() > 1
            )
        )
        print(f"  released clusters split across components: "
              f"{report['n_released_clusters_split_across_components']:,}")

        payload["thresholds"][f"{threshold:.2f}"] = report  # type: ignore[index]

        if threshold == args.threshold:
            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            out = PROCESSED_DIR / f"linkage_groups_{int(round(threshold * 100))}.parquet"
            pd.DataFrame(
                {
                    "row": np.arange(len(frame), dtype=np.int64),
                    "linkage_group": result.labels,
                }
            ).to_parquet(out, index=False)
            print(f"  group ids written    {out} (gitignored)")
            payload["groups_written_to"] = str(out)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "linkage_components.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {REPORT_DIR / 'linkage_components.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
