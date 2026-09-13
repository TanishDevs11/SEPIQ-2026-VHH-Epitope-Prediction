"""Build all 5 official-format Track A submission variants (15 files total).

Writes `submissions/track_a/<variant>/prediction_ONUxx.csv` for each of the
5 variants x 3 real blind targets (ONU11/13/23), using only already-built,
already-checked routes (`src/chain_a_predictions.py` for chain A,
`src/paratope.py` for chain B - identical across all 5 variants, since the
paratope task doesn't depend on HER2-side hedge routing). No training, no
fitting, no retuning - see `reports/submission_build/task3_variants.md` for
the per-variant construction and rationale.
"""

from __future__ import annotations

from src import chain_a_predictions as chain_a
from src import paratope
from src import submission_format as fmt

VARIANTS = [
    "v1_deployed",
    "v2_evidence_corrected",
    "v3_phase8b_routing",
    "v4_fully_sharp",
    "v5_fusion",
]


def main() -> None:
    chain_b_by_target = {target_id: paratope.paratope_scores(target_id) for target_id in fmt.TEMPLATE_TARGETS}

    for variant in VARIANTS:
        for target_id in fmt.TEMPLATE_TARGETS:
            chain_a_scores = chain_a.build_variant_chain_a(variant, target_id)
            filled = fmt.fill_template(target_id, chain_a_scores, chain_b_by_target[target_id])
            out_path = fmt.out_path_for(variant, target_id)
            fmt.write_submission(target_id, filled, out_path)
            print(f"wrote {out_path} ({len(filled)} rows)")


if __name__ == "__main__":
    main()
