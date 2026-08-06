"""
Phase 1 EDA: distributional analysis.

Computes aggregate-only statistics (no raw sequences, no identifiers, no raw
rows) for sequence composition, length, read depth, IE-score distributions,
and label balance from data/raw/AVIDa-hHER2.csv. Writes JSON/CSV aggregates
and figures to reports/eda/. Read-only against data/raw/.

All heavy lifting uses polars lazy scan_csv with explicit column projection
and, where possible, streaming group-by aggregation rather than materializing
full 1.84M-row frames, to stay within a constrained-memory environment.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats as sstats
from scipy.signal import find_peaks

DATA_PATH = Path("data/raw/AVIDa-hHER2.csv")
OUT_DIR = Path("reports/eda")
FIG_DIR = OUT_DIR / "figures"

CANONICAL_AA = "ACDEFGHIKLMNPQRSTVWY"

TRAS_COLS = [
    "Marin-Her2_Trastuzumab_C1_37C-1st-B",
    "Marin-Her2_Trastuzumab_C1_4C-1st-B",
    "Marin-Her2_Trastuzumab_C2_37C-1st-B",
    "Marin-Her2_Trastuzumab_C2_4C-1st-B",
    "Marin-Her2_Trastuzumab_C3_37C-1st-B",
    "Marin-Her2_Trastuzumab_C3_4C-1st-B",
]
PERT_COLS = [
    "Marin-Her2_Pertuzumab_C3_37C-1st-B",
    "Marin-Her2_Pertuzumab_C3_4C-1st-B",
]
RAB_COLS = [
    "Marin-Her2_RabMAb_C3_37C-1st-B",
    "Marin-Her2_RabMAb_C3_4C-1st-B",
]
COMPETITION_COLS = TRAS_COLS + PERT_COLS + RAB_COLS

HER2_BASELINE_COLS = [
    "Marin-Her2_37C-1st-B",
    "Marin-Her2_C1_37C-2nd-B",
    "Marin-Her2_C1_37C-2nd-C",
    "Marin-Her2_C2_37C-2nd-B",
    "Marin-Her2_C2_37C-2nd-C",
]
CONTROL_COLS = [
    "Marin-NC1_37C-1st-B",
    "Marin-NC2_37C-1st-B",
    "Marin-NC2_4C-1st-B",
    "Marin-NC3_C1_37C-2nd-B",
    "Marin-NC3_C1_37C-2nd-C",
    "Marin-NC3_C2_37C-2nd-B",
    "Marin-NC3_C2_37C-2nd-C",
    "Marin-Comparator_C1_37C-2nd-B",
    "Marin-Comparator_C1_37C-2nd-C",
    "Marin-Comparator_C2_37C-2nd-B",
    "Marin-Comparator_C2_37C-2nd-C",
]
ALL_26_COLS = CONTROL_COLS + HER2_BASELINE_COLS + COMPETITION_COLS
assert len(ALL_26_COLS) == 26, len(ALL_26_COLS)
AGG_COLS = ["background_IE_score", "target_IE_score"]

COL_CATEGORY = {}
for c in CONTROL_COLS:
    COL_CATEGORY[c] = "control"
for c in HER2_BASELINE_COLS:
    COL_CATEGORY[c] = "HER2 (unblocked baseline)"
for c in TRAS_COLS:
    COL_CATEGORY[c] = "Trastuzumab"
for c in PERT_COLS:
    COL_CATEGORY[c] = "Pertuzumab"
for c in RAB_COLS:
    COL_CATEGORY[c] = "RabMAb"
COL_CATEGORY["background_IE_score"] = "control (aggregate)"
COL_CATEGORY["target_IE_score"] = "HER2 (aggregate, all target conditions)"


def _shannon_entropy_bits(counts: dict[str, int]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    h = 0.0
    for n in counts.values():
        if n == 0:
            continue
        p = n / total
        h -= p * math.log2(p)
    return h


def _scan(cols: list[str]) -> pl.LazyFrame:
    """Lazily scan the raw CSV, projected to only the requested columns."""
    return pl.scan_csv(DATA_PATH).select(cols)


def _group_label_expr() -> pl.Expr:
    return (
        pl.when(pl.col("binary_label") == 1.0)
        .then(pl.lit("binder"))
        .when(pl.col("binary_label") == 0.0)
        .then(pl.lit("non_binder"))
        .otherwise(pl.lit("unlabeled"))
        .alias("group")
    )


# ---------------------------------------------------------------------------
# Task 1: sequence composition
# ---------------------------------------------------------------------------
def task1_sequence_composition() -> dict[str, Any]:
    print("== Task 1: sequence composition ==")
    lf = _scan(["sequence", "binary_label"])
    lf = lf.with_columns(_group_label_expr())

    count_exprs = [
        pl.col("sequence").str.count_matches(letter).sum().alias(f"count_{letter}")
        for letter in CANONICAL_AA
    ]
    length_expr = pl.col("sequence").str.len_chars().sum().alias("total_length_chars")
    n_expr = pl.len().alias("n_sequences")

    by_group = (
        lf.group_by("group")
        .agg(count_exprs + [length_expr, n_expr])
        .collect(engine="streaming")
    )
    overall = (
        _scan(["sequence"])
        .select(count_exprs + [length_expr, n_expr])
        .collect(engine="streaming")
    )

    # non-canonical residue check (invalid = doesn't fullmatch canonical alphabet)
    invalid_pattern = rf"^[{CANONICAL_AA}]+$"
    invalid_count = (
        _scan(["sequence"])
        .select(
            (~pl.col("sequence").str.contains(invalid_pattern)).sum().alias("n_invalid")
        )
        .collect(engine="streaming")["n_invalid"][0]
    )
    invalid_chars_found: list[str] = []
    invalid_examples_n = 0
    if invalid_count and invalid_count > 0:
        bad = (
            _scan(["sequence"])
            .filter(~pl.col("sequence").str.contains(invalid_pattern))
            .collect(engine="streaming")["sequence"]
        )
        invalid_examples_n = len(bad)
        chars: set[str] = set()
        for s in bad:
            for ch in str(s).upper():
                if ch not in CANONICAL_AA:
                    chars.add(ch)
        invalid_chars_found = sorted(chars)

    result: dict[str, Any] = {"groups": {}, "overall": {}, "invalid": {}}

    def _pack(row: dict[str, Any]) -> dict[str, Any]:
        counts = {letter: int(row[f"count_{letter}"]) for letter in CANONICAL_AA}
        n_seq = int(row["n_sequences"])
        total_len = int(row["total_length_chars"])
        freqs = {k: (v / total_len if total_len else 0.0) for k, v in counts.items()}
        entropy = _shannon_entropy_bits(counts)
        return {
            "n_sequences": n_seq,
            "total_residues": total_len,
            "counts": counts,
            "frequencies": freqs,
            "shannon_entropy_bits": entropy,
            "max_possible_entropy_bits": math.log2(len(CANONICAL_AA)),
        }

    for row in by_group.iter_rows(named=True):
        result["groups"][row["group"]] = _pack(row)
    result["overall"] = _pack(overall.row(0, named=True))
    result["invalid"] = {
        "n_invalid_sequences": int(invalid_count) if invalid_count else 0,
        "n_invalid_examples_collected": invalid_examples_n,
        "invalid_characters_found": invalid_chars_found,
    }

    # N/C-terminal fixed-offset positional entropy proxy (not a real MSA;
    # explicitly a caveat carried into the report).
    n_term_positions = list(range(0, 15))
    c_term_positions = list(range(-15, 0))
    pos_exprs = []
    pos_names = []
    for i in n_term_positions:
        name = f"nterm_{i}"
        pos_exprs.append(pl.col("sequence").str.slice(i, 1).alias(name))
        pos_names.append(("N", i, name))
    for i in c_term_positions:
        name = f"cterm_{i}"
        pos_exprs.append(pl.col("sequence").str.slice(i, 1).alias(name))
        pos_names.append(("C", i, name))

    pos_df = (
        _scan(["sequence"])
        .select(pos_exprs)
        .collect(engine="streaming")
    )
    positional_entropy = []
    for terminus, offset, name in pos_names:
        vc = pos_df[name].value_counts()
        counts = {
            str(r[name]): int(r["count"])
            for r in vc.iter_rows(named=True)
            if r[name] is not None and str(r[name]) in CANONICAL_AA
        }
        positional_entropy.append(
            {
                "terminus": terminus,
                "offset": offset,
                "shannon_entropy_bits": _shannon_entropy_bits(counts),
                "n_observed": sum(counts.values()),
                "modal_residue": max(counts, key=counts.get) if counts else None,
                "modal_frequency": (
                    max(counts.values()) / sum(counts.values()) if counts else 0.0
                ),
            }
        )
    result["positional_entropy_termini_proxy"] = positional_entropy

    del pos_df
    gc.collect()

    with open(OUT_DIR / "task1_sequence_composition.json", "w") as f:
        json.dump(result, f, indent=2)

    # figure: overall AA frequency bar chart, all vs binder vs non_binder vs unlabeled
    fig_composition_bar(result)

    print(
        f"  n_sequences overall={result['overall']['n_sequences']}, "
        f"invalid={result['invalid']['n_invalid_sequences']}"
    )
    return result


def fig_composition_bar(result: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    groups = ["overall", "binder", "non_binder", "unlabeled"]
    labels_map = {
        "overall": result["overall"],
        "binder": result["groups"].get("binder"),
        "non_binder": result["groups"].get("non_binder"),
        "unlabeled": result["groups"].get("unlabeled"),
    }
    x = np.arange(len(CANONICAL_AA))
    width = 0.2
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, g in enumerate(groups):
        data = labels_map[g]
        if data is None:
            continue
        freqs = [data["frequencies"][letter] for letter in CANONICAL_AA]
        ax.bar(x + (i - 1.5) * width, freqs, width, label=g)
    ax.set_xticks(x)
    ax.set_xticklabels(list(CANONICAL_AA))
    ax.set_xlabel("Amino acid")
    ax.set_ylabel("Frequency")
    ax.set_title("Overall amino-acid composition: corpus vs. binder vs. non-binder vs. unlabeled")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "aa_composition_by_group.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Task 2: length analysis
# ---------------------------------------------------------------------------
FUSION_MOTIFS = {
    "his_tag_6x": "HHHHHH",
    "flag_tag": "DYKDDDDK",
    "myc_tag": "EQKLISEEDL",
    "ha_tag": "YPYDVPDYA",
    "gs_linker_10": "GGGGSGGGGS",
    "gs_linker_5": "GGGGS",
}


def task2_length_analysis() -> dict[str, Any]:
    print("== Task 2: length analysis ==")
    lengths = (
        _scan(["sequence"])
        .select(pl.col("sequence").str.len_chars().alias("length"))
        .collect(engine="streaming")["length"]
        .to_numpy()
    )
    n = len(lengths)
    percentiles = [1, 5, 25, 50, 75, 95, 99]
    pct_values = {f"p{p}": float(np.percentile(lengths, p)) for p in percentiles}

    result: dict[str, Any] = {
        "n_sequences": int(n),
        "min": int(lengths.min()),
        "max": int(lengths.max()),
        "mean": float(lengths.mean()),
        "median": float(np.median(lengths)),
        "std": float(lengths.std(ddof=1)),
        "percentiles": pct_values,
    }

    # tails
    near_min_threshold = 105
    near_max_threshold = 195
    n_near_min = int((lengths <= near_min_threshold).sum())
    n_near_max = int((lengths >= near_max_threshold).sum())
    n_exact_100 = int((lengths == 100).sum())
    n_exact_199 = int((lengths == 199).sum())
    result["tails"] = {
        "near_min_threshold": near_min_threshold,
        "n_le_near_min_threshold": n_near_min,
        "pct_le_near_min_threshold": 100.0 * n_near_min / n,
        "near_max_threshold": near_max_threshold,
        "n_ge_near_max_threshold": n_near_max,
        "pct_ge_near_max_threshold": 100.0 * n_near_max / n,
        "n_exact_100": n_exact_100,
        "n_exact_199": n_exact_199,
    }

    # canonical VHH window comparison
    vhh_lo, vhh_hi = 120, 130
    n_outside_canonical = int(((lengths < vhh_lo) | (lengths > vhh_hi)).sum())
    result["canonical_window"] = {
        "lo": vhh_lo,
        "hi": vhh_hi,
        "n_inside": int(n - n_outside_canonical),
        "pct_inside": 100.0 * (n - n_outside_canonical) / n,
        "n_outside": n_outside_canonical,
        "pct_outside": 100.0 * n_outside_canonical / n,
    }

    # inspect longest sequences' content -- aggregate characterization only,
    # no raw sequence text persisted to any committed file.
    long_cutoff = 190
    long_lf = (
        _scan(["sequence", "label", "binary_label"])
        .with_columns(pl.col("sequence").str.len_chars().alias("length"))
        .filter(pl.col("length") >= long_cutoff)
    )
    long_df = long_lf.collect(engine="streaming")
    n_long = len(long_df)

    motif_hits = {name: 0 for name in FUSION_MOTIFS}
    cys_counts = []
    label_counts: dict[str, int] = {}
    for row in long_df.iter_rows(named=True):
        seq = row["sequence"]
        cys_counts.append(seq.count("C"))
        lbl = row["label"]
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
        for name, motif in FUSION_MOTIFS.items():
            if motif in seq:
                motif_hits[name] += 1

    any_motif_rows = 0
    if n_long:
        for row in long_df.iter_rows(named=True):
            seq = row["sequence"]
            if any(motif in seq for motif in FUSION_MOTIFS.values()):
                any_motif_rows += 1

    result["long_tail_characterization"] = {
        "cutoff": long_cutoff,
        "n_sequences": n_long,
        "label_breakdown": label_counts,
        "cysteine_count_mean": float(np.mean(cys_counts)) if cys_counts else None,
        "cysteine_count_median": float(np.median(cys_counts)) if cys_counts else None,
        "cysteine_count_typical_vhh": 4,
        "fusion_or_tag_motif_hits": motif_hits,
        "n_with_any_fusion_or_tag_motif": any_motif_rows,
        "pct_with_any_fusion_or_tag_motif": (100.0 * any_motif_rows / n_long) if n_long else 0.0,
    }

    del long_df, long_lf
    gc.collect()

    with open(OUT_DIR / "task2_length_analysis.json", "w") as f:
        json.dump(result, f, indent=2)

    fig_length_histogram(lengths, result)

    print(f"  n={n}, min={result['min']}, max={result['max']}, median={result['median']}")
    return result


def fig_length_histogram(lengths: np.ndarray, result: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(lengths, bins=100, color="#4c72b0", edgecolor="none")
    axes[0].axvline(120, color="green", linestyle="--", label="canonical VHH 120-130 aa")
    axes[0].axvline(130, color="green", linestyle="--")
    axes[0].set_xlabel("Sequence length (aa)")
    axes[0].set_ylabel("Count")
    axes[0].set_yscale("log")
    axes[0].set_title("Full-corpus sequence length distribution (log-y)")
    axes[0].legend()

    tail_mask = (lengths <= 110) | (lengths >= 185)
    axes[1].hist(lengths[tail_mask], bins=60, color="#c44e52", edgecolor="none")
    axes[1].set_xlabel("Sequence length (aa)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Tail detail: length <=110 or >=185 aa")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "length_distribution.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Task 3: read depth
# ---------------------------------------------------------------------------
def task3_read_depth() -> dict[str, Any]:
    print("== Task 3: read depth ==")
    lf = _scan(["total", "binary_label"] + COMPETITION_COLS)
    lf = lf.with_columns(
        [
            _group_label_expr(),
            pl.any_horizontal(
                [pl.col(c).is_not_null() for c in COMPETITION_COLS]
            ).alias("comp_assayed"),
        ]
    )

    def _agg_block(gcols: list[str]) -> pl.DataFrame:
        return (
            lf.group_by(gcols)
            .agg(
                [
                    pl.len().alias("n"),
                    pl.col("total").mean().alias("mean_total"),
                    pl.col("total").median().alias("median_total"),
                    pl.col("total").std().alias("std_total"),
                    pl.col("total").quantile(0.25).alias("q25_total"),
                    pl.col("total").quantile(0.75).alias("q75_total"),
                    pl.col("total").min().alias("min_total"),
                    pl.col("total").max().alias("max_total"),
                ]
            )
            .collect(engine="streaming")
        )

    by_group = _agg_block(["group"])
    by_comp_assayed = _agg_block(["comp_assayed"])
    by_group_and_comp = _agg_block(["group", "comp_assayed"])
    overall = (
        lf.select(
            [
                pl.len().alias("n"),
                pl.col("total").mean().alias("mean_total"),
                pl.col("total").median().alias("median_total"),
            ]
        )
        .collect(engine="streaming")
    )

    result: dict[str, Any] = {
        "overall": overall.row(0, named=True),
        "by_group": by_group.to_dicts(),
        "by_comp_assayed": by_comp_assayed.to_dicts(),
        "by_group_and_comp_assayed": by_group_and_comp.to_dicts(),
    }

    # the specific ~2x claim from g3_verdict.md: binders WITH vs WITHOUT competition data
    binder_rows = {
        r["comp_assayed"]: r for r in by_group_and_comp.to_dicts() if r["group"] == "binder"
    }
    if True in binder_rows and False in binder_rows:
        with_data = binder_rows[True]
        without_data = binder_rows[False]
        result["g3_bias_check"] = {
            "binders_with_competition_data": {
                "n": with_data["n"],
                "mean_total": with_data["mean_total"],
                "median_total": with_data["median_total"],
            },
            "binders_without_competition_data": {
                "n": without_data["n"],
                "mean_total": without_data["mean_total"],
                "median_total": without_data["median_total"],
            },
            "ratio_mean": with_data["mean_total"] / without_data["mean_total"],
            "ratio_median": with_data["median_total"] / without_data["median_total"],
        }

    # log-scale histogram, binned via lazy aggregation (memory-safe)
    log_bin_expr = (
        pl.when(pl.col("total") > 0)
        .then((pl.col("total").log10() * 10).floor() / 10)
        .otherwise(-1.0)
        .alias("log10_total_bin")
    )
    hist_lf = _scan(["total", "binary_label"] + COMPETITION_COLS)
    hist_lf = hist_lf.with_columns(
        [
            _group_label_expr(),
            pl.any_horizontal(
                [pl.col(c).is_not_null() for c in COMPETITION_COLS]
            ).alias("comp_assayed"),
            log_bin_expr,
        ]
    )
    hist_df = (
        hist_lf.group_by(["group", "comp_assayed", "log10_total_bin"])
        .agg(pl.len().alias("n"))
        .collect(engine="streaming")
    )
    hist_df.write_csv(OUT_DIR / "task3_read_depth_log_histogram.csv")

    with open(OUT_DIR / "task3_read_depth.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    fig_read_depth(hist_df, result)

    gc.collect()
    print(f"  overall n={result['overall']['n']}, mean_total={result['overall']['mean_total']:.2f}")
    return result


def fig_read_depth(hist_df: "pl.DataFrame", result: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # panel 1: binder vs non_binder vs unlabeled, log10(total) density
    ax = axes[0]
    for g in ["binder", "non_binder", "unlabeled"]:
        sub = hist_df.filter((pl.col("group") == g) & (pl.col("log10_total_bin") >= 0))
        sub = sub.group_by("log10_total_bin").agg(pl.col("n").sum()).sort("log10_total_bin")
        if len(sub) == 0:
            continue
        x = sub["log10_total_bin"].to_numpy()
        y = sub["n"].to_numpy()
        y_density = y / y.sum()
        ax.plot(x, y_density, label=g, drawstyle="steps-mid")
    ax.set_xlabel("log10(total NGS reads)")
    ax.set_ylabel("Density (within group)")
    ax.set_title("Read depth by binder status (log10 scale)")
    ax.legend()

    # panel 2: binders only, competition-assayed vs not
    ax = axes[1]
    for flag, label in [(True, "competition-assayed"), (False, "not assayed")]:
        sub = hist_df.filter((pl.col("group") == "binder") & (pl.col("comp_assayed") == flag) & (pl.col("log10_total_bin") >= 0))
        sub = sub.group_by("log10_total_bin").agg(pl.col("n").sum()).sort("log10_total_bin")
        if len(sub) == 0:
            continue
        x = sub["log10_total_bin"].to_numpy()
        y = sub["n"].to_numpy()
        y_density = y / y.sum()
        ax.plot(x, y_density, label=label, drawstyle="steps-mid")
    ax.set_xlabel("log10(total NGS reads)")
    ax.set_ylabel("Density (within subset)")
    ax.set_title("Binders: read depth by competition-assay availability")
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "read_depth_distributions.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Task 4: IE-score distributions
# ---------------------------------------------------------------------------
SENTINEL_ZERO_SOURCE_COLS = {
    "target_IE_score": HER2_BASELINE_COLS + COMPETITION_COLS,
    "background_IE_score": CONTROL_COLS,
}


def _peak_count(counts_arr: np.ndarray) -> int:
    """Prominence-based peak count: robust to single-bin noise, unlike a
    height-only threshold (fine-grained IE-score histograms are extremely
    spiky/discretized -- see top-K value concentration below)."""
    kernel = np.array([1, 1, 1, 1, 1]) / 5
    smoothed = np.convolve(counts_arr, kernel, mode="same")
    if smoothed.max() <= 0:
        return 0
    peaks, _ = find_peaks(
        smoothed,
        prominence=smoothed.max() * 0.10,
        distance=4,
    )
    return int(len(peaks))


def task4_ie_scores() -> dict[str, Any]:
    print("== Task 4: IE-score distributions ==")
    all_cols = ALL_26_COLS + AGG_COLS
    result: dict[str, Any] = {"columns": {}, "sentinel_zero_findings": {}}
    hist_records = []

    # ---- sentinel-zero check for the two aggregate columns -----------------
    # background_IE_score / target_IE_score show 0% null in the raw file, but
    # a large mass sits at exactly 0.0. Verify whether that 0.0 is a real
    # measured score or a default emitted when NONE of the constituent
    # per-sublibrary columns had data for that row.
    for agg_col, source_cols in SENTINEL_ZERO_SOURCE_COLS.items():
        lf = _scan([agg_col] + source_cols).with_columns(
            pl.any_horizontal([pl.col(c).is_not_null() for c in source_cols]).alias(
                "any_source_nonnull"
            )
        )
        cross = (
            lf.group_by(
                ["any_source_nonnull", (pl.col(agg_col) == 0.0).alias("agg_is_zero")]
            )
            .agg(pl.len().alias("n"))
            .collect(engine="streaming")
            .to_dicts()
        )
        cross_map = {(r["any_source_nonnull"], r["agg_is_zero"]): r["n"] for r in cross}
        n_zero_no_source = cross_map.get((False, True), 0)
        n_zero_with_source = cross_map.get((True, True), 0)
        n_nonzero_no_source = cross_map.get((False, False), 0)
        n_total = sum(cross_map.values())
        is_clean_sentinel = n_zero_with_source == 0 and n_nonzero_no_source == 0
        result["sentinel_zero_findings"][agg_col] = {
            "n_total": n_total,
            "n_rows_zero_and_no_source_data": n_zero_no_source,
            "n_rows_zero_but_has_source_data": n_zero_with_source,
            "n_rows_nonzero_but_no_source_data": n_nonzero_no_source,
            "is_clean_missingness_sentinel": is_clean_sentinel,
            "pct_of_column_that_is_sentinel": 100.0 * n_zero_no_source / n_total if n_total else 0.0,
        }
        print(
            f"  sentinel check {agg_col}: 0.0-and-no-source-data = {n_zero_no_source} "
            f"({100.0 * n_zero_no_source / n_total:.1f}%); clean sentinel = {is_clean_sentinel}"
        )

    for col in all_cols:
        lf = _scan([col])
        stats_row = (
            lf.select(
                [
                    pl.col(col).is_not_null().sum().alias("n_nonnull"),
                    pl.col(col).n_unique().alias("n_unique"),
                    pl.col(col).mean().alias("mean"),
                    pl.col(col).median().alias("median"),
                    pl.col(col).std().alias("std"),
                    pl.col(col).min().alias("min"),
                    pl.col(col).max().alias("max"),
                    pl.col(col).quantile(0.25).alias("q25"),
                    pl.col(col).quantile(0.75).alias("q75"),
                    pl.col(col).skew().alias("skew"),
                    pl.col(col).kurtosis().alias("kurtosis"),
                    (pl.col(col) == -500.0).sum().alias("n_clamp_neg500"),
                    (pl.col(col) == 500.0).sum().alias("n_clamp_pos500"),
                    pl.col(col).quantile(0.005).alias("p005"),
                    pl.col(col).quantile(0.995).alias("p995"),
                ]
            )
            .collect(engine="streaming")
            .row(0, named=True)
        )

        # top-K value concentration: the primary, bin-width-independent
        # characterization of shape for these heavily discretized scores
        # (they are derived from a chi-square test on tiny integer NGS read
        # counts, so only a small set of exact values is achievable).
        vc = (
            _scan([col])
            .drop_nulls()
            .group_by(col)
            .agg(pl.len().alias("n"))
            .sort("n", descending=True)
            .head(8)
            .collect(engine="streaming")
        )
        n_nonnull = int(stats_row["n_nonnull"])
        top_vals = vc.to_dicts()
        cum = 0
        top1_pct = top2_pct = top8_pct = 0.0
        for i, r in enumerate(top_vals):
            cum += r["n"]
            if i == 0:
                top1_pct = 100.0 * cum / n_nonnull if n_nonnull else 0.0
            if i == 1:
                top2_pct = 100.0 * cum / n_nonnull if n_nonnull else 0.0
        top8_pct = 100.0 * cum / n_nonnull if n_nonnull else 0.0

        # trimmed histogram for shape/modality assessment (excludes clamp
        # mass, reported separately as n_clamp_neg500 / n_clamp_pos500)
        lo, hi = stats_row["p005"], stats_row["p995"]
        if lo is None or hi is None or lo == hi:
            modality = "insufficient_data"
            n_peaks = None
            bin_edges = None
            bin_counts = None
        else:
            n_bins = 120
            edges = np.linspace(lo, hi, n_bins + 1)
            bin_expr = (
                ((pl.col(col) - lo) / (hi - lo) * n_bins)
                .floor()
                .clip(0, n_bins - 1)
                .alias("bin")
            )
            binned = (
                _scan([col])
                .filter(pl.col(col).is_between(lo, hi))
                .with_columns(bin_expr)
                .group_by("bin")
                .agg(pl.len().alias("n"))
                .collect(engine="streaming")
                .sort("bin")
            )
            counts_arr = np.zeros(n_bins)
            for r in binned.iter_rows(named=True):
                b = int(r["bin"])
                if 0 <= b < n_bins:
                    counts_arr[b] = r["n"]
            n_peaks = _peak_count(counts_arr)
            modality = "unimodal" if n_peaks <= 1 else f"multimodal ({n_peaks} peaks)"
            bin_edges = edges.tolist()
            bin_counts = counts_arr.tolist()

        col_result = {
            "category": COL_CATEGORY.get(col, "unknown"),
            "n_nonnull": n_nonnull,
            "n_unique_values": int(stats_row["n_unique"]),
            "mean": stats_row["mean"],
            "median": stats_row["median"],
            "std": stats_row["std"],
            "min": stats_row["min"],
            "max": stats_row["max"],
            "q25": stats_row["q25"],
            "q75": stats_row["q75"],
            "iqr": (stats_row["q75"] - stats_row["q25"]) if stats_row["q75"] is not None else None,
            "skew": stats_row["skew"],
            "kurtosis": stats_row["kurtosis"],
            "n_clamp_neg500": int(stats_row["n_clamp_neg500"]),
            "n_clamp_pos500": int(stats_row["n_clamp_pos500"]),
            "pct_clamp_neg500": 100.0 * stats_row["n_clamp_neg500"] / n_nonnull if n_nonnull else 0.0,
            "pct_clamp_pos500": 100.0 * stats_row["n_clamp_pos500"] / n_nonnull if n_nonnull else 0.0,
            "top8_values": [{"value": r[col], "n": r["n"], "pct": 100.0 * r["n"] / n_nonnull if n_nonnull else 0.0} for r in top_vals],
            "top1_pct_mass": top1_pct,
            "top2_pct_mass": top2_pct,
            "top8_pct_mass": top8_pct,
            "trimmed_range_p005_p995": [lo, hi],
            "modality": modality,
            "n_peaks_detected": n_peaks,
        }
        result["columns"][col] = col_result
        if bin_edges is not None:
            centers = [(bin_edges[i] + bin_edges[i + 1]) / 2 for i in range(len(bin_edges) - 1)]
            for c, n in zip(centers, bin_counts):
                hist_records.append({"column": col, "category": COL_CATEGORY.get(col), "bin_center": c, "n": n})
        print(f"  {col}: n_nonnull={col_result['n_nonnull']}, median={col_result['median']:.3f}, modality={modality}")

    # re-characterize the two aggregates EXCLUDING the missingness-sentinel
    # zero rows, so their "real" shape (when a measurement actually exists)
    # isn't dominated by the artifact spike found above.
    for agg_col in AGG_COLS:
        finding = result["sentinel_zero_findings"][agg_col]
        if not finding["is_clean_missingness_sentinel"]:
            continue
        lf = _scan([agg_col]).filter(pl.col(agg_col) != 0.0)
        stats_row = (
            lf.select(
                [
                    pl.len().alias("n"),
                    pl.col(agg_col).median().alias("median"),
                    pl.col(agg_col).mean().alias("mean"),
                    pl.col(agg_col).std().alias("std"),
                    pl.col(agg_col).skew().alias("skew"),
                    pl.col(agg_col).quantile(0.005).alias("p005"),
                    pl.col(agg_col).quantile(0.995).alias("p995"),
                ]
            )
            .collect(engine="streaming")
            .row(0, named=True)
        )
        lo, hi = stats_row["p005"], stats_row["p995"]
        n_bins = 120
        bin_expr = (
            ((pl.col(agg_col) - lo) / (hi - lo) * n_bins).floor().clip(0, n_bins - 1).alias("bin")
        )
        binned = (
            _scan([agg_col])
            .filter((pl.col(agg_col) != 0.0) & pl.col(agg_col).is_between(lo, hi))
            .with_columns(bin_expr)
            .group_by("bin")
            .agg(pl.len().alias("n"))
            .collect(engine="streaming")
            .sort("bin")
        )
        counts_arr = np.zeros(n_bins)
        for r in binned.iter_rows(named=True):
            b = int(r["bin"])
            if 0 <= b < n_bins:
                counts_arr[b] = r["n"]
        n_peaks_excl = _peak_count(counts_arr)
        result["sentinel_zero_findings"][agg_col]["nonsentinel_reanalysis"] = {
            "n": int(stats_row["n"]),
            "median": stats_row["median"],
            "mean": stats_row["mean"],
            "std": stats_row["std"],
            "skew": stats_row["skew"],
            "trimmed_range_p005_p995": [lo, hi],
            "n_peaks_detected": n_peaks_excl,
            "modality": "unimodal" if n_peaks_excl <= 1 else f"multimodal ({n_peaks_excl} peaks)",
        }
        print(
            f"  {agg_col} (sentinel-excluded): n={stats_row['n']}, median={stats_row['median']:.3f}, "
            f"modality={result['sentinel_zero_findings'][agg_col]['nonsentinel_reanalysis']['modality']}"
        )

    hist_df = pl.DataFrame(hist_records)
    hist_df.write_csv(OUT_DIR / "task4_ie_score_histograms.csv")

    with open(OUT_DIR / "task4_ie_scores.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    fig_ie_score_ridge(hist_df, result)

    gc.collect()
    return result


def fig_ie_score_ridge(hist_df: "pl.DataFrame", result: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    cols = list(result["columns"].keys())
    # order by category for readability
    cat_order = [
        "control",
        "control (aggregate)",
        "HER2 (unblocked baseline)",
        "HER2 (aggregate, all target conditions)",
        "Trastuzumab",
        "Pertuzumab",
        "RabMAb",
    ]
    cols_sorted = sorted(
        cols,
        key=lambda c: (cat_order.index(result["columns"][c]["category"]), c),
    )
    color_map = {
        "control": "#8c8c8c",
        "control (aggregate)": "#4d4d4d",
        "HER2 (unblocked baseline)": "#4c72b0",
        "HER2 (aggregate, all target conditions)": "#1f3b6e",
        "Trastuzumab": "#c44e52",
        "Pertuzumab": "#dd8452",
        "RabMAb": "#55a868",
    }

    fig, ax = plt.subplots(figsize=(11, max(8, 0.32 * len(cols_sorted))))
    y_step = 1.0
    for i, col in enumerate(cols_sorted):
        sub = hist_df.filter(pl.col("column") == col).sort("bin_center")
        if len(sub) == 0:
            continue
        x = sub["bin_center"].to_numpy()
        y = sub["n"].to_numpy().astype(float)
        if y.max() > 0:
            y = y / y.max()
        baseline = i * y_step
        color = color_map.get(result["columns"][col]["category"], "#333333")
        ax.plot(x, baseline + y * 0.85, color=color, linewidth=1.2)
        ax.fill_between(x, baseline, baseline + y * 0.85, color=color, alpha=0.35)
        ax.axhline(baseline, color="#dddddd", linewidth=0.5, zorder=0)

    ax.set_yticks([i * y_step for i in range(len(cols_sorted))])
    short_names = [c.replace("Marin-", "").replace("_IE_score", "") for c in cols_sorted]
    ax.set_yticklabels(short_names, fontsize=7)
    ax.set_xlabel("IE-score (trimmed to 0.5-99.5 pct range per column; clamp mass excluded, reported separately)")
    ax.set_title("Ridge plot: per-column IE-score density, grouped by competitor/condition")

    from matplotlib.patches import Patch

    handles = [Patch(color=v, label=k) for k, v in color_map.items() if k in [result["columns"][c]["category"] for c in cols_sorted]]
    ax.legend(handles=handles, loc="upper right", fontsize=7)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ie_score_ridge_by_competitor.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Task 5: label balance
# ---------------------------------------------------------------------------
def task5_label_balance() -> dict[str, Any]:
    print("== Task 5: label balance ==")
    lf = _scan(["label", "binary_label"] + COMPETITION_COLS)

    total_n = _scan(["label"]).select(pl.len()).collect(engine="streaming").item()

    label_counts = (
        lf.group_by("label").agg(pl.len().alias("n")).collect(engine="streaming").to_dicts()
    )
    label_counts = {r["label"]: r["n"] for r in label_counts}

    n_labeled = int(label_counts.get("Yes", 0) + label_counts.get("Not", 0))
    n_binder = int(label_counts.get("Yes", 0))
    n_nonbinder = int(label_counts.get("Not", 0))
    n_noise = int(label_counts.get("noise", 0))
    n_nonsig = int(label_counts.get("non-sig.", 0))

    lf2 = lf.with_columns(
        [
            pl.any_horizontal([pl.col(c).is_not_null() for c in TRAS_COLS]).alias("has_tras"),
            pl.any_horizontal([pl.col(c).is_not_null() for c in PERT_COLS]).alias("has_pert"),
            pl.any_horizontal([pl.col(c).is_not_null() for c in RAB_COLS]).alias("has_rab"),
            pl.any_horizontal([pl.col(c).is_not_null() for c in COMPETITION_COLS]).alias("has_any_comp"),
        ]
    )

    # corpus-wide competition coverage
    corpus_comp_n = (
        lf2.select(pl.col("has_any_comp").sum().alias("n")).collect(engine="streaming").item()
    )

    # restricted to labeled clones
    labeled_comp_n = (
        lf2.filter(pl.col("binary_label").is_not_null())
        .select(pl.col("has_any_comp").sum().alias("n"))
        .collect(engine="streaming")
        .item()
    )

    # restricted to binders: the Tier-1 headline table
    binder_lf = lf2.filter(pl.col("binary_label") == 1.0)
    binder_overlap = (
        binder_lf.group_by(["has_tras", "has_pert", "has_rab"])
        .agg(pl.len().alias("n"))
        .collect(engine="streaming")
        .to_dicts()
    )
    binder_any_comp_n = int(
        binder_lf.select(pl.col("has_any_comp").sum().alias("n")).collect(engine="streaming").item()
    )
    binder_has_tras_n = int(
        binder_lf.select(pl.col("has_tras").sum().alias("n")).collect(engine="streaming").item()
    )
    binder_has_pert_n = int(
        binder_lf.select(pl.col("has_pert").sum().alias("n")).collect(engine="streaming").item()
    )
    binder_has_rab_n = int(
        binder_lf.select(pl.col("has_rab").sum().alias("n")).collect(engine="streaming").item()
    )

    result = {
        "total_n": int(total_n),
        "label_counts": {k: int(v) for k, v in label_counts.items()},
        "n_labeled": n_labeled,
        "n_binder": n_binder,
        "n_nonbinder": n_nonbinder,
        "n_noise": n_noise,
        "n_nonsig": n_nonsig,
        "pct_labeled_of_total": 100.0 * n_labeled / total_n,
        "pct_binder_of_total": 100.0 * n_binder / total_n,
        "class_ratio_binder_to_nonbinder": n_binder / n_nonbinder if n_nonbinder else None,
        "class_ratio_nonbinder_to_binder": n_nonbinder / n_binder if n_binder else None,
        "corpus_wide_any_competition_data_n": int(corpus_comp_n),
        "corpus_wide_any_competition_data_pct": 100.0 * corpus_comp_n / total_n,
        "labeled_any_competition_data_n": int(labeled_comp_n),
        "binder_competition_usable": {
            "n_binder_total": n_binder,
            "n_with_any_competition_data": binder_any_comp_n,
            "pct_of_binders": 100.0 * binder_any_comp_n / n_binder,
            "n_with_trastuzumab_data": binder_has_tras_n,
            "pct_trastuzumab_of_binders": 100.0 * binder_has_tras_n / n_binder,
            "n_with_pertuzumab_data": binder_has_pert_n,
            "pct_pertuzumab_of_binders": 100.0 * binder_has_pert_n / n_binder,
            "n_with_rabmab_data": binder_has_rab_n,
            "pct_rabmab_of_binders": 100.0 * binder_has_rab_n / n_binder,
        },
        "binder_overlap_table": binder_overlap,
    }

    with open(OUT_DIR / "task5_label_balance.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    fig_label_balance(result)

    gc.collect()
    print(f"  total={total_n}, labeled={n_labeled}, binder={n_binder}, nonbinder={n_nonbinder}")
    return result


def fig_label_balance(result: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # funnel
    ax = axes[0]
    stages = [
        ("Total corpus", result["total_n"]),
        ("Labeled (Yes/Not)", result["n_labeled"]),
        ("Binders (Yes)", result["n_binder"]),
        ("Binders w/ competition data", result["binder_competition_usable"]["n_with_any_competition_data"]),
    ]
    names = [s[0] for s in stages]
    vals = [s[1] for s in stages]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color="#4c72b0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Count (log scale)")
    ax.set_title("Label-availability funnel")
    for i, v in enumerate(vals):
        ax.text(v, i, f"  {v:,}", va="center", fontsize=9)

    # per-competitor usable-label counts among binders
    ax = axes[1]
    comp = result["binder_competition_usable"]
    names = ["Trastuzumab", "Pertuzumab", "RabMAb"]
    vals = [
        comp["n_with_trastuzumab_data"],
        comp["n_with_pertuzumab_data"],
        comp["n_with_rabmab_data"],
    ]
    ax.bar(names, vals, color=["#c44e52", "#dd8452", "#55a868"])
    ax.axhline(result["n_binder"], color="black", linestyle="--", linewidth=1, label=f"all binders (n={result['n_binder']:,})")
    ax.set_ylabel("Binders with usable competition data")
    ax.set_title("Per-competitor usable-label counts (among binders)")
    ax.legend()
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "label_balance_funnel_and_competitors.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found. This script requires the raw data locally.")

    task1_sequence_composition()
    gc.collect()
    task2_length_analysis()
    gc.collect()
    task3_read_depth()
    gc.collect()
    task4_ie_scores()
    gc.collect()
    task5_label_balance()
    gc.collect()

    print("\nAll Phase 1 EDA aggregates and figures written to reports/eda/.")


if __name__ == "__main__":
    main()
