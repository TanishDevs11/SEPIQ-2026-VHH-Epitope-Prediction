"""Generate the synthetic MOCK corpus. This is NEVER real data.

    python scripts/make_mock_data.py            # defaults from configs/pipeline.yaml
    python scripts/make_mock_data.py --clusters 200 --out /tmp/small.parquet

Purpose: let every stage of the pipeline -- gates, features, CV, calibration,
reproducibility -- be built and tested before Hugging Face approves access to
the gated dataset, and keep being testable afterwards without touching
licensed data.

What is faithful to the real corpus:

* **Schema.** The same column names as ``configs/schema.yaml``, including the
  forbidden ones (``Total``, both IE-scores, the ``Marin...`` sublibrary
  columns), so the forbidden-feature enforcement has real columns to catch.
* **Label logic.** Labels are not drawn at random. IE-scores are sampled from
  the region of (background, target) space that yields the intended class, and
  the label is then derived through ``sepiq_b.labels.derive_labels`` -- the
  same function the G2 gate uses. The generator asserts the round trip, so a
  mismatch between this file and the card's rules fails loudly here.
* **Cluster structure.** Clones are generated as cluster founders plus
  near-identical mutants, mirroring 93%-identity clustering. Members of a
  cluster share almost all of their planted signal, which is precisely why
  cluster-grouped CV is mandatory -- a random split would leak.
* **Imbalance.** Binders are rare (~3.5%), matching the real label mix.
* **ID ordering.** ``#ONU ID`` is assigned after sorting by descending
  ``Total``, as the card describes, so the ID encodes the read count. This is
  what makes ``#ONU ID`` a leakage risk, and the mock reproduces it rather
  than hiding it.
* **A read-count/label correlation.** ``Total`` is boosted for binders, so the
  G2 leakage probe has something real to detect instead of trivially passing.
* **The -500 sentinel** appears in some ``noise`` rows, as the card describes.

What is NOT faithful, stated so no one over-reads a mock result:

* The planted signal is a handful of CDR3 motifs plus net charge and length.
  Real VHH binding is not that. ``signal_strength`` in
  ``configs/pipeline.yaml`` controls how much of the label it explains.
* Aggregated IE-scores are sampled directly. The real columns are aggregated
  from the per-sublibrary values by a smallest/largest rule; the mock's
  sublibrary columns are plausible read counts, not the aggregation's inputs.
* The framework is one consensus-like scaffold, so framework diversity is far
  below the real corpus's.

Output goes to ``track_b/data/mock/`` which is **gitignored**, alongside a
metadata JSON recording the seed and parameters so a corpus is reproducible
from its own sidecar.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepiq_b import load_pipeline_config, load_schema  # noqa: E402
from sepiq_b.io import MOCK_METADATA, MOCK_TABLE, sha256_file  # noqa: E402
from sepiq_b.labels import (  # noqa: E402
    NEG_INF_SENTINEL,
    LabelRules,
    derive_binary_label,
    derive_labels,
)

# A VHH-like framework, split at the three CDR insertion points. Loosely
# camelid-consensus in character (the hallmark FR2 tetrad and the WGQGTQVTVSS
# FR4 are present) but NOT a real clone from any dataset -- it is written here
# so the mock contains no licensed sequence, not even a framework.
FR1 = "QVQLQESGGGLVQAGGSLRLSCAAS"
FR2 = "WFRQAPGKEREFVA"
FR3 = "RFTISRDNAKNTVYLQMNSLKPEDTAVYYCAA"
FR4 = "WGQGTQVTVSS"

# Amino-acid pools. CDRs are not uniform over the alphabet in real repertoires:
# CDR3 is enriched in aromatics and arginine, which these weights imitate.
AA = "ACDEFGHIKLMNPQRSTVWY"
CDR_WEIGHTS = np.array(
    # A    C    D    E    F    G    H    I    K    L    M    N    P    Q    R    S    T    V    W    Y
    [7.0, 1.0, 6.0, 5.0, 4.0, 8.0, 2.5, 4.0, 4.5, 6.0, 1.5, 4.5, 4.0, 4.0, 7.0, 8.0, 6.5, 6.0, 3.0, 7.0]
)
CDR_WEIGHTS = CDR_WEIGHTS / CDR_WEIGHTS.sum()

# Motifs that raise the planted binding propensity when present in CDR3.
# Arbitrary, documented, and the only sequence->label link in the mock.
SIGNAL_MOTIFS = ("WGR", "YYD", "RLP")
POSITIVE_CHARGE = set("KR")
NEGATIVE_CHARGE = set("DE")

LABEL_ORDER = ("Yes", "Not", "noise", "non-sig.")


# ---------------------------------------------------------------------------
# Sequence generation
# ---------------------------------------------------------------------------


def _random_cdr(rng: np.random.Generator, low: int, high: int) -> str:
    length = int(rng.integers(low, high + 1))
    return "".join(rng.choice(list(AA), size=length, p=CDR_WEIGHTS))


def _assemble(cdr1: str, cdr2: str, cdr3: str) -> str:
    return FR1 + cdr1 + FR2 + cdr2 + FR3 + cdr3 + FR4


def _mutate_cdr(cdr: str, rng: np.random.Generator, n_mutations: int) -> str:
    """Point-mutate a CDR, which is how cluster members are made.

    Mutations are confined to the CDRs, so a cluster's members keep >=93%
    overall identity to the founder (the CDRs are a minority of the ~125 aa
    domain) -- the same relationship the real 93%-identity clusters have.
    """
    if not cdr or n_mutations <= 0:
        return cdr
    chars = list(cdr)
    positions = rng.choice(len(chars), size=min(n_mutations, len(chars)), replace=False)
    for position in positions:
        chars[position] = str(rng.choice(list(AA), p=CDR_WEIGHTS))
    return "".join(chars)


def signal_score(cdr3: str) -> float:
    """The planted, sequence-only binding propensity. Range roughly [0, 1].

    Three ingredients, all computable from the sequence alone so a model can
    in principle recover them: motif hits, CDR3 net positive charge, and CDR3
    length. Returned through a logistic so it saturates rather than growing
    without bound.
    """
    motif_hits = sum(cdr3.count(motif) for motif in SIGNAL_MOTIFS)
    net_charge = sum(1 for c in cdr3 if c in POSITIVE_CHARGE) - sum(
        1 for c in cdr3 if c in NEGATIVE_CHARGE
    )
    length_term = (len(cdr3) - 14) / 8.0
    logit = 1.6 * motif_hits + 0.22 * net_charge + 0.45 * length_term - 0.9
    return float(1.0 / (1.0 + np.exp(-logit)))


# ---------------------------------------------------------------------------
# IE-score sampling, by intended label class
# ---------------------------------------------------------------------------


def _sample_ie_scores(
    labels: np.ndarray, rng: np.random.Generator, rules: LabelRules
) -> tuple[np.ndarray, np.ndarray]:
    """Sample (background, target) IE-scores that RE-DERIVE to ``labels``.

    Each class gets its own region of the plane, read straight off the card's
    rules (SPEC.md section 3). The caller asserts the round trip, so if a
    region is wrong the generator fails rather than quietly producing a corpus
    whose labels do not match its own IE-scores.

    Note which rule each region targets:
      Not       -> rule 1 (target >= 1.3); background unconstrained but kept
                   above the noise floor so rule 1 is clearly what fires.
      noise     -> rule 2 (background <= -3) while target stays below 1.3,
                   because rule 1 outranks rule 2.
      Yes       -> rule 3 (background < 0, background - target > 2) or
                   rule 5 (background >= 0, target <= -1.3), chosen 50/50.
      non-sig.  -> rule 4 (background < 0, gap too small) or rule 6
                   (background >= 0, target not significant), 50/50.
    """
    n = len(labels)
    background = np.zeros(n, dtype=float)
    target = np.zeros(n, dtype=float)

    not_min = rules.not_target_ie_min
    noise_max = rules.noise_background_ie_max
    delta_min = rules.yes_background_target_delta_min
    yes_target_max = rules.yes_target_ie_max
    # Keep "negative background" samples strictly inside (-3, 0) so rule 2
    # cannot steal a row that is meant to be Yes or non-sig.
    neg_lo, neg_hi = noise_max + 0.2, -0.05
    eps = 0.01

    for label in LABEL_ORDER:
        mask = labels == label
        count = int(mask.sum())
        if count == 0:
            continue

        if label == "Not":
            target[mask] = not_min + rng.exponential(1.2, count)
            background[mask] = rng.normal(0.0, 1.0, count).clip(neg_lo, None)

        elif label == "noise":
            background[mask] = noise_max - rng.exponential(2.0, count)
            target[mask] = rng.normal(-1.0, 1.5, count).clip(None, not_min - eps)
            # The card says -500 substitutes for negative infinity. Give ~8% of
            # noise rows the sentinel so code paths that must tolerate it
            # (scaling, plotting, the G1 range checks) actually see it.
            sentinel = rng.random(count) < 0.08
            indices = np.flatnonzero(mask)[sentinel]
            background[indices] = NEG_INF_SENTINEL

        elif label == "Yes":
            via_rule3 = rng.random(count) < 0.5
            indices = np.flatnonzero(mask)
            i3, i5 = indices[via_rule3], indices[~via_rule3]
            # rule 3: background negative, target far below it
            background[i3] = rng.uniform(neg_lo, neg_hi, len(i3))
            target[i3] = background[i3] - delta_min - rng.exponential(1.0, len(i3)) - eps
            # rule 5: background positive, target strongly negative
            background[i5] = rng.exponential(0.8, len(i5))
            target[i5] = yes_target_max - rng.exponential(1.0, len(i5)) - eps

        else:  # "non-sig."
            via_rule4 = rng.random(count) < 0.5
            indices = np.flatnonzero(mask)
            i4, i6 = indices[via_rule4], indices[~via_rule4]
            # rule 4: background negative, gap NOT big enough for rule 3
            background[i4] = rng.uniform(neg_lo, neg_hi, len(i4))
            lower = background[i4] - delta_min + eps
            upper = np.full(len(i4), not_min - eps)
            target[i4] = rng.uniform(lower, upper)
            # rule 6: background positive, target between the two thresholds
            background[i6] = rng.exponential(0.8, len(i6))
            target[i6] = rng.uniform(yes_target_max + eps, not_min - eps, len(i6))

    return background, target


def _assign_labels(
    scores: np.ndarray,
    rng: np.random.Generator,
    fractions: dict[str, float],
    signal_strength: float,
) -> np.ndarray:
    """Turn planted signal into intended labels, hitting the target mix.

    ``noise`` is assigned first and *independently* of the signal: it is an
    experimental artifact (a clone that enriched in the negative controls), and
    nothing about a sequence should predict it. The remaining clones are ranked
    by ``signal_strength * signal + (1 - signal_strength) * uniform`` and cut
    into Yes (top) / non-sig. (middle) / Not (bottom).

    The uniform term is what makes the task non-trivial: at
    ``signal_strength = 0`` the labels are pure noise and the G4 shuffled-label
    control and the G5 performance gate would both correctly say so.
    """
    n = len(scores)
    labels = np.empty(n, dtype=object)

    n_noise = int(round(fractions["noise"] * n))
    noise_idx = rng.choice(n, size=n_noise, replace=False)
    labels[noise_idx] = "noise"

    remaining = np.setdiff1d(np.arange(n), noise_idx, assume_unique=False)
    ranking = signal_strength * scores[remaining] + (1.0 - signal_strength) * rng.random(
        len(remaining)
    )
    order = remaining[np.argsort(-ranking)]

    n_yes = int(round(fractions["Yes"] * n))
    n_not = int(round(fractions["Not"] * n))
    n_yes = min(n_yes, len(order))
    n_not = min(n_not, len(order) - n_yes)

    labels[order[:n_yes]] = "Yes"
    if n_not:
        labels[order[len(order) - n_not :]] = "Not"
    unassigned = labels == None  # noqa: E711 - object array, `is None` won't vectorise
    labels[unassigned] = "non-sig."
    return labels


# ---------------------------------------------------------------------------
# Corpus assembly
# ---------------------------------------------------------------------------


def generate_corpus(
    n_clusters: int,
    mean_cluster_size: float,
    fractions: dict[str, float],
    signal_strength: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    schema = load_schema()
    rules = LabelRules.from_schema(schema)

    cluster_ids: list[int] = []
    sequences: list[str] = []
    cdr3s: list[str] = []

    for cluster_index in range(n_clusters):
        cdr1 = _random_cdr(rng, 7, 9)
        cdr2 = _random_cdr(rng, 6, 8)
        cdr3 = _random_cdr(rng, 8, 22)

        # Cluster sizes: geometric, so most clusters are singletons and a few
        # are large -- the shape Track A measured on the real corpus (77%
        # singletons at 90% identity; see ../src/splitting.py).
        size = 1 + rng.geometric(1.0 / max(mean_cluster_size, 1.01)) - 1
        size = max(1, min(int(size), 40))

        for member in range(size):
            if member == 0:
                member_cdr3 = cdr3
                sequence = _assemble(cdr1, cdr2, cdr3)
            else:
                member_cdr3 = _mutate_cdr(cdr3, rng, int(rng.integers(1, 3)))
                sequence = _assemble(
                    _mutate_cdr(cdr1, rng, int(rng.integers(0, 2))),
                    _mutate_cdr(cdr2, rng, int(rng.integers(0, 2))),
                    member_cdr3,
                )
            cluster_ids.append(cluster_index)
            sequences.append(sequence)
            cdr3s.append(member_cdr3)

    # The card says sequences are unique. Deduplicate so G1's uniqueness check
    # is meaningful rather than noisy -- a collision here is a mock artifact,
    # not a property worth modelling.
    seen: set[str] = set()
    keep = [i for i, s in enumerate(sequences) if not (s in seen or seen.add(s))]
    cluster_ids = [cluster_ids[i] for i in keep]
    sequences = [sequences[i] for i in keep]
    cdr3s = [cdr3s[i] for i in keep]

    n = len(sequences)
    scores = np.array([signal_score(c) for c in cdr3s])
    labels = _assign_labels(scores, rng, fractions, signal_strength)
    background, target = _sample_ie_scores(labels, rng, rules)

    frame = pd.DataFrame(
        {
            schema.column("sequence"): sequences,
            schema.column("background_ie"): np.round(background, 4),
            schema.column("target_ie"): np.round(target, 4),
            schema.column("cluster_number"): cluster_ids,
        }
    )

    # Derive the label through the SAME function G2 uses, then assert the round
    # trip. If this fails, _sample_ie_scores and the card's rules disagree.
    derived = derive_labels(
        frame[schema.column("background_ie")],
        frame[schema.column("target_ie")],
        rules=rules,
    )
    mismatches = int((derived.to_numpy() != labels).sum())
    if mismatches:
        raise AssertionError(
            f"mock generator inconsistency: {mismatches}/{n} sampled IE-score "
            "pairs do not re-derive to their intended label. Fix "
            "_sample_ie_scores or configs/schema.yaml:label_rules."
        )

    frame[schema.column("label")] = derived.to_numpy()
    frame[schema.column("binary_label")] = derive_binary_label(derived, schema)

    # Read counts. Lognormal, boosted for binders so the G2 leakage probe has a
    # real correlation to find -- and so `Total` is demonstrably unusable as a
    # feature rather than theoretically unusable.
    base = rng.lognormal(mean=4.2, sigma=1.5, size=n)
    boost = np.where(labels == "Yes", rng.uniform(3.0, 12.0, n), 1.0)
    boost = np.where(labels == "noise", rng.uniform(1.5, 4.0, n), boost)
    total = np.maximum(1, (base * boost).round()).astype(np.int64)
    frame[schema.column("total_reads")] = total

    # Sublibrary read counts: a realistic subset of the real naming scheme
    # (alpaca prefix, mother library B or C, phase, temperature). Present so
    # the forbidden-feature enforcement and the sublibrary detector have real
    # columns to act on. Competition sublibraries exist only for library B, as
    # the card states.
    sublibraries = [
        "Marin-B-1st-4",
        "Marin-B-1st-37",
        "Marin-B-2nd-4",
        "Marin-C-1st-4",
        "Marin-C-2nd-37",
        "Marin-B-Her2_Trastuzumab-2nd-37",
        "Marin-B-Her2_Pertuzumab-2nd-37",
    ]
    for name in sublibraries:
        share = rng.dirichlet(np.ones(len(sublibraries)))[0]
        frame[name] = np.maximum(0, (total * share * rng.uniform(0.5, 1.5, n)).round()).astype(
            np.int64
        )

    # Cluster naming and sizes. `Cluster size` is computed from the actual
    # membership so G1's consistency check passes on a correct corpus -- and
    # catches a bug if it ever stops being computed this way.
    frame[schema.column("cluster")] = [f"Cluster_{i:06d}" for i in frame[schema.column("cluster_number")]]
    sizes = frame[schema.column("cluster_number")].map(
        frame[schema.column("cluster_number")].value_counts()
    )
    frame[schema.column("cluster_size")] = sizes.astype(np.int64)

    # `#ONU ID`: "Clone numbers are assigned in descending order based on total
    # read counts." Reproduced exactly, which is why the ID is a leakage risk.
    frame = frame.sort_values(schema.column("total_reads"), ascending=False).reset_index(drop=True)
    frame[schema.column("id")] = np.arange(1, len(frame) + 1)

    ordered = [
        schema.column("id"),
        schema.column("total_reads"),
        schema.column("sequence"),
        schema.column("label"),
        schema.column("binary_label"),
        schema.column("cluster"),
        schema.column("cluster_number"),
        schema.column("cluster_size"),
        schema.column("background_ie"),
        schema.column("target_ie"),
        *sublibraries,
    ]
    return frame[ordered]


def main(argv: list[str] | None = None) -> int:
    config = load_pipeline_config()
    mock_config = config["mock"]

    parser = argparse.ArgumentParser(description=__doc__ or "", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clusters", type=int, default=int(mock_config["n_clusters"]))
    parser.add_argument(
        "--mean-cluster-size", type=float, default=float(mock_config["mean_cluster_size"])
    )
    parser.add_argument(
        "--signal-strength", type=float, default=float(mock_config["signal_strength"])
    )
    parser.add_argument("--seed", type=int, default=int(config["seed"]))
    parser.add_argument("--out", type=Path, default=MOCK_TABLE)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    fractions = {str(k): float(v) for k, v in mock_config["label_target_fractions"].items()}

    frame = generate_corpus(
        n_clusters=args.clusters,
        mean_cluster_size=args.mean_cluster_size,
        fractions=fractions,
        signal_strength=args.signal_strength,
        seed=args.seed,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(args.out, index=False)

    schema = load_schema()
    label_counts = frame[schema.column("label")].value_counts().to_dict()
    metadata = {
        "data_source": "mock",
        "warning": "SYNTHETIC DATA. Not the SEPIQ corpus. Never report these numbers as real.",
        "seed": args.seed,
        "n_clusters_requested": args.clusters,
        "mean_cluster_size": args.mean_cluster_size,
        "signal_strength": args.signal_strength,
        "n_rows": int(len(frame)),
        "n_clusters_actual": int(frame[schema.column("cluster")].nunique()),
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "signal_motifs": list(SIGNAL_MOTIFS),
        "table_sha256": sha256_file(args.out),
    }
    metadata_path = (
        MOCK_METADATA if args.out == MOCK_TABLE else args.out.with_suffix(".metadata.json")
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if not args.quiet:
        print(f"[MOCK] wrote {len(frame):,} rows x {frame.shape[1]} cols -> {args.out}")
        print(f"[MOCK] clusters: {metadata['n_clusters_actual']:,}  seed: {args.seed}")
        print("[MOCK] label counts:")
        for label in LABEL_ORDER:
            count = label_counts.get(label, 0)
            print(f"[MOCK]   {label:<10} {count:>8,}  ({count / len(frame):6.2%})")
        print(f"[MOCK] metadata -> {metadata_path}")
        print("[MOCK] SYNTHETIC. Every metric computed from this corpus is a")
        print("[MOCK] pipeline smoke test, never evidence about the real task.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
