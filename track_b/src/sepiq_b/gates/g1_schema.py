"""G1 — schema and integrity gate.

Confronts ``configs/schema.yaml`` (transcribed from the *public* dataset card,
with the files themselves gated) against the table actually in hand. A
disagreement means the config is wrong, and the fix is the config -- never a
looser gate.

Checks, in order of severity:

* **Required columns present.** A missing one is a hard FAIL; nothing
  downstream can work without it.
* **Sequences use only the 20 canonical amino acids.** Offenders are
  *quarantined and counted*, never silently dropped: a corpus with 5% ambiguous
  residues is a different dataset from one with 0.01%, and dropping rows
  quietly would hide that.
* **Length distribution inside a sane VHH range** (90-160 aa by default).
  Outliers are flagged, not removed.
* **No empty sequences**, **no duplicate sequences** (the card says the corpus
  is unique, so a duplicate is a schema surprise worth a WARN), **unique
  ``#ONU ID``**.
* **``Cluster size`` equals actual member count.** A mismatch means the
  clustering columns were not carried over faithfully, which would quietly
  corrupt every grouped split.
* **Row counts per ``Label``**, reported for the record.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import Gate, GateContext, GateResult, GateStatus, Measurement


class G1SchemaGate(Gate):
    gate_id = "g1_schema"
    name = "Schema & integrity"
    depends_on = ("g0_spec",)

    def check(self, context: GateContext) -> GateResult:
        schema = context.schema
        frame: pd.DataFrame = context.dataset.frame
        settings = context.gate_config(self.gate_id)

        result = GateResult(gate_id=self.gate_id, name=self.name, status=GateStatus.PASS)
        result.measurements.append(self.measure_info("n_rows", int(len(frame))))
        result.measurements.append(self.measure_info("n_columns", int(frame.shape[1])))

        # -- required columns ----------------------------------------------
        present = set(frame.columns)
        missing = [c for c in schema.required_columns if c not in present]
        result.measurements.append(
            Measurement(
                "missing_required_columns",
                missing,
                [],
                "==",
                GateStatus.FAIL if missing else GateStatus.PASS,
                "fix configs/schema.yaml if the real headers differ",
            )
        )
        if missing:
            result.status = GateStatus.FAIL
            result.messages.append(
                f"Missing required column(s): {missing}. The schema in "
                "configs/schema.yaml is transcribed from the public card and has "
                "not been verified against real data; correct the config to match "
                "the real headers, then rerun."
            )
            return result

        # Which card columns are absent but not strictly required? Worth
        # knowing before a modelling run depends on one.
        optional_expected = [
            schema.column(key)
            for key in ("total_reads", "binary_label", "cluster", "cluster_number", "cluster_size")
        ]
        absent_optional = [c for c in optional_expected if c not in present]
        if absent_optional:
            result.measurements.append(
                Measurement(
                    "absent_optional_columns",
                    absent_optional,
                    [],
                    "==",
                    GateStatus.WARN,
                    "expected from the card but not found",
                )
            )

        # -- card vs. file naming ------------------------------------------
        # The dataset card documents display names the files do not use
        # (`Sequence` vs `sequence`, `Cluster size` vs `Cluster_size`, ...).
        # Reported rather than left implicit, so that a reader comparing this
        # repo against the card is told about the re-spelling instead of
        # discovering it when a column lookup returns nothing.
        renamed = schema.renamed_columns()
        result.details["card_name_to_real_header"] = renamed
        result.measurements.append(
            self.measure_info(
                "n_columns_renamed_from_card",
                len(renamed),
                "card display name differs from the real CSV header",
            )
        )
        if renamed:
            result.messages.append(
                f"{len(renamed)} column(s) are spelled differently in the files "
                "than on the dataset card: "
                + ", ".join(f"{card!r} -> {real!r}" for card, real in sorted(renamed.items()))
                + ". The real header wins; the card's spelling is kept in "
                "configs/schema.yaml:card_aliases for the documentation trail. "
                "Code reaches columns only through schema.column(<logical name>)."
            )

        # -- schema provenance ---------------------------------------------
        if not schema.verified_against_real_data and context.dataset.source == "hf":
            result.messages.append(
                "configs/schema.yaml still has verified_against_real_data: false "
                "while running on real data. If this gate passes, set it to true "
                "so later readers know the schema was confronted with the files."
            )

        # -- sequences ------------------------------------------------------
        sequence_column = schema.column("sequence")
        sequences = frame[sequence_column].astype(str)

        n_empty = int((sequences.str.len() == 0).sum() + frame[sequence_column].isna().sum())
        result.measurements.append(
            self.measure_max("n_empty_sequences", n_empty, 0, GateStatus.FAIL)
        )

        alphabet = set(schema.alphabet)
        non_canonical_mask = sequences.apply(lambda s: bool(set(s) - alphabet))
        n_non_canonical = int(non_canonical_mask.sum())
        fraction_non_canonical = n_non_canonical / max(len(frame), 1)
        offending = sorted(
            set("".join(sequences[non_canonical_mask].tolist())) - alphabet
        )
        result.measurements.append(
            self.measure_max(
                "fraction_non_canonical_sequences",
                fraction_non_canonical,
                float(settings.get("max_non_canonical_sequence_fraction", 0.01)),
                GateStatus.FAIL,
                "rows are quarantined, never silently dropped",
            )
        )
        if n_non_canonical:
            result.details["non_canonical"] = {
                "n_rows": n_non_canonical,
                "offending_characters": offending,
            }
            result.messages.append(
                f"{n_non_canonical:,} sequence(s) contain non-canonical "
                f"character(s) {offending}. These are QUARANTINED (recorded in "
                "gates.json details, excluded from feature building), not dropped "
                "silently. 'X'/'B'/'Z' are ambiguity codes; '*' is a stop codon."
            )
            context.cache["quarantined_rows"] = np.flatnonzero(non_canonical_mask.to_numpy())

        lengths = sequences.str.len()
        outlier_mask = (lengths < schema.min_length) | (lengths > schema.max_length)
        fraction_outliers = float(outlier_mask.mean())
        result.measurements.append(
            self.measure_max(
                "fraction_length_outliers",
                fraction_outliers,
                float(settings.get("max_length_outlier_fraction", 0.02)),
                GateStatus.WARN,
                f"outside {schema.min_length}-{schema.max_length} aa",
            )
        )
        result.measurements.append(self.measure_info("sequence_length_min", int(lengths.min())))
        result.measurements.append(self.measure_info("sequence_length_max", int(lengths.max())))
        result.measurements.append(
            self.measure_info("sequence_length_median", float(lengths.median()))
        )

        n_duplicate_sequences = int(sequences.duplicated().sum())
        duplicate_status = (
            GateStatus.WARN
            if (n_duplicate_sequences and settings.get("warn_on_duplicate_sequences", True))
            else GateStatus.PASS
        )
        result.measurements.append(
            Measurement(
                "n_duplicate_sequences",
                n_duplicate_sequences,
                0,
                "==",
                duplicate_status,
                "the card calls the corpus 'unique VHH sequences'",
            )
        )
        if n_duplicate_sequences:
            result.messages.append(
                f"{n_duplicate_sequences:,} duplicate sequence(s) found, but the "
                "dataset card describes the corpus as unique. Treat this as a "
                "schema surprise: confirm whether rows differ in some other "
                "column before deduplicating."
            )

        # -- identifiers ----------------------------------------------------
        id_column = schema.column("id")
        if id_column in present:
            n_duplicate_ids = int(frame[id_column].duplicated().sum())
            result.measurements.append(
                self.measure_max("n_duplicate_onu_ids", n_duplicate_ids, 0, GateStatus.FAIL)
            )

        # -- clusters -------------------------------------------------------
        cluster_column = schema.column("cluster")
        size_column = schema.column("cluster_size")
        if cluster_column in present:
            result.measurements.append(
                self.measure_info("n_clusters", int(frame[cluster_column].nunique()))
            )
            if size_column in present:
                actual = frame.groupby(cluster_column, observed=True)[sequence_column].transform(
                    "count"
                )
                recorded = pd.to_numeric(frame[size_column], errors="coerce")
                mismatched = int((actual != recorded).sum())
                result.measurements.append(
                    self.measure_max(
                        "n_cluster_size_mismatches",
                        mismatched,
                        0,
                        GateStatus.WARN,
                        "'Cluster size' vs. counted members in this table",
                    )
                )
                if mismatched:
                    result.messages.append(
                        f"'Cluster size' disagrees with the counted membership on "
                        f"{mismatched:,} row(s). Expected if this table is a SUBSET "
                        "of the corpus (sizes were computed on the whole), which is "
                        "why this is a WARN. On the full table it would mean the "
                        "cluster columns were not carried over faithfully."
                    )

        # -- labels ---------------------------------------------------------
        label_column = schema.column("label")
        counts = frame[label_column].value_counts(dropna=False)
        label_counts = {str(k): int(v) for k, v in counts.items()}
        result.details["label_counts"] = label_counts
        result.measurements.append(self.measure_info("label_counts", label_counts))

        known_labels = {
            schema.label(key)
            for key in ("binder", "non_binder", "noise", "non_significant")
        }
        unexpected = sorted(set(label_counts) - known_labels - {"nan", "None", "<NA>"})
        result.measurements.append(
            Measurement(
                "unexpected_label_values",
                unexpected,
                [],
                "==",
                GateStatus.FAIL if unexpected else GateStatus.PASS,
                "label vocabulary from the card",
            )
        )
        if unexpected:
            result.messages.append(
                f"Unexpected Label value(s): {unexpected}. Either the card's "
                "vocabulary is incomplete or configs/schema.yaml:labels is wrong."
            )

        for key in ("binder", "non_binder", "noise", "non_significant"):
            value = schema.label(key)
            count = label_counts.get(value, 0)
            result.measurements.append(
                self.measure_info(
                    f"n_label_{key}", count, f"{count / max(len(frame), 1):.2%} of rows"
                )
            )

        # -- IE-score ranges -------------------------------------------------
        for key in ("background_ie", "target_ie"):
            column = schema.column(key)
            values = pd.to_numeric(frame[column], errors="coerce")
            result.measurements.append(
                self.measure_info(
                    f"{key}_min_max",
                    [float(values.min()), float(values.max())],
                    "-500 is the documented substitute for negative infinity",
                )
            )
            n_na = int(values.isna().sum())
            result.measurements.append(
                Measurement(
                    f"n_{key}_non_numeric",
                    n_na,
                    0,
                    "==",
                    GateStatus.WARN if n_na else GateStatus.PASS,
                    "non-numeric or missing IE-score; G2 reports these unresolvable",
                )
            )

        context.cache["label_counts"] = label_counts
        return result


def quarantined_indices(context: GateContext) -> np.ndarray:
    """Rows G1 quarantined for non-canonical residues. Empty if G1 found none."""
    value: Any = context.cache.get("quarantined_rows")
    return np.asarray(value, dtype=int) if value is not None else np.array([], dtype=int)
