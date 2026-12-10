"""G9 — reproducibility gate, with the licence-provenance checks folded in.

The repo names G9 *reproducibility* (``track_b/README.md``, the
``g9_reproducibility`` block of ``configs/pipeline.yaml``, and the code
comments in ``io.py``, ``models/baselines.py``, ``features/kmer.py`` and
``gates/g4_sanity.py`` that defer to it). The data-use concern (licence) is
real too; the parts of it that are about *provenance* -- what exactly was
downloaded, from which commit, with which checksums -- are reproducibility
facts, so they live here as ``licence.*`` sub-checks rather than as an
invented G10. Repository hygiene (no redistribution) is G8.

Reproducibility:

* **Seeds** -- the configured seed is in the G6 seed list; the global RNGs
  were fixed by the runner (``reproducibility.seed_everything``); every
  LightGBM fit ran with ``deterministic=True`` and an explicit seed.
* **Environment** -- library versions are written to
  ``reports/environment.txt`` and compared with the root ``requirements.txt``
  pins (a mismatch is a WARN: the run is still reproducible on *this*
  environment, but not on the pinned one).
* **Raw data** -- the SHA-256 of the raw file the run used equals the digest
  the processed Parquet cache was built from, the verified-download record and
  the download checksum file.
* **Bit-for-bit OOF** -- G5's LightGBM cross-validation is re-fitted with the
  same seed, folds and features, and the out-of-fold vectors are compared
  (``oof_max_abs_difference``: 0.0 on CPU, 1e-6 if LightGBM runs on GPU).

Licence sub-checks:

* ``licence.provenance_recorded`` -- ``reports/data_check.json`` records the
  gated repo, its commit, and each file's size and SHA-256.
* ``licence.acknowledgement_present`` -- the SEPIQ/COGNANO acknowledgement and
  data-use notice in ``track_b/README.md``.
* ``licence.evaluation_endpoints_in_code`` -- no URL in ``track_b/src`` or
  ``track_b/scripts`` points at the organisers' held-out targets (CAPRI target
  or round pages); any other non-allowlisted host is a WARN for review. This
  is a static heuristic: it shows the code does not *fetch* hidden labels or
  ground truth, which is the checkable part of CLAUDE.md rule 2.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .. import RAW_DIR, REPORT_DIR, TRACK_B_ROOT
from ..cv import run_cross_validation
from ..hygiene import check_readme_notice
from ..reproducibility import seed_everything, torch_in_use, write_environment
from .base import Gate, GateContext, GateResult, GateStatus, Measurement

URL_PATTERN = re.compile(r"https?://([A-Za-z0-9.\-]+)(/[^\s\"'<>)]*)?")
#: Hosts the code may reference: the gated dataset's own host.
ALLOWED_HOSTS = ("huggingface.co",)
#: URL paths that would mean touching the held-out evaluation.
EVALUATION_PATHS = re.compile(r"complex-pred/capri/(target|round)|capri-docking\.org/.*target", re.IGNORECASE)


def _endpoint_scan(roots: list[Path]) -> tuple[list[str], list[str]]:
    """``(evaluation_urls, other_hosts)`` referenced in Python under ``roots``.

    Returns locations (``file:host``), never full URLs with query strings.
    """
    evaluation: list[str] = []
    other: list[str] = []
    for root in roots:
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for match in URL_PATTERN.finditer(text):
                host = match.group(1).lower()
                where = f"{root.name}/{path.relative_to(root).as_posix()}:{host}"
                if EVALUATION_PATHS.search(match.group(0)):
                    evaluation.append(where)
                elif not any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS):
                    other.append(where)
    return evaluation, other


def _checksum_file_digest(name: str) -> str | None:
    path = RAW_DIR / "CHECKSUMS.sha256"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].lstrip("*") == name:
            return parts[0].lower()
    return None


class G9ReproducibilityGate(Gate):
    gate_id = "g9_reproducibility"
    name = "Reproducibility & provenance"
    depends_on = ("g5_performance",)

    def check(self, context: GateContext) -> GateResult:
        result = GateResult(gate_id=self.gate_id, name=self.name, status=GateStatus.PASS)
        settings = context.gate_config(self.gate_id)
        config = context.config

        self._seeds(context, config, result)
        self._environment(settings, result)
        self._raw_digest(context, result)
        self._oof_rerun(context, settings, config, result)
        self._licence(context, result)
        return result

    # -- seeds ----------------------------------------------------------------

    def _seeds(self, context: GateContext, config: dict[str, Any], result: GateResult) -> None:
        seed = int(config.get("seed", 0))
        seeds = [int(s) for s in config.get("seeds", [])]
        result.measurements.append(self.measure_info("seed", seed, "configs/pipeline.yaml"))
        result.measurements.append(
            Measurement(
                "seed_in_rank_stability_list",
                seed in seeds,
                True,
                "==",
                GateStatus.PASS if seed in seeds else GateStatus.FAIL,
                f"seeds: {seeds}",
            )
        )
        record = context.cache.get("seed_record")
        by_runner = record is not None
        if record is None:
            record = seed_everything(seed, config)
            context.cache["seed_record"] = record
        result.measurements.append(
            Measurement(
                "global_rngs_seeded",
                {k: record[k] for k in ("python_random", "numpy_global", "torch")},
                None,
                "",
                GateStatus.PASS,
                "by the runner before G0" if by_runner else "by G9 (gate run outside the runner)",
            )
        )
        result.measurements.append(
            self.measure_info("pythonhashseed", record.get("pythonhashseed"), "reported only; no code path depends on str hashing")
        )
        cv = context.cache.get("cv_lightgbm")
        if cv is not None and cv.fit_results:
            deterministic = all(f.details.get("deterministic") is True for f in cv.fit_results)
            result.measurements.append(
                Measurement(
                    "lightgbm_deterministic_and_seeded",
                    deterministic and cv.seed == seed,
                    True,
                    "==",
                    GateStatus.PASS if deterministic and cv.seed == seed else GateStatus.FAIL,
                    f"{len(cv.fit_results)} fold fits, seed {cv.seed}",
                )
            )
        result.measurements.append(
            self.measure_info("torch_in_use", torch_in_use(config), f"torch: {record.get('torch')}")
        )

    # -- environment ------------------------------------------------------------

    def _environment(self, settings: dict[str, Any], result: GateResult) -> None:
        requirements = (TRACK_B_ROOT / str(settings.get("pinned_requirements", "../requirements.txt"))).resolve()
        out = Path(str(settings.get("environment_report", "reports/environment.txt")))
        if not out.is_absolute():
            out = TRACK_B_ROOT / out
        table = write_environment(out, requirements)
        mismatched = sorted(n for n, row in table.items() if row["state"] == "MISMATCH")
        unpinned = sorted(n for n, row in table.items() if row["state"] == "unpinned")
        result.measurements.append(
            self.measure_info("environment_report", out.name, f"{len(table)} packages; pins from {requirements.name}")
        )
        result.measurements.append(
            Measurement(
                "pinned_version_mismatches",
                mismatched,
                [],
                "==",
                GateStatus.WARN if mismatched else GateStatus.PASS,
                "installed != requirements.txt pin",
            )
        )
        if unpinned:
            result.measurements.append(self.measure_info("unpinned_packages", unpinned))
        result.details["environment"] = table

    # -- raw data digest --------------------------------------------------------

    def _raw_digest(self, context: GateContext, result: GateResult) -> None:
        from ..io import MOCK_TABLE, PROCESSED_METADATA, sha256_file

        dataset = context.dataset
        if dataset is None:
            result.measurements.append(
                Measurement("raw_data_sha256", "no dataset", None, "", GateStatus.FAIL, "G9 needs the loaded corpus")
            )
            return

        if dataset.is_mock:
            recorded = dataset.files.get(MOCK_TABLE.name)
            if not recorded:
                result.measurements.append(
                    Measurement(
                        "raw_data_sha256_matches_record",
                        "no recorded digest",
                        None,
                        "",
                        GateStatus.WARN,
                        "in-memory MOCK frame; nothing on disk to compare",
                    )
                )
                return
            current = sha256_file(MOCK_TABLE) if MOCK_TABLE.exists() else None
            ok = current == recorded
            result.measurements.append(
                Measurement(
                    "raw_data_sha256_matches_record",
                    ok,
                    True,
                    "==",
                    GateStatus.PASS if ok else GateStatus.FAIL,
                    f"MOCK table vs mock_metadata.json ({(current or 'missing')[:12]})",
                )
            )
            return

        name = context.schema.main_table_name
        current = dataset.files.get(name) or dataset.data_hash
        records: dict[str, str | None] = {}
        if PROCESSED_METADATA.exists():
            records["processed_metadata.raw_sha256"] = json.loads(PROCESSED_METADATA.read_text(encoding="utf-8")).get("raw_sha256")
        else:
            records["processed_metadata.raw_sha256"] = None
        check = REPORT_DIR / "data_check.json"
        if check.exists():
            files = json.loads(check.read_text(encoding="utf-8")).get("files", [])
            records["data_check.json"] = next((f.get("sha256") for f in files if f.get("name") == name), None)
        else:
            records["data_check.json"] = None
        records["CHECKSUMS.sha256"] = _checksum_file_digest(name)

        result.measurements.append(self.measure_info("raw_data_sha256", current, f"{name}, hashed at load"))
        for source, digest in records.items():
            if digest is None:
                status, value = GateStatus.WARN, "not recorded"
            else:
                status = GateStatus.PASS if digest == current else GateStatus.FAIL
                value = digest == current
            result.measurements.append(
                Measurement(f"raw_sha256_matches.{source}", value, True, "==", status, "")
            )

    # -- bit-for-bit OOF ------------------------------------------------------

    def _oof_rerun(
        self, context: GateContext, settings: dict[str, Any], config: dict[str, Any], result: GateResult
    ) -> None:
        if not bool(settings.get("rerun_oof", True)):
            result.measurements.append(
                Measurement(
                    "oof_bit_for_bit",
                    "not verified",
                    None,
                    "",
                    GateStatus.WARN,
                    "rerun_oof is off in configs/pipeline.yaml",
                )
            )
            return
        needed = ("cv_lightgbm", "feature_matrix", "y", "folds")
        missing = [key for key in needed if context.cache.get(key) is None]
        if missing:
            result.measurements.append(
                Measurement(
                    "oof_bit_for_bit",
                    "no G5 run to compare",
                    None,
                    "",
                    GateStatus.FAIL,
                    f"missing from the gate context: {missing}; run G3-G5 first (--only does not)",
                )
            )
            return

        first = context.cache["cv_lightgbm"]
        device = str(config.get("models", {}).get("lightgbm", {}).get("device", "cpu")).lower()
        key = "gpu_oof_max_abs_difference" if device in ("gpu", "cuda") else "oof_max_abs_difference"
        tolerance = float(settings.get(key, 0.0))

        second = run_cross_validation(
            context.cache["feature_matrix"],
            np.asarray(context.cache["y"]).astype(int),
            context.cache["folds"],
            "lightgbm",
            seed=first.seed,
            config=config,
            sample_weight=context.cache.get("sample_weight"),
        )
        same_mask = bool(np.array_equal(first.scored_mask, second.scored_mask))
        if same_mask:
            diff = float(np.max(np.abs(first.oof[first.scored_mask] - second.oof[second.scored_mask])))
        else:
            diff = float("inf")
        result.measurements.append(
            Measurement(
                "oof_max_abs_difference",
                diff,
                tolerance,
                "<=",
                GateStatus.PASS if same_mask and diff <= tolerance else GateStatus.FAIL,
                f"LightGBM on {device}, seed {first.seed}, {int(first.scored_mask.sum())} scored rows, rerun {second.seconds:.1f}s",
            )
        )
        result.measurements.append(
            self.measure_info(
                "rerun_auprc",
                second.overall.get("auprc"),
                f"first run {first.overall.get('auprc'):.6f}",
            )
        )

    # -- licence sub-checks ----------------------------------------------------

    def _licence(self, context: GateContext, result: GateResult) -> None:
        dataset = context.dataset
        real = dataset is not None and not dataset.is_mock
        check = REPORT_DIR / "data_check.json"
        problems: list[str] = []
        if not check.exists():
            problems.append("reports/data_check.json missing")
        else:
            record = json.loads(check.read_text(encoding="utf-8"))
            if not record.get("repo_id"):
                problems.append("no repo_id")
            if not re.fullmatch(r"[0-9a-f]{40}", str(record.get("repo_sha", ""))):
                problems.append("no 40-hex repo commit")
            files = record.get("files", [])
            if not files:
                problems.append("no files listed")
            for entry in files:
                if not re.fullmatch(r"[0-9a-f]{64}", str(entry.get("sha256", ""))):
                    problems.append(f"{entry.get('name')}: no sha256")
                if entry.get("local_bytes") is None or entry.get("size_match") is not True:
                    problems.append(f"{entry.get('name')}: size not verified")
        bad = GateStatus.FAIL if real else GateStatus.WARN
        result.measurements.append(
            Measurement(
                "licence.provenance_recorded",
                problems or True,
                True,
                "==",
                bad if problems else GateStatus.PASS,
                "gated repo, commit, file sizes and SHA-256 in reports/data_check.json",
            )
        )

        notice = check_readme_notice(TRACK_B_ROOT.parent)
        result.measurements.append(
            Measurement(
                "licence.acknowledgement_present",
                notice.ok,
                True,
                "==",
                GateStatus.PASS if notice.ok else GateStatus.FAIL,
                "SEPIQ/COGNANO acknowledgement and data-use notice in track_b/README.md",
            )
        )

        evaluation, other = _endpoint_scan([TRACK_B_ROOT / "src", TRACK_B_ROOT / "scripts"])
        result.measurements.append(
            Measurement(
                "licence.evaluation_endpoints_in_code",
                len(evaluation),
                0,
                "==",
                GateStatus.FAIL if evaluation else GateStatus.PASS,
                "static scan of track_b/src and scripts for held-out target URLs (heuristic)",
            )
        )
        result.measurements.append(
            Measurement(
                "licence.non_allowlisted_hosts_in_code",
                len(other),
                0,
                "==",
                GateStatus.WARN if other else GateStatus.PASS,
                f"allowed: {', '.join(ALLOWED_HOSTS)}",
            )
        )
        for where in (evaluation + other)[:10]:
            result.messages.append(f"URL host to review: {where}")
