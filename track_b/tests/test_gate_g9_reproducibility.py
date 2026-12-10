"""G9 -- reproducibility (with licence-provenance sub-checks), on MOCK data.

Runs G2 -> G3 on the small mock corpus, fits G5's LightGBM CV once, then lets
G9 re-fit it and compare out-of-fold vectors. The environment report is
written to tmp_path, never to the tracked reports/environment.txt.
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from sepiq_b.cv import run_cross_validation
from sepiq_b.features.matrix import build_feature_matrix
from sepiq_b.gates.base import GateContext, GateStatus
from sepiq_b.gates.g2_labels import G2LabelLeakageGate
from sepiq_b.gates.g3_splits import G3SplitGate
from sepiq_b.gates.g9_reproducibility import G9ReproducibilityGate, _endpoint_scan
from sepiq_b.reproducibility import compare_to_pins, read_pins, seed_everything


def _config(config, tmp_path, **overrides):
    cfg = copy.deepcopy(config)
    cfg["gates"]["g9_reproducibility"]["environment_report"] = str(tmp_path / "environment.txt")
    cfg["gates"]["g9_reproducibility"].update(overrides)
    return cfg


@pytest.fixture(scope="module")
def primed_cache(mock_dataset, schema, config):
    """The cache G9 reads, built the way G3 and G5 build it."""
    context = GateContext(source="mock", schema=schema, config=config, dataset=mock_dataset)
    G2LabelLeakageGate().run(context)
    G3SplitGate().run(context)
    matrix = build_feature_matrix(context.cache["supervised_frame"], schema=schema, config=config)
    context.cache["feature_matrix"] = matrix
    context.cache["cv_lightgbm"] = run_cross_validation(
        matrix,
        np.asarray(context.cache["y"]).astype(int),
        context.cache["folds"],
        "lightgbm",
        seed=int(config["seed"]),
        config=config,
        sample_weight=context.cache.get("sample_weight"),
    )
    return dict(context.cache)


def _run(primed_cache, mock_dataset, schema, cfg, **cache_overrides):
    context = GateContext(source="mock", schema=schema, config=cfg, dataset=mock_dataset)
    context.cache.update(primed_cache)
    context.cache.update(cache_overrides)
    return G9ReproducibilityGate().run(context)


def _m(result, name):
    return next(m for m in result.measurements if m.name == name)


def test_rerun_reproduces_oof_bit_for_bit(primed_cache, mock_dataset, schema, config, tmp_path):
    result = _run(primed_cache, mock_dataset, schema, _config(config, tmp_path))
    oof = _m(result, "oof_max_abs_difference")
    assert oof.value == 0.0 and oof.status is GateStatus.PASS
    assert result.status is not GateStatus.FAIL, [(m.name, m.value) for m in result.measurements]
    assert (tmp_path / "environment.txt").exists()


def test_a_perturbed_oof_vector_fails(primed_cache, mock_dataset, schema, config, tmp_path):
    first = primed_cache["cv_lightgbm"]
    oof = first.oof.copy()
    oof[np.flatnonzero(first.scored_mask)[0]] += 1e-9
    tampered = dataclasses.replace(first, oof=oof)
    result = _run(primed_cache, mock_dataset, schema, _config(config, tmp_path), cv_lightgbm=tampered)
    assert _m(result, "oof_max_abs_difference").status is GateStatus.FAIL
    assert result.status is GateStatus.FAIL


def test_disabled_rerun_warns_instead_of_claiming(primed_cache, mock_dataset, schema, config, tmp_path):
    result = _run(primed_cache, mock_dataset, schema, _config(config, tmp_path, rerun_oof=False))
    assert _m(result, "oof_bit_for_bit").status is GateStatus.WARN


def test_missing_g5_cache_fails(mock_dataset, schema, config, tmp_path):
    context = GateContext(source="mock", schema=schema, config=_config(config, tmp_path), dataset=mock_dataset)
    result = G9ReproducibilityGate().run(context)
    assert _m(result, "oof_bit_for_bit").status is GateStatus.FAIL


def test_seed_missing_from_seed_list_fails(primed_cache, mock_dataset, schema, config, tmp_path):
    cfg = _config(config, tmp_path, rerun_oof=False)
    cfg["seeds"] = [1, 2, 3]
    result = _run(primed_cache, mock_dataset, schema, cfg)
    assert _m(result, "seed_in_rank_stability_list").status is GateStatus.FAIL


def test_licence_subchecks_are_reported(primed_cache, mock_dataset, schema, config, tmp_path):
    result = _run(primed_cache, mock_dataset, schema, _config(config, tmp_path, rerun_oof=False))
    names = {m.name for m in result.measurements}
    assert {
        "licence.provenance_recorded",
        "licence.acknowledgement_present",
        "licence.evaluation_endpoints_in_code",
    } <= names
    assert _m(result, "licence.evaluation_endpoints_in_code").value == 0


def test_seed_everything_is_repeatable():
    seed_everything(123)
    a = (np.random.rand(3), __import__("random").random())
    seed_everything(123)
    b = (np.random.rand(3), __import__("random").random())
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


def test_pin_comparison(tmp_path):
    req = tmp_path / "requirements.txt"
    req.write_text("numpy==1.0.0\nscikit_learn==2.0\n# comment\nfoo>=3\n", encoding="utf-8")
    pins = read_pins(req)
    table = compare_to_pins({"numpy": "1.0.0", "scikit-learn": "2.1", "lightgbm": "4.0", "torch": None}, pins)
    assert table["numpy"]["state"] == "match"
    assert table["scikit-learn"]["state"] == "MISMATCH"
    assert table["lightgbm"]["state"] == "unpinned"
    assert table["torch"]["state"] == "not installed"


def test_endpoint_scan_flags_held_out_target_urls(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "ok.py").write_text("URL = 'https://huggingface.co/datasets/x'\n", encoding="utf-8")
    (src / "bad.py").write_text(
        "URL = 'https://www.ebi.ac.uk/pdbe/complex-pred/capri/target/66/381/'\n", encoding="utf-8"
    )
    (src / "other.py").write_text("URL = 'https://example.org/page'\n", encoding="utf-8")
    evaluation, other = _endpoint_scan([src])
    assert evaluation == ["src/bad.py:www.ebi.ac.uk"]
    assert other == ["src/other.py:example.org"]
