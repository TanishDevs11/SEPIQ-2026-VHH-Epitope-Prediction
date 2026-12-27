"""The committed README figures must equal a fresh render of the committed reports."""

from __future__ import annotations

import importlib.util
import xml.etree.ElementTree as ET

import pytest

from sepiq_b import TRACK_B_ROOT
from sepiq_b.hygiene import SEQUENCE_RUN_PATTERN, scan_token_text

MAX_FIGURE_BYTES = 200 * 1024

spec = importlib.util.spec_from_file_location("make_figures", TRACK_B_ROOT / "scripts" / "make_figures.py")
make_figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_figures)

NAMES = sorted(make_figures.FIGURE_BUILDERS)


@pytest.mark.parametrize("name", NAMES)
def test_committed_figure_matches_a_fresh_run(name):
    fresh = make_figures.FIGURE_BUILDERS[name]().encode("utf-8")
    assert fresh == make_figures.FIGURE_BUILDERS[name]().encode("utf-8")
    assert (make_figures.FIGURES / name).read_bytes() == fresh, "run python scripts/make_figures.py"


def test_every_committed_figure_has_a_generator():
    assert sorted(p.name for p in make_figures.FIGURES.iterdir()) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_figure_is_small_valid_and_clean(name):
    """The hygiene text scan skips .svg, so its rules are applied here."""
    raw = (make_figures.FIGURES / name).read_bytes()
    text = raw.decode("utf-8")
    assert len(raw) <= MAX_FIGURE_BYTES
    ET.fromstring(text)
    assert scan_token_text(text) is None
    assert SEQUENCE_RUN_PATTERN.search(text) is None


def test_disagreeing_sources_are_an_error(tmp_path, monkeypatch):
    for source in ("split_comparison.md", "cv_metrics.json"):
        body = (make_figures.REPORTS / source).read_text(encoding="utf-8")
        if source.endswith(".md"):
            assert "| lightgbm | 0.9661 | 0.8000 |" in body
            body = body.replace("| lightgbm | 0.9661 | 0.8000 |", "| lightgbm | 0.9661 | 0.8100 |")
        (tmp_path / source).write_text(body, encoding="utf-8")
    monkeypatch.setattr(make_figures, "REPORTS", tmp_path)
    with pytest.raises(make_figures.SourceError, match="lightgbm"):
        make_figures.load_split_auprc()
