"""Seeds and the environment record, shared by the gate runner, G9 and
``scripts/write_environment.py``.

Seeding. Every model in this pipeline already takes an explicit seed
(``random_state`` for scikit-learn and LightGBM, ``np.random.default_rng``
for every sampler), and no module draws from a global RNG. :func:`seed_everything`
fixes the global RNGs anyway -- Python ``random``, NumPy's legacy global
state, and torch when it is in use -- so that a future call to a global RNG is
reproducible rather than silently random. It never *imports* torch: torch is
optional (``plm`` extra) and slow to import, so it is seeded only when it is
already loaded or a config block that uses it is enabled.

Environment. :func:`environment_report` renders the interpreter, platform and
library versions, and the comparison against the pins in the repo root's
``requirements.txt`` (which ``track_b/pyproject.toml`` defers to). The text
holds no path, user name, token or timestamp, so it is stable across runs and
safe to commit.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

#: Libraries whose version can change a number this pipeline reports.
TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "pyarrow",
    "PyYAML",
    "huggingface_hub",
    "torch",
)

_PIN = re.compile(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s;#]+)")


def torch_in_use(config: dict[str, Any] | None) -> bool:
    config = config or {}
    plm = bool(config.get("features", {}).get("plm", {}).get("enabled", False))
    cnn = bool(config.get("models", {}).get("cnn", {}).get("enabled", False))
    return plm or cnn or "torch" in sys.modules


def seed_everything(seed: int, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Fix every global RNG this process could use; return what was done."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    record: dict[str, Any] = {
        "seed": int(seed),
        "python_random": True,
        "numpy_global": True,
        # Only the interpreter's launch environment can set this; it is
        # reported, not set. Nothing here depends on str hashing (k-mer
        # hashing uses a stable digest; tests/test_features.py checks it).
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unset"),
        "torch": "not in use",
    }
    if torch_in_use(config):
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            record["torch"] = "seeded"
        except ImportError:
            record["torch"] = "enabled in config but not installed"
    return record


def installed_versions(packages: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in packages:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def read_pins(requirements: Path) -> dict[str, str]:
    """``name==version`` lines, keyed by normalised name."""
    if not requirements.exists():
        return {}
    pins: dict[str, str] = {}
    for line in requirements.read_text(encoding="utf-8").splitlines():
        match = _PIN.match(line)
        if match:
            pins[_normalise(match.group(1))] = match.group(2)
    return pins


def _normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def compare_to_pins(versions: dict[str, str | None], pins: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Per package: installed, pinned, and whether they agree."""
    table: dict[str, dict[str, Any]] = {}
    for name, installed in versions.items():
        pinned = pins.get(_normalise(name))
        if installed is None:
            state = "not installed"
        elif pinned is None:
            state = "unpinned"
        elif installed == pinned:
            state = "match"
        else:
            state = "MISMATCH"
        table[name] = {"installed": installed, "pinned": pinned, "state": state}
    return table


def environment_report(requirements: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    table = compare_to_pins(installed_versions(), read_pins(requirements))
    lines = [
        "# Track B environment (written by G9 / `make env`; no paths, no timestamps)",
        f"python {platform.python_version()} ({platform.python_implementation()})",
        f"platform {platform.system()} {platform.release()} {platform.machine()}",
        f"pins from {requirements.name} (repo root)",
        "",
        f"{'package':<18} {'installed':<16} {'pinned':<16} state",
    ]
    for name, row in table.items():
        lines.append(f"{name:<18} {str(row['installed']):<16} {str(row['pinned']):<16} {row['state']}")
    return "\n".join(lines) + "\n", table


def write_environment(path: Path, requirements: Path) -> dict[str, dict[str, Any]]:
    text, table = environment_report(requirements)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return table
