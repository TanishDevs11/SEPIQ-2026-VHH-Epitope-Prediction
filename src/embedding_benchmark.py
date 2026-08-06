"""Phase 5 scaffold for future PLM embedding benchmarks.

No benchmarks are executed in Phase 5. This module only defines the planned
comparison arms and the placeholder pipeline entry points.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


BENCHMARK_ARMS = (
    "handcrafted",
    "esm2",
    "prott5",
    "antiberty",
    "combined_features",
)


@dataclass(frozen=True)
class BenchmarkPlan:
    """Description of a future embedding benchmark run."""

    arms: tuple[str, ...] = BENCHMARK_ARMS
    status: str = "planned"


def planned_benchmark_arms() -> tuple[str, ...]:
    """Return the future feature arms expected in PLM benchmarking."""

    return BENCHMARK_ARMS


def build_benchmark_plan(arms: Iterable[str] = BENCHMARK_ARMS) -> BenchmarkPlan:
    """Build a placeholder benchmark plan without fitting models."""

    selected_arms = tuple(arms)
    unknown = sorted(set(selected_arms) - set(BENCHMARK_ARMS))
    if unknown:
        available = ", ".join(BENCHMARK_ARMS)
        raise ValueError(f"Unsupported benchmark arm(s) {unknown}. Available: {available}.")
    return BenchmarkPlan(arms=selected_arms)


def run_benchmark(*args: object, **kwargs: object) -> None:
    """Placeholder for Phase 6+ benchmark execution.

    Raises:
        NotImplementedError: Always raised in Phase 5.
    """

    raise NotImplementedError(
        "Embedding benchmarks are intentionally deferred. Phase 5 only creates "
        "the PLM infrastructure scaffold; no inference or model evaluation is run."
    )
