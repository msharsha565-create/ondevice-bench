"""Acceptance gates and variant selection.

A variant passes only if every configured gate holds. The gates already bound
how much accuracy you may lose, so among passing variants the recommendation is
the smallest model, with higher accuracy as tie-breaker. Gates left as None are
not checked.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class Criteria:
    max_metric_drop: float = 0.02      # absolute drop vs the fp32 baseline
    max_size_mb: float | None = None
    max_latency_ms: float | None = None
    max_ram_delta_mb: float | None = None


def evaluate(result: dict[str, Any], baseline: dict[str, Any], c: Criteria) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    drop = baseline["metric"] - result["metric"]
    if drop > c.max_metric_drop:
        reasons.append(f"metric drop {drop:.4f} > {c.max_metric_drop}")
    if c.max_size_mb is not None and result["size_mb"] > c.max_size_mb:
        reasons.append(f"size {result['size_mb']:.2f} MB > {c.max_size_mb}")
    if c.max_latency_ms is not None and result["latency_median_ms"] > c.max_latency_ms:
        reasons.append(f"latency {result['latency_median_ms']:.1f} ms > {c.max_latency_ms}")
    ram = result.get("ram_delta_mb")
    if c.max_ram_delta_mb is not None and ram is not None and ram > c.max_ram_delta_mb:
        reasons.append(f"RAM growth {ram:.1f} MB > {c.max_ram_delta_mb}")
    return (not reasons), reasons


def select_best(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    passing = [r for r in results if r["passed"]]
    if not passing:
        return None
    return min(passing, key=lambda r: (r["size_mb"], -r["metric"]))
