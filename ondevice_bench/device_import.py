"""Turn on-device benchmark results into the same gated report as host runs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .criteria import Criteria, evaluate, select_best
from .runner import render_markdown


def import_device_results(config: dict[str, Any], device_results: str | Path,
                          out_dir: str | Path,
                          host_results: str | Path | None = None) -> dict[str, Any]:
    data = json.loads(Path(device_results).read_text())
    criteria = Criteria(**config.get("criteria", {}))

    host_latency: dict[str, float] = {}
    if host_results is not None:
        host = json.loads(Path(host_results).read_text())
        host_latency = {r["variant"]: r["latency_median_ms"] for r in host["results"]}

    results = []
    for v in data["variants"]:
        r = {
            "variant": v["variant"],
            "size_mb": v["size_mb"],
            "metric": v["metric"],
            "samples": v["samples"],
            "latency_median_ms": v["latency_median_ms"],
            "latency_p90_ms": v["latency_p90_ms"],
            "ram_delta_mb": v.get("ram_delta_mb"),
        }
        if r["variant"] in host_latency:
            r["host_latency_median_ms"] = host_latency[r["variant"]]
        results.append(r)

    baseline = next((r for r in results if r["variant"] == "fp32"), None)
    if baseline is None:
        raise ValueError("Device results must include the fp32 baseline")

    for r in results:
        r["passed"], r["reasons"] = evaluate(r, baseline, criteria)
        r["metric_name"] = data["metric_name"]
        r["metric_drop"] = baseline["metric"] - r["metric"]

    chosen = select_best(results)
    summary = {
        "source": "device",
        "device": data.get("device"),
        "runtime": data.get("runtime"),
        "threads": data.get("threads"),
        "metric_name": data["metric_name"],
        "criteria": criteria.__dict__,
        "results": results,
        "recommended": chosen["variant"] if chosen else None,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    (out / "report.md").write_text(render_markdown(summary))
    return summary
