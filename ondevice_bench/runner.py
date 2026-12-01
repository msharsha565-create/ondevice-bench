"""Run every variant against a task, apply the gates, and write reports."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .criteria import Criteria, evaluate, select_best
from .measure import latency_ms, make_session, rss_mb, size_mb
from .tasks import load_task
from .variants import make_variant

DEFAULT_VARIANTS = ["fp32", "int8_dynamic", "int8_static"]


def benchmark_variant(name: str, path: Path, task: Any, cfg: dict) -> dict[str, Any]:
    samples = list(task.eval_samples())
    if not samples:
        raise ValueError("Task produced no eval samples")

    ram_before = rss_mb()
    session = make_session(path, threads=int(cfg.get("threads", 1)))
    scores = [task.score(session.run(None, feed), target) for feed, target in samples]
    lat = latency_ms(session, samples[0][0],
                     warmup=int(cfg.get("warmup", 5)), runs=int(cfg.get("runs", 50)))
    ram_after = rss_mb()
    ram_delta = None if ram_before is None or ram_after is None else ram_after - ram_before

    return {
        "variant": name,
        "file": str(path),
        "size_mb": size_mb(path),
        "metric": sum(scores) / len(scores),
        "samples": len(scores),
        "latency_median_ms": lat["median_ms"],
        "latency_p90_ms": lat["p90_ms"],
        "ram_delta_mb": ram_delta,
    }


def run(config: dict[str, Any]) -> dict[str, Any]:
    base_model = Path(config["model"])
    out_dir = Path(config.get("output_dir", "runs/latest"))
    task = load_task(config["task"])
    criteria = Criteria(**config.get("criteria", {}))
    variant_options = config.get("variant_options", {})
    bench_cfg = config.get("benchmark", {})

    variants = list(config.get("variants", DEFAULT_VARIANTS))
    if "fp32" not in variants:
        variants.insert(0, "fp32")  # baseline is always required
    variants = [variants[0]] + [v for v in variants[1:] if v != variants[0]]

    results = []
    for name in variants:
        artifact = make_variant(name, base_model, out_dir / "models", task,
                                variant_options.get(name, {}))
        results.append(benchmark_variant(name, artifact, task, bench_cfg))

    baseline = results[0]
    for r in results:
        r["passed"], r["reasons"] = evaluate(r, baseline, criteria)
        r["metric_name"] = task.metric_name
        r["metric_drop"] = baseline["metric"] - r["metric"]

    chosen = select_best(results)
    summary = {
        "metric_name": task.metric_name,
        "criteria": criteria.__dict__,
        "results": results,
        "recommended": chosen["variant"] if chosen else None,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "report.md").write_text(render_markdown(summary))
    return summary


def render_markdown(summary: dict[str, Any]) -> str:
    metric = summary["metric_name"]
    is_device = summary.get("source") == "device"
    with_host = any("host_latency_median_ms" in r for r in summary["results"])
    title = "# On-device compression report" if not is_device else "# On-device benchmark report"
    lines = [title, ""]
    if is_device:
        lines.append(f"Device: `{summary.get('device')}`, runtime: `{summary.get('runtime')}`, "
                     f"threads: {summary.get('threads')}")
    lines += [
        f"Metric: `{metric}` (baseline = fp32)",
        "",
    ]
    header = f"| Variant | Size MB | {metric} | Drop | Median ms | P90 ms | RAM Δ MB | Status |"
    divider = "|---|---|---|---|---|---|---|---|"
    if with_host:
        header = header.replace("| Status |", "| Host median ms | Status |")
        divider = divider.replace("|---|---|", "|---|---|---|", 1)
    lines += [header, divider]
    for r in summary["results"]:
        ram = "n/a" if r["ram_delta_mb"] is None else f"{r['ram_delta_mb']:.1f}"
        status = "PASS" if r["passed"] else "FAIL: " + "; ".join(r["reasons"])
        host_col = ""
        if with_host:
            host = r.get("host_latency_median_ms")
            host_col = f" {host:.2f} |" if host is not None else " n/a |"
        lines.append(
            f"| {r['variant']} | {r['size_mb']:.2f} | {r['metric']:.4f} | "
            f"{r['metric_drop']:+.4f} | {r['latency_median_ms']:.2f} | "
            f"{r['latency_p90_ms']:.2f} | {ram} |{host_col} {status} |")
    lines.append("")
    if summary["recommended"]:
        lines.append(f"**Recommended:** `{summary['recommended']}`")
    else:
        lines.append("**No variant passed all gates.** Relax criteria or try other compression.")
    lines.append("")
    if is_device:
        lines.append(f"_Latency and RAM were measured on device `{summary.get('device')}`._")
    else:
        lines.append("_Latency and RAM are host-CPU numbers. Re-measure on the target device before shipping._")
    return "\n".join(lines) + "\n"
