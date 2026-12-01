"""Install the demo model (synthetic CNN, int8) so the site runs before real assets are fetched.

The demo model is NOT a food recognizer. It was trained on nothing and labels are placeholders.
Its purpose is to prove the browser pipeline (load, preprocess, infer, show results, offline).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # ondevice-bench/
FOOD = ROOT / "food_demo"
sys.path.insert(0, str(ROOT))

from ondevice_bench.tasks import ClassificationTask  # noqa: E402
from ondevice_bench.variants import make_variant     # noqa: E402

DEMO_MODEL = ROOT / "examples" / "demo" / "model.onnx"
DEMO_DATA = ROOT / "examples" / "demo" / "data.npz"


def main() -> None:
    web = FOOD / "web"
    work = FOOD / "_work"
    task = ClassificationTask(dataset=str(DEMO_DATA))
    artifact = make_variant("int8_static", DEMO_MODEL, work, task, {"calib_samples": 100})
    shutil.copyfile(artifact, web / "models" / "demo_int8.onnx")
    shutil.rmtree(work, ignore_errors=True)

    labels = [f"demo class {i}" for i in range(10)]
    (web / "models" / "config.json").write_text(json.dumps({
        "name": "Demo model (synthetic CNN, int8)",
        "model": "models/demo_int8.onnx",
        "input_size": 32,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "labels": labels,
        "demo": True,
    }, indent=2))

    # Convert the harness results (same synthetic data) into the benchmark page format.
    results = json.loads((ROOT / "runs" / "demo" / "results.json").read_text())
    variants = []
    for r in results["results"]:
        variants.append({
            "name": r["variant"],
            "file": Path(r["file"]).name,
            "size_mb": r["size_mb"],
            "top1": r["metric"],
            "samples": r["samples"],
            "latency_median_ms": r["latency_median_ms"],
            "latency_p90_ms": r["latency_p90_ms"],
            "host": "harness run on host CPU (ONNX Runtime)",
        })
    (web / "benchmark.json").write_text(json.dumps({
        "dataset": "SYNTHETIC demo data (labels from the model itself + 10% noise). Not real accuracy.",
        "demo": True,
        "variants": variants,
    }, indent=2))
    print("demo assets installed")


if __name__ == "__main__":
    main()
