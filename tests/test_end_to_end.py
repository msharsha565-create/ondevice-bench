import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))

from make_demo import build_model, NUM_CLASSES  # noqa: E402
from ondevice_bench.runner import run  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    import onnx
    import onnxruntime as ort

    d = tmp_path_factory.mktemp("demo")
    rng = np.random.default_rng(1)
    model = build_model(rng)
    model_path = d / "model.onnx"
    onnx.save(model, model_path)
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = rng.standard_normal((40, 3, 32, 32)).astype(np.float32)
    calib = rng.standard_normal((20, 3, 32, 32)).astype(np.float32)
    labels = np.array([sess.run(None, {"input": x[None]})[0].argmax() for x in inputs])
    np.savez(d / "data.npz", inputs=inputs, labels=labels, calib_inputs=calib)
    return d


def test_end_to_end_reports_and_gates(demo, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    cfg = {
        "model": str(demo / "model.onnx"),
        "task": {"type": "classification", "dataset": str(demo / "data.npz")},
        "variants": ["fp32", "int8_dynamic", "int8_static", "demo_plugins:prune"],
        "variant_options": {"int8_static": {"calib_samples": 20},
                            "demo_plugins:prune": {"sparsity": 0.3}},
        "criteria": {"max_metric_drop": 0.5},
        "benchmark": {"warmup": 1, "runs": 3},
        "output_dir": str(demo / "runs"),
    }
    summary = run(cfg)
    by_name = {r["variant"]: r for r in summary["results"]}

    assert set(by_name) == {"fp32", "int8_dynamic", "int8_static", "demo_plugins:prune"}
    assert by_name["fp32"]["metric"] == 1.0  # labels were produced by fp32 itself
    assert by_name["int8_dynamic"]["size_mb"] < by_name["fp32"]["size_mb"]
    assert by_name["int8_static"]["size_mb"] < by_name["fp32"]["size_mb"]
    assert summary["recommended"] is not None

    saved = json.loads((demo / "runs" / "results.json").read_text())
    assert saved["recommended"] == summary["recommended"]
    report = (demo / "runs" / "report.md").read_text()
    assert "On-device compression report" in report and "Recommended" in report


def test_baseline_is_always_first(demo, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    cfg = {
        "model": str(demo / "model.onnx"),
        "task": {"type": "classification", "dataset": str(demo / "data.npz")},
        "variants": ["int8_dynamic"],
        "benchmark": {"warmup": 0, "runs": 1},
        "output_dir": str(demo / "runs2"),
    }
    summary = run(cfg)
    assert summary["results"][0]["variant"] == "fp32"
