import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))

from make_demo import NUM_CLASSES, build_model  # noqa: E402
from ondevice_bench.bundle import export_bundle  # noqa: E402
from ondevice_bench.device_import import import_device_results  # noqa: E402
from ondevice_bench.runner import render_markdown  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("devdemo")
    rng = np.random.default_rng(2)
    model = build_model(rng)
    model_path = d / "model.onnx"
    onnx.save(model, model_path)
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = rng.standard_normal((6, 3, 32, 32)).astype(np.float32)
    calib = rng.standard_normal((4, 3, 32, 32)).astype(np.float32)
    labels = np.array([sess.run(None, {"input": x[None]})[0].argmax() for x in inputs])
    np.savez(d / "data.npz", inputs=inputs, labels=labels, calib_inputs=calib)
    config = {
        "model": str(model_path),
        "task": {"type": "classification", "dataset": str(d / "data.npz")},
        "variants": ["fp32", "int8_dynamic", "int8_static"],
        "variant_options": {"int8_static": {"calib_samples": 4}},
        "criteria": {"max_metric_drop": 0.5},
    }
    return d, config


def test_bundle_layout_and_sample_bytes(demo, tmp_path):
    d, config = demo
    manifest_path = export_bundle(config, tmp_path / "bundle")
    manifest = json.loads(manifest_path.read_text())

    assert manifest["metric_name"] == "top1_accuracy"
    assert manifest["input_name"] == "input"
    assert manifest["input_shape"] == [1, 3, 32, 32]
    assert len(manifest["samples"]) == 6
    assert [v["name"] for v in manifest["variants"]] == ["fp32", "int8_dynamic", "int8_static"]

    expected_bytes = 1 * 3 * 32 * 32 * 4
    for s in manifest["samples"]:
        assert (tmp_path / "bundle" / s["file"]).stat().st_size == expected_bytes
    for v in manifest["variants"]:
        assert (tmp_path / "bundle" / v["file"]).exists()
    assert not (tmp_path / "bundle" / "_work").exists()


def test_bundle_sample_roundtrip_values(demo, tmp_path):
    d, config = demo
    export_bundle(config, tmp_path / "bundle", max_samples=2)
    manifest = json.loads((tmp_path / "bundle" / "manifest.json").read_text())
    data = np.load(d / "data.npz")

    first = np.frombuffer((tmp_path / "bundle" / manifest["samples"][0]["file"]).read_bytes(),
                          dtype="<f4").reshape(1, 3, 32, 32)
    np.testing.assert_array_equal(first[0], data["inputs"][0])
    assert manifest["samples"][0]["label"] == int(data["labels"][0])
    assert len(manifest["samples"]) == 2


def test_bundle_rejects_unsupported_metric(tmp_path):
    cfg = {"model": "x.onnx", "task": {"type": "ondevice_bench.tasks:Task"}}
    with pytest.raises(Exception):
        export_bundle(cfg, tmp_path / "b")


def _device_json(tmp_path, variants):
    payload = {
        "source": "device", "device": "Test Phone", "runtime": "onnxruntime-android 1.32.0",
        "threads": 1, "metric_name": "top1_accuracy", "variants": variants,
    }
    p = tmp_path / "device.json"
    p.write_text(json.dumps(payload))
    return p


def _v(name, size, metric, median, ram=None):
    return {"variant": name, "size_mb": size, "metric": metric, "samples": 100,
            "latency_median_ms": median, "latency_p90_ms": median * 1.1, "ram_delta_mb": ram}


def test_import_gates_and_picks_smallest_passing(tmp_path):
    cfg = {"criteria": {"max_metric_drop": 0.02, "max_latency_ms": 120.0}}
    dev = _device_json(tmp_path, [
        _v("fp32", 10.0, 0.95, 90.0, 40.0),
        _v("int8_dynamic", 2.6, 0.94, 60.0, 12.0),   # passes, smallest
        _v("int8_static", 2.6, 0.945, 45.0, 12.0),   # passes, same size
        _v("pruned", 10.0, 0.94, 150.0, 40.0),       # fails latency
    ])
    host = tmp_path / "host.json"
    host.write_text(json.dumps({"results": [
        {"variant": "fp32", "latency_median_ms": 30.0},
        {"variant": "int8_dynamic", "latency_median_ms": 20.0},
    ]}))

    summary = import_device_results(cfg, dev, tmp_path / "out", host_results=host)

    by = {r["variant"]: r for r in summary["results"]}
    assert by["int8_dynamic"]["passed"] and by["int8_static"]["passed"]
    assert not by["pruned"]["passed"]
    assert any("latency" in reason for reason in by["pruned"]["reasons"])
    assert by["int8_dynamic"]["host_latency_median_ms"] == 20.0
    assert summary["recommended"] == "int8_static"  # same size as dynamic; higher accuracy wins
    assert summary["source"] == "device"


def test_import_requires_fp32_baseline(tmp_path):
    dev = _device_json(tmp_path, [_v("int8_dynamic", 2.6, 0.94, 60.0)])
    with pytest.raises(ValueError, match="fp32"):
        import_device_results({"criteria": {}}, dev, tmp_path / "out")


def test_device_report_is_labelled_as_measured(tmp_path):
    dev = _device_json(tmp_path, [_v("fp32", 10.0, 0.95, 90.0)])
    summary = import_device_results({"criteria": {}}, dev, tmp_path / "out")
    md = render_markdown(summary)
    assert "measured on device `Test Phone`" in md
    assert "Test Phone" in md
    assert "host-CPU" not in md
    assert "On-device benchmark report" in md
