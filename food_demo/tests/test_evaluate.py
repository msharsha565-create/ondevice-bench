"""Tests for the shared eval code, using a small Parquet file with Food-101's schema."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "food_demo" / "scripts"))
from evaluate import evaluate_model, preprocess, read_rows, write_benchmark_json  # noqa: E402

DEMO = ROOT / "food_demo" / "web" / "models"
CFG = json.loads((DEMO / "config.json").read_text())


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _shard(tmp_path, n=12):
    rng = np.random.default_rng(3)
    images = [{"bytes": _png(rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)), "path": None}
              for _ in range(n)]
    labels = [int(i % 10) for i in range(n)]
    table = pa.table({
        "image": pa.array(images, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "label": pa.array(labels, type=pa.int64()),
    })
    path = tmp_path / "shard.parquet"
    pq.write_table(table, path)
    return path


def test_preprocess_shape_and_range():
    img = Image.fromarray(np.full((50, 40, 3), 255, np.uint8), "RGB")
    x = preprocess(img, 32, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    assert x.shape == (1, 3, 32, 32) and x.dtype == np.float32
    np.testing.assert_allclose(x, 1.0, atol=1e-6)  # white -> (1 - 0.5) / 0.5


def test_preprocess_matches_manual_normalization():
    arr = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    img = Image.fromarray(arr, "RGB")  # already 32x32: resize is identity
    x = preprocess(img, 32, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    expected = (arr / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    np.testing.assert_allclose(x[0].transpose(1, 2, 0), expected, rtol=1e-5, atol=1e-5)


def test_read_rows_and_sampling(tmp_path):
    shard = _shard(tmp_path, n=12)
    rows = read_rows(shard)
    assert len(rows) == 12 and all(isinstance(lb, int) for _, lb in rows)
    sample = read_rows(shard, limit=5, seed=0)
    assert len(sample) == 5
    assert sample == read_rows(shard, limit=5, seed=0)  # deterministic


def test_evaluate_model_end_to_end(tmp_path):
    shard = _shard(tmp_path, n=12)
    rows = read_rows(shard)
    res = evaluate_model(DEMO / Path(CFG["model"]).name, rows, CFG["input_size"],
                         CFG["mean"], CFG["std"], latency_runs=3, warmup=1)
    assert res["samples"] == 12
    assert 0.0 <= res["top1"] <= 1.0
    assert res["latency_median_ms"] > 0 and res["latency_p90_ms"] >= res["latency_median_ms"] * 0.5


def test_write_benchmark_json(tmp_path):
    out = tmp_path / "benchmark.json"
    write_benchmark_json(out, "unit test", [{"name": "x", "file": "x.onnx", "size_mb": 1.0,
                                             "top1": 0.5, "latency_median_ms": 2.0,
                                             "latency_p90_ms": 3.0, "samples": 4, "host": "h"}])
    data = json.loads(out.read_text())
    assert data["dataset"] == "unit test" and data["variants"][0]["top1"] == 0.5
