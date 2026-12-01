"""Build a small random CNN and a synthetic dataset so the harness can run end to end.

Labels come from the fp32 model with 10% random label noise, so fp32 is near
(but not exactly) 100% and compressed variants show a real, measurable drop.
This is a smoke test for the pipeline, not a real accuracy result.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

OUT = Path(__file__).parent / "demo"
NUM_CLASSES = 10


def build_model(rng: np.random.Generator) -> onnx.ModelProto:
    def w(*shape):
        return numpy_helper.from_array(
            (rng.standard_normal(shape) * 0.1).astype(np.float32), name="")

    def init(name, arr):
        t = numpy_helper.from_array(arr.astype(np.float32), name=name)
        return t

    inits = [
        init("c1_w", rng.standard_normal((32, 3, 3, 3)) * 0.2),
        init("c1_b", np.zeros(32)),
        init("c2_w", rng.standard_normal((64, 32, 3, 3)) * 0.1),
        init("c2_b", np.zeros(64)),
        init("fc1_w", rng.standard_normal((64 * 8 * 8, 256)) * 0.02),
        init("fc1_b", np.zeros(256)),
        init("fc2_w", rng.standard_normal((256, NUM_CLASSES)) * 0.05),
        init("fc2_b", np.zeros(NUM_CLASSES)),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "c1_w", "c1_b"], ["c1"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Conv", ["p1", "c2_w", "c2_b"], ["c2"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("MaxPool", ["r2"], ["p2"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["p2"], ["flat"], axis=1),
        helper.make_node("Gemm", ["flat", "fc1_w", "fc1_b"], ["h"]),
        helper.make_node("Relu", ["h"], ["hr"]),
        helper.make_node("Gemm", ["hr", "fc2_w", "fc2_b"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "demo_cnn",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, NUM_CLASSES])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    return model


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    model = build_model(rng)
    model_path = OUT / "model.onnx"
    onnx.save(model, model_path)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    def predict(x):
        return np.concatenate([sess.run(None, {"input": x[i:i + 1]})[0] for i in range(len(x))])

    inputs = rng.standard_normal((300, 3, 32, 32)).astype(np.float32)
    calib = rng.standard_normal((100, 3, 32, 32)).astype(np.float32)
    labels = predict(inputs).argmax(1)
    noise = rng.random(len(labels)) < 0.10
    labels[noise] = rng.integers(0, NUM_CLASSES, noise.sum())

    np.savez(OUT / "data.npz", inputs=inputs, labels=labels, calib_inputs=calib)
    print(f"wrote {model_path} and {OUT / 'data.npz'}", file=sys.stderr)


if __name__ == "__main__":
    main()
