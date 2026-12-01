"""Create a 32x32 test image and the top-3 the Python pipeline expects for the demo model.

The browser test must reproduce these predictions. 32x32 is the model's input size, so the
browser's resize is an identity and both pipelines see the same pixels.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "food_demo" / "scripts"))
from evaluate import preprocess  # noqa: E402
import onnxruntime as ort  # noqa: E402

cfg = json.loads((ROOT / "food_demo/web/models/config.json").read_text())
rng = np.random.default_rng(7)
pixels = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
img = Image.fromarray(pixels, "RGB")
fixtures = HERE / "fixtures"
fixtures.mkdir(exist_ok=True)
img.save(fixtures / "test_32.png")

sess = ort.InferenceSession(str(ROOT / "food_demo/web/models" / Path(cfg["model"]).name),
                            providers=["CPUExecutionProvider"])
x = preprocess(img, cfg["input_size"], cfg["mean"], cfg["std"])
logits = sess.run(None, {sess.get_inputs()[0].name: x})[0].reshape(-1)
probs = np.exp(logits - logits.max()); probs /= probs.sum()
order = np.argsort(-probs)[:3]
expected = {"top": [{"label": cfg["labels"][i], "p": float(probs[i])} for i in order]}
(fixtures / "expected.json").write_text(json.dumps(expected, indent=2))
print(json.dumps(expected, indent=2))
