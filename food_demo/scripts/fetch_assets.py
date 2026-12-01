"""Download the Food-101 models and an eval subset, benchmark them, and install the web assets.

Run this on your own machine (it needs unrestricted access to huggingface.co and its CDN):

    python food_demo/scripts/fetch_assets.py --samples 500

What it does:
  1. Downloads the fp32, int8 and q4 ONNX models of onnx-community/swin-finetuned-food101-ONNX
     and one validation shard of ethz/food101 into food_demo/assets/ (not committed).
  2. Benchmarks each model on a random subset of the validation shard (top-1, latency, size).
  3. Writes web/benchmark.json and installs the q4 model + config into web/models/.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from evaluate import evaluate_model, read_rows, write_benchmark_json  # noqa: E402

MODEL_REPO = "https://huggingface.co/onnx-community/swin-finetuned-food101-ONNX/resolve/main"
DATA_REPO = "https://huggingface.co/datasets/ethz/food101/resolve/main/data"
FILES = {
    "fp32": ("onnx/model.onnx", "food101_fp32.onnx"),
    "int8": ("onnx/model_int8.onnx", "food101_int8.onnx"),
    "q4": ("onnx/model_q4.onnx", "food101_q4.onnx"),
}
SHARD = "validation-00000-of-00003.parquet"


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"have {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {dest.name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--latency-runs", type=int, default=30)
    args = ap.parse_args()

    assets = ROOT / "assets"
    web = ROOT / "web"
    meta = ROOT / "hf_meta"

    for key, (remote, local) in FILES.items():
        download(f"{MODEL_REPO}/{remote}", assets / local)
    download(f"{DATA_REPO}/{SHARD}", assets / SHARD)
    download(f"{MODEL_REPO}/config.json", meta / "config.json")
    download(f"{MODEL_REPO}/preprocessor_config.json", meta / "preprocessor_config.json")

    cfg = json.loads((meta / "config.json").read_text())
    pre = json.loads((meta / "preprocessor_config.json").read_text())
    labels = [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]
    size = int(pre["size"]["height"])
    mean, std = pre["image_mean"], pre["image_std"]

    rows = read_rows(assets / SHARD, limit=args.samples, seed=0)
    print(f"evaluating on {len(rows)} validation images")

    variants = []
    for key, (_, local) in FILES.items():
        path = assets / local
        res = evaluate_model(path, rows, size, mean, std, latency_runs=args.latency_runs)
        variants.append({"name": key, "file": local, "size_mb": path.stat().st_size / 2**20, **res})
        print(f"{key}: top1={res['top1']:.4f} median={res['latency_median_ms']:.1f} ms "
              f"size={variants[-1]['size_mb']:.1f} MB")

    write_benchmark_json(web / "benchmark.json",
                         dataset=f"ethz/food101 validation subset (n={len(rows)}, seed 0)",
                         variants=variants)

    shutil.copyfile(assets / FILES["q4"][1], web / "models" / "food101_q4.onnx")
    (web / "models" / "config.json").write_text(json.dumps({
        "name": "Food-101 (Swin-T, q4)",
        "model": "models/food101_q4.onnx",
        "input_size": size,
        "mean": mean,
        "std": std,
        "labels": labels,
        "demo": False,
    }, indent=2))
    print("installed web/models and web/benchmark.json")


if __name__ == "__main__":
    main()
