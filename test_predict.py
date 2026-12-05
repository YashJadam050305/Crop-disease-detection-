"""Smoke test: load the trained model and predict one sample per class.

Usage:
    python test_predict.py [--samples samples] [--model plant_disease_model.keras]

Prints the predicted class + confidence for each sample image, and a
summary of how many of the 5 samples were classified correctly.
Exits non-zero if the model file is missing or any prediction fails.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="samples")
    ap.add_argument("--model", default="plant_disease_model.keras")
    args = ap.parse_args()

    model_path = (REPO_ROOT / args.model).resolve()
    if not model_path.exists():
        print(f"FAIL: model file not found: {model_path}")
        return 1
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path)
    class_names = json.loads((REPO_ROOT / "class_names.json").read_text())
    samples_dir = (REPO_ROOT / args.samples).resolve()
    if not samples_dir.exists():
        print(f"FAIL: samples folder not found: {samples_dir}")
        return 1

    correct = 0
    total = 0
    for class_dir in sorted(samples_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        images = sorted(class_dir.glob("*.jpg"))
        if not images:
            continue
        image = Image.open(images[0]).convert("RGB").resize((224, 224))
        # Raw 0-255 float32: the model's Rescaling layer maps to [-1, 1].
        x = np.array(image, dtype="float32")[None, ...]
        probs = model.predict(x, verbose=0)[0]
        best = class_names[int(np.argmax(probs))]
        conf = float(np.max(probs))
        ok = best == class_dir.name
        correct += ok
        total += 1
        print(f"{class_dir.name:25s} -> {best:25s} {conf:6.1%} "
              f"{'OK' if ok else 'WRONG'}")
    print(f"\n{correct}/{total} sample images classified correctly")
    return 0 if correct == total else 2


if __name__ == "__main__":
    sys.exit(main())
