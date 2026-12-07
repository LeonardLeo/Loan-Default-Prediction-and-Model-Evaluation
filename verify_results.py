"""Check the published aggregate report against a fresh analysis."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

CHARTS = ("batch_lift", "model_comparison", "precision_recall", "score_reliability")


def compare(expected, actual, path="report"):
    if type(expected) is not type(actual):
        raise ValueError(f"{path}: type mismatch")
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{path}: fields differ")
        for key in expected:
            compare(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            raise ValueError(f"{path}: length mismatch")
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(expected, actual, rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError(f"{path}: {expected} != {actual}")
    elif expected != actual:
        raise ValueError(f"{path}: {expected} != {actual}")


def chart_difference(published, regenerated):
    with Image.open(published) as ref, Image.open(regenerated) as fresh:
        if min(ref.size) < 300 or min(fresh.size) < 300:
            raise ValueError("Unexpected chart resolution")
        if abs(ref.width / ref.height - fresh.width / fresh.height) > .01:
            raise ValueError("Chart aspect ratios differ")
        target = ref.size
        a = np.asarray(ref.convert("RGB"), dtype=np.float32)
        b = np.asarray(fresh.convert("RGB").resize(target, Image.Resampling.LANCZOS),
                       dtype=np.float32)
        return float(np.abs(a-b).mean())


def verify(published=Path("docs/results"), generated=Path("results")):
    compare(json.loads((published/"metrics.json").read_text()),
            json.loads((generated/"metrics.json").read_text()))
    for name in CHARTS:
        diff = chart_difference(published/"reference_charts"/f"{name}.jpg", generated/f"{name}.png")
        # Allow compression and small rendering differences, not wholesale changes.
        if diff > 6:
            raise ValueError(f"{name}: mean pixel difference {diff:.2f} exceeds 6")
        print(f"{name}: mean pixel difference {diff:.2f}")
    print("Published metrics and chart consistency checks passed.")


if __name__ == "__main__":
    verify()
