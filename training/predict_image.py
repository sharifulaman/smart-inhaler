"""Classify one or more photos with the trained inhaler-in-mouth model.

    python training/predict_image.py photo1.jpg photo2.png
    python training/predict_image.py some_folder/
"""
from __future__ import annotations

import argparse
import os
import sys

import joblib
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_image_classifier import DISPLAY, features, load_backbone  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--model", default="models/inhaler_mouth_clf.joblib")
    ap.add_argument("--uncertain", type=float, default=0.6, help="below this confidence print 'Unable to Determine'")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    net = load_backbone(bundle["backbone"])
    files = []
    for p in a.paths:
        files += [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.lower().endswith(EXTS)] if os.path.isdir(p) else [p]
    for f in files:
        x = features(net, Image.open(f), bundle.get("crop", "none"))[None]
        prob = bundle["head"].predict_proba(x)[0]
        i = int(prob.argmax())
        label = DISPLAY[bundle["classes"][i]] if prob[i] >= a.uncertain else "Unable to Determine"
        print(f"{os.path.basename(f)}: {label}  (confidence {prob[i]:.2f})")


if __name__ == "__main__":
    main()
