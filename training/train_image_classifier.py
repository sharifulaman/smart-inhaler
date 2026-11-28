"""Train a still-image classifier: is the inhaler IN the mouth (correct) or OUTSIDE the mouth (wrong)?

Approach (suited to a small dataset of ~80 photos):
  1. A frozen ImageNet-pretrained CNN turns each photo into a feature vector
     (averaged over a few flipped / cropped views for robustness).
  2. A logistic-regression head is trained on those vectors.
  3. Accuracy is measured with repeated stratified 5-fold cross-validation, so every number reported
     comes from photos the model did not train on. The final model is then fit on all photos.

Usage:
    python training/train_image_classifier.py \
        --images "C:/Users/<you>/OneDrive/Desktop/Using Dataset/Using Dataset" \
        --labels data/image_dataset/labels.csv \
        --backbone all              # or convnext_tiny / efficientnet_v2_s / resnet50
Output: models/inhaler_mouth_clf.joblib and models/inhaler_mouth_clf_report.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import joblib
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models

CLASSES = ["correct", "wrong_outside_mouth"]
DISPLAY = {"correct": "Correct (inhaler in mouth)", "wrong_outside_mouth": "Wrong (inhaler outside mouth)"}
IMAGENET_NORM = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
CLIP_NORM = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])

BACKBONES = {
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "efficientnet_v2_s": (models.efficientnet_v2_s, models.EfficientNet_V2_S_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    # OpenCLIP image encoders (pip install open_clip_torch); weights download on first use
    "clip_vit_b16": ("ViT-B-16", "laion2b_s34b_b88k"),
    "clip_vit_l14": ("ViT-L-14", "laion2b_s32b_b82k"),
}


class _ClipImage(torch.nn.Module):
    def __init__(self, arch, tag):
        super().__init__()
        import open_clip
        self.m = open_clip.create_model(arch, pretrained=tag).eval()
        self.norm = CLIP_NORM

    def forward(self, x):
        return self.m.encode_image(x)


def load_backbone(name: str):
    if name.startswith("clip_"):
        return _ClipImage(*BACKBONES[name])
    ctor, weights = BACKBONES[name]
    net = ctor(weights=weights)
    if name.startswith("convnext"):
        net.classifier[2] = torch.nn.Identity()
    elif name.startswith("efficientnet"):
        net.classifier = torch.nn.Identity()
    else:
        net.fc = torch.nn.Identity()
    net.norm = IMAGENET_NORM
    return net.eval()


def views(img: Image.Image, norm, size: int = 224):
    """Whole image (letterboxed) + centre crop, each with a horizontal flip."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    pad = ImageOps.pad(img, (size, size), color=(255, 255, 255))
    crop = TF.center_crop(TF.resize(img, size), size)
    out = []
    for v in (pad, crop):
        t = TF.normalize(TF.to_tensor(v), *norm)
        out += [t, torch.flip(t, dims=[2])]
    return torch.stack(out)


@torch.no_grad()
def embed(net, img: Image.Image) -> np.ndarray:
    f = net(views(img, net.norm))
    f = torch.nn.functional.normalize(f, dim=1).mean(0)
    return f.numpy()


_FACE = None
_FACE_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "mediapipe", "face_landmarker.task")


def mouth_crop(img: Image.Image, scale: float = 3.0):
    """Square crop centred on the mouth, side = scale x outer-eye-corner distance, so the inhaler in front
    of the mouth stays in view. Returns None when no face is found."""
    global _FACE
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    if _FACE is None:
        _FACE = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_FACE_MODEL), num_faces=1,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3))
    img = ImageOps.exif_transpose(img).convert("RGB")
    res = _FACE.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(img)))
    if not res.face_landmarks:
        return None
    lm = np.array([[p.x * img.width, p.y * img.height] for p in res.face_landmarks[0]])
    mx, my = (lm[61] + lm[291]) / 2
    half = max(scale * np.linalg.norm(lm[33] - lm[263]), 40) / 2
    return img.crop((int(mx - half), int(my - half), int(mx + half), int(my + half)))


def features(net, img: Image.Image, crop: str = "none") -> np.ndarray:
    """Whole-photo embedding; with crop='mouth' the mouth-crop embedding is appended
    (the whole photo is reused when no face is found)."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    f = embed(net, img)
    if crop == "mouth":
        mc = mouth_crop(img)
        f = np.concatenate([f, embed(net, mc if mc is not None else img), [float(mc is not None)]])
    return f


def read_labels(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] in CLASSES]
    return [r["filename"] for r in rows], np.array([CLASSES.index(r["label"]) for r in rows])


def make_head():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced"))


def evaluate(X, y, seed=0):
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed)
    accs, f1s = [], []
    for tr, te in rskf.split(X, y):
        m = make_head().fit(X[tr], y[tr])
        p = m.predict(X[te])
        accs.append(accuracy_score(y[te], p)); f1s.append(f1_score(y[te], p, average="macro"))
    pred = cross_val_predict(make_head(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(f1s)), pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", default="data/image_dataset/labels.csv")
    ap.add_argument("--backbone", default="all", help="all, or comma list of: " + ", ".join(BACKBONES))
    ap.add_argument("--crop", default="mouth", choices=["none", "mouth", "both"],
                    help="mouth = add a MediaPipe mouth-region crop; both = try none and mouth, keep the better")
    ap.add_argument("--out", default="models/inhaler_mouth_clf.joblib")
    a = ap.parse_args()

    files, y = read_labels(a.labels)
    print(f"{len(files)} labelled photos: " + ", ".join(f"{c}={int((y == i).sum())}" for i, c in enumerate(CLASSES)))
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    names = list(BACKBONES) if a.backbone == "all" else a.backbone.split(",")
    crops = ["none", "mouth"] if a.crop == "both" else [a.crop]
    results = {}
    for bb in names:
        print(f"\n[{bb}] extracting features ...", flush=True)
        net = load_backbone(bb)
        mode = "mouth" if "mouth" in crops else "none"
        Xm = np.stack([features(net, Image.open(os.path.join(a.images, fn)), mode) for fn in files])
        dim = (Xm.shape[1] - 1) // 2 if mode == "mouth" else Xm.shape[1]
        if mode == "mouth":
            print(f"[{bb}] face found in {int(Xm[:, -1].sum())}/{len(files)} photos")
        for cr in crops:
            name = f"{bb}+{cr}"
            X = Xm[:, :dim] if cr == "none" else Xm
            acc, sd, f1, pred = evaluate(X, y)
            cm = confusion_matrix(y, pred).tolist()
            wrong = [(files[i], CLASSES[y[i]], CLASSES[pred[i]]) for i in np.where(pred != y)[0]]
            results[name] = dict(X=X, acc=acc, sd=sd, f1=f1, cm=cm, wrong=wrong)
            print(f"[{name}] CV accuracy {acc:.3f} +/- {sd:.3f}   macro-F1 {f1:.3f}")
            print(f"[{name}] confusion (rows=true {CLASSES}, cols=pred): {cm}")

    best = max(results, key=lambda k: results[k]["acc"])
    r = results[best]
    head = make_head().fit(r["X"], y)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    bb, cr = best.split("+")
    joblib.dump({"backbone": bb, "crop": cr, "head": head, "classes": CLASSES}, a.out)
    report = {
        "best_backbone": best, "n_images": len(files),
        "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        "cv": "5-fold stratified x5 repeats",
        "results": {k: {"accuracy_mean": v["acc"], "accuracy_std": v["sd"], "macro_f1": v["f1"],
                        "confusion_matrix": v["cm"], "misclassified": v["wrong"]} for k, v in results.items()},
    }
    with open(os.path.splitext(a.out)[0] + "_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nBest backbone: {best} (CV accuracy {r['acc']:.3f}). Saved {a.out}")
    print("Misclassified in CV (file, true, predicted):")
    for w in r["wrong"]:
        print("  ", *w)


if __name__ == "__main__":
    sys.exit(main())
