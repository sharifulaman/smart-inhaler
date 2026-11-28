"""Fine-tune a pretrained CNN end-to-end (with augmentation) on the in-mouth / outside-mouth photos.

Reports stratified 5-fold cross-validated accuracy, then (with --save) trains on all photos and saves
models/inhaler_mouth_cnn.pt.

    python training/finetune_image_classifier.py --images "<photo folder>" --arch efficientnet_b0 --save
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from torchvision import models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_image_classifier import CLASSES, IMAGENET_NORM, read_labels  # noqa: E402

ARCHS = {
    "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "efficientnet_v2_s": (models.efficientnet_v2_s, models.EfficientNet_V2_S_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
}
SIZE = 224
TRAIN_TF = T.Compose([
    T.RandomResizedCrop(SIZE, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(12),
    T.ColorJitter(0.3, 0.3, 0.3, 0.05),
    T.ToTensor(), T.Normalize(*IMAGENET_NORM),
])
EVAL_TF = T.Compose([T.Resize(SIZE), T.CenterCrop(SIZE), T.ToTensor(), T.Normalize(*IMAGENET_NORM)])


def build(arch):
    ctor, w = ARCHS[arch]
    net = ctor(weights=w)
    if arch.startswith("efficientnet"):
        net.classifier[-1] = torch.nn.Linear(net.classifier[-1].in_features, len(CLASSES))
    else:
        net.fc = torch.nn.Linear(net.fc.in_features, len(CLASSES))
    return net


def load(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def train(arch, imgs, y, epochs, seed):
    torch.manual_seed(seed)
    net = build(arch)
    head = [p for n, p in net.named_parameters() if n.startswith(("classifier", "fc"))]
    body = [p for n, p in net.named_parameters() if not n.startswith(("classifier", "fc"))]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(len(imgs)), max(1, len(imgs) // 16)):
            x = torch.stack([TRAIN_TF(imgs[i]) for i in b])
            loss = lossf(net(x), torch.tensor(y[b]))
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net.eval()


@torch.no_grad()
def predict_proba(net, imgs):
    out = []
    for im in imgs:
        x = EVAL_TF(im)[None]
        p = (net(x).softmax(1) + net(torch.flip(x, dims=[3])).softmax(1)) / 2
        out.append(p[0].numpy())
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", default="data/image_dataset/labels.csv")
    ap.add_argument("--arch", default="efficientnet_b0", choices=list(ARCHS))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out", default="models/inhaler_mouth_cnn.pt")
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    files, y = read_labels(a.labels)
    imgs = [load(os.path.join(a.images, f)) for f in files]
    pred = np.zeros(len(y), int)
    t0 = time.time()
    for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(files, y)):
        net = train(a.arch, [imgs[i] for i in tr], y[tr], a.epochs, seed=k)
        pred[te] = predict_proba(net, [imgs[i] for i in te]).argmax(1)
        print(f"fold {k + 1}/5 acc {accuracy_score(y[te], pred[te]):.3f}  ({time.time() - t0:.0f}s)", flush=True)
    acc, cm = accuracy_score(y, pred), confusion_matrix(y, pred).tolist()
    print(f"[{a.arch} fine-tuned] CV accuracy {acc:.3f}  confusion (rows=true {CLASSES}): {cm}")

    if a.save:
        net = train(a.arch, imgs, y, a.epochs, seed=99)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        torch.save({"arch": a.arch, "state_dict": net.state_dict(), "classes": CLASSES}, a.out)
        with open(os.path.splitext(a.out)[0] + "_report.json", "w") as f:
            json.dump({"arch": a.arch, "epochs": a.epochs, "cv_accuracy": acc, "confusion_matrix": cm,
                       "misclassified": [(files[i], CLASSES[y[i]], CLASSES[pred[i]]) for i in np.where(pred != y)[0]]},
                      f, indent=2)
        print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
