"""Evaluasi ensemble (rata-rata probabilitas MobileNetV3 + ResNet50) di test set."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from engine import CLASSES, ROOT, TF, forward, load_models

MODELS = load_models()
data = ROOT / "poopscan_work" / "data"
df = pd.read_csv(data / "splits.csv")
df = df[df.split == "test"].reset_index(drop=True)
y, pred = [], []
for i, r in df.iterrows():
    im = Image.open(data / Path(r.path.replace("\\", "/"))).convert("RGB")
    x = TF(im).unsqueeze(0)
    with torch.no_grad():
        p = torch.stack([forward(MODELS[n], n, x)[0].softmax(1)[0] for n in MODELS]).mean(0)
    y.append(CLASSES.index(r.label))
    pred.append(int(p.argmax()))
    if (i + 1) % 100 == 0:
        print(f"{i + 1}/{len(df)}")

cm = np.zeros((3, 3))
np.add.at(cm, (y, pred), 1)
precision = np.diag(cm) / np.maximum(cm.sum(0), 1)
recall = np.diag(cm) / np.maximum(cm.sum(1), 1)
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
row = {"model": "ensemble", "accuracy": np.trace(cm) / cm.sum(),
       "precision": precision.mean(), "recall": recall.mean(), "f1": f1.mean()}
with open(ROOT / "results" / "ensemble.csv", "w", newline="") as f:
    w = csv.DictWriter(f, row.keys())
    w.writeheader()
    w.writerow(row)
for k, v in row.items():
    print(k, v if k == "model" else f"{v:.4%}")
print(f"salah prediksi: {int(cm.sum() - np.trace(cm))} dari {len(df)}")
