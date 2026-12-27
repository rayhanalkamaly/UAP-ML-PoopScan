import base64
import csv
import io
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parent
CLASSES = ["cocci", "healthy", "salmo"]
INFO = {
    "cocci": ("Coccidiosis", "Pisahkan ayam yang dicurigai, jaga litter tetap kering, dan hubungi dokter hewan untuk pemeriksaan."),
    "healthy": ("Sehat", "Pola feses mirip kelas sehat. Tetap pantau nafsu makan, aktivitas, dan kebersihan kandang."),
    "salmo": ("Salmonella", "Pisahkan ayam yang dicurigai, pakai sarung tangan (bisa menular ke manusia), dan hubungi dokter hewan."),
}
NAMES = {"mobilenetv3": "MobileNetV3", "resnet50": "ResNet50"}


def load(name):
    if name == "mobilenetv3":
        m = models.mobilenet_v3_large()
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 3)
    else:
        m = models.resnet50()
        m.fc = nn.Linear(m.fc.in_features, 3)
    state = torch.load(ROOT / "results" / f"{name}_web.pt", map_location="cpu")
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return m.eval()


MODELS = {n: load(n) for n in NAMES}
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def forward(name, x):
    """Kembalikan logits dan feature map konvolusi terakhir (untuk Grad-CAM)."""
    m = MODELS[name]
    if name == "mobilenetv3":
        a = m.features(x)
        return m.classifier(torch.flatten(m.avgpool(a), 1)), a
    a = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    a = m.layer4(m.layer3(m.layer2(m.layer1(a))))
    return m.fc(torch.flatten(m.avgpool(a), 1)), a


def heatmap(cam):
    v = np.asarray(cam, dtype=np.float32) / 255
    rgb = np.stack([np.clip(1.5 - np.abs(4 * v - c), 0, 1) for c in (3, 2, 1)], -1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


def data_url(im):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def infer(name, im):
    """Probabilitas 3 kelas dan Grad-CAM (0..1) untuk kelas teratas."""
    t0 = time.perf_counter()
    logits, a = forward(name, TF(im).unsqueeze(0))
    probs = logits.softmax(1)[0]
    grad = torch.autograd.grad(logits[0, int(probs.argmax())], a)[0]
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * a).sum(1))[0].detach()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = Image.fromarray((cam.numpy() * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR)
    return probs.detach().numpy(), np.asarray(cam, dtype=np.float32), round((time.perf_counter() - t0) * 1000)


def view(name, im, probs, cam, ms):
    key = CLASSES[int(probs.argmax())]
    label, advice = INFO[key]
    blended = Image.blend(im, heatmap(cam), 0.48)
    return {
        "name": name, "key": key, "label": label, "advice": advice, "ms": ms,
        "probs": [{"key": c, "label": INFO[c][0], "value": float(p)} for c, p in zip(CLASSES, probs)],
        "heatmap": data_url(blended),
    }


def analyze(im):
    im = im.resize((256, 256))  # sama dengan resize di 01_data_preparation
    out = {n: infer(n, im) for n in MODELS}
    views = {n: view(NAMES[n], im, *r) for n, r in out.items()}
    p, c, ms = zip(*out.values())
    views["ensemble"] = view("Ensemble", im, np.mean(p, 0), np.mean(c, 0), sum(ms))
    agree = len({views[n]["key"] for n in MODELS}) == 1
    return {"image": data_url(im), "agree": agree, "views": views}


def read_csv(name):
    path = ROOT / "results" / name
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024


@app.get("/")
def index():
    names = {**NAMES, "ensemble": "Ensemble"}
    rows = [{"name": names[r["model"]], **{k: float(r[k]) * 100 for k in ("accuracy", "precision", "recall", "f1")}}
            for r in read_csv("comparison.csv") + read_csv("ensemble.csv")]
    tuning = [{"name": NAMES[r["model"]], "lr": r["lr"], "f1": float(r["best_val_f1"]) * 100}
              for r in read_csv("tuning.csv")]
    return render_template("index.html", rows=rows, tuning=tuning)


@app.get("/figures/<any('confusion_matrix.png', 'training_curves.png'):name>")
def figure(name):
    return send_from_directory(ROOT / "results", name)


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if file is None:
        return jsonify(error="Belum ada foto yang dipilih."), 400
    try:
        im = ImageOps.exif_transpose(Image.open(file.stream)).convert("RGB")
    except Exception:
        return jsonify(error="File ini tidak bisa dibaca sebagai gambar. Pakai foto JPG atau PNG."), 400
    return jsonify(analyze(im))


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="Ukuran foto lebih dari 15 MB. Pilih foto yang lebih kecil."), 413


if __name__ == "__main__":
    app.run(port=5000)
