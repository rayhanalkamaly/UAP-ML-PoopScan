"""Inti model PoopScan: dipakai aplikasi Streamlit dan evaluate_ensemble.py."""
import base64
import io
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms as T

ROOT = Path(__file__).resolve().parent
CLASSES = ["cocci", "healthy", "salmo"]
NAMES = {"mobilenetv3": "MobileNetV3", "resnet50": "ResNet50"}
INFO = {
    "cocci": ("Coccidiosis", "Pisahkan ayam yang dicurigai, jaga litter tetap kering, dan hubungi dokter hewan untuk pemeriksaan."),
    "healthy": ("Sehat", "Pola feses mirip kelas sehat. Tetap pantau nafsu makan, aktivitas, dan kebersihan kandang."),
    "salmo": ("Salmonella", "Pisahkan ayam yang dicurigai, pakai sarung tangan (bisa menular ke manusia), dan hubungi dokter hewan."),
}
TF = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def load_models():
    out = {}
    for name in NAMES:
        if name == "mobilenetv3":
            m = models.mobilenet_v3_large()
            m.classifier[3] = nn.Linear(m.classifier[3].in_features, 3)
        else:
            m = models.resnet50()
            m.fc = nn.Linear(m.fc.in_features, 3)
        state = torch.load(ROOT / "results" / f"{name}_web.pt", map_location="cpu")
        m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        out[name] = m.eval()
    return out


def forward(m, name, x):
    """Logits dan feature map konvolusi terakhir (untuk Grad-CAM)."""
    if name == "mobilenetv3":
        a = m.features(x)
        return m.classifier(torch.flatten(m.avgpool(a), 1)), a
    a = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    a = m.layer4(m.layer3(m.layer2(m.layer1(a))))
    return m.fc(torch.flatten(m.avgpool(a), 1)), a


def infer(m, name, im):
    t0 = time.perf_counter()
    logits, a = forward(m, name, TF(im).unsqueeze(0))
    probs = logits.softmax(1)[0]
    grad = torch.autograd.grad(logits[0, int(probs.argmax())], a)[0]
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * a).sum(1))[0].detach()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    cam = Image.fromarray((cam.numpy() * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR)
    return probs.detach().numpy(), np.asarray(cam, dtype=np.float32), round((time.perf_counter() - t0) * 1000)


def heatmap(cam):
    v = np.asarray(cam, dtype=np.float32) / 255
    rgb = np.stack([np.clip(1.5 - np.abs(4 * v - c), 0, 1) for c in (3, 2, 1)], -1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


def data_url(im):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def _view(im, probs, cam, ms):
    return {"key": CLASSES[int(probs.argmax())], "ms": ms, "probs": [float(p) for p in probs],
            "heatmap": data_url(Image.blend(im, heatmap(cam), 0.48))}


def analyze(models_, im):
    """im: PIL RGB 256x256 (sama dengan resize di 01_data_preparation)."""
    res = {n: infer(models_[n], n, im) for n in NAMES}
    views = {n: _view(im, *r) for n, r in res.items()}
    p, c, ms = zip(*res.values())
    views["ensemble"] = _view(im, np.mean(p, 0), np.mean(c, 0), sum(ms))
    return {"image": data_url(im), "agree": len({views[n]["key"] for n in NAMES}) == 1, "views": views}
