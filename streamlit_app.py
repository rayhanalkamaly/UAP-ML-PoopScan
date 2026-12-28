import csv
import io

import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image, ImageOps

import engine
from engine import CLASSES, INFO, NAMES, ROOT

COLORS = {"cocci": "#c27400", "healthy": "#2b8a57", "salmo": "#b93a32"}
VIEWS = {"mobilenetv3": "MobileNetV3", "resnet50": "ResNet50", "ensemble": "Ensemble"}
TEST_SIZE = 966

st.set_page_config(page_title="PoopScan", page_icon="🐔", layout="wide")

st.markdown(
    """<style>
@font-face { font-family:"Bricolage Grotesque"; src:url(/app/static/font.woff2) format("woff2"); font-weight:200 800; font-display:swap; }
:root { --ink:#14231c; --muted:#5c6b62; --line:#cfd8cf; --stage:#183127; --yolk:#f5b800; }
.stApp { background:#eef1ec; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp td, .stApp th,
.stApp button, .stApp input, .stApp textarea { font-family:"Bricolage Grotesque", system-ui, sans-serif; }
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer, #MainMenu { display:none !important; }
.block-container { max-width:1180px; padding:1.3rem 1.5rem 3rem; }

.brand { display:flex; align-items:center; gap:10px; font-weight:700; font-size:22px; letter-spacing:-.02em; margin-bottom:6px; }
.brand i { width:22px; height:28px; background:var(--yolk); border-radius:50% 50% 48% 48% / 60% 60% 40% 40%; transform:rotate(-12deg); }

.stTabs [data-baseweb="tab-list"] { gap:4px; border-bottom:0; }
.stTabs [data-testid="stTab"] { height:auto !important; padding:8px 18px !important; border-radius:99px; }
.stTabs [data-testid="stTab"] p { color:var(--muted); font-size:16px; }
.stTabs [aria-selected="true"] { background:var(--ink); }
.stTabs [aria-selected="true"] p { color:#eef1ec !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

.st-key-stage { background:radial-gradient(circle at 50% 42%, #294c3d 0, var(--stage) 68%); border-radius:28px; padding:28px;
  min-height:560px; align-items:center; justify-content:center; color:#dbe6de; }
.st-key-stage iframe { background:transparent; }
.empty { display:grid; justify-items:center; gap:8px; text-align:center; padding:40px 0; }
.empty b { font-weight:500; font-size:22px; color:#eef3ee; }
.empty small { color:#a9bfb1; font-size:15px; }
.ring { width:min(230px, 52vw); aspect-ratio:1; border-radius:50%; border:1.5px dashed #6f9380; margin-bottom:18px; position:relative; }
.ring::after { content:""; position:absolute; inset:34% 37% 30%; background:var(--yolk); border-radius:50% 50% 48% 48% / 60% 60% 40% 40%; }
.stagenote { color:#a9bfb1; font-size:14px; text-align:center; margin:4px 0 0; }

.hero { font-weight:700; font-size:clamp(30px, 3.4vw, 44px); line-height:1.06; letter-spacing:-.035em; margin:4px 0 14px; }
.lead { color:var(--muted); font-size:17px; margin:0 0 18px; }
.tips { margin:22px 0 0; border-top:1px solid var(--line); }
.tips div { padding:11px 0; border-bottom:1px solid var(--line); }
.pre { color:var(--muted); margin:18px 0 0; }
.label { font-weight:700; font-size:clamp(40px, 5.2vw, 62px); line-height:1.05; letter-spacing:-.04em; margin:0 0 16px; }
.spec { display:flex; height:18px; border-radius:99px; overflow:hidden; background:var(--line); }
.row { display:flex; justify-content:space-between; padding:4px 0; }
.dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:10px; }
.chip { display:inline-block; padding:6px 14px; border-radius:99px; font-weight:500; font-size:15px; margin:4px 0 14px; }
.chip.ok { background:#d6ecde; color:#1d5b37; }
.chip.warn { background:#f7e2b4; color:#7a4d00; }
.advice { border-left:4px solid var(--c); padding:2px 0 2px 14px; margin:0 0 10px; }
.note { color:var(--muted); font-size:13px; margin:22px 0 0 !important; }

[data-testid="stFileUploaderDropzone"] { background:#fff; border:1.5px dashed #9fb2a5; border-radius:14px; }
[data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:14px; }

.cards { display:grid; grid-template-columns:repeat(3, 1fr); gap:12px; margin:8px 0 6px; }
.card { background:#fff; border-radius:18px; padding:18px 20px; }
.card b { display:block; font-size:34px; letter-spacing:-.03em; line-height:1.1; margin:2px 0 6px; }
.card span { color:var(--muted); font-size:14px; }
.card.best { background:var(--ink); color:#eef1ec; }
.card.best span { color:#a9bfb1; }
.stMarkdown table.tbl { display:table; width:100%; max-width:100%; margin:0; border:0; border-collapse:separate; border-spacing:0; background:#fff;
  border-radius:14px; overflow:hidden; font-variant-numeric:tabular-nums; }
.stMarkdown table.tbl th, .stMarkdown table.tbl td { padding:12px 14px; text-align:right; border:0; border-bottom:1px solid #e3e8e1; background:transparent; white-space:nowrap; }
.stMarkdown table.tbl th { color:var(--muted); font-weight:400; font-size:14px; }
.stMarkdown table.tbl th:first-child, .stMarkdown table.tbl td:first-child { text-align:left; white-space:normal; }
.stMarkdown table.tbl tr:last-child td { border-bottom:0; }
[data-testid="stExpanderDetails"] table.tbl th, [data-testid="stExpanderDetails"] table.tbl td { padding:10px 8px; font-size:14px; }
[data-testid="stMarkdownContainer"] { overflow-x:auto; }
@media (max-width:600px) { .stMarkdown table.tbl th, .stMarkdown table.tbl td { padding:10px 5px !important; font-size:13px !important; } }
.sect { font-weight:600; font-size:24px; letter-spacing:-.02em; margin:34px 0 12px; }
.steps { counter-reset:s; list-style:none; padding:0; margin:0; display:grid; gap:10px; }
.steps li { counter-increment:s; background:#fff; border-radius:14px; padding:14px 16px 14px 56px; position:relative; }
.steps li::before { content:counter(s); position:absolute; left:16px; top:14px; width:28px; height:28px; border-radius:50%;
  background:var(--yolk); color:var(--ink); font-weight:700; display:grid; place-items:center; }

@media (max-width:900px) {
  .block-container { padding:1rem 1rem 2rem; }
  .st-key-stage { padding:16px; min-height:380px; border-radius:22px; }
  .cards { grid-template-columns:1fr; }
}
@media (prefers-reduced-motion:reduce) { * { animation:none !important; transition:none !important; } }
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model...")
def get_models():
    torch.set_num_threads(2)
    return engine.load_models()


@st.cache_data(show_spinner="Memeriksa foto...", max_entries=16)
def analyze(raw: bytes):
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB").resize((256, 256))
    return engine.analyze(get_models(), im)


WIPE = """
<style>
  body { margin:0; }
  .v { position:relative; width:min(100%,420px); aspect-ratio:1; margin:auto; border-radius:20px; overflow:hidden; --x:50%; }
  .v img { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; }
  .v .h { clip-path:inset(0 0 0 var(--x)); }
  .d { position:absolute; top:0; bottom:0; left:var(--x); width:2px; margin-left:-1px; background:#f5b800; pointer-events:none; }
  .d i { position:absolute; top:50%; left:50%; width:42px; height:42px; transform:translate(-50%,-50%); border-radius:50%; background:#f5b800;
         box-shadow:inset 0 0 0 13px #f5b800, inset 0 0 0 15px #14231c; }
  input { position:absolute; inset:0; width:100%; height:100%; margin:0; opacity:0; cursor:ew-resize; }
  p { display:flex; justify-content:space-between; width:min(100%,420px); margin:8px auto 0; font:14px system-ui,sans-serif; color:#a9bfb1; }
</style>
<div class="v" id="v"><img src="__ORIG__" alt="Foto asli"><img class="h" src="__HEAT__" alt="Grad-CAM">
<div class="d"><i></i></div>
<input type="range" min="0" max="100" value="50" aria-label="Geser untuk membandingkan foto asli dan Grad-CAM"
 oninput="document.getElementById('v').style.setProperty('--x', this.value + '%')"></div>
<p><span>Foto asli</span><span>Grad-CAM</span></p>
"""


def csv_rows(name):
    path = ROOT / "results" / name
    if not path.exists():
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


st.markdown('<div class="brand"><i></i>PoopScan</div>', unsafe_allow_html=True)
periksa, evaluasi, tentang = st.tabs(["Periksa", "Evaluasi model", "Tentang"])

with periksa:
    left, right = st.columns([1.2, 0.8], gap="large")

    with right:
        st.markdown('<div class="hero">Feses bisa memberi tanda sebelum satu kandang sakit.</div>'
                    '<p class="lead">Foto feses ayam dari dekat. Dua model akan memeriksanya dan menunjukkan bagian mana yang mereka lihat.</p>',
                    unsafe_allow_html=True)
        source = st.segmented_control("Sumber foto", ["Unggah", "Kamera", "Contoh"], default="Unggah",
                                      label_visibility="collapsed") or "Unggah"
        raw = None
        if source == "Unggah":
            f = st.file_uploader("Pilih foto feses", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
            raw = f.getvalue() if f else None
        elif source == "Kamera":
            f = st.camera_input("Foto dari atas, jarak sekitar 30 cm", label_visibility="collapsed")
            raw = f.getvalue() if f else None
        else:
            samples = sorted((ROOT / "samples").glob("*.jpg"))
            if samples:
                pick = st.selectbox("Foto contoh dari dataset", samples,
                                    format_func=lambda p: INFO[p.stem.split("_")[0]][0] + " " + p.stem.split("_")[1])
                raw = pick.read_bytes()
                st.caption("Contoh diambil dari dataset, mungkin termasuk data yang dipakai untuk melatih model.")
            else:
                st.info("Folder samples belum ada.")

        data = None
        if raw:
            try:
                data = analyze(raw)
            except Exception:
                st.error("File ini tidak bisa dibaca sebagai gambar. Pakai foto JPG atau PNG.")

        if data:
            view_key = st.segmented_control("Model", list(VIEWS), format_func=VIEWS.get, default="mobilenetv3",
                                            label_visibility="collapsed") or "mobilenetv3"
            v = data["views"][view_key]
            label, advice = INFO[v["key"]]
            color = COLORS[v["key"]]
            bars = "".join(f'<i style="width:{p * 100}%;background:{COLORS[c]}"></i>' for c, p in zip(CLASSES, v["probs"]))
            rows = "".join(f'<div class="row"><span><span class="dot" style="background:{COLORS[c]}"></span>{INFO[c][0]}</span>'
                           f'<b>{p * 100:.1f}%</b></div>' for c, p in zip(CLASSES, v["probs"]))
            views = data["views"]
            m_label, r_label = INFO[views["mobilenetv3"]["key"]][0], INFO[views["resnet50"]["key"]][0]
            chip = (f'<span class="chip ok">Kedua model sepakat: {m_label}</span>' if data["agree"] else
                    f'<span class="chip warn">Model tidak sepakat: {m_label} dan {r_label}. Coba foto ulang.</span>')
            st.markdown(f'<p class="pre">Paling mirip dengan</p><div class="label" style="color:{color}">{label}</div>'
                        f'<div class="spec">{bars}</div><div style="margin:14px 0 4px">{rows}</div>{chip}'
                        f'<div class="advice" style="--c:{color}">{advice}</div>', unsafe_allow_html=True)
            with st.expander("Hasil tiap model"):
                st.markdown(table(["Model", "Prediksi", "Keyakinan", "Waktu"],
                                  [[VIEWS[k], INFO[vv["key"]][0], f'{max(vv["probs"]) * 100:.1f}%', f'{vv["ms"]} ms']
                                   for k, vv in views.items()]), unsafe_allow_html=True)
        else:
            st.markdown('<div class="tips"><div>Satu feses per foto, posisikan di tengah</div>'
                        '<div>Cahaya cukup, tanpa bayangan tangan</div>'
                        '<div>Foto dari atas, jarak sekitar 30 cm</div></div>', unsafe_allow_html=True)
        st.markdown('<p class="note">Skrining awal, bukan diagnosis. Model hanya mengenal tiga kelas, termasuk saat fotonya bukan feses ayam.</p>',
                    unsafe_allow_html=True)

    with left:
        with st.container(key="stage"):
            if data:
                page = WIPE.replace("__ORIG__", data["image"]).replace("__HEAT__", data["views"][view_key]["heatmap"])
                if hasattr(st, "iframe"):
                    st.iframe(page, height="content")
                else:
                    components.html(page, height=500)
                st.markdown('<p class="stagenote">Geser garis kuning. Merah dan kuning adalah bagian yang paling memengaruhi prediksi.</p>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="empty"><div class="ring"></div><b>Foto feses akan muncul di sini</b>'
                            '<small>Pilih atau ambil foto di sebelah kanan</small></div>', unsafe_allow_html=True)

with evaluasi:
    st.markdown('<div class="hero">Seberapa bisa dipercaya?</div>'
                f'<p class="lead">Diuji pada {TEST_SIZE} foto yang tidak dipakai untuk melatih model. Data dibagi 70% train, 15% validation, '
                '15% test, dengan foto yang mirip dijaga di bagian yang sama.</p>', unsafe_allow_html=True)
    names = {**NAMES, "ensemble": "Ensemble"}
    results = csv_rows("comparison.csv") + csv_rows("ensemble.csv")
    best = max((float(r["accuracy"]) for r in results), default=0)
    st.markdown('<div class="cards">' + "".join(
        f'<div class="card{" best" if float(r["accuracy"]) == best else ""}"><span>{names[r["model"]]}</span>'
        f'<b>{float(r["accuracy"]) * 100:.2f}%</b>'
        f'<span>F1 {float(r["f1"]) * 100:.2f}%, salah {round((1 - float(r["accuracy"])) * TEST_SIZE)} dari {TEST_SIZE}</span></div>'
        for r in results) + "</div>", unsafe_allow_html=True)
    st.markdown('<div class="sect">Hasil di test set</div>', unsafe_allow_html=True)
    st.markdown(table(["Model", "Accuracy", "Precision", "Recall", "F1"],
                      [[names[r["model"]]] + [f'{float(r[k]) * 100:.2f}%' for k in ("accuracy", "precision", "recall", "f1")]
                       for r in results]), unsafe_allow_html=True)
    st.markdown('<div class="sect">Hyperparameter tuning</div>', unsafe_allow_html=True)
    st.markdown(table(["Model", "Learning rate", "F1 validation terbaik"],
                      [[names[r["model"]], r["lr"], f'{float(r["best_val_f1"]) * 100:.2f}%'] for r in csv_rows("tuning.csv")]),
                unsafe_allow_html=True)
    st.markdown('<div class="sect">Di mana model salah</div>', unsafe_allow_html=True)
    st.image(str(ROOT / "results" / "confusion_matrix.png"))
    st.markdown('<div class="sect">Proses belajar</div>', unsafe_allow_html=True)
    st.image(str(ROOT / "results" / "training_curves.png"))
    st.markdown('<div class="sect">Batasan</div>', unsafe_allow_html=True)
    st.write("Foto berasal dari peternakan di Arusha dan Kilimanjaro, Tanzania, dan latar tiap kelas tampak berbeda. "
             "Akurasi di kandang lain bisa lebih rendah. Sampel Salmonella diambil dari ayam yang sengaja diinokulasi, bukan kasus alami.")

with tentang:
    st.markdown('<div class="hero">Cara kerja PoopScan</div>'
                '<p class="lead">Dua model deep learning memeriksa foto, lalu hasilnya digabung dan dijelaskan dengan Grad-CAM.</p>'
                '<ol class="steps">'
                '<li>Foto diubah ukurannya menjadi 256 piksel, lalu 224 piksel untuk model.</li>'
                '<li>MobileNetV3 dan ResNet50 masing-masing menghitung probabilitas tiga kelas.</li>'
                '<li>Ensemble merata-ratakan probabilitas kedua model.</li>'
                '<li>Grad-CAM menghitung bagian foto yang paling memengaruhi prediksi dan menampilkannya sebagai heatmap.</li>'
                '</ol>', unsafe_allow_html=True)
    st.markdown('<div class="sect">Dataset</div>', unsafe_allow_html=True)
    st.markdown(table(["Kelas", "Jumlah gambar"], [["Coccidiosis", "2.103"], ["Sehat", "2.057"], ["Salmonella", "2.276"],
                                                   ["Total", "6.436"]]), unsafe_allow_html=True)
    st.write("Sumber: [Machuve et al. (2021), Machine Learning Dataset for Poultry Diseases Diagnostics, Zenodo](https://zenodo.org/records/4495536). "
             "Foto diambil di Arusha dan Kilimanjaro, Tanzania, dengan HP.")
    st.markdown('<div class="sect">Model</div>', unsafe_allow_html=True)
    st.markdown(table(["Model", "Parameter", "Ciri"],
                      [["MobileNetV3-Large", "4,2 juta", "Ringan, cocok untuk perangkat terbatas"],
                       ["ResNet50", "23,5 juta", "Dalam, memakai residual connection"]]), unsafe_allow_html=True)
    st.write("Keduanya memakai bobot ImageNet, dilatih dua fase (classifier dulu, lalu seluruh layer), dan learning rate dipilih lewat F1 validation.")
    st.markdown('<p class="note">Kode dan notebook: <a href="https://github.com/rayhanalkamaly/UAP-ML-PoopScan">github.com/rayhanalkamaly/UAP-ML-PoopScan</a></p>',
                unsafe_allow_html=True)