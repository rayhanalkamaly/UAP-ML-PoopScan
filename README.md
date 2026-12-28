# PoopScan

Klasifikasi penyakit ayam dari foto feses (Coccidiosis, Salmonella, Sehat) menggunakan MobileNetV3 dan ResNet50, dengan Grad-CAM dan aplikasi web Streamlit.

**Live demo:** https://poultrylensai.streamlit.app/

Ujian Akhir Praktikum Machine Learning, Semester 7, Universitas Muhammadiyah Malang.
Nama: M. Rayhan Shaffarukhan Alkamaly
NIM: 202310370311346

![Tampilan hasil PoopScan](assets/tampilan-hasil.png)

## Daftar isi
1. [Deskripsi project](#1-deskripsi-project)
2. [Dataset](#2-dataset)
3. [Langkah instalasi](#3-langkah-instalasi)
4. [Deskripsi model](#4-deskripsi-model)
5. [Hasil dan analisis](#5-hasil-dan-analisis)
6. [Fitur aplikasi web](#6-fitur-aplikasi-web)
7. [Keterbatasan](#7-keterbatasan)
8. [Live demo](#8-live-demo)
9. [Struktur repository](#9-struktur-repository)
10. [Referensi](#10-referensi)

## 1. Deskripsi project

### Latar belakang
Coccidiosis dan Salmonellosis adalah penyakit umum pada ayam yang menurunkan produksi dan bisa menyebabkan kematian dalam jumlah besar. Pada peternakan kecil dan menengah, diagnosis sering terlambat karena akses ke dokter hewan dan pemeriksaan laboratorium terbatas. Perubahan pada feses adalah salah satu tanda awal yang bisa dilihat langsung oleh peternak.

### Tujuan
1. Membangun model deep learning yang mengklasifikasikan foto feses ayam ke tiga kelas: Coccidiosis, Salmonella, dan Sehat.
2. Membandingkan dua arsitektur (MobileNetV3 dan ResNet50) dengan metrik accuracy, precision, recall, dan F1-score.
3. Menjelaskan keputusan model memakai Grad-CAM, supaya terlihat bagian gambar yang dipakai model.
4. Menyediakan aplikasi web yang bisa dipakai langsung dari browser atau HP.

Aplikasi ini adalah alat **skrining awal**, bukan pengganti diagnosis dokter hewan.

## 2. Dataset

| Item | Keterangan |
|---|---|
| Nama | Machine Learning Dataset for Poultry Diseases Diagnostics (Version 1) |
| Sumber | [Zenodo, doi:10.5281/zenodo.4495536](https://zenodo.org/records/4495536) |
| Penulis | Machuve, Nwankwo, Mduma, Mbelwa, Maguo, Munisi (2021) |
| Pengambilan data | Arusha dan Kilimanjaro (Tanzania), September sampai Desember 2020, memakai aplikasi Open Data Kit di HP |
| Jumlah | 6.436 gambar berlabel |
| Kelas | 3: Coccidiosis, Salmonella, Sehat |

| Kelas | Jumlah gambar |
|---|---|
| Coccidiosis (`cocci`) | 2.103 |
| Sehat (`healthy`) | 2.057 |
| Salmonella (`salmo`) | 2.276 |

Kelas relatif seimbang sehingga tidak dilakukan oversampling. Tidak ada augmentasi untuk menambah jumlah data, augmentasi hanya dipakai saat training.

### Preprocessing dan pembagian data
1. Gambar di-resize ke 256 x 256 piksel (orientasi EXIF dikoreksi).
2. Gambar yang sama atau nyaris sama dideteksi dengan perceptual hash (pHash, ambang jarak Hamming 4), lalu dikelompokkan. Ditemukan 574 gambar (8,9%) yang termasuk kelompok mirip. Tidak ada kelompok yang berisi kelas berbeda.
3. Data dibagi stratified dan group-aware sehingga satu kelompok gambar mirip selalu berada di satu bagian saja. Ini mencegah data leakage antara train dan test.

| Bagian | Jumlah |
|---|---|
| Train | 4.504 |
| Validation | 966 |
| Test | 966 |

Saat training, gambar diubah ke 224 x 224 dan dinormalisasi dengan statistik ImageNet.

## 3. Langkah instalasi

### Prasyarat
- Python 3.10 atau lebih baru
- Git
- RAM 4 GB atau lebih. GPU tidak diperlukan untuk menjalankan aplikasi.

### Langkah
```bash
git clone https://github.com/rayhanalkamaly/UAP-ML-PoopScan.git
cd UAP-ML-PoopScan
```

Model hasil training sudah ada di folder `results/`, jadi tidak perlu training ulang.

**Dengan PDM:**
```bash
python -m pip install pdm
python -m pdm install
python -m pdm run streamlit run streamlit_app.py
```

**Dengan pip:**
```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Buka http://localhost:8501 di browser.

### Mengulang training (opsional)
Notebook dijalankan di Google Colab atau di laptop:

1. `01_data_preparation.ipynb`: mengunduh dataset dari Zenodo, EDA, deteksi gambar mirip, dan pembagian data. Menghasilkan `poopscan_data.zip`.
2. `02_training.ipynb`: melatih kedua model di Colab (Runtime > T4 GPU). Upload `poopscan_data.zip` saat diminta. Hasilnya diunduh sebagai `poopscan_results.zip`.

### Menghitung ulang akurasi ensemble (opsional)
Butuh folder `poopscan_work/` dari notebook 1.
```bash
python evaluate_ensemble.py
```

## 4. Deskripsi model

Kedua model memakai bobot pretrained ImageNet (transfer learning) dari `torchvision`, dengan layer klasifikasi terakhir diganti menjadi 3 kelas.

| | MobileNetV3-Large | ResNet50 |
|---|---|---|
| Ciri utama | Ringan, memakai depthwise separable convolution dan blok squeeze-and-excitation | Dalam, memakai residual connection |
| Parameter | 4,2 juta | 23,5 juta |
| Layer terakhir yang diganti | `classifier[3]` | `fc` |

### Strategi training
Training dilakukan dua fase:
1. **Head only (3 epoch, lr 1e-3):** hanya classifier yang dilatih, backbone dibekukan.
2. **Fine-tuning (8 epoch):** seluruh layer dilatih dengan learning rate kecil.

| Pengaturan | Nilai |
|---|---|
| Optimizer | AdamW, weight decay 1e-4 |
| Loss | Cross entropy |
| Batch size | 64 |
| Seed | 42 |
| Augmentasi (hanya train) | RandomResizedCrop (scale 0,8 sampai 1,0), flip horizontal dan vertikal, rotasi 15 derajat, perubahan brightness dan contrast 0,15 |

Perubahan hue tidak dipakai karena warna feses adalah ciri penting antar kelas.

### Hyperparameter tuning
Learning rate fase fine-tuning dicoba pada dua nilai. Konfigurasi dipilih berdasarkan **F1 macro pada validation set**, bukan test set. Bobot yang disimpan adalah epoch dengan F1 validation tertinggi.

| Model | Learning rate | F1 validation terbaik |
|---|---|---|
| MobileNetV3 | 1e-4 | 98,97% |
| MobileNetV3 | **3e-4** | **99,17%** |
| ResNet50 | **1e-4** | **99,28%** |
| ResNet50 | 3e-4 | 99,17% |

### Ensemble
Probabilitas kedua model dirata-ratakan (soft voting). Pada aplikasi web, heatmap Grad-CAM ensemble juga merupakan rata-rata dari kedua model.

### Grad-CAM
Grad-CAM dihitung dari gradien skor kelas prediksi terhadap feature map konvolusi terakhir (`features` pada MobileNetV3, `layer4` pada ResNet50). Area merah-kuning adalah bagian yang paling memengaruhi prediksi.

## 5. Hasil dan analisis

### Perbandingan pada test set (966 gambar)

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Gambar salah |
|---|---|---|---|---|---|
| MobileNetV3 | 98,86% | 98,88% | 98,86% | 98,87% | 11 |
| ResNet50 | **99,17%** | **99,17%** | **99,19%** | **99,18%** | **8** |
| Ensemble | **99,17%** | 99,18% | 99,18% | 99,18% | **8** |

| | MobileNetV3 | ResNet50 |
|---|---|---|
| Parameter | **4,2 juta** | 23,5 juta |
| Waktu prediksi 966 gambar test (Colab GPU) | **2,96 detik** | 4,81 detik |

### Metrik per kelas

**MobileNetV3**

| Kelas | Precision | Recall | F1 | Jumlah |
|---|---|---|---|---|
| Coccidiosis | 0,9937 | 0,9968 | 0,9952 | 315 |
| Sehat | 0,9902 | 0,9806 | 0,9854 | 309 |
| Salmonella | 0,9826 | 0,9883 | 0,9854 | 342 |

**ResNet50**

| Kelas | Precision | Recall | F1 | Jumlah |
|---|---|---|---|---|
| Coccidiosis | 0,9968 | 0,9937 | 0,9952 | 315 |
| Sehat | 0,9872 | 0,9968 | 0,9919 | 309 |
| Salmonella | 0,9912 | 0,9854 | 0,9883 | 342 |

### Confusion matrix
![Confusion matrix](results/confusion_matrix.png)

### Kurva training
Garis putus-putus menandai awal fine-tuning.

![Kurva training](results/training_curves.png)

### Analisis
1. **Kedua model sangat akurat.** Selisih ResNet50 dan MobileNetV3 hanya 3 gambar dari 966, terlalu kecil untuk menyimpulkan satu model pasti lebih baik secara umum.
2. **Trade-off efisiensi.** MobileNetV3 memiliki parameter sekitar 5,6 kali lebih sedikit dan lebih cepat, dengan akurasi hanya sedikit di bawah ResNet50. Karena itu MobileNetV3 cocok untuk perangkat terbatas, misalnya HP peternak.
3. **Pola kesalahan.** Kesalahan terbanyak terjadi antara kelas Sehat dan Salmonella (MobileNetV3: 8 gambar, ResNet50: 5 gambar). Kelas Coccidiosis hampir selalu benar.
4. **Ayam sakit yang terbaca sehat** adalah kesalahan paling berbahaya untuk skrining. Pada test set, MobileNetV3 melakukannya 3 kali dan ResNet50 4 kali, semuanya pada Salmonella.
5. **Penurunan F1 MobileNetV3 di epoch 4** terjadi di awal fine-tuning, saat seluruh layer pretrained mulai diperbarui bersamaan. Performanya pulih pada epoch berikutnya.
6. **Ensemble tidak melampaui ResNet50.** Akurasi dan F1-nya sama dengan ResNet50, dan lebih baik dari MobileNetV3 (11 kesalahan menjadi 8). Kedua model cenderung salah pada gambar yang sama sehingga rata-rata probabilitas tidak menambah informasi baru. Ensemble tetap dipakai di aplikasi karena memberi dua sudut pandang sekaligus.
7. **Sumber peningkatan akurasi** adalah transfer learning, fine-tuning dua fase, augmentasi, dan tuning learning rate.

## 6. Fitur aplikasi web

- Input foto lewat unggah file, kamera HP, atau foto contoh.
- Pilihan tampilan hasil: MobileNetV3, ResNet50, atau Ensemble.
- Probabilitas ketiga kelas, dan status apakah kedua model sepakat.
- Grad-CAM dengan slider before-after untuk membandingkan foto asli dan heatmap.
- Halaman evaluasi model (tabel metrik, tuning, confusion matrix, kurva training, dan batasan).
- Tampilan responsif untuk desktop dan HP.

## 7. Keterbatasan

- **Domain data.** Seluruh foto berasal dari peternakan di Tanzania dengan HP, dan latar tiap kelas tampak berbeda. Model mungkin ikut memakai latar sebagai petunjuk, sehingga akurasi pada kandang dan kamera lain bisa lebih rendah.
- **Label kelas Salmonella.** Sampel Salmonella diambil satu minggu setelah ayam diinokulasi, bukan dari kasus alami di peternakan.
- **Tidak ada kelas "bukan feses".** Model selalu memilih salah satu dari tiga kelas, termasuk untuk foto yang bukan feses ayam.
- **Hanya tiga kelas.** Penyakit lain (misalnya Newcastle) tidak dikenali.
- **Bukan diagnosis.** Label dataset ini tidak dikonfirmasi PCR untuk setiap gambar. Hasil aplikasi perlu dikonfirmasi dokter hewan.

## 8. Live demo

<!-- ISI link setelah deploy -->
Aplikasi dapat dicoba di: **[PoopScan](https://poultrylensai.streamlit.app/)**

Gambar uji yang disarankan adalah foto dari test set dataset, atau foto feses ayam sendiri.

## 9. Struktur repository

```
UAP-ML-PoopScan/
├── 01_data_preparation.ipynb   # download, EDA, deteksi duplikat, split
├── 02_training.ipynb           # training, tuning, evaluasi
├── streamlit_app.py            # tampilan web (Streamlit)
├── engine.py                   # prediksi, Grad-CAM, ensemble
├── evaluate_ensemble.py        # evaluasi ensemble pada test set
├── samples/                    # contoh foto untuk dicoba
├── static/                     # font
├── .streamlit/config.toml      # tema
├── requirements.txt            # dependensi untuk Streamlit Cloud
├── results/                    # model (.pt), metrik (.csv, .json), grafik (.png)
├── assets/                     # screenshot untuk README
├── pyproject.toml              # dependensi (PDM)
└── pdm.lock
```

Teknologi: Python, PyTorch, torchvision, scikit-learn, Streamlit.

## 10. Referensi

- Machuve, D., Nwankwo, E., Mduma, N., Mbelwa, H., Maguo, E., & Munisi, C. (2021). *Machine Learning Dataset for Poultry Diseases Diagnostics* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.4495536
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Howard, A., et al. (2019). Searching for MobileNetV3. *ICCV*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*.