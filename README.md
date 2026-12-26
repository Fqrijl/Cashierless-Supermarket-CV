# Cashierless Supermarket Berbasis Computer Vision 

Studi Kasus Ujian Akhir Semester (UAS) — Mata Kuliah Pengolahan Citra Digital (PCD)  
**Penyusun:** Fiqri Arrijal (`F1E324009`)  
**Dosen Pengampu:** Pradita Eko Prasetyo Utomo, S.Pd., M.Cs.  
**Program Studi Informatika — Fakultas Sains dan Teknologi — Universitas Jambi (2026)**

> **Live Web Demo (Streamlit Cloud):** https://cashierless-supermarket-cv-q8pttqweqynvohc77cpgfs.streamlit.app/  
> **Notebook Eksperimen (Google Colab):** https://colab.research.google.com/drive/1Ksk-oYX5otFmz4hDgabBP_pdc8tt8jSg

---

## Ringkasan Proyek

Proyek ini mengimplementasikan simulasi sistem **Cashierless Supermarket** (*Just Walk Out*) berbasis perangkat lunak Computer Vision yang menggabungkan:
1. **Deteksi Produk (`YOLO11s`)** pada dataset **RPC (Retail Product Checkout)** — 17 meta-kategori produk (4.800 train / 1.200 val / 2.000 *held-out test*, 87.903 *bounding box*).
2. **Multi-Object Tracking (`ByteTrack` vs `BoT-SORT`)** untuk menjaga stabilitas Track ID produk lintas frame secara *real-time*.
3. **Human-Object Interaction Recognition (`Take`, `Put`, `Touch`)** pada dataset **RetailAction (Standard AI)** — membandingkan *baseline* **R3D-18** (*single-view*, Cross-Entropy) melawan model usulan **R(2+1)D-18 + BiGRU Pose Kinematics Fusion** (*dual-view*, *Class-Balanced Sampler*, *Focal Loss* $\gamma=2.0$).
4. **Virtual Shopping Cart & Automatic Checkout** — pemindaian QR Code (`OpenCV`), asosiasi pelanggan–produk, mesin konfirmasi temporal-spasial (`EventConfirmationEngine` yang menolak `TOUCH` dan memvalidasi perpindahan `TAKE`/`PUT`), basis data **SQLite**, serta antarmuka web interaktif **Streamlit**.

---

## Ringkasan Hasil Eksperimen Aktual (NVIDIA RTX 3050 4 GB VRAM, FP16 AMP)

### 1. Deteksi Produk — YOLO11s pada Held-Out Test Set RPC (2.000 Citra / 14.301 Objek)
| Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Kecepatan GPU |
|---:|---:|---:|---:|---:|---:|
| **99,36%** | **99,06%** | **99,21%** | **99,42%** | **91,77%** | **46,66 FPS** (21,43 ms/img) |

### 2. Multi-Object Tracking — ByteTrack vs BoT-SORT (90 Frame, 810 Instansi GT)
| Tracker | MOTA | ID Consistency | ID Switches | Recall | Precision | FPS |
|---|---:|---:|---:|---:|---:|---:|
| **ByteTrack** | **0,9938** | **99,38%** | **1** | 100,0% | 99,51% | 31,44 |
| **BoT-SORT** | 0,9901 | 98,27% | 3 | 100,0% | 99,39% | 31,63 |

### 3. Human-Object Interaction — RetailAction Held-Out Test Set (264 Event Clip-Disjoint)
| Model | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Recall `Put` |
|---|---:|---:|---:|---:|---:|
| Baseline: R3D-18 (Single-View, CE) | 95,83% | 42,42% | 0,4601 | 0,9451 | 27,27% (3/11) |
| **Proposed: R(2+1)D-18 + BiGRU Pose (Dual-View, Focal)** | **95,08%** | **50,85%** | **0,4927** | **0,9470** | **54,55% (6/11)** |

### 4. Simulasi Virtual Shopping Cart & Automatic Checkout
- **6 Skenario Terkontrol:** Akurasi pencatatan barang **100,0%**, Keberhasilan Asosiasi **100,0%**, **0 False Addition**, **0 False Removal** (6/6 *exact cart match*).
- **Integrasi Model-in-the-Loop (21 klip nyata YOLO11s + R(2+1)D-18+Pose + QR + SQLite):** Akurasi barang **75,00%**, Keberhasilan Asosiasi **76,19%**, **0 False Addition**, **0 False Removal**, QR Round-Trip **Terverifikasi**.

---

## Struktur Proyek

```text
├── notebooks/
│   └── Cashierless_Supermarket_YOLO_RetailAction.ipynb  # Notebook 8 langkah + gambar tertanam
├── src/
│   ├── rpc/                 # prepare_rpc_yolo.py, train_eval_yolo.py, track_demo.py
│   ├── retailaction/        # prepare_retailaction.py, train_eval_hoi.py
│   ├── simulation/          # database.py, qr_session.py, cart_engine.py, scenarios.py
│   ├── app/streamlit_app.py # Aplikasi web interaktif (Tab 0–5: Full Workflow + Demo)
│   └── utils/config.py
├── scripts/
│   ├── download_datasets.py
│   ├── inspect_datasets.py
│   └── build_storytelling_demo_video.py
├── docs/literature_references.md  # 21 referensi ilmiah terverifikasi
├── outputs/                 # JSON metrik & grafik PNG (14 visualisasi)
├── NOTICE.txt               # Atribusi resmi lisensi RPC & RetailAction
└── requirements.txt
```

## Dataset (Tidak Di-upload ke GitHub)

Karena ukuran dataset besar serta adanya ketentuan lisensi masing-masing dataset, folder `data/`, bobot model (`*.pt`), dan video hasil render (`*.mp4`, `*.webm`) **tidak disimpan di repository GitHub ini**.

### 1. Sumber Resmi Dataset (Unduh Manual / Otomatis)
| Dataset | Fungsi | Sumber Resmi | Lisensi |
|---|---|---|---|
| **RPC (Retail Product Checkout)** | Deteksi 17 meta-kategori produk (`YOLO11s`) & tracking (`ByteTrack`/`BoT-SORT`) | [Hugging Face: `benjamintli/retail-product-checkout`](https://huggingface.co/datasets/benjamintli/retail-product-checkout) • [Situs Resmi RPC](https://rpc-dataset.github.io/) | CC BY-NC-SA 4.0 |
| **RetailAction** | Klasifikasi interaksi `Take`, `Put`, `Touch` & pose 24 sendi (`R(2+1)D-18 + BiGRU`) | [Hugging Face: `standard-cognition/RetailAction`](https://huggingface.co/datasets/standard-cognition/RetailAction) | Standard.AI Dataset License |

File yang digunakan pada eksperimen ini:
- **RPC** (`~2,57 GB` mentah → `~1,01 GB` format YOLO):
  - `data/validation-00000..00002-of-00003.parquet` (6.000 citra *dense checkout*)
  - `data/test-00000..00002-of-00011.parquet` (diambil 2.000 citra *held-out test*)
  - `data/train-00000-of-00019.parquet` (eksemplar EDA)
- **RetailAction** (`~5,38 GB` arsip → `~5,37 GB` ekstrak + `~1,23 GB` fitur terproses):
  - `data/validation.tar` (1.277 klip)
  - `data/test.tar` (2.501 klip)

Untuk mengunduh ulang otomatis dari Hugging Face:
```bash
python scripts/download_datasets.py
```

### 2. Arsip Data Hasil Ekstrak (Google Drive)
Data yang **sudah diekstrak dan diproses** (siap pakai tanpa proses ekstraksi ulang dari `.tar`/`.parquet`) juga dicadangkan di folder Google Drive proyek UAS berikut *(gunakan sesuai ketentuan akademik & lisensi dataset)*:
- **Google Drive (`UAS`):** https://drive.google.com/drive/folders/1NK5H8O1eNXK-vCTrEezx-CmxAvfdRUC1
  - `rpc_yolo_dataset.zip` → ekstrak ke `data/rpc/yolo_dataset/`
  - `retailaction_processed.zip` → ekstrak ke `data/retailaction/processed/`
  - `retailaction_extracted.zip` → ekstrak ke `data/retailaction/extracted/`

## Mode Online (Streamlit Community Cloud) vs Lokal

- **Live Web Demo (Streamlit Cloud):** https://cashierless-supermarket-cv-q8pttqweqynvohc77cpgfs.streamlit.app/

### 1. Yang Langsung Jalan Penuh di Versi Online (Tanpa Setup)
Video showcase WebM ringan (`~22 MB` total) sudah disertakan di repository agar aplikasi di **Streamlit Community Cloud** dapat memutar alur lengkap secara *online*:
- **Tab 0 — Demo Full Workflow:** Video utuh 26 detik + 8 klip adegan interaktif (`QR Check-In → Orang Berjalan → YOLO11s+ByteTrack → TAKE #1 → TAKE #2 → TOUCH → PUT → Checkout`).
- **Tab 1 — Check-In QR & Sesi Pelanggan:** Generator & scanner QR (`OpenCV`) + SQLite.
- **Tab 2 — Deteksi & Tracking (Video Demo):** Pemutar video hasil **ByteTrack** & **BoT-SORT** + metrik tracking.
- **Tab 4 — Simulasi Keranjang Virtual:** Runner Skenario 1–6 + struk digital otomatis.
- **Tab 5 — Dashboard Evaluasi:** Metrik JSON & seluruh grafik PNG hasil eksperimen.

*(Inferensi langsung **unggah gambar/video baru** pada Tab 2 dan eksplorasi 3.778 klip multi-kamera pada Tab 3 membutuhkan file bobot lokal `models/*.pt` dan folder `data/`, sehingga dijalankan secara lokal dengan langkah clone di bawah.)*

## Cara Clone & Menjalankan Secara Lokal (Full Fitur + GPU)

```bash
# 1. Clone repository GitHub
git clone https://github.com/Fqrijl/Cashierless-Supermarket-CV.git
cd Cashierless-Supermarket-CV

# 2. Buat & aktifkan virtual environment (Python 3.12 disarankan)
python -m venv .venv
.\.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate       # Linux / macOS

# 3. Install dependensi (gunakan PyTorch CUDA 12.4 jika memiliki GPU NVIDIA)
pip install -r requirements.txt

# 4. Unduh dataset (pilih salah satu opsi):
#    Opsi A — Unduh cepat arsip hasil ekstrak dari Google Drive:
#      https://drive.google.com/drive/folders/1NK5H8O1eNXK-vCTrEezx-CmxAvfdRUC1
#      Ekstrak:
#        - rpc_yolo_dataset.zip       -> data/rpc/yolo_dataset/
#        - retailaction_processed.zip -> data/retailaction/processed/
#        - retailaction_extracted.zip -> data/retailaction/extracted/
#
#    Opsi B — Unduh ulang otomatis dari sumber resmi Hugging Face:
python scripts/download_datasets.py
python src/rpc/prepare_rpc_yolo.py
python src/retailaction/prepare_retailaction.py

# 5. (Opsional) Latih ulang model untuk mengaktifkan inferensi live di Tab 2 & Tab 3
python src/rpc/train_eval_yolo.py
python src/retailaction/train_eval_hoi.py

# 6. Jalankan aplikasi web interaktif Streamlit
streamlit run src/app/streamlit_app.py
```

## Lisensi & Atribusi Dataset
- **RPC Dataset:** CC BY-NC-SA 4.0 — Wei et al. (2019, 2022).
- **RetailAction Dataset:** *This Dataset is licensed under the Standard.AI Dataset License, Copyright © Standard Corp. All Rights Reserved.* — Mazzini et al. (ICCV 2025 Workshops). Lihat [NOTICE.txt](NOTICE.txt) dan salinan lisensi lengkap di [docs/RETAILACTION_LICENSE.txt](docs/RETAILACTION_LICENSE.txt).
