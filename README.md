# Proyek Klasifikasi Gambar: American Sign Language (ASL)

Proyek ini adalah bagian dari submission kelas "Belajar Pengembangan Machine Learning" di Dicoding. Tujuannya adalah membangun model klasifikasi gambar menggunakan Convolutional Neural Network (CNN) untuk mengenali gambar *hand sign* dari American Sign Language (ASL).

- **Nama:** ABIL KHAIRI
- **Email:** <abil.internship@gmail.com>
- **ID Dicoding:** khairiabill

---

## 📚 Table of Contents

1. [Project Identification](#1-project-identification)
2. [Architecture Overview](#2-architecture-overview)
3. [Installation & Setup](#3-installation--setup)

## 1. Project Identification

### Deskripsi & Tujuan

Model ini dilatih untuk mengklasifikasikan 24 kategori huruf dari American Sign Language (A-Y, tidak termasuk J dan Z yang memerlukan gerakan). Dataset yang digunakan diambil dari Kaggle dan terdiri dari puluhan ribu gambar grayscale berukuran 28x28 piksel. Setelah model berhasil dilatih, model tersebut dikonversi ke dalam beberapa format standar untuk deployment: **SavedModel**, **TF-Lite**, dan **TFJS**.

### Dataset

- **Sumber:** [Sign Language MNIST di Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist)
- **Format:** CSV, dengan setiap baris berisi label dan 784 nilai piksel.
- **Ukuran Gambar:** 28x28 grayscale.
- **Jumlah Kelas:** 24.
- **Pembagian Data:** Dataset dibagi menjadi tiga bagian dengan rasio 80:10:10.
  - **Data Training:** 27.701 gambar
  - **Data Validasi:** 3.463 gambar
  - **Data Testing:** 3.463 gambar

### Fitur Utama

- **Pipeline otomatis:** Unduhan dataset via `kagglehub`, parsing CSV, serta penyimpanan cache NumPy (`sign_language_mnist_cache.npz`) agar eksekusi berikutnya lebih cepat.
- **Preprocessing kuat:** Normalisasi piksel, augmentasi (`ImageDataGenerator` dengan rotasi, zoom, pergeseran, dan flip horizontal), serta *train/val/test split* terstratifikasi menjaga distribusi kelas.
- **Model CNN terukur:** Dua blok `Conv2D` + `MaxPooling2D`, lapisan `Flatten`, *dense bottleneck* 512 neuron, dan softmax 26 neuron memberikan akurasi validasi 98,61% dalam 30 epoch.
- **Multi-format deployment:** Artefak `model.h5`, `saved_model/`, `tflite/model.tflite` + `labels.txt`, dan `tfjs_model/` siap dipakai di mobile, edge, maupun web.

## 2. Architecture Overview

### Arsitektur Model

Model dibangun menggunakan arsitektur CNN dengan Keras Sequential API. Berikut susunan layernya:

- **`Conv2D`**: 32 filter, kernel (3,3), aktivasi ReLU.
- **`MaxPooling2D`**: (2,2).
- **`Conv2D`**: 32 filter, kernel (3,3), aktivasi ReLU.
- **`MaxPooling2D`**: (2,2).
- **`Flatten`**: Mengubah data menjadi 1D.
- **`Dense`**: 512 neuron, aktivasi ReLU.
- **`Dense`**: 26 neuron (output), aktivasi Softmax.

Model ini juga menerapkan **augmentasi gambar** pada data training untuk meningkatkan robustisitas, seperti rotasi, zoom, dan flip horizontal. Pipeline pelatihan berjalan secara linear: ingestion → caching → preprocessing → training → evaluasi → ekspor artefak.

### Evaluasi & Hasil

Model dilatih selama 30 epoch dan berhasil mencapai performa yang sangat baik, melebihi kriteria submission.

- **Akurasi Validasi Akhir:** **98.61%**

Grafik akurasi dan loss menunjukkan bahwa model belajar dengan baik tanpa mengalami *overfitting* yang signifikan. Notebook juga menghasilkan confusion matrix, classification report, serta contoh inferensi untuk validasi kualitatif.

### Struktur Direktori

```text
.
|-- README.md
|-- BFDL_Image_Classification_Abil_Khairi.ipynb   # Notebook eksplorasi & submission asli
|-- bfdl_image_classification_abil_khairi.py      # Skrip eksekusi linier (auto-generated)
|-- requirements.txt                               # Daftar dependensi lengkap
|-- model.h5                                       # Bobot Keras utama
|-- saved_model/                                   # Ekspor TensorFlow SavedModel
|-- tflite/                                        # Artefak TFLite + labels.txt
|-- tfjs_model/                                    # Artefak TensorFlow.js
```

### Dependency & Data Flow

```mermaid
graph TD
    A[Sign Language MNIST CSV] --> B[kagglehub download]
    B --> C[parse_data_from_input]
    C --> D[Cache (.npz)]
    D --> E[train_test_split 80/10/10]
    E --> F[ImageDataGenerator]
    F --> G[Sequential CNN Training]
    G --> H[Evaluation + Reports]
    G --> I[model.h5]
    I --> J[SavedModel]
    I --> K[TF-Lite Export]
    I --> L[TFJS Export]
```

### Ringkasan API (N/A)

| Method | Endpoint | Description | Auth Required |
| --- | --- | --- | --- |
| N/A | N/A | Proyek ini berupa pipeline training batch, bukan layanan HTTP. | ❌ |

## 3. Installation & Setup

### Prasyarat

- Python 3.11+ dengan `pip` dan dukungan *virtual environment*.
- Akun Kaggle + API token (untuk `kagglehub`).
- Dependensi pada `requirements.txt` (TensorFlow, TensorFlow.js, scikit-learn, matplotlib, seaborn, plotly, dsb).
- (Opsional) JupyterLab / Notebook bila ingin menjalankan `.ipynb` langsung.

### Langkah Instalasi

1. **Ekstrak arsip submission** ke direktori kerja pilihan Anda (jika menerima dalam bentuk ZIP).
2. **Kloning atau salin repo** bila bekerja dari VCS.
3. **Buat virtual environment** dan instal dependensi:

   ```bash
   python -m venv .venv
   # Windows
   .\.venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

### Konfigurasi Opsional

Contoh `.env` untuk menyimpan kredensial Kaggle dan menyesuaikan lokasi output:

```bash
KAGGLE_USERNAME=abilkhairi
KAGGLE_KEY=your_api_token
CACHE_FILE=sign_language_mnist_cache.npz
MODEL_DIR=saved_model
TFLITE_DIR=tflite
TFJS_DIR=tfjs_model
```

### Menjalankan Proyek

- **Notebook (Eksplorasi Lengkap):**

  ```bash
  jupyter lab BFDL_Image_Classification_Abil_Khairi.ipynb
  ```

- **Skrip end-to-end (otomatis unduh data, latih, evaluasi, ekspor):**

  ```bash
  python bfdl_image_classification_abil_khairi.py
  ```

- **Regenerasi artefak TFJS bila `model.h5` sudah tersedia:**

  ```bash
  tensorflowjs_converter --input_format=keras model.h5 tfjs_model
  ```

> Tips: Eksekusi pertama memakan waktu lebih lama karena `kagglehub.dataset_download` mengunduh dua arsip CSV (~260 MB). Setelah cache `.npz` dibuat, run berikutnya jauh lebih cepat.
