# Batak Laklak "Ya" (ᯛ) Aksara Extractor & Dataset Generator

![Python](https://shields.io)
![OpenCV](https://shields.io)
![Dataset](https://shields.io)

Alat ekstraksi otomatis (*auto-crop*) dan generator dataset CSV untuk mendeteksi kemunculan aksara Batak **"Ya" (ᯛ)** dari naskah digital kuno **Pustaha Laklak** (`07.03 Siaji Tilik Keselamatan 1`). Proyek ini dibangun untuk memenuhi kebutuhan ekstraksi data citra (*BLOB*) dan pemetaan koordinat spasial karakter pada studi kasus **Sistem Basis Data**.

## ✨ Fitur Utama
- **Multi-Scale Template Matching & Ink Filtering:** Menyesuaikan skala ukuran aksara dan memisahkan goresan tinta dari tekstur serat kulit kayu (*laklak*) menggunakan `OpenCV` dan `NumPy`.
- **Automated Spatial Indexing:** Menghitung posisi nomor `halaman`, `baris` (atas ke bawah), dan `urutan_karakter` / kolom (kiri ke kanan) secara otomatis.
- **Standardized Naming & CSV Export:** Menyimpan potongan citra dengan format `{halaman}_baris{baris}_kolom{urutan_karakter}.png` dan merekap 358 kemunculan valid ke dalam `kemunculan_Ya.csv`.

## 📁 Struktur Repositori
```text
├── hasil_crop_Ya/        # 358 citra aksara Batak "Ya" hasil ekstraksi valid (.png)
├── kemunculan_Ya.csv     # Dataset tabular koordinat kemunculan aksara (358 baris)
├── scan_ya.py            # Skrip utama multi-scale matching & contact-sheet generator
├── potong_ya.py          # Skrip pemotong otomatis berbasis OpenCV
├── .gitignore            # Pengecualian citra mentah beresolusi tinggi & PDF besar
└── README.md             # Dokumentasi proyek
```

## 📊 Skema Dataset (`kemunculan_Ya.csv`)

| Kolom | Tipe Data | Deskripsi | Contoh |
| :--- | :--- | :--- | :--- |
| `file_gambar` | `VARCHAR` | Nama file citra hasil potongan karakter | `2_baris4_kolom10.png` |
| `pustaha` | `INT` | ID identitas naskah Pustaha Laklak | `1` |
| `halaman` | `INT` | Nomor halaman naskah (`2` – `118`) | `2` |
| `baris` | `INT` | Urutan baris teks dari atas ke bawah | `4` |
| `urutan_karakter` | `INT` | Urutan kolom karakter dari kiri ke kanan | `10` |
| `nama_aksara` | `VARCHAR` | Label induk aksara Batak yang diekstrak | `Ya` |

## 🚀 Cara Menjalankan
1. Instal dependensi yang dibutuhkan:
   ```bash
   pip install opencv-python numpy
   ```
2. Letakkan file halaman naskah (`page_0001.jpg` s.d. `page_0118.jpg`) di direktori utama, lalu jalankan:
   ```bash
   python scan_ya.py
   ```
