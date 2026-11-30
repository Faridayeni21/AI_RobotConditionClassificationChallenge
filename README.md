# Robot Condition Classification — Panduan Lengkap

Pipeline machine learning untuk memprediksi `fault_type` (`normal`, `motor_fault`, `wheel_slip`, `sensor_fault`) dari telemetri robot simulasi. Metrik kompetisi: **macro-F1**.

---

## 1. Ringkasan hasil

| Item | Nilai |
|---|---|
| Model final | **Linear Discriminant Analysis (LDA) + Iterative Imputer** |
| Macro-F1 CV (5-fold × 3 ulangan) | **0.822 ± 0.014** |
| Baseline instruktur (public LB) | 0.688 |
| Baseline kita (Logistic Regression) | 0.820 ± 0.015 |
| F1 per kelas (OOF) | normal 0.928 · motor_fault 0.800 · wheel_slip 0.836 · sensor_fault 0.722 |
| Adversarial validation AUC | 0.504 (train dan test berdistribusi sama) |
| Waktu training model final | sekitar 0.1 detik |

Perkiraan skor leaderboard (hasil simulasi dari prediksi OOF):
- Public (30% test): sekitar 0.79 sampai 0.85. Rentangnya lebar karena sampelnya kecil.
- Private (70% test): sekitar 0.80 sampai 0.84.

---

## 2. Isi folder

```
robot_fault_project/
├── robot_fault_classification.py      ← kode utama (bisa dijalankan per cell di VS Code)
├── robot_fault_classification.ipynb   ← versi notebook, sudah berisi output & grafik
├── requirements.txt                   ← daftar library
├── README.md                          ← panduan ini
├── .gitignore
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── submission.csv                     ← file yang di-upload ke Kaggle
└── outputs/
    ├── cv_results.csv                         ← tabel perbandingan semua model
    ├── final_model_classification_report.csv  ← precision/recall/F1 per kelas
    ├── summary.json                           ← ringkasan angka untuk laporan
    ├── versions.json                          ← versi Python & library
    ├── final_model.joblib                     ← model terlatih
    └── figures/                               ← 8 grafik untuk laporan & slide
```

> Script mencari data secara otomatis di `data/`, di folder saat ini, atau di `/kaggle/input` (Kaggle Notebook). Nama `train1.csv`/`test1.csv` juga dikenali.

---

## 3. Persiapan (cukup sekali)

### 3.1 Install software
1. **Python 3.10 atau lebih baru** dari python.org. Saat install di Windows, centang **"Add Python to PATH"**.
2. **VS Code** dari code.visualstudio.com.
3. Di VS Code, buka tab Extensions (Ctrl+Shift+X), lalu install **Python** dan **Jupyter** (keduanya dari Microsoft).

### 3.2 Buka folder proyek
1. Ekstrak `robot_fault_project.zip`.
2. Di VS Code: **File → Open Folder…**, lalu pilih folder `robot_fault_project`.

### 3.3 Buat virtual environment & install library
Buka terminal di VS Code (**Terminal → New Terminal**), lalu jalankan:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Jika muncul error "running scripts is disabled", jalankan dulu:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, lalu ulangi perintah `activate`.

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Terakhir, tekan **Ctrl+Shift+P**, ketik **"Python: Select Interpreter"**, lalu pilih yang berisi `.venv`.

---

## 4. Menjalankan kode (pilih salah satu)

### Opsi A — Notebook (.ipynb), paling mudah untuk dipresentasikan
1. Buka `robot_fault_classification.ipynb`.
2. Klik **Select Kernel** di pojok kanan atas, lalu pilih **.venv**.
3. Klik **Run All**. Proses selesai dalam sekitar 2–4 menit.

### Opsi B — File .py per cell (mode interaktif)
1. Buka `robot_fault_classification.py`.
2. Di atas setiap baris `# %%` ada tombol **Run Cell**. Klik satu per satu dari atas, atau tekan **Shift+Enter**.
3. Hasil dan grafik muncul di panel **Interactive** di sebelah kanan.

### Opsi C — Sekali jalan lewat terminal
```bash
python robot_fault_classification.py
```
Grafik tidak ditampilkan di layar, tapi semuanya tersimpan di `outputs/figures/`.

**Hasil akhirnya:** file `submission.csv` dengan kolom `Id,fault_type` (4081 baris).

### Menjalankan di Kaggle Notebook (opsional)
Buat notebook baru di halaman kompetisi, lalu **File → Import Notebook** dan pilih file `.ipynb`. Data kompetisi otomatis terdeteksi dari `/kaggle/input`.

---

## 5. Submit ke Kaggle
1. Buka halaman kompetisi, klik **Submit Prediction**, lalu upload `submission.csv`.
2. Isi deskripsi, misalnya: `LDA + IterativeImputer | CV macro-F1 0.822±0.014`.
3. **Penting: pilih final submission secara manual.** Di tab **My Submissions**, centang (Select) submission dengan **CV terbaik**, bukan yang skor public-nya paling tinggi. Kalau tidak dipilih, Kaggle biasanya otomatis mengambil yang public-nya tertinggi, padahal skor public sangat dipengaruhi keberuntungan sampel.
4. Aturan menyarankan **maksimal 1 submission per hari**. Gunakan jatah itu untuk mengecek format, bukan untuk "mengejar" skor public.

---

## 6. Penjelasan alur (sesuai rubrik penilaian)

### 6.1 Problem framing & EDA (10 poin) — bagian 3 di kode
- **Imbalance:** normal 66.8%, motor_fault 16.2%, wheel_slip 11.8%, sensor_fault 5.2% (rasio 12.9 : 1). Karena itu metriknya macro-F1: setiap kelas bobotnya sama, sehingga kelas kecil seperti `sensor_fault` tetap penting.
- **Missing value:** terdapat di `motor_temp_c` (1.9%), `vibration_rms` (2.9%), `imu_yaw_std` (1.9%), dan `lidar_quality` (4.5%). Persentasenya sama di semua kelas, jadi missing terjadi secara acak (MCAR) dan bukan petunjuk label.
- **Ciri tiap kelas** (lihat `03_sensor_boxplots_by_class.png`):
  - motor_fault: arus, suhu motor, dan getaran naik.
  - wheel_slip: wheel_slip_ratio naik tajam, ditambah odometri/IMU/encoder.
  - sensor_fault: lidar_quality turun, odometri/IMU/encoder naik.
- **Korelasi:** arus dan suhu motor bergantung linear pada kecepatan dan payload. Ini petunjuk bahwa model linear akan cocok.

### 6.2 Metodologi, preprocessing, validasi (20 poin) — bagian 4–5
- `Id` dibuang dari fitur.
- Kategorikal diubah dengan One-Hot Encoding.
- Numerik diproses dengan **IterativeImputer** lalu StandardScaler.
- IterativeImputer menebak nilai kosong dari kolom lain. Contohnya, suhu motor yang hilang ditebak dari suhu lingkungan, payload, dan arus. Cara ini lebih akurat daripada mengisi dengan median.
- Semua langkah dibungkus dalam `Pipeline`, sehingga saat CV imputer dan scaler **hanya di-fit pada fold training**. Ini sesuai aturan nomor 3–4 dan mencegah leakage.
- **Validasi:** `RepeatedStratifiedKFold(5 fold × 3 ulangan, seed 42)`. Stratified menjaga proporsi kelas di setiap fold. Pengulangan membuat estimasi lebih stabil. Semua model memakai fold yang sama, jadi perbandingannya adil.

### 6.3 Eksperimen & perbandingan (20 poin) — bagian 6
Ada 9 konfigurasi (baseline + 8 alternatif). Hasil lengkapnya ada di `outputs/cv_results.csv`.

| Model | Macro-F1 CV |
|---|---|
| **M7 LDA + iterative imputer (final)** | **0.822 ± 0.014** |
| M0 Logistic Regression (baseline) | 0.820 ± 0.015 |
| M6 LDA + median imputer | 0.819 ± 0.013 |
| M8 Ensemble LDA+LR+HGB | 0.817 ± 0.016 |
| M5 QDA | 0.812 ± 0.012 |
| M4 MLP | 0.807 ± 0.015 |
| M3 HistGradientBoosting | 0.789 ± 0.011 |
| M1 LogReg class_weight=balanced | 0.764 ± 0.011 |
| M2 Random Forest | 0.753 ± 0.014 |

Temuan penting:
1. **Model linear menang** atas model pohon dan neural network. Batas antar kelas di data ini memang hampir linear, sehingga model yang lebih kompleks hanya menambah varians (overfit pada noise).
2. **LDA sedikit lebih baik dari Logistic Regression.** LDA mengasumsikan data tiap kelas berdistribusi Gaussian dengan kovarians yang sama. Kalau asumsi ini mendekati benar, LDA memakai data lebih efisien.
3. **Imputasi iterative lebih baik dari median:** +0.003, konsisten di sebagian besar fold.
4. **class_weight="balanced" justru merusak** (turun 0.056). Model jadi terlalu sering menebak kelas fault, sehingga presisinya anjlok.
5. **Ensemble tidak membantu**, karena model-model lemah menurunkan rata-rata.

### 6.4 Implementasi reproducible (15 poin)
- Seed tetap (`SEED = 42`), dan versi library tercatat di `outputs/versions.json`.
- Notebook bisa di-*Run All* dari nol untuk menghasilkan `submission.csv` yang identik. Ini sudah diverifikasi: model yang dilatih ulang secara terpisah menghasilkan prediksi yang sama persis.
- Ada pengecekan otomatis (assert) untuk format submission: kolom, jumlah baris, urutan Id, dan label yang valid.

### 6.5 Analisis error & komunikasi (15 poin) — bagian 7–9
- **Kesalahan terbanyak adalah fault yang terlewat** (diprediksi normal). Contohnya, 274 motor_fault diprediksi normal. Nilai sensor baris-baris ini di antara normal dan fault, jadi faultnya "ringan". Ini batas alami data, bukan bug model.
- Error sedikit lebih tinggi di `skid_steer` (12.8%), `wet_ground` (12.2%), dan baris yang punya missing value (13.6% vs 11.0%).
- Prediksi yang salah umumnya ragu-ragu: median confidence 0.71, dibanding 0.98 untuk prediksi benar.
- **Tuning bobot/threshold kelas** menaikkan skor di data yang dipakai untuk tuning, tapi turun di data baru. Itu overfitting, jadi tidak dipakai.
- **Adversarial validation** menghasilkan AUC 0.504. Artinya train dan test tidak bisa dibedakan, sehingga skor CV adalah estimasi yang wajar untuk private LB.
- **Cek leakage Id:** model yang hanya memakai Id mendapat macro-F1 0.20, setara menebak. Jadi Id tidak membocorkan label.
- **Biaya komputasi:** LDA dilatih dalam 0.1 detik dan memprediksi 4081 baris dalam kurang dari 10 ms. Random Forest dan HistGB butuh 25 kali lebih lama, padahal hasilnya lebih buruk.

---

## 7. Kenapa model ini robust untuk private leaderboard?
1. **Dipilih berdasarkan CV (15 evaluasi), bukan public LB.** Simulasi menunjukkan skor public bisa bergeser ±0.03 hanya karena sampelnya berbeda (lihat `07_leaderboard_noise_simulation.png`).
2. **Model sederhana bervarians rendah.** LDA hanya punya sedikit parameter, sehingga kecil kemungkinannya "menghafal" noise di train.
3. **Tidak ada tuning yang overfit.** Tidak ada threshold tuning, oversampling, atau trik yang hanya bagus di satu split.
4. **Distribusi train dan test sama** (AUC adversarial 0.50), jadi performa CV akan terbawa ke test.

---

## 8. Persiapan "defense" — pertanyaan yang mungkin muncul

**T: Apa itu LDA?**
J: LDA menghitung rata-rata fitur untuk setiap kelas dan satu matriks kovarians bersama. Data baru dimasukkan ke kelas yang probabilitasnya paling tinggi menurut distribusi Gaussian tersebut. Hasil akhirnya adalah batas keputusan yang linear.

**T: Kenapa tidak pakai SMOTE atau class_weight untuk imbalance?**
J: Sudah diuji (M1). Dengan class_weight="balanced" skor turun dari 0.820 ke 0.764, karena model terlalu sering menebak fault. Macro-F1 menghitung precision **dan** recall, jadi yang dibutuhkan adalah keseimbangan keduanya, bukan memaksa recall naik.

**T: Kenapa imputasi tidak dilakukan sebelum split?**
J: Imputer belajar statistik (nilai median atau model regresi). Kalau di-fit pada seluruh data, informasi dari fold validasi bocor ke training dan skor CV jadi terlalu optimis. Aturan kompetisi nomor 4 juga mewajibkan imputer di-fit hanya di fold training.

**T: Kenapa skor model kompleks (Random Forest, boosting) lebih rendah?**
J: Pola di data ini hampir linear dan noise-nya tinggi. Model pohon membangun batas keputusan berbentuk tangga, sehingga butuh lebih banyak data untuk meniru batas yang linear. Akibatnya model pohon lebih mudah overfit pada noise.

**T: Seberapa yakin LDA lebih baik dari Logistic Regression?**
J: Selisihnya kecil (+0.0025) tetapi konsisten: LDA lebih baik di 12 dari 15 fold. Pada pengujian tambahan dengan 30 fold, selisihnya +0.004 dengan standard error 0.0008.

**T: Apakah data test dipakai untuk training?**
J: Tidak. Data test hanya dipakai untuk (1) prediksi akhir dan (2) diagnostik adversarial validation, yang tidak memakai label dan tidak ikut membentuk model.

---

## 9. Saran struktur presentasi 5 menit (6 slide)
1. **Masalah** (30 detik): 4 kelas, data tidak seimbang, metrik macro-F1.
2. **EDA** (1 menit): grafik `01_class_distribution`, `03_sensor_boxplots_by_class`, dan temuan missing value acak.
3. **Metode** (1 menit): pipeline (imputer, scaler, model) dan skema CV 5×3 stratified.
4. **Eksperimen** (1 menit): grafik `05_model_comparison`; model linear menang, balanced weighting merusak.
5. **Evaluasi & error** (1 menit): `06_confusion_matrix_final`; kesalahan utama adalah fault ringan yang tertebak normal.
6. **Robustness & keterbatasan** (30 detik): adversarial AUC 0.50, simulasi noise leaderboard, dan keterbatasan data simulasi.

---

## 10. Keterbatasan & deployment nyata (untuk laporan)
- Data **simulasi**, bukan pengukuran robot sungguhan, sehingga hasilnya tidak boleh diklaim sebagai bukti eksperimen nyata.
- Setiap baris dianggap observasi independen. Di dunia nyata telemetri berupa **time series**, dan fault berkembang seiring waktu. Fitur temporal (tren, perubahan mendadak) kemungkinan jauh lebih informatif.
- Asumsi "satu kondisi dominan": di dunia nyata fault bisa terjadi bersamaan (multi-label).
- Untuk deployment perlu kalibrasi per robot, pemantauan *data drift*, dan ambang biaya kesalahan. Melewatkan motor_fault biasanya lebih mahal daripada alarm palsu.

---

## 11. Troubleshooting
- **`TypeError: ufunc 'isnan' not supported...` di MLP.** Ini bug scikit-learn 1.7.0: MLPClassifier dengan early stopping error kalau labelnya teks. Sudah diperbaiki di kode: model dilatih dengan label angka (`y_enc`), lalu hasil prediksinya diubah kembali ke teks lewat `CLASSES`. Hasilnya sudah diuji identik di scikit-learn 1.7.0 dan 1.9.1.
- **Bagian 6 terasa lama.** Itu wajar. Random Forest dan HistGradientBoosting memang paling berat. Total waktu sekitar 3–6 menit, tergantung laptop.
- **`FileNotFoundError` untuk data.** Pastikan `train.csv`, `test.csv`, dan `sample_submission.csv` ada di folder `data/`.
- **File `final_model.joblib`** berisi dictionary `{"model": ..., "classes": ...}`. Untuk memprediksi: `obj = joblib.load(...)`, lalu `obj["classes"][obj["model"].predict(X)]`.

---

## 12. Contoh pernyataan penggunaan AI (wajib di laporan)
> "Dalam proyek ini saya menggunakan Claude (Anthropic) sebagai asisten untuk menjelaskan konsep, menyusun kerangka kode, dan debugging. Seluruh kode telah saya jalankan, pahami, dan verifikasi sendiri. Keputusan pemilihan model didasarkan pada hasil cross-validation yang saya jalankan."

Sesuaikan isinya dengan cara kamu benar-benar menggunakan AI.
