# %% [markdown]
# # Farida Yeni Asih
# # 522333/TK/57648
# 
# # Robot Condition Classification — Pipeline Lengkap
# 
# **Tujuan:** memprediksi `fault_type` (`normal`, `motor_fault`, `wheel_slip`, `sensor_fault`)
# dari telemetri robot (data simulasi). Metrik kompetisi: **macro-F1**.
# 
# **Prinsip utama pipeline ini (sesuai aturan kompetisi):**
# 1. Semua keputusan model diambil dari Cross-Validation (CV) pada data train .
# 2. Semua preprocessing yang "belajar statistik" (imputasi, scaling) berada di dalam Pipeline,
#    sehingga hanya di-fit pada fold training → tidak ada data leakage.
# 3. Seed tetap (`SEED = 42`) dan versi paket dicatat → hasil bisa direproduksi.

# %% [markdown]
# ## 1 Install Library yang Diperlukan

# %%
import os
import sys
import json
import time
import glob
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

INTERACTIVE = "ipykernel" in sys.modules
if not INTERACTIVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (wajib sebelum IterativeImputer)
from sklearn.impute import SimpleImputer, IterativeImputer
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.metrics import (f1_score, classification_report, confusion_matrix,
                             roc_auc_score, precision_recall_fscore_support)
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import (RandomForestClassifier, HistGradientBoostingClassifier,
                              VotingClassifier)
from sklearn.neural_network import MLPClassifier
import joblib

warnings.filterwarnings("ignore")  # menyembunyikan ConvergenceWarning/collinearity warning agar output rapi
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

SEED = 42
np.random.seed(SEED)

N_SPLITS = 5    # 5 fold
N_REPEATS = 3   # diulang 3x dengan acakan berbeda untuk estimasi skor lebih stabil

OUT_DIR = Path("outputs")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "fault_type"
ID_COL = "Id"
LABELS = ["normal", "motor_fault", "wheel_slip", "sensor_fault"]  # urutan tampilan
CAT_COLS = ["terrain", "robot_type"]
NUM_COLS = ["commanded_speed_mps", "payload_kg", "ambient_temp_c", "motor_current_a",
            "motor_temp_c", "vibration_rms", "wheel_slip_ratio", "odom_residual_m",
            "imu_yaw_std", "lidar_quality", "battery_voltage_v", "encoder_disagreement"]
SENSOR_COLS = NUM_COLS[3:]          # 9 kolom hasil pengukuran sensor
CONDITION_COLS = NUM_COLS[:3]       # 3 kolom kondisi operasi (perintah/lingkungan)


def save_fig(name):
    """Simpan grafik ke outputs/figures, lalu tampilkan (mode interaktif) atau tutup (mode script)."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=130)
    if INTERACTIVE:
        plt.show()
    else:
        plt.close()


def section(title):
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


# Catat versi paket (syarat reproducibility)
versions = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scikit-learn": sklearn.__version__,
    "matplotlib": matplotlib.__version__,
    "seed": SEED,
}
with open(OUT_DIR / "versions.json", "w") as f:
    json.dump(versions, f, indent=2)
print("Versi paket:", versions)

# %% [markdown]
# ## 2 Mencari File Data dan Pengecekan Data

# %%
# Mencari file secara otomatis di: ./data, folder, atau /kaggle/input (Kaggle Notebook).
def find_file(patterns):
    search_dirs = ["data", ".", "/kaggle/input", "/kaggle/input/*"]
    for d in search_dirs:
        for p in patterns:
            hits = sorted(glob.glob(os.path.join(d, p)))
            if hits:
                return hits[0]
    raise FileNotFoundError(f"File {patterns} tidak ditemukan. Taruh CSV di folder 'data/'.")


TRAIN_PATH = find_file(["train.csv", "train1.csv", "train*.csv"])
TEST_PATH = find_file(["test.csv", "test1.csv", "test*.csv"])
SAMPLE_PATH = find_file(["sample_submission.csv", "sample_submission*.csv"])
print("Train :", TRAIN_PATH)
print("Test  :", TEST_PATH)
print("Sample:", SAMPLE_PATH)

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)
sample = pd.read_csv(SAMPLE_PATH)

print("\nUkuran train :", train.shape)
print("Ukuran test  :", test.shape)
print("Ukuran sample:", sample.shape)

# Pengecekan integritas dasar
assert train[ID_COL].is_unique and test[ID_COL].is_unique, "Id harus unik"
assert len(set(train[ID_COL]) & set(test[ID_COL])) == 0, "Id train dan test tidak boleh overlap"
assert list(sample.columns) == [ID_COL, TARGET], "Format sample submission harus Id,fault_type"
assert set(sample[ID_COL]) == set(test[ID_COL]), "Id di sample harus sama dengan Id di test"
assert set(train[TARGET].unique()) == set(LABELS), "Label train tidak sesuai 4 kelas"
print("Cek integritas: OK")
train.head()

# %% [markdown]
# ## 3. Exploratory Data Analysis (EDA)
# Memeriksa distribusi kelas (imbalance), missing value, distribusi fitur per kelas,
# korelasi antar fitur, dan apakah pola missing berkaitan dengan label.

# %%
section("3a. Distribusi kelas")
class_counts = train[TARGET].value_counts().reindex(LABELS)
class_pct = (class_counts / len(train) * 100).round(1)
print(pd.DataFrame({"jumlah": class_counts, "persen": class_pct}))
print(f"Rasio kelas terbesar : terkecil = {class_counts.max() / class_counts.min():.1f} : 1")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(LABELS, class_counts.values, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"])
for i, v in enumerate(class_counts.values):
    ax.text(i, v + 50, f"{v}\n({class_pct.iloc[i]}%)", ha="center", fontsize=9)
ax.set_ylabel("Jumlah baris")
ax.set_title("Distribusi kelas di train (imbalanced)")
ax.set_ylim(0, class_counts.max() * 1.2)
save_fig("01_class_distribution")

# %%
section("3b. Missing values")
miss = pd.DataFrame({
    "train_%": (train[NUM_COLS + CAT_COLS].isna().mean() * 100).round(2),
    "test_%": (test[NUM_COLS + CAT_COLS].isna().mean() * 100).round(2),
})
print(miss[miss.sum(axis=1) > 0])
print("\nJumlah kolom kosong per baris (train):")
print(train[NUM_COLS].isna().sum(axis=1).value_counts().sort_index())

# Apakah missing berhubungan dengan label? (kalau ya, missing itu sendiri informatif)
miss_cols = miss.index[miss["train_%"] > 0].tolist()
miss_by_class = (train[miss_cols].isna().groupby(train[TARGET]).mean() * 100).round(2).reindex(LABELS)
print("\nPersentase missing per kelas (%):")
print(miss_by_class)
print("→ Persentase missing hampir sama di semua kelas: missing terjadi acak (MCAR),\n"
      "  jadi indikator missing kemungkinan tidak membantu; yang penting adalah imputasi yang baik.")

fig, ax = plt.subplots(figsize=(7, 3.5))
miss_by_class.T.plot(kind="bar", ax=ax)
ax.set_ylabel("% missing")
ax.set_title("Persentase missing per kolom, dipisah per kelas")
ax.legend(fontsize=8)
save_fig("02_missing_by_class")

# %%
section("3c. Median fitur per kelas")
median_by_class = train.groupby(TARGET)[NUM_COLS].median().reindex(LABELS).T.round(3)
print(median_by_class)
print("\nInterpretasi singkat:")
print(" - motor_fault : arus motor, suhu motor, dan getaran lebih tinggi; tegangan baterai sedikit lebih rendah")
print(" - wheel_slip  : wheel_slip_ratio jauh lebih tinggi, odometri/IMU/encoder juga naik")
print(" - sensor_fault: lidar_quality turun tajam, odometri/IMU/encoder naik, slip normal")

fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for ax, col in zip(axes.ravel(), SENSOR_COLS):
    data = [train.loc[train[TARGET] == c, col].dropna().values for c in LABELS]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, 5))
    ax.set_xticklabels(["normal", "motor", "slip", "sensor"], fontsize=8)
    ax.set_title(col, fontsize=10)
fig.suptitle("Distribusi sensor per kelas (boxplot, tanpa outlier)")
save_fig("03_sensor_boxplots_by_class")

# %%
section("3d. Fitur kategorikal vs kelas (proporsi per baris)")
for c in CAT_COLS:
    print(f"\n{c}:")
    print((pd.crosstab(train[c], train[TARGET], normalize="index") * 100).round(1)[LABELS])

# %%
corr = train[NUM_COLS].corr()
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(NUM_COLS)))
ax.set_xticklabels(NUM_COLS, rotation=90, fontsize=8)
ax.set_yticks(range(len(NUM_COLS)))
ax.set_yticklabels(NUM_COLS, fontsize=8)
for i in range(len(NUM_COLS)):
    for j in range(len(NUM_COLS)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
plt.colorbar(im, ax=ax, fraction=0.046)
ax.set_title("Korelasi Pearson antar fitur numerik")
save_fig("04_correlation_heatmap")
print("Catatan: arus/suhu/getaran motor berkorelasi dengan kecepatan dan payload →"
      " fitur sensor saling terkait secara linear. Ini alasan model linear bekerja baik.")

# %% [markdown]
# ## 4. Preprocessing
# - Id dibuang dari fitur (hanya identitas acak, bukan variabel fisik; aturan melarang memanfaatkan Id).
# - Kategorikal (`terrain`, `robot_type`) → One-Hot Encoding.
# - Numerik → imputasi missing value → standardisasi (mean 0, std 1).
# - Dua pilihan imputasi yang dibandingkan:
#   - `median`: isi nilai kosong dengan median kolom (sederhana).
#   - `iterative`: tebak nilai kosong dari kolom lain lewat regresi berulang
#     (misal `motor_temp_c` diprediksi dari suhu lingkungan, payload, arus). Lebih akurat karena fiturnya saling berkorelasi.
# - Semua langkah ada di dalam `Pipeline`, jadi saat CV hanya di-fit pada fold training.

# %%
X = train[NUM_COLS + CAT_COLS].copy()
y = train[TARGET].values                     # label teks (untuk laporan & metrik)
X_test = test[NUM_COLS + CAT_COLS].copy()

# Model dilatih dengan label ANGKA (0..3), bukan teks.
# Alasan: beberapa versi scikit-learn (mis. 1.7.0) punya bug — MLPClassifier dengan
# early_stopping=True error jika labelnya teks. Label angka aman di semua versi.
CLASSES = np.array(sorted(np.unique(y)))     # ['motor_fault','normal','sensor_fault','wheel_slip']
y_enc = np.searchsorted(CLASSES, y)          # contoh: 'normal' → 1
print("Mapping label:", {str(c): i for i, c in enumerate(CLASSES)})


def make_preprocessor(imputer="median"):
    if imputer == "median":
        imp = SimpleImputer(strategy="median")
    elif imputer == "iterative":
        imp = IterativeImputer(max_iter=10, random_state=SEED)
    else:
        raise ValueError(imputer)
    num_pipe = Pipeline([("imputer", imp), ("scaler", StandardScaler())])
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num_pipe, NUM_COLS), ("cat", cat_pipe, CAT_COLS)])


def make_pipe(model, imputer="median"):
    return Pipeline([("prep", make_preprocessor(imputer)), ("model", model)])

# %% [markdown]
# ## 5. Skema validasi
# Repeated Stratified K-Fold (5 fold × 3 ulangan = 15 evaluasi).
# - *Stratified*: proporsi kelas di setiap fold sama dengan data asli (penting karena `sensor_fault` hanya ~5%).
# - *Repeated*: pembagian fold diacak ulang 3 kali → rata-rata skor lebih stabil, std menunjukkan seberapa "berisik" skor.
# - Semua model dievaluasi dengan fold yang persis sama → perbandingan adil (paired comparison).
# - Dari CV juga disimpan prediksi out-of-fold (OOF): setiap baris train diprediksi oleh model yang tidak pernah melihat baris itu.

# %%
cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
SPLITS = list(cv.split(X, y))


def cv_evaluate(pipe, name):
    """Latih & evaluasi pipeline di semua fold. Return skor per fold, probabilitas OOF per ulangan, dan waktu."""
    fold_scores, fit_times, pred_times = [], [], []
    oof = np.zeros((N_REPEATS, len(X), len(CLASSES)))
    for k, (tr_idx, va_idx) in enumerate(SPLITS):
        rep = k // N_SPLITS
        m = clone(pipe)
        t0 = time.perf_counter()
        m.fit(X.iloc[tr_idx], y_enc[tr_idx])          # latih dengan label angka
        t1 = time.perf_counter()
        proba = m.predict_proba(X.iloc[va_idx])        # kolom proba urut sesuai CLASSES
        t2 = time.perf_counter()
        oof[rep, va_idx] = proba
        pred = CLASSES[proba.argmax(1)]
        fold_scores.append(f1_score(y[va_idx], pred, average="macro"))
        fit_times.append(t1 - t0)
        pred_times.append(t2 - t1)
    fold_scores = np.array(fold_scores)
    print(f"{name:32s} macro-F1 = {fold_scores.mean():.4f} ± {fold_scores.std():.4f}  "
          f"(fit {np.mean(fit_times):.2f}s/fold)", flush=True)
    return {"name": name, "scores": fold_scores, "oof": oof,
            "fit_s": float(np.mean(fit_times)), "pred_s": float(np.mean(pred_times))}

# %% [markdown]
# ## 6. Eksperimen: baseline vs model alternatif
# | Kode | Model | Alasan dicoba |
# |---|---|---|
# | M0 | Logistic Regression + imputasi median | **Baseline** sederhana |
# | M1 | Logistic Regression `class_weight=balanced` | Konfigurasi penanganan imbalance |
# | M2 | Random Forest (balanced) | Model pohon non-linear, robust |
# | M3 | HistGradientBoosting (balanced) | Boosting, kuat di data tabular |
# | M4 | MLP (neural network kecil) | Non-linear fleksibel |
# | M5 | QDA | Model generatif Gaussian, kovarians per kelas |
# | M6 | LDA + imputasi median | Model generatif Gaussian, kovarians bersama |
# | M7 | **LDA + imputasi iterative** | LDA + imputasi yang memanfaatkan korelasi antar fitur |
# | M8 | Ensemble (LDA + LogReg + HGB) | Cek apakah gabungan model membantu |

# %%
section("6. Perbandingan model (Repeated Stratified 5-Fold x3)")
experiments = {
    "M0_LogReg_median (baseline)": make_pipe(LogisticRegression(max_iter=5000, random_state=SEED), "median"),
    "M1_LogReg_balanced": make_pipe(LogisticRegression(max_iter=5000, class_weight="balanced",
                                                       random_state=SEED), "median"),
    "M2_RandomForest_balanced": make_pipe(RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                                                 class_weight="balanced_subsample",
                                                                 n_jobs=-1, random_state=SEED), "median"),
    "M3_HistGB_balanced": make_pipe(HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                                                   max_leaf_nodes=15, l2_regularization=1.0,
                                                                   class_weight="balanced",
                                                                   random_state=SEED), "median"),
    "M4_MLP": make_pipe(MLPClassifier(hidden_layer_sizes=(32,), alpha=0.1, max_iter=1000,
                                      early_stopping=True, random_state=SEED), "median"),
    "M5_QDA": make_pipe(QuadraticDiscriminantAnalysis(reg_param=0.05), "iterative"),
    "M6_LDA_median": make_pipe(LinearDiscriminantAnalysis(), "median"),
    "M7_LDA_iterative": make_pipe(LinearDiscriminantAnalysis(), "iterative"),
    "M8_Ensemble_LDA_LR_HGB": Pipeline([
        ("prep", make_preprocessor("iterative")),
        ("model", VotingClassifier(voting="soft", estimators=[
            ("lda", LinearDiscriminantAnalysis()),
            ("lr", LogisticRegression(max_iter=5000, random_state=SEED)),
            ("hgb", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                                   l2_regularization=1.0, random_state=SEED)),
        ])),
    ]),
}

results = {}
for name, pipe in experiments.items():
    results[name] = cv_evaluate(pipe, name)

# %%
BASELINE = "M0_LogReg_median (baseline)"
base_scores = results[BASELINE]["scores"]
rows = []
for name, r in results.items():
    diff = r["scores"] - base_scores
    # macro-F1 dari OOF (rata-rata probabilitas 3 ulangan)
    oof_pred = CLASSES[r["oof"].mean(0).argmax(1)]
    per_class = f1_score(y, oof_pred, labels=LABELS, average=None)
    rows.append({
        "model": name,
        "cv_macroF1_mean": r["scores"].mean(),
        "cv_macroF1_std": r["scores"].std(),
        "diff_vs_baseline": diff.mean(),
        "diff_se": diff.std(ddof=1) / np.sqrt(len(diff)) if name != BASELINE else 0.0,
        "folds_better_than_baseline": f"{int((diff > 0).sum())}/{len(diff)}",
        **{f"F1_{c}": v for c, v in zip(LABELS, per_class)},
        "fit_sec_per_fold": r["fit_s"],
        "predict_sec_per_fold": r["pred_s"],
    })
res_df = pd.DataFrame(rows).sort_values("cv_macroF1_mean", ascending=False).reset_index(drop=True)
res_df.to_csv(OUT_DIR / "cv_results.csv", index=False)
print(res_df.round(4).to_string())

fig, ax = plt.subplots(figsize=(8, 4.5))
order = res_df.sort_values("cv_macroF1_mean")
colors = ["#C44E52" if "M7" in n else ("#8C8C8C" if "baseline" in n else "#4C72B0") for n in order["model"]]
ax.barh(order["model"], order["cv_macroF1_mean"], xerr=order["cv_macroF1_std"], color=colors, capsize=3)
ax.set_xlim(0.70, 0.86)
ax.set_xlabel("Macro-F1 (rata-rata 15 fold, error bar = std)")
ax.set_title("Perbandingan model (CV pada train)")
save_fig("05_model_comparison")

# %%
m7 = results["M7_LDA_iterative"]["scores"]
m0 = results["M0_LogReg_median (baseline)"]["scores"]
tabel = pd.DataFrame({
    "ulangan": [k // N_SPLITS + 1 for k in range(len(SPLITS))],
    "fold":    [k % N_SPLITS + 1 for k in range(len(SPLITS))],
    "LDA (M7)":    m7.round(4),
    "LogReg (M0)": m0.round(4),
    "selisih":     (m7 - m0).round(4),
})
print(tabel.to_string(index=False))
print("LDA lebih baik di", (m7 > m0).sum(), "dari", len(m7), "fold")

# %% [markdown]
# ### Kriteria Pemilihan Model
# Pilih model dengan rata-rata macro-F1 CV tertinggi. Bandingkan juga selisihnya terhadap baseline
# (`diff_vs_baseline` ± `diff_se`) dan berapa fold yang lebih baik.
# Skor public leaderboard tidak dijadikan standar utama dalam memilih model.

# %%
best_name = res_df.loc[0, "model"]
FINAL_NAME = best_name
final_pipe = experiments[FINAL_NAME]
print(f"Model terbaik menurut CV: {FINAL_NAME}")
print(f"  macro-F1 CV = {res_df.loc[0, 'cv_macroF1_mean']:.4f} ± {res_df.loc[0, 'cv_macroF1_std']:.4f}")
print(f"  selisih vs baseline = {res_df.loc[0, 'diff_vs_baseline']:+.4f} (SE {res_df.loc[0, 'diff_se']:.4f}), "
      f"lebih baik di {res_df.loc[0, 'folds_better_than_baseline']} fold")

# %% [markdown]
# ## 7. Evaluasi Detail Model Final (Prediksi Out-Of-Fold)
# Confusion matrix + precision/recall/F1 per kelas dari prediksi OOF
# (probabilitas 3 ulangan CV dirata-rata, kemudian diambil kelas dengan probabilitas tertinggi).

# %%
section(f"7. Evaluasi detail: {FINAL_NAME}")
final_oof_proba = results[FINAL_NAME]["oof"].mean(0)
final_oof_pred = CLASSES[final_oof_proba.argmax(1)]

report = classification_report(y, final_oof_pred, labels=LABELS, digits=4, output_dict=True)
report_df = pd.DataFrame(report).T
report_df.to_csv(OUT_DIR / "final_model_classification_report.csv")
print(classification_report(y, final_oof_pred, labels=LABELS, digits=4))

cm = confusion_matrix(y, final_oof_pred, labels=LABELS)
cm_norm = cm / cm.sum(axis=1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, mat, title, fmt in [(axes[0], cm, "Jumlah", "d"), (axes[1], cm_norm, "Dinormalisasi per baris (recall)", ".2f")]:
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks(range(4))
    ax.set_xticklabels(LABELS, rotation=30)
    ax.set_yticks(range(4))
    ax.set_yticklabels(LABELS)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label asli")
    ax.set_title(f"Confusion matrix — {title}")
    thr = mat.max() / 2
    for i in range(4):
        for j in range(4):
            ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                    color="white" if mat[i, j] > thr else "black")
save_fig("06_confusion_matrix_final")
print(pd.DataFrame(cm, index=[f"asli_{c}" for c in LABELS], columns=[f"pred_{c}" for c in LABELS]))

# %%
# Confusion matrix gabungan
cm = confusion_matrix(y, final_oof_pred, labels=LABELS)
pct = cm / cm.sum(axis=1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(7, 6))
ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.1f}%)", ha="center", va="center",
                fontsize=14, color="white" if pct[i, j] > 50 else "black")
ax.set_xticks(range(4)); ax.set_xticklabels(LABELS, rotation=20, fontsize=12)
ax.set_yticks(range(4)); ax.set_yticklabels(LABELS, fontsize=12)
ax.set_xlabel("Prediksi", fontsize=13); ax.set_ylabel("Label asli", fontsize=13)
ax.set_title("Confusion matrix OOF: jumlah dan % per baris", fontsize=14)
save_fig("06b_confusion_matrix_slide")

# %%
# Public LB = 30% test (~1224 baris), private = 70% (~2857 baris).
# Diambil sampel acak sebesar itu dari prediksi OOF berkali-kali untuk melihat variasi skornya.
rng = np.random.default_rng(SEED)
n_pub = int(round(0.3 * len(test)))
n_priv = len(test) - n_pub
sim = {"public (30%)": [], "private (70%)": []}
for _ in range(1000):
    idx = rng.permutation(len(y))
    sim["public (30%)"].append(f1_score(y[idx[:n_pub]], final_oof_pred[idx[:n_pub]], average="macro"))
    sim["private (70%)"].append(f1_score(y[idx[:n_priv]], final_oof_pred[idx[:n_priv]], average="macro"))
for k, v in sim.items():
    v = np.array(v)
    print(f"{k:14s}: rata-rata {v.mean():.4f}, std {v.std():.4f}, rentang 95% [{np.percentile(v, 2.5):.4f}, {np.percentile(v, 97.5):.4f}]")
print("→ Skor public bisa naik-turun ±0.02 hanya karena keberuntungan sampel."
      " Karena itu keputusan diambil dari CV, bukan dari public LB.")

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(sim["public (30%)"], bins=40, alpha=0.6, label=f"public (n={n_pub})")
ax.hist(sim["private (70%)"], bins=40, alpha=0.6, label=f"private (n={n_priv})")
ax.set_xlabel("Macro-F1")
ax.set_title("Simulasi variasi skor leaderboard (model sama, sampel berbeda)")
ax.legend()
save_fig("07_leaderboard_noise_simulation")

# %% [markdown]
# ## 8. Analisis Error
# Kelas mana yang paling sering tertukar, apakah error lebih banyak di terrain/robot tertentu,
# apakah baris dengan missing value lebih sering salah, dan seperti apa baris yang salah diprediksi.

# %%
section("8. Analisis error")
err = pd.DataFrame({"true": y, "pred": final_oof_pred,
                    "conf": final_oof_proba.max(1),
                    "terrain": train["terrain"], "robot_type": train["robot_type"],
                    "has_missing": train[NUM_COLS].isna().any(axis=1)})
err["wrong"] = err["true"] != err["pred"]
print(f"Total error OOF: {err['wrong'].sum()} dari {len(err)} ({err['wrong'].mean() * 100:.1f}%)")
print("\nPasangan salah paling sering (asli → prediksi):")
print(err[err["wrong"]].groupby(["true", "pred"]).size().sort_values(ascending=False).head(6))
for g in ["terrain", "robot_type", "has_missing"]:
    t = err.groupby(g)["wrong"].agg(["mean", "size"]).rename(columns={"mean": "error_rate", "size": "n"})
    print(f"\nError rate per {g}:")
    print(t.round(3))

# %%
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(err.loc[~err["wrong"], "conf"], bins=30, alpha=0.6, density=True, label="benar")
ax.hist(err.loc[err["wrong"], "conf"], bins=30, alpha=0.6, density=True, label="salah")
ax.set_xlabel("Probabilitas kelas yang diprediksi")
ax.set_title("Confidence: prediksi salah umumnya ragu-ragu (prob. rendah)")
ax.legend()
save_fig("08_confidence_correct_vs_wrong")
print(f"Median confidence prediksi benar: {err.loc[~err['wrong'], 'conf'].median():.3f}")
print(f"Median confidence prediksi salah: {err.loc[err['wrong'], 'conf'].median():.3f}")

# %%
# Contoh: motor_fault yang benar terdeteksi vs yang terlewat (diprediksi normal)
for fault in ["motor_fault", "wheel_slip", "sensor_fault"]:
    m_ok = (err["true"] == fault) & (err["pred"] == fault)
    m_miss = (err["true"] == fault) & (err["pred"] == "normal")
    comp = pd.DataFrame({
        f"{fault}_terdeteksi": train.loc[m_ok, SENSOR_COLS].median(),
        f"{fault}_terlewat(pred normal)": train.loc[m_miss, SENSOR_COLS].median(),
        "normal_asli": train.loc[err["true"] == "normal", SENSOR_COLS].median(),
    }).round(3)
    print(f"\nMedian sensor — {fault} (terdeteksi n={m_ok.sum()}, terlewat n={m_miss.sum()}):")
    print(comp)
print("\n→ Fault yang terlewat punya nilai sensor yang sangat mirip kondisi normal (fault 'ringan')."
      " Ini batas alami data (noise simulasi), bukan sekadar kelemahan model.")

# %% [markdown]
# ## 9. Uji robustness dan Leakage
# 1. Tuning threshold/bobot kelas: apakah menggeser keputusan demi macro-F1 benar-benar membantu, atau hanya overfit?
# 2. Adversarial validation: apakah distribusi train dan test berbeda? (kalau mirip, skor CV bisa dipercaya untuk private LB)
# 3. Cek leakage Id: memastikan Id tidak membawa informasi label.

# %%
section("9a. Apakah tuning bobot/threshold kelas membantu?")


def tune_class_weights(proba, y_true, grid=np.arange(0.5, 2.01, 0.1), n_rounds=3):
    w = np.ones(proba.shape[1])
    best = f1_score(y_true, CLASSES[proba.argmax(1)], average="macro")
    for _ in range(n_rounds):
        for k in range(len(w)):
            for g in grid:
                w2 = w.copy()
                w2[k] = g
                s = f1_score(y_true, CLASSES[(proba * w2).argmax(1)], average="macro")
                if s > best + 1e-9:
                    best, w = s, w2
    return w, best


oof_reps = results[FINAL_NAME]["oof"]
w_tuned, s_tuned = tune_class_weights(oof_reps[0], y)
print("Bobot hasil tuning di ulangan-1:", {str(c): round(float(w), 2) for c, w in zip(CLASSES, w_tuned)})
print(f"Ulangan-1 (dipakai tuning): argmax {f1_score(y, CLASSES[oof_reps[0].argmax(1)], average='macro'):.4f} → tuned {s_tuned:.4f}")
for r in range(1, N_REPEATS):
    s_plain = f1_score(y, CLASSES[oof_reps[r].argmax(1)], average="macro")
    s_w = f1_score(y, CLASSES[(oof_reps[r] * w_tuned).argmax(1)], average="macro")
    print(f"Ulangan-{r + 1} (data 'baru')  : argmax {s_plain:.4f} → pakai bobot {s_w:.4f}  (selisih {s_w - s_plain:+.4f})")
print("→ Kalau kenaikan hanya muncul di data yang dipakai tuning, itu overfitting."
      " Keputusan: pakai argmax probabilitas apa adanya (lebih robust untuk private LB).")

# %%
section("9b. Adversarial validation")
# Label buatan: 0 = baris train, 1 = baris test. Kalau model tidak bisa membedakan (AUC ≈ 0.5),
# berarti distribusi fitur train dan test sama. Label fault_type TIDAK dipakai di sini.
adv_X = pd.concat([X, X_test], ignore_index=True)
adv_y = np.r_[np.zeros(len(X)), np.ones(len(X_test))]
adv_pipe = make_pipe(HistGradientBoostingClassifier(max_iter=200, random_state=SEED), "median")
adv_proba = cross_val_predict(adv_pipe, adv_X, adv_y, method="predict_proba",
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
adv_auc = roc_auc_score(adv_y, adv_proba)
print(f"AUC adversarial = {adv_auc:.3f}")
print("→ AUC ≈ 0.5 artinya train dan test berasal dari distribusi yang sama,"
      " sehingga skor CV adalah estimasi yang wajar untuk private leaderboard.")

# %%
section("9c. Cek leakage Id")
id_only = cross_val_predict(HistGradientBoostingClassifier(random_state=SEED),
                            train[[ID_COL]], y_enc, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
id_f1 = f1_score(y_enc, id_only, average="macro")
print(f"Macro-F1 model yang HANYA memakai Id = {id_f1:.4f}")
print("→ Mendekati skor menebak acak/kelas mayoritas: Id tidak membawa informasi label."
      " Id tetap dibuang dari fitur sesuai aturan kompetisi.")

# %% [markdown]
# ## 10. Melatih Model Final di Seluruh Data Train & Membuat Hasil untuk Submission
# Model final di-fit ulang pada 100% data train (preprocessing ikut di-fit di sini),
# kemudian memprediksi `test.csv`. Urutan Id mengikuti `sample_submission.csv`.

# %%
section("10. Training final & submission")
t0 = time.perf_counter()
final_model = clone(final_pipe).fit(X, y_enc)
fit_time = time.perf_counter() - t0

t0 = time.perf_counter()
test_pred = CLASSES[final_model.predict(X_test)]   # angka → teks label
pred_time = time.perf_counter() - t0

submission = pd.DataFrame({ID_COL: test[ID_COL].values, TARGET: test_pred})
submission = sample[[ID_COL]].merge(submission, on=ID_COL, how="left")  # urutan sama dengan sample

# Validasi format sebelum disimpan
assert list(submission.columns) == [ID_COL, TARGET]
assert len(submission) == len(sample)
assert submission[TARGET].notna().all()
assert set(submission[TARGET]).issubset(set(LABELS))
assert (submission[ID_COL].values == sample[ID_COL].values).all()

submission.to_csv("submission.csv", index=False)
# Simpan model + daftar kelas (model memprediksi angka; CLASSES untuk mengubahnya ke teks)
joblib.dump({"model": final_model, "classes": CLASSES}, OUT_DIR / "final_model.joblib")
print(f"Model final  : {FINAL_NAME}")
print(f"Waktu fit    : {fit_time:.2f} s  |  waktu prediksi {len(X_test)} baris: {pred_time * 1000:.1f} ms")
print("submission.csv tersimpan:", submission.shape)
print("\nDistribusi prediksi test vs distribusi train (%):")
print(pd.DataFrame({
    "pred_test_%": (submission[TARGET].value_counts(normalize=True) * 100).reindex(LABELS).round(1),
    "train_%": (pd.Series(y).value_counts(normalize=True) * 100).reindex(LABELS).round(1),
}))
submission.head()

# %%
summary = {
    "final_model": FINAL_NAME,
    "cv_scheme": f"RepeatedStratifiedKFold({N_SPLITS} folds x {N_REPEATS} repeats), seed {SEED}",
    "cv_macroF1_mean": round(float(results[FINAL_NAME]["scores"].mean()), 4),
    "cv_macroF1_std": round(float(results[FINAL_NAME]["scores"].std()), 4),
    "baseline_cv_macroF1": round(float(base_scores.mean()), 4),
    "oof_per_class_F1": {c: round(report[c]["f1-score"], 4) for c in LABELS},
    "adversarial_auc": round(float(adv_auc), 3),
    "id_only_macroF1": round(float(id_f1), 4),
    "final_fit_seconds": round(fit_time, 2),
    "versions": versions,
}


# %%
with open(OUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
print("\nSelesai. File penting: submission.csv, outputs/cv_results.csv, outputs/figures/*.png")


