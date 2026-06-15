# ============================================================
# Prediksi Penumpang Kapal Laut - Sulawesi Tengah 2025
# Algoritma: Regresi Linear + SVC | Sumber: BPS Sulteng 2025
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, classification_report, confusion_matrix, ConfusionMatrixDisplay

# ── Load Data ──────────────────────────────────────────────
df = pd.read_csv('dataset_penumpang_kapal_final.csv')
print(f"Dataset: {df.shape[0]} baris, {df.shape[1]} kolom\n")
print(df[['kabupaten_kota','wisatawan_nusantara','total_penumpang_laut','kategori_penumpang']].head())

# ── Fitur & Target ─────────────────────────────────────────
FITUR = ['jumlah_penduduk', 'kepadatan_penduduk_km2', 'frekuensi_pelayaran', 'wisatawan_nusantara']
X = df[FITUR]

# ── Regresi Linear ─────────────────────────────────────────
y_reg = df['total_penumpang_laut']
X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)

reg = LinearRegression().fit(X_train, y_train)
y_pred = reg.predict(X_test)

print("\n=== REGRESI LINEAR ===")
print(f"R² Score : {r2_score(y_test, y_pred):.4f}")
print(f"MAE      : {mean_absolute_error(y_test, y_pred):.2f}")
print(f"RMSE     : {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}")

# ── SVC ────────────────────────────────────────────────────
le = LabelEncoder()
y_svc = le.fit_transform(df['kategori_penumpang'])
X_train2, X_test2, y_train2, y_test2 = train_test_split(X, y_svc, test_size=0.2, random_state=42, stratify=y_svc)

scaler = StandardScaler()
svc = SVC(kernel='rbf', random_state=42).fit(scaler.fit_transform(X_train2), y_train2)
y_pred2 = svc.predict(scaler.transform(X_test2))

print("\n=== SVC ===")
print(classification_report(y_test2, y_pred2, target_names=le.classes_))

# ── Visualisasi ────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Prediksi Penumpang Kapal Laut - Sulawesi Tengah 2025', fontweight='bold')

# Heatmap korelasi
sns.heatmap(df[FITUR + ['total_penumpang_laut']].corr(), annot=True, fmt='.2f',
            cmap='coolwarm', ax=axes[0], linewidths=0.5)
axes[0].set_title('Korelasi Variabel')

# Aktual vs Prediksi (Regresi)
axes[1].scatter(y_test, y_pred, alpha=0.6, color='steelblue', edgecolors='white')
lim = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
axes[1].plot(lim, lim, 'r--')
axes[1].set_xlabel('Aktual')
axes[1].set_ylabel('Prediksi')
axes[1].set_title(f'Regresi: Aktual vs Prediksi\nR² = {r2_score(y_test, y_pred):.4f}')

# Confusion Matrix (SVC)
ConfusionMatrixDisplay(confusion_matrix(y_test2, y_pred2), display_labels=le.classes_).plot(
    ax=axes[2], cmap='Blues', colorbar=False)
axes[2].set_title('Confusion Matrix SVC')

plt.tight_layout()
plt.savefig('output_visualisasi.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Grafik disimpan: output_visualisasi.png")

# ── Prediksi Data Baru (Kota Palu - Juli) ─────────────────
baru = pd.DataFrame([{'jumlah_penduduk': 397500, 'kepadatan_penduduk_km2': 1115,
                       'frekuensi_pelayaran': 151, 'wisatawan_nusantara': 303682}])

print("\n=== PREDIKSI DATA BARU (Kota Palu - Juli) ===")
print(f"Jumlah Penumpang (Regresi) : {reg.predict(baru)[0]:,.0f} orang")
print(f"Kategori (SVC)             : {le.inverse_transform(svc.predict(scaler.transform(baru)))[0]}")