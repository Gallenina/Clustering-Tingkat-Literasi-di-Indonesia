import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

# =========================
# 1. Membaca dataset
# =========================
df = pd.read_excel("Dataset_Literasi.xlsx")
df.columns = df.columns.str.strip()

# =========================
# 2. Menentukan fitur
# =========================
fitur = [
    'Jumlah Perpustakaan Umum Terakreditasi-total',
    'Jumlah Sekolah SMP (Negeri+Swasta)',
    'Buta huruf 10 tahun ke atas Laki-laki + Perempuan'
]

X = df[fitur]

# =========================
# 3. Visualisasi sebelum preprocessing
# =========================

# Histogram
X.hist(figsize=(10,5))
plt.suptitle("Distribusi Data Sebelum Standardisasi")
plt.show()

# Boxplot
plt.figure(figsize=(10,5))
plt.boxplot([X[col] for col in X.columns], labels=X.columns)
plt.title("Boxplot Data Sebelum Standardisasi")
plt.xticks(rotation=15)
plt.show()

# =========================
# 4. Standardisasi
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_scaled_df = pd.DataFrame(
    X_scaled,
    columns=fitur
)

# =========================
# 5. Visualisasi setelah preprocessing
# =========================

X_scaled_df.hist(figsize=(10,5))
plt.suptitle("Distribusi Data Setelah Standardisasi")
plt.show()

# =========================
# 6. Simpan hasil
# =========================
hasil = pd.concat(
    [df[['Tahun', 'Provinsi']], X_scaled_df],
    axis=1
)

hasil.to_excel("Hasil_Preprocessing.xlsx", index=False)

print("Preprocessing selesai")
