import pandas as pd
from sklearn.model_selection import train_test_split

# Ambil fitur numerik
X_final = pd.read_excel("Hasil_Preprocessing.xlsx").drop(columns=['Tahun', 'Provinsi'])

# Splitting
X_train, X_test = train_test_split(
    X_final,
    test_size=0.2,
    random_state=42
)

# Tampilkan jumlah data
print("Jumlah data training:", len(X_train))
print("Jumlah data testing:", len(X_test))

# Tampilkan isi data
print("\n=== DATA TRAINING ===")
print(X_train)

print("\n=== DATA TESTING ===")
print(X_test)

# Simpan ke Excel
X_train.to_excel("Data_Training.xlsx", index=False)
X_test.to_excel("Data_Testing.xlsx", index=False)

print("\nFile berhasil disimpan!")