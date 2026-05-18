import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# =====================================
# 1. BACA DATA PREPROCESSING
# =====================================
df = pd.read_excel(
    "Hasil_Preprocessing.xlsx"
)

# Ambil fitur
X = df.drop(
    columns=['Tahun', 'Provinsi']
)


# =====================================
# 2. SPLITTING DATA
# =====================================
X_train, X_test = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)

print("=== SPLITTING DATA ===")
print("Training:", len(X_train))
print("Testing :", len(X_test))


# =====================================
# 3. TRAIN MODEL K-MEANS
# =====================================
kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

# Training
train_labels = kmeans.fit_predict(
    X_train
)

# Score training
train_score = silhouette_score(
    X_train,
    train_labels
)


# =====================================
# 4. VALIDASI DATA TESTING
# =====================================
# Prediksi cluster testing
test_labels = kmeans.predict(
    X_test
)

# Score testing
test_score = silhouette_score(
    X_test,
    test_labels
)


# =====================================
# 5. HASIL VALIDASI
# =====================================
print("\n=== HASIL VALIDASI MODEL ===")

print(
    "Silhouette Score Training:",
    round(train_score, 4)
)

print(
    "Silhouette Score Testing :",
    round(test_score, 4)
)


# =====================================
# 6. INTERPRETASI
# =====================================
selisih = abs(
    train_score - test_score
)

print(
    "Selisih score:",
    round(selisih, 4)
)

if selisih < 0.1:
    
    print(
        "\nModel stabil pada data testing."
    )

else:
    
    print(
        "\nModel kurang stabil pada data testing."
    )