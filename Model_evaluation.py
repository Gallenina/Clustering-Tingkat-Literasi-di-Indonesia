import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# =====================================
# 1. BACA DATA HASIL PREPROCESSING
# =====================================
df = pd.read_excel("Hasil_Preprocessing.xlsx")

# Ambil fitur (hapus metadata)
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
# 3. EVALUASI K-MEANS
# =====================================
kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

kmeans_labels = kmeans.fit_predict(
    X_train
)

silhouette_kmeans = silhouette_score(
    X_train,
    kmeans_labels
)


# =====================================
# 4. EVALUASI HIERARCHICAL
# =====================================
hierarchical = AgglomerativeClustering(
    n_clusters=3
)

hierarchical_labels = hierarchical.fit_predict(
    X_train
)

silhouette_hierarchical = silhouette_score(
    X_train,
    hierarchical_labels
)


# =====================================
# 5. HASIL EVALUASI
# =====================================
print("\n=== HASIL MODEL EVALUATION ===")

print(
    "Silhouette Score K-Means:",
    round(silhouette_kmeans, 4)
)

print(
    "Silhouette Score Hierarchical:",
    round(silhouette_hierarchical, 4)
)


# =====================================
# 6. KESIMPULAN
# =====================================
if silhouette_kmeans > silhouette_hierarchical:
    
    print(
        "\nAlgoritma terbaik: K-Means"
    )

elif silhouette_hierarchical > silhouette_kmeans:
    
    print(
        "\nAlgoritma terbaik: Hierarchical Clustering"
    )

else:
    
    print(
        "\nKedua algoritma memiliki performa yang setara"
    )