import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# =====================================
# 1. BACA HASIL PREPROCESSING
# =====================================
df = pd.read_excel("Hasil_Preprocessing.xlsx")

print("=== DATA PREPROCESSING ===")
print(df.head())


# =====================================
# 2. PISAHKAN METADATA DAN FITUR
# =====================================
metadata = df[['Tahun', 'Provinsi']]

X = df.drop(
    columns=['Tahun', 'Provinsi']
)


# =====================================
# 3. ELBOW METHOD
# =====================================
wcss = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42
    )

    kmeans.fit(X)

    wcss.append(
        kmeans.inertia_
    )

plt.figure(figsize=(8,6))

plt.plot(
    range(1,11),
    wcss,
    marker='o'
)

plt.title("Elbow Method")
plt.xlabel("Jumlah Cluster (K)")
plt.ylabel("WCSS")
plt.grid()

plt.show()


# =====================================
# 4. SPLITTING DATA
# =====================================
X_train, X_test, meta_train, meta_test = train_test_split(
    X,
    metadata,
    test_size=0.2,
    random_state=42
)

print("\n=== SPLITTING DATA ===")
print("Jumlah data training:", len(X_train))
print("Jumlah data testing :", len(X_test))


# =====================================
# 5. MODEL K-MEANS
# =====================================
kmeans = KMeans(
    n_clusters=3,
    random_state=42
)

kmeans.fit(X_train)

kmeans_labels = kmeans.labels_

hasil_kmeans = pd.concat(
    [
        meta_train.reset_index(drop=True),
        X_train.reset_index(drop=True)
    ],
    axis=1
)

hasil_kmeans[
    'Cluster_KMeans'
] = kmeans_labels


# Label K-Means
mapping_kmeans = {
    0: 'Rendah',
    1: 'Sedang',
    2: 'Tinggi'
}

hasil_kmeans[
    'Kategori_Literasi'
] = hasil_kmeans[
    'Cluster_KMeans'
].map(mapping_kmeans)

# Simpan
hasil_kmeans.to_excel(
    "Hasil_KMeans_Provinsi.xlsx",
    index=False
)

print("\n=== HASIL K-MEANS ===")
print(
    hasil_kmeans[
        ['Tahun', 'Provinsi',
         'Cluster_KMeans',
         'Kategori_Literasi']
    ]
)


# =====================================
# 6. MODEL HIERARCHICAL
# =====================================
hierarchical = AgglomerativeClustering(
    n_clusters=3
)

hierarchical_labels = hierarchical.fit_predict(
    X_train
)

hasil_hierarchical = pd.concat(
    [
        meta_train.reset_index(drop=True),
        X_train.reset_index(drop=True)
    ],
    axis=1
)

hasil_hierarchical[
    'Cluster_Hierarchical'
] = hierarchical_labels


# Label Hierarchical
mapping_hierarchical = {
    0: 'Tinggi',
    1: 'Sedang',
    2: 'Rendah'
}

hasil_hierarchical[
    'Kategori_Literasi'
] = hasil_hierarchical[
    'Cluster_Hierarchical'
].map(mapping_hierarchical)

# Simpan
hasil_hierarchical.to_excel(
    "Hasil_Hierarchical_Provinsi.xlsx",
    index=False
)

print("\n=== HASIL HIERARCHICAL ===")
print(
    hasil_hierarchical[
        ['Tahun', 'Provinsi',
         'Cluster_Hierarchical',
         'Kategori_Literasi']
    ]
)


# =====================================
# 7. VISUALISASI K-MEANS
# =====================================
plt.figure(figsize=(8,6))

for cluster in sorted(
    hasil_kmeans[
        'Cluster_KMeans'
    ].unique()
):

    data_cluster = hasil_kmeans[
        hasil_kmeans[
            'Cluster_KMeans'
        ] == cluster
    ]

    plt.scatter(
        data_cluster[
            'Jumlah Perpustakaan Umum Terakreditasi-total'
        ],
        data_cluster[
            'Jumlah Sekolah SMP (Negeri+Swasta)'
        ],
        label=f'Cluster {cluster}'
    )

plt.title("Clustering K-Means")
plt.xlabel("Jumlah Perpustakaan")
plt.ylabel("Jumlah SMP")
plt.legend()
plt.grid()

plt.show()


# =====================================
# 8. VISUALISASI HIERARCHICAL
# =====================================
plt.figure(figsize=(8,6))

for cluster in sorted(
    hasil_hierarchical[
        'Cluster_Hierarchical'
    ].unique()
):

    data_cluster = hasil_hierarchical[
        hasil_hierarchical[
            'Cluster_Hierarchical'
        ] == cluster
    ]

    plt.scatter(
        data_cluster[
            'Jumlah Perpustakaan Umum Terakreditasi-total'
        ],
        data_cluster[
            'Jumlah Sekolah SMP (Negeri+Swasta)'
        ],
        label=f'Cluster {cluster}'
    )

plt.title("Clustering Hierarchical")
plt.xlabel("Jumlah Perpustakaan")
plt.ylabel("Jumlah SMP")
plt.legend()
plt.grid()

plt.show()


# =====================================
# 9. DENDROGRAM
# =====================================
linked = linkage(
    X_train,
    method='ward'
)

plt.figure(figsize=(12,6))

dendrogram(
    linked
)

plt.title("Dendrogram Hierarchical")
plt.xlabel("Data")
plt.ylabel("Jarak")

plt.show()


print("\n=== MODEL DEVELOPMENT SELESAI ===")