import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

# ─────────────────────────────────────────────
# 1. Wczytanie i wstępne czyszczenie danych
# ─────────────────────────────────────────────
FILE = r"d:\ProjektyPython\UczeniemaszZad1\Online Retail 2.xlsx"

print("Wczytywanie danych...")
df = pd.read_excel(FILE, sheet_name="Online Retail")
print(f"  Wiersze surowe:          {len(df):>7}")

# Usunięcie wierszy bez CustomerID
df = df.dropna(subset=['CustomerID'])
print(f"  Po usunięciu braku CID:  {len(df):>7}")

# Usunięcie zwrotów (Quantity <= 0) i błędnych cen
df = df[df['Quantity'] > 0]
df = df[df['UnitPrice'] > 0]
print(f"  Po filtracji Qty/Price:  {len(df):>7}")

# Usunięcie duplikatów
df = df.drop_duplicates()
print(f"  Po usunięciu duplikatów: {len(df):>7}")

# Kolumna wartości pozycji
df['LineTotal'] = df['Quantity'] * df['UnitPrice']

# ─────────────────────────────────────────────
# 2. Inżynieria cech na poziomie klienta (RFM+)
# ─────────────────────────────────────────────
max_date = df['InvoiceDate'].max()

customer_df = df.groupby('CustomerID').agg(
    recency_days      = ('InvoiceDate',  lambda x: (max_date - x.max()).days),
    n_transactions    = ('InvoiceNo',    'nunique'),
    total_revenue     = ('LineTotal',    'sum'),
    avg_order_value   = ('LineTotal',    'mean'),
    n_unique_products = ('StockCode',    'nunique'),
    avg_quantity      = ('Quantity',     'mean'),
).reset_index()

print(f"\nUnikalnych klientów: {len(customer_df)}")
print(customer_df.describe().round(2))

features = ['recency_days', 'n_transactions', 'total_revenue',
            'avg_order_value', 'n_unique_products', 'avg_quantity']
X_raw = customer_df[features].copy()

# ─────────────────────────────────────────────
# 3. Wykrywanie i usuwanie wartości odstających
# ─────────────────────────────────────────────
z = np.abs(zscore(X_raw))
mask_clean = (z < 3).all(axis=1)
X_clean = X_raw[mask_clean].copy()
cust_clean = customer_df[mask_clean].copy()
print(f"\nUsunięto outlierów (|z|>3): {(~mask_clean).sum()} "
      f"({(~mask_clean).mean()*100:.1f}%)")
print(f"Klientów po czyszczeniu: {len(X_clean)}")

# Boxplot przed / po
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
X_raw.boxplot(ax=axes[0])
axes[0].set_title("Boxplot cech – przed usunięciem outlierów")
axes[0].tick_params(axis='x', rotation=30)
X_clean.boxplot(ax=axes[1])
axes[1].set_title("Boxplot cech – po usunięciu outlierów")
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(r"d:\ProjektyPython\UczeniemaszZad1\lab5_boxplots.png", dpi=120)
plt.close()

# ─────────────────────────────────────────────
# 4. Skalowanie i redukcja PCA (2D do wizualizacji)
# ─────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_clean)

pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"\nPCA – wyjaśniona wariancja PC1+PC2: "
      f"{pca.explained_variance_ratio_.sum()*100:.1f}%")

# ─────────────────────────────────────────────
# 5. K-Means – metoda łokcia (dobór k)
# ─────────────────────────────────────────────
k_range = range(2, 11)
inertias, sil_scores = [], []
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(list(k_range), inertias, marker='o', color='steelblue')
axes[0].set_title("Metoda łokcia – K-Means")
axes[0].set_xlabel("Liczba klastrów k")
axes[0].set_ylabel("Inercja (WCSS)")
axes[0].grid(True)

axes[1].plot(list(k_range), sil_scores, marker='s', color='darkorange')
axes[1].set_title("Silhouette Score vs k")
axes[1].set_xlabel("Liczba klastrów k")
axes[1].set_ylabel("Silhouette Score")
axes[1].grid(True)
plt.tight_layout()
plt.savefig(r"d:\ProjektyPython\UczeniemaszZad1\lab5_elbow.png", dpi=120)
plt.close()

best_k = int(np.array(list(k_range))[np.argmax(sil_scores)])
print(f"\nOptymalne k (najwyższy Silhouette): {best_k}")

# ─────────────────────────────────────────────
# 6. K-Means z optymalnym k
# ─────────────────────────────────────────────
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_scaled)

# ─────────────────────────────────────────────
# 7. DBSCAN – wykres k-distances (dobór eps)
# ─────────────────────────────────────────────
min_samples = 5
nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X_scaled)
distances, _ = nbrs.kneighbors(X_scaled)
k_dist = np.sort(distances[:, -1])

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(k_dist, color='purple')
ax.set_title(f"k-distance graph (DBSCAN, k={min_samples})")
ax.set_xlabel("Punkty posortowane wg odległości")
ax.set_ylabel(f"Odległość do {min_samples}-tego sąsiada")
ax.grid(True)
plt.tight_layout()
plt.savefig(r"d:\ProjektyPython\UczeniemaszZad1\lab5_kdist.png", dpi=120)
plt.close()

# Dobieramy eps jako ~90. percentyl odległości (empirycznie)
eps_val = float(np.percentile(k_dist, 90))
print(f"\nDBSCAN – eps (90. percentyl k-dist): {eps_val:.3f}")
dbscan = DBSCAN(eps=eps_val, min_samples=min_samples)
labels_dbscan = dbscan.fit_predict(X_scaled)
n_noise = (labels_dbscan == -1).sum()
n_clusters_dbscan = len(set(labels_dbscan)) - (1 if -1 in labels_dbscan else 0)
print(f"DBSCAN – klastrów: {n_clusters_dbscan}, szum: {n_noise} pkt")

# ─────────────────────────────────────────────
# 8. Agglomerative Clustering (Ward)
# ─────────────────────────────────────────────
agg = AgglomerativeClustering(n_clusters=best_k, linkage='ward')
labels_agg = agg.fit_predict(X_scaled)

# ─────────────────────────────────────────────
# 9. Gaussian Mixture Model
# ─────────────────────────────────────────────
gmm = GaussianMixture(n_components=best_k, random_state=42)
labels_gmm = gmm.fit_predict(X_scaled)

# ─────────────────────────────────────────────
# 10. Ewaluacja metrykami wewnętrznymi
# ─────────────────────────────────────────────
def evaluate_clustering(X, labels, name):
    # Silhouette i inne wymagają >= 2 klastrów i braku jednoelementowych
    unique = set(labels) - {-1}
    if len(unique) < 2:
        print(f"  {name:<28} – zbyt mało klastrów do ewaluacji")
        return {"Silhouette": None, "CH": None, "DB": None}
    # Dla DBSCAN – pomijamy szum przy metrykach
    mask = labels != -1
    Xm, lm = X[mask], labels[mask]
    sil = silhouette_score(Xm, lm)
    ch  = calinski_harabasz_score(Xm, lm)
    db  = davies_bouldin_score(Xm, lm)
    print(f"  {name:<28}  Sil={sil:.4f}  CH={ch:>8.1f}  DB={db:.4f}")
    return {"Silhouette": sil, "CH": ch, "DB": db}

print("\n======================================")
print("  EWALUACJA KLASTERYZACJI")
print("  (Silhouette↑  CH↑  DB↓)")
print("======================================")
res_km  = evaluate_clustering(X_scaled, labels_kmeans,  f"K-Means (k={best_k})")
res_db  = evaluate_clustering(X_scaled, labels_dbscan,  f"DBSCAN (eps={eps_val:.2f})")
res_agg = evaluate_clustering(X_scaled, labels_agg,     f"Agglomerative (k={best_k})")
res_gmm = evaluate_clustering(X_scaled, labels_gmm,     f"GMM (k={best_k})")

# ─────────────────────────────────────────────
# 11. Wizualizacja w przestrzeni PCA
# ─────────────────────────────────────────────
all_labels = {
    f"K-Means (k={best_k})":       labels_kmeans,
    f"DBSCAN":                      labels_dbscan,
    f"Agglomerative (k={best_k})": labels_agg,
    f"GMM (k={best_k})":           labels_gmm,
}
cmaps = ['viridis', 'plasma', 'Set1', 'tab10']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Klasteryzacja w przestrzeni PCA (2D)", fontsize=14, fontweight='bold')
for ax, (title, lbl), cmap in zip(axes.flat, all_labels.items(), cmaps):
    sc = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=lbl, cmap=cmap,
                    s=10, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    plt.colorbar(sc, ax=ax)
plt.tight_layout()
plt.savefig(r"d:\ProjektyPython\UczeniemaszZad1\lab5_clustering_pca.png", dpi=120)
plt.close()

# ─────────────────────────────────────────────
# 12. Interpretacja klastrów K-Means
# ─────────────────────────────────────────────
cust_clean = cust_clean.copy()
cust_clean['cluster_kmeans'] = labels_kmeans

cluster_profile = cust_clean.groupby('cluster_kmeans')[features].mean().round(2)
print("\n======================================")
print(f"  PROFIL KLASTRÓW – K-Means (k={best_k})")
print("======================================")
print(cluster_profile.to_string())

# Heatmapa profilu klastrów (znormalizowana)
profile_norm = (cluster_profile - cluster_profile.min()) / \
               (cluster_profile.max() - cluster_profile.min())
fig, ax = plt.subplots(figsize=(10, 4))
sns.heatmap(profile_norm.T, annot=cluster_profile.T.values,
            fmt='.0f', cmap='YlOrRd', ax=ax, linewidths=0.5)
ax.set_title(f"Profil klastrów K-Means (k={best_k}) – wartości średnie")
ax.set_xlabel("Klaster")
plt.tight_layout()
plt.savefig(r"d:\ProjektyPython\UczeniemaszZad1\lab5_cluster_profile.png", dpi=120)
plt.close()

# ─────────────────────────────────────────────
# 13. Wnioski
# ─────────────────────────────────────────────
print("\n======================================")
print("  WNIOSKI")
print("======================================")
print(f"  Zbiór: Online Retail ({len(cust_clean)} klientów po czyszczeniu)")
print(f"  Cechy: {features}")
print(f"  Opt. k (Silhouette): {best_k}")
print()
for i, row in cluster_profile.iterrows():
    rev  = row['total_revenue']
    rec  = row['recency_days']
    ntx  = row['n_transactions']
    desc = ("VIP – wysoka wartość, częste zakupy"     if rev > cluster_profile['total_revenue'].median() and ntx > cluster_profile['n_transactions'].median()
       else "Nieaktywni – dawno kupowali, mało"       if rec > cluster_profile['recency_days'].median()
       else "Okazjonalni – niska wartość, rzadko")
    print(f"  Klaster {i}: {desc}  "
          f"(avg_revenue={rev:.0f}, recency={rec:.0f}d, n_tx={ntx:.0f})")
