import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


df = pd.read_csv("segmentacao.csv")
df.head()


df = pd.get_dummies(
    df,
    columns=["region"],
    drop_first=True
)

df.head()


plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.hist(
    df["age"],
    bins=15,
    color="skyblue",
    edgecolor="black"
)
plt.title("Distribuição de Idades")
plt.xlabel("Idade")
plt.ylabel("Frequência")


plt.subplot(1, 3, 2)
plt.hist(
    df["income"],
    bins=15,
    color="orange",
    edgecolor="black"
)
plt.title("Distribuição de Renda")
plt.xlabel("Renda Anual")
plt.ylabel("Frequência")


plt.subplot(1, 3, 3)
plt.hist(
    df["spending_score"],
    bins=15,
    color="green",
    edgecolor="black"
)
plt.title("Distribuição do Índice de Gastos")
plt.xlabel("Spending Score")
plt.ylabel("Frequência")


plt.tight_layout()
plt.show()


X = df.drop(columns=["customer_id"])

X.head()


scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


pca = PCA(n_components=0.95)

X_pca = pca.fit_transform(X_scaled)

print(
    f"Número de componentes principais: {X_pca.shape[1]}"
)


inertia = []

silhouette_scores = []

cluster_range = range(2, 10)


for k in cluster_range:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_pca)

    inertia.append(
        kmeans.inertia_
    )

    silhouette_scores.append(
        silhouette_score(
            X_pca,
            kmeans.labels_
        )
    )


for k, sil_score in zip(
    cluster_range,
    silhouette_scores
):

    print(
        f"Clusters: {k}, "
        f"Silhouette Score: {sil_score:.4f}"
    )


# silhouette score

plt.figure(figsize=(10, 5))

plt.plot(
    cluster_range,
    silhouette_scores,
    marker="o",
    linestyle="--",
    color="green"
)

plt.title("Silhouette Score")

plt.xlabel("Número de Clusters")

plt.ylabel("Silhouette Score")

plt.show()


# método do cotovelo

plt.figure(figsize=(10, 5))

plt.plot(
    cluster_range,
    inertia,
    marker="o",
    linestyle="--"
)

plt.title("Método do Cotovelo")

plt.xlabel("Número de Clusters")

plt.ylabel("Inércia")

plt.show()


k = 4

kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X_pca)

df.head(10)


plt.figure(figsize=(10, 6))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=df["cluster"],
    cmap="viridis",
    alpha=0.7,
    edgecolors="black"
)

plt.title("Segmentação de Clientes")

plt.xlabel("Componente Principal 1")

plt.ylabel("Componente Principal 2")

plt.colorbar(
    label="Cluster"
)

plt.show()