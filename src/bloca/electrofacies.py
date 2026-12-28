"""S7 - Electrofacies par apprentissage non supervise (K-means, hierarchique)."""
from __future__ import annotations

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def _prepare(df: pd.DataFrame, feats: list[str]):
    X = SimpleImputer(strategy="median").fit_transform(df[feats])
    return StandardScaler().fit_transform(X)


def choose_k(df: pd.DataFrame, feats: list[str], k_range=range(3, 10), sample=20000, seed=42):
    """Coude (inertie) + silhouette pour choisir le nombre de groupes."""
    sub = df.sample(min(sample, len(df)), random_state=seed)
    X = _prepare(sub, feats)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_, sample_size=min(5000, len(X)),
                                                    random_state=seed)})
    return pd.DataFrame(rows)


def kmeans_electrofacies(df: pd.DataFrame, feats: list[str], k: int, seed=42) -> pd.Series:
    X = _prepare(df, feats)
    return pd.Series(KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X),
                     index=df.index, name="EF_KMEANS")


def hierarchical_electrofacies(df: pd.DataFrame, feats: list[str], k: int,
                               max_samples=15000, seed=42) -> pd.Series:
    """Ward est en O(n^2) en memoire : on sous-echantillonne puis on propage
    par le centroide le plus proche."""
    sub = df.sample(min(max_samples, len(df)), random_state=seed)
    Xs = _prepare(sub, feats)
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
    centroids = pd.DataFrame(Xs).groupby(labels).mean().values
    X = _prepare(df, feats)
    d = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return pd.Series(d.argmin(axis=1), index=df.index, name="EF_HIER")


def describe_clusters(df: pd.DataFrame, labels: pd.Series, feats: list[str]) -> pd.DataFrame:
    """Moyenne des courbes par groupe : c'est ici que le geologue nomme chaque groupe
    (ex. GR bas + densite moderee = gres propre)."""
    return df[feats].groupby(labels).mean().round(2).assign(n=labels.value_counts().sort_index())


def compare_with_supervised(labels: pd.Series, lith: pd.Series) -> dict:
    """Tableau croise et indice de Rand ajuste entre electrofacies et lithologie."""
    labels, lith = labels.reset_index(drop=True), lith.reset_index(drop=True)
    mask = lith.notna()
    return {
        "crosstab": pd.crosstab(labels[mask], lith[mask]),
        "ari": adjusted_rand_score(lith[mask], labels[mask]),
    }
