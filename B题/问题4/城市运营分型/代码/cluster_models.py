"""K-means++ / Ward 扫描、标签对齐与一致性。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

import config


def _metrics(X: np.ndarray, labels: np.ndarray) -> dict:
    n_labels = len(set(labels))
    if n_labels < 2 or n_labels >= len(labels):
        return dict(silhouette=np.nan, sse=np.nan, ch=np.nan, db=np.nan)
    # SSE：类内平方和
    sse = 0.0
    for k in set(labels):
        pts = X[labels == k]
        center = pts.mean(axis=0)
        sse += float(((pts - center) ** 2).sum())
    return dict(
        silhouette=float(silhouette_score(X, labels)),
        sse=sse,
        ch=float(calinski_harabasz_score(X, labels)),
        db=float(davies_bouldin_score(X, labels)),
    )


def fit_kmeans(X: np.ndarray, k: int, random_state: int = config.RANDOM_STATE) -> np.ndarray:
    km = KMeans(n_clusters=k, init='k-means++', n_init=20, random_state=random_state)
    return km.fit_predict(X)


def fit_ward(X: np.ndarray, k: int, Z=None) -> tuple[np.ndarray, np.ndarray]:
    if Z is None:
        Z = linkage(X, method='ward')
    labels = fcluster(Z, t=k, criterion='maxclust') - 1  # 0-based
    return labels, Z


def scan_kmeans(X: np.ndarray, k_range=None) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    k_range = k_range or config.K_RANGE
    rows = []
    labels_map: dict[int, np.ndarray] = {}
    for k in k_range:
        labels = fit_kmeans(X, k)
        m = _metrics(X, labels)
        rows.append({'model': 'kmeans++', 'k': k, **m})
        labels_map[k] = labels
    return pd.DataFrame(rows), labels_map


def scan_ward(X: np.ndarray, k_range=None) -> tuple[pd.DataFrame, dict[int, np.ndarray], np.ndarray]:
    k_range = k_range or config.K_RANGE
    Z = linkage(X, method='ward')
    rows = []
    labels_map: dict[int, np.ndarray] = {}
    for k in k_range:
        labels, _ = fit_ward(X, k, Z=Z)
        m = _metrics(X, labels)
        rows.append({'model': 'ward', 'k': k, **m})
        labels_map[k] = labels
    return pd.DataFrame(rows), labels_map, Z


def align_labels(ref: np.ndarray, other: np.ndarray) -> np.ndarray:
    """匈牙利算法将 other 标签对齐到 ref。"""
    ref = np.asarray(ref)
    other = np.asarray(other)
    n_ref = int(ref.max()) + 1
    n_other = int(other.max()) + 1
    n = max(n_ref, n_other)
    cost = np.zeros((n, n), dtype=float)
    for i in range(n_ref):
        for j in range(n_other):
            cost[i, j] = -np.sum((ref == i) & (other == j))
    r_ind, c_ind = linear_sum_assignment(cost)
    mapping = {c: r for r, c in zip(r_ind, c_ind)}
    return np.array([mapping.get(int(x), int(x)) for x in other], dtype=int)


def ari_and_agree(a: np.ndarray, b: np.ndarray) -> dict:
    b_aligned = align_labels(a, b)
    agree = float(np.mean(a == b_aligned))
    return {
        'ari': float(adjusted_rand_score(a, b)),
        'agree': agree,
        'labels_aligned': b_aligned,
    }
