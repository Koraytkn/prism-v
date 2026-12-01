import logging

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


class ClusteringSkipped(RuntimeError):
    pass


def clean_exemplars(image_indices: np.ndarray, activations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop slot 0 (the running-minimum marker), keep each image once (at its highest activation)."""
    idxs = np.asarray(image_indices).reshape(-1).astype(np.int64)[1:]
    acts = np.asarray(activations).reshape(-1).astype(np.float64)[1:]
    if idxs.size == 0:
        return idxs, acts
    order = np.argsort(-acts, kind="stable")
    idxs, acts = idxs[order], acts[order]
    _, first = np.unique(idxs, return_index=True)
    keep = np.sort(first)
    return idxs[keep], acts[keep]


def effective_k(n: int, k: int, floor_multiplier: int = 3, k_min: int = 2) -> int:
    """Lower k when a neuron has fewer than floor_multiplier * k distinct exemplars."""
    if n < floor_multiplier * k_min:
        raise ClusteringSkipped(f"only {n} distinct exemplars")
    if n >= floor_multiplier * k:
        return k
    k_eff = max(k_min, n // floor_multiplier)
    logging.warning("k lowered from %d to %d (%d exemplars)", k, k_eff, n)
    return k_eff


def kmeans(embeddings: np.ndarray, k: int, seed: int = 42, n_init: int = 20) -> dict:
    k_eff = effective_k(embeddings.shape[0], k)
    km = KMeans(n_clusters=k_eff, random_state=seed, n_init=n_init).fit(embeddings)
    labels = km.labels_.astype(np.int32)
    centroids = np.stack([embeddings[labels == c].mean(axis=0) for c in range(k_eff)]).astype(np.float32)
    return {
        "k_effective": k_eff,
        "labels": labels,
        "centroids": centroids,
        "cluster_sizes": np.bincount(labels, minlength=k_eff).tolist(),
        "silhouette": float(silhouette_score(embeddings, labels)) if k_eff < embeddings.shape[0] else None,
    }


def centroid_closest(embeddings: np.ndarray, labels: np.ndarray, centroids: np.ndarray, k_per_cluster: int) -> dict:
    """Per cluster, the rows of the k_per_cluster members closest to the centroid (Euclidean)."""
    dist = np.linalg.norm(embeddings - centroids[labels], axis=1)
    out = {}
    for c in np.unique(labels):
        rows = np.flatnonzero(labels == c)
        order = np.argsort(dist[rows], kind="stable")[:k_per_cluster]
        out[int(c)] = [(int(rows[r]), float(dist[rows[r]])) for r in order]
    return out
