"""特征扰动、留一/子集与方法对照稳健性。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from cluster_models import ari_and_agree, fit_kmeans


def perturb_consistency(
    X: np.ndarray,
    ref_labels: np.ndarray,
    k: int,
    n_runs: int = config.N_PERTURB,
    sigma: float = config.NOISE_SIGMA,
    seed: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_runs):
        noise = rng.normal(0.0, sigma, size=X.shape)
        labels = fit_kmeans(X + noise, k, random_state=seed + i + 1)
        m = ari_and_agree(ref_labels, labels)
        rows.append({'run': i + 1, 'ari': m['ari'], 'agree': m['agree']})
    return pd.DataFrame(rows)


def leave_one_out(
    X: np.ndarray,
    cols: list[str],
    ref_labels: np.ndarray,
    k: int,
) -> pd.DataFrame:
    rows = []
    for j, name in enumerate(cols):
        mask = [i for i in range(len(cols)) if i != j]
        X_sub = X[:, mask]
        labels = fit_kmeans(X_sub, k)
        m = ari_and_agree(ref_labels, labels)
        rows.append({'dropped': name, 'ari': m['ari'], 'agree': m['agree']})
    return pd.DataFrame(rows)


def subset_runs(
    X: np.ndarray,
    cols: list[str],
    ref_labels: np.ndarray,
    k: int,
) -> pd.DataFrame:
    plans = {
        '无avg_growth': [c for c in cols if c != 'avg_growth'],
        '无density': [c for c in cols if c != 'density'],
    }
    rows = []
    for name, keep in plans.items():
        if len(keep) < 2 or len(keep) == len(cols):
            rows.append({'subset': name, 'ari': np.nan, 'agree': np.nan, 'note': '子集无效或未变化'})
            continue
        idx = [cols.index(c) for c in keep]
        labels = fit_kmeans(X[:, idx], k)
        m = ari_and_agree(ref_labels, labels)
        rows.append({'subset': name, 'ari': m['ari'], 'agree': m['agree'], 'note': ','.join(keep)})
    return pd.DataFrame(rows)


def method_compare(ref_labels: np.ndarray, ward_labels: np.ndarray) -> dict:
    m = ari_and_agree(ref_labels, ward_labels)
    return {'ari': m['ari'], 'agree': m['agree'], 'ward_aligned': m['labels_aligned']}
