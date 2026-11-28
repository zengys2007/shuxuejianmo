"""Z-score 标准化与相关性去冗余。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def correlation_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].corr(method='pearson')


def drop_redundant(
    corr: pd.DataFrame,
    cols: list[str],
    threshold: float = config.CORR_THRESHOLD,
) -> tuple[list[str], list[dict]]:
    """|r|>=threshold 时按 KEEP_PRIORITY 保留优先级更高者。"""
    kept = list(cols)
    notes: list[dict] = []
    priority = {c: i for i, c in enumerate(config.KEEP_PRIORITY)}

    changed = True
    while changed:
        changed = False
        sub = corr.loc[kept, kept]
        for i, a in enumerate(kept):
            for b in kept[i + 1:]:
                r = float(sub.loc[a, b])
                if abs(r) >= threshold:
                    # 优先保留 priority 更小（更靠前）的
                    drop = b if priority.get(a, 99) <= priority.get(b, 99) else a
                    keep = a if drop == b else b
                    notes.append({
                        'pair': f'{a}|{b}',
                        'r': r,
                        'dropped': drop,
                        'kept': keep,
                        'reason': f'|r|={abs(r):.3f}>={threshold}，保留优先列 {keep}',
                    })
                    kept.remove(drop)
                    changed = True
                    break
            if changed:
                break
    return kept, notes


def zscore_fit_transform(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, pd.Series, pd.Series]:
    mu = df[cols].mean()
    sigma = df[cols].std(ddof=0).replace(0, 1.0)
    X = ((df[cols] - mu) / sigma).to_numpy(dtype=float)
    return X, mu, sigma


def prepare_matrix(raw: pd.DataFrame) -> dict:
    cols = [c for c in config.FEATURE_COLS if c in raw.columns]
    corr = correlation_matrix(raw, cols)
    kept_cols, notes = drop_redundant(corr, cols)
    X, mu, sigma = zscore_fit_transform(raw, kept_cols)
    return {
        'kept_cols': kept_cols,
        'corr': corr,
        'redundancy_notes': notes,
        'X': X,
        'mu': mu,
        'sigma': sigma,
        'cities': raw['city'].tolist(),
    }


if __name__ == '__main__':
    from load_features import load_city_features

    raw, _ = load_city_features()
    prep = prepare_matrix(raw)
    print('kept_cols', prep['kept_cols'])
    print('notes', prep['redundancy_notes'])
    print('X', prep['X'].shape)
