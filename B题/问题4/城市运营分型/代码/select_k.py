"""按设计定 K：Silhouette 为主，冲突时偏好 {3,4,5}。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config


def select_k(metrics_df: pd.DataFrame) -> dict:
    """metrics_df 需含 model='kmeans++' 的 k, silhouette, ch, db, sse。"""
    km = metrics_df[metrics_df['model'] == 'kmeans++'].copy()
    if km.empty:
        raise ValueError('无 kmeans++ 指标')

    best_sil_k = int(km.loc[km['silhouette'].idxmax(), 'k'])
    best_ch_k = int(km.loc[km['ch'].idxmax(), 'k'])
    best_db_k = int(km.loc[km['db'].idxmin(), 'k'])

    # SSE 肘部：相邻二阶差分最大处（简易）
    km_sorted = km.sort_values('k')
    sse = km_sorted['sse'].to_numpy(dtype=float)
    ks = km_sorted['k'].to_numpy(dtype=int)
    elbow_k = int(ks[0])
    if len(sse) >= 3:
        d1 = np.diff(sse)
        d2 = np.diff(d1)
        # 惯性下降变缓：二阶差分最大（最不那么负）的点对应 k=ks[i+1]
        elbow_k = int(ks[1 + int(np.argmax(d2))])

    preferred = [k for k in sorted(config.PREFERRED_K) if k in set(ks)]
    conflict = len({best_sil_k, best_ch_k, best_db_k}) > 1

    if not conflict:
        chosen = best_sil_k
        rule = 'Silhouette/CH/DB 一致，取 Silhouette 最优'
    else:
        # 在 {3,4,5} 中取 Silhouette 最高；若无则退回全局 Silhouette
        sub = km[km['k'].isin(preferred)]
        if len(sub):
            chosen = int(sub.loc[sub['silhouette'].idxmax(), 'k'])
            rule = (
                f'指标冲突(sil={best_sil_k},ch={best_ch_k},db={best_db_k})，'
                f'在 {{{",".join(map(str, preferred))}}} 内取 Silhouette 最优'
            )
        else:
            chosen = best_sil_k
            rule = '指标冲突且无偏好 K，退回全局 Silhouette 最优'

    return {
        'k': chosen,
        'rule': rule,
        'best_silhouette_k': best_sil_k,
        'best_ch_k': best_ch_k,
        'best_db_k': best_db_k,
        'elbow_sse_k': elbow_k,
        'conflict': conflict,
    }


def save_k_record(record: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
