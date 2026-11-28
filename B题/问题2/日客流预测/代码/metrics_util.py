"""城级误差与等权汇总。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def city_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    """pred columns: city, date, y_true_pax, y_pred_pax (and optional)."""
    rows = []
    for city, g in pred.groupby('city'):
        yt = g['y_true_pax'].to_numpy(dtype=float)
        yp = g['y_pred_pax'].to_numpy(dtype=float)
        mask = np.isfinite(yt) & np.isfinite(yp)
        if mask.sum() == 0:
            continue
        yt, yp = yt[mask], yp[mask]
        mae = float(np.mean(np.abs(yp - yt)))
        mape = float(np.mean(np.abs(yp - yt) / np.maximum(yt, 1e-3)))
        med = float(np.median(yt))
        nmae = mae / max(med, 1e-3)
        rows.append(dict(city=city, mae=mae, mape=mape, nmae=nmae, n=int(mask.sum())))
    return pd.DataFrame(rows)


def summarize_cities(city_df: pd.DataFrame) -> dict:
    if city_df.empty:
        return dict(mae=np.nan, mape=np.nan, nmae=np.nan, worst3='')
    worst = city_df.sort_values('nmae', ascending=False).head(3)['city'].tolist()
    return dict(
        mae=float(city_df['mae'].mean()),
        mape=float(city_df['mape'].mean()),
        nmae=float(city_df['nmae'].mean()),
        worst3=','.join(worst),
    )


def to_pax(log_pred: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.expm1(log_pred))
