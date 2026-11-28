"""M2 尾端外推基线（Huber + B 样条趋势 + 星期 FE），与问题一同源设定。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.linalg import solve

import config

# 复用问题一基准中的设计思想（独立实现，避免改动清洗脚本）
TRAIN_RADIUS = 730


def trend_basis(x, train_mask):
    low, high = x[train_mask].min(), x[train_mask].max()
    intervals = max(2, int(np.ceil((high - low) / 90)))
    edges = np.linspace(low, high, intervals + 1)
    knots = np.r_[[low] * 3, edges, [high] * 3]
    return BSpline.design_matrix(np.clip(x, low, high), knots, 3).toarray(), low, high


def smoothness(size, strength):
    identity = np.eye(size)
    diffs = np.diff(identity, n=2, axis=0)
    return strength * (diffs.T @ diffs)


def huber_fit(matrix, y, penalty):
    level = max(float(np.median(np.abs(y))), 1e-6)
    scaled = y / level
    coefficients = solve(matrix.T @ matrix + penalty, matrix.T @ scaled, assume_a='pos')
    residual = scaled - matrix @ coefficients
    mad = np.median(np.abs(residual - np.median(residual)))
    cutoff = 1.345 * max(1.4826 * mad, 0.01)
    for _ in range(30):
        residual = scaled - matrix @ coefficients
        weights = cutoff / np.maximum(cutoff, np.abs(residual))
        weighted = matrix.T * weights
        proposal = solve(weighted @ matrix + penalty, weighted @ scaled, assume_a='pos')
        if np.max(np.abs(proposal - coefficients)) < 1e-6:
            return proposal * level
        coefficients = proposal
    return coefficients * level


def predict_city_m2(dates, y, valid, origin, horizon_end):
    """dates: DatetimeIndex aligned arrays y, valid for one city full history through horizon."""
    day = np.arange(len(dates), dtype=float)
    weekday = dates.dayofweek.to_numpy()
    week = np.eye(7)[weekday, 1:]
    origin_i = int(np.where(dates == origin)[0][0])
    end_i = int(np.where(dates == horizon_end)[0][0])
    left = max(0, origin_i - TRAIN_RADIUS)
    # train: valid & <= origin
    train = valid.copy()
    train[(np.arange(len(dates)) > origin_i)] = False
    train[:left] = False
    if train.sum() < 90:
        return None
    t = day
    trend, low, high = trend_basis(t, train)
    matrix = np.column_stack((np.ones(len(t)), week, trend))
    penalty = np.eye(matrix.shape[1]) * 1e-5
    end = 7 + trend.shape[1]
    penalty[7:end, 7:end] += smoothness(trend.shape[1], 8)
    coef = huber_fit(matrix[train], y[train], penalty)
    # 趋势在训练窗外钳制：对未来日用 clip 到 high（已在 trend_basis）
    hidden = (np.arange(len(dates)) > origin_i) & (np.arange(len(dates)) <= end_i)
    pred = np.maximum(0.0, matrix[hidden] @ coef)
    return dates[hidden], pred


def run_m2_baseline(base: pd.DataFrame, origin: pd.Timestamp, horizon_end: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for city, g in base.groupby('city'):
        g = g.sort_values('date')
        # 需要完整日历到 horizon_end
        full_idx = pd.date_range(g['date'].min(), horizon_end, freq='D')
        s = g.set_index('date')
        y = s.reindex(full_idx)['pax_final'].to_numpy(dtype=float)
        # valid: 实测标签
        if 'source' in s.columns:
            src = s.reindex(full_idx)['source']
            valid = src.eq(config.OBSERVED_SOURCE).fillna(False).to_numpy()
        else:
            valid = np.isfinite(y)
        # 用 y_pax 实测覆盖
        y_obs = s.reindex(full_idx)['y_pax'].to_numpy(dtype=float) if 'y_pax' in s.columns else y
        y_fit = np.where(np.isfinite(y_obs), y_obs, y)
        valid = valid & np.isfinite(y_fit)
        out = predict_city_m2(full_idx, y_fit, valid, origin, horizon_end)
        if out is None:
            continue
        dts, pred = out
        truth = s.reindex(dts)['y_pax'] if 'y_pax' in s.columns else np.nan
        for dt, p, yt in zip(dts, pred, truth):
            rows.append(dict(
                city=city, date=dt, y_pred_pax=float(p),
                y_pred_log=float(np.log1p(p)),
                y_pax=yt if yt == yt else np.nan,
                y=np.log1p(yt) if yt == yt else np.nan,
                is_label=bool(yt == yt),
            ))
    return pd.DataFrame(rows)
