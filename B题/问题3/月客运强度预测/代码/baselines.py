"""季节基线：同月均值 / 季节指数×近期水平。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def seasonal_month_mean(hist: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """各城同月历史均值（至少 1 个观测）。"""
    h = hist.dropna(subset=['rho']).copy()
    means = h.groupby(['city', 'month'])['rho'].mean()
    global_m = h.groupby('month')['rho'].mean()
    rows = []
    for t in targets:
        p = pd.Period(t, freq='M')
        for city in sorted(h['city'].unique()):
            val = means.get((city, p.month), np.nan)
            if pd.isna(val):
                val = float(global_m.get(p.month, h['rho'].mean()))
            rows.append(dict(city=city, target_ym=t, rho_pred=float(val), model='seasonal_mean'))
    return pd.DataFrame(rows)


def seasonal_index_level(hist: pd.DataFrame, targets: list[str], level_months: int = 6) -> pd.DataFrame:
    """
    近期水平 × 月度季节指数。
    季节指数 = 同月均值 / 全年均值；水平 = 最近 level_months 均值。
    """
    h = hist.dropna(subset=['rho']).sort_values('period')
    rows = []
    for city, g in h.groupby('city'):
        g = g.copy()
        month_mean = g.groupby('month')['rho'].mean()
        overall = g['rho'].mean()
        if overall <= 0 or not np.isfinite(overall):
            idx = {m: 1.0 for m in range(1, 13)}
        else:
            idx = {m: float(month_mean.get(m, overall) / overall) for m in range(1, 13)}
        level = float(g.tail(level_months)['rho'].mean())
        if not np.isfinite(level):
            level = float(overall)
        for t in targets:
            p = pd.Period(t, freq='M')
            pred = level * idx.get(p.month, 1.0)
            rows.append(dict(city=city, target_ym=t, rho_pred=pred, model='seasonal_index'))
    return pd.DataFrame(rows)


def yoy_persist(hist: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """去年同月 × 近 3 月同比均值（若无同比则退回季节均值）。"""
    h = hist.dropna(subset=['rho']).copy()
    h['period'] = pd.PeriodIndex(h['period'])
    lookup = h.set_index(['city', 'period'])['rho']
    seas = seasonal_month_mean(hist, targets).set_index(['city', 'target_ym'])['rho_pred']
    rows = []
    for city, g in h.groupby('city'):
        g = g.sort_values('period')
        yoy = g['rho'] / g['rho'].shift(12)
        recent_yoy = yoy.tail(3).replace([np.inf, -np.inf], np.nan).dropna()
        factor = float(recent_yoy.mean()) if len(recent_yoy) else 1.0
        if not np.isfinite(factor) or factor <= 0:
            factor = 1.0
        for t in targets:
            p = pd.Period(t, freq='M')
            last_year = lookup.get((city, p - 12), np.nan)
            if pd.isna(last_year):
                pred = float(seas.get((city, t), np.nan))
            else:
                pred = float(last_year) * factor
            rows.append(dict(city=city, target_ym=t, rho_pred=pred, model='yoy_persist'))
    return pd.DataFrame(rows)
