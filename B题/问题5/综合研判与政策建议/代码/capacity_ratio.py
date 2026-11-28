"""方案 B：预测 / 近窗同星期实测均值。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from load_upstream import load_daily_panel, load_q2_forecast, load_select_metrics


def _dow_baseline(panel: pd.DataFrame, asof: pd.Timestamp, weeks: int) -> pd.DataFrame:
    """asof 之前 weeks 周内、有实测的同星期均值。"""
    start = asof - pd.Timedelta(days=7 * weeks)
    hist = panel[(panel['date'] >= start) & (panel['date'] < asof)].copy()
    hist = hist.dropna(subset=['pax_raw'])
    hist = hist[hist['pax_raw'] > 0]
    hist['dow'] = hist['date'].dt.dayofweek
    g = (
        hist.groupby(['city', 'dow'], as_index=False)
        .agg(base_pax=('pax_raw', 'mean'), n_base=('pax_raw', 'size'))
    )
    return g


def _tier(r: float, mape: float) -> str:
    if not np.isfinite(r):
        return '数据不足'
    dev = abs(r - 1.0)
    if dev <= mape:
        return '维持A档'
    if dev < config.BAND2:
        return '±1档'
    return '±2档'


def build_capacity_ratio() -> pd.DataFrame:
    metrics = load_select_metrics()
    mape = metrics['daily_mape']
    asof = pd.Timestamp(config.FORECAST_START)

    panel = load_daily_panel()
    base = _dow_baseline(panel, asof, config.BASELINE_WEEKS)

    pred = load_q2_forecast().copy()
    pred['dow'] = pred['date'].dt.dayofweek
    pred['dow_name'] = pred['date'].dt.day_name()
    # 中文星期
    cn = {0: '周一', 1: '周二', 2: '周三', 3: '周四', 4: '周五', 5: '周六', 6: '周日'}
    pred['星期'] = pred['dow'].map(cn)

    m = pred.merge(base, on=['city', 'dow'], how='left')
    m['r'] = m['y_pred_pax'] / m['base_pax']
    m['触发'] = m['r'].map(lambda x: _tier(float(x), mape))
    m['建议倍率'] = np.where(
        m['触发'] == '维持A档',
        1.0,
        np.where(m['触发'] == '±1档', m['r'].clip(0.7, 1.3), m['r'].clip(0.6, 1.4)),
    )
    # 实际执行倍率：A 的星期档需看板侧合并；这里输出 B 相对常态的 r
    out = m[
        [
            'city',
            'date',
            '星期',
            'y_pred_pax',
            'base_pax',
            'n_base',
            'r',
            '触发',
            '建议倍率',
        ]
    ].copy()
    out['mape阈值'] = mape
    out['基准窗口周'] = config.BASELINE_WEEKS
    out['y_pred_pax'] = out['y_pred_pax'].round(2)
    out['base_pax'] = out['base_pax'].round(2)
    out['r'] = out['r'].round(4)
    out['建议倍率'] = out['建议倍率'].round(4)
    return out.sort_values(['city', 'date']).reset_index(drop=True)


def summarize_ratio(ratio: pd.DataFrame) -> pd.DataFrame:
    """按城汇总触发分布与 r 分位。"""
    if ratio.empty:
        return ratio
    g = ratio.groupby('city', as_index=False).agg(
        日数=('r', 'size'),
        r中位=('r', 'median'),
        r均值=('r', 'mean'),
        维持A档=('触发', lambda s: int((s == '维持A档').sum())),
        加一档=('触发', lambda s: int((s == '±1档').sum())),
        加二档=('触发', lambda s: int((s == '±2档').sum())),
        数据不足=('触发', lambda s: int((s == '数据不足').sum())),
    )
    for c in ['r中位', 'r均值']:
        g[c] = g[c].round(4)
    return g.sort_values('r中位', ascending=False).reset_index(drop=True)
