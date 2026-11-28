"""月度特征：季节、春节月、滞后、滚动、外生规模（对齐问题二直接/递归）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from load_panel import build_panel, period_str


SPRING_MONTHS = {
    (2019, 2), (2020, 1), (2021, 2), (2022, 1), (2023, 1),
    (2024, 2), (2025, 1), (2026, 2), (2027, 2),
}

# 直接多步含 horizon；递归一步预测不含 horizon
FEATURE_COLS_DIRECT = [
    'city_id', 'month', 'sin_m', 'cos_m', 'is_spring', 'horizon',
    'n_lines', 'log_mileage', 'age_years', 'log_pop', 'log_density',
    'lag1', 'lag2', 'lag3', 'lag6', 'lag12',
    'roll3', 'roll6', 'roll12', 'yoy', 'mom',
]

FEATURE_COLS_RECURSIVE = [
    'city_id', 'month', 'sin_m', 'cos_m', 'is_spring',
    'n_lines', 'log_mileage', 'age_years', 'log_pop', 'log_density',
    'lag1', 'lag2', 'lag3', 'lag6', 'lag12',
    'roll3', 'roll6', 'roll12', 'yoy', 'mom',
]

# 兼容旧名
FEATURE_COLS = FEATURE_COLS_DIRECT
CAT_FEATURES = ['city_id', 'month']


def _spring_flag(year: int, month: int) -> int:
    return int((year, month) in SPRING_MONTHS)


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(['city', 'period']).copy()
    g = out.groupby('city', group_keys=False)
    out['lag1'] = g['rho'].shift(1)
    out['lag2'] = g['rho'].shift(2)
    out['lag3'] = g['rho'].shift(3)
    out['lag6'] = g['rho'].shift(6)
    out['lag12'] = g['rho'].shift(12)
    out['roll3'] = g['rho'].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    out['roll6'] = g['rho'].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean())
    out['roll12'] = g['rho'].transform(lambda s: s.shift(1).rolling(12, min_periods=1).mean())
    out['yoy'] = out['rho'] / out['lag12'].replace(0, np.nan) - 1.0
    out['yoy'] = out.groupby('city')['yoy'].shift(1)
    out['mom'] = out.groupby('city')['rho'].pct_change(fill_method=None)
    out['mom'] = out.groupby('city')['mom'].shift(1)
    for c in ['yoy', 'mom', 'lag1', 'lag2', 'lag3', 'lag6', 'lag12', 'roll3', 'roll6', 'roll12']:
        out[c] = out[c].replace([np.inf, -np.inf], np.nan)
    return out


def encode_cities(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    cities = sorted(df['city'].unique())
    mapping = {c: i for i, c in enumerate(cities)}
    out = df.copy()
    out['city_id'] = out['city'].map(mapping).astype(int)
    return out, mapping


def make_feature_frame(panel: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    panel = build_panel() if panel is None else panel
    df = add_lags(panel)
    df['is_spring'] = [_spring_flag(int(y), int(m)) for y, m in zip(df['year'], df['month'])]
    df['sin_m'] = np.sin(2 * np.pi * df['month'] / 12)
    df['cos_m'] = np.cos(2 * np.pi * df['month'] / 12)
    df, mapping = encode_cities(df)
    df['y'] = np.log(df['rho'].clip(lower=config.RHO_FLOOR))
    df['is_label'] = df['rho'].notna()
    return df, mapping


def last_known_state(hist: pd.DataFrame) -> pd.DataFrame:
    h = hist.dropna(subset=['rho']).sort_values('period')
    return h.groupby('city').tail(1).set_index('city')


def _sanitize(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    skip = {'city', 'origin_ym', 'target_ym', 'origin_period', 'target_period'}
    for c in out.columns:
        if c in skip:
            continue
        out[c] = pd.to_numeric(out[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
    return out


def build_horizon_train(df: pd.DataFrame, max_h: int = 6) -> pd.DataFrame:
    """直接多步训练样本。"""
    rows = []
    for city, g in df.sort_values('period').groupby('city'):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            base = g.iloc[i]
            if pd.isna(base.get('rho')):
                continue
            for h in range(1, max_h + 1):
                j = i + h
                if j >= len(g):
                    break
                tgt = g.iloc[j]
                if pd.isna(tgt['rho']):
                    continue
                rows.append({
                    'city': city,
                    'city_id': int(base['city_id']),
                    'origin_ym': base['ym'],
                    'target_ym': tgt['ym'],
                    'horizon': h,
                    'month': int(tgt['month']),
                    'sin_m': np.sin(2 * np.pi * tgt['month'] / 12),
                    'cos_m': np.cos(2 * np.pi * tgt['month'] / 12),
                    'is_spring': _spring_flag(int(tgt['year']), int(tgt['month'])),
                    'n_lines': base['n_lines'],
                    'log_mileage': base['log_mileage'],
                    'age_years': (
                        float(base['age_years']) + h / 12.0 if pd.notna(base['age_years']) else np.nan
                    ),
                    'log_pop': base['log_pop'],
                    'log_density': base['log_density'],
                    'lag1': base['rho'],
                    'lag2': base['lag1'],
                    'lag3': base['lag2'],
                    'lag6': base['lag6'],
                    'lag12': base['lag12'],
                    'roll3': base['roll3'],
                    'roll6': base['roll6'],
                    'roll12': base['roll12'],
                    'yoy': base['yoy'],
                    'mom': base['mom'],
                    'y': float(np.log(max(tgt['rho'], config.RHO_FLOOR))),
                    'rho_true': float(tgt['rho']),
                    'origin_period': base['period'],
                    'target_period': tgt['period'],
                })
    return _sanitize(pd.DataFrame(rows))


def build_onestep_train(df: pd.DataFrame) -> pd.DataFrame:
    """递归：一步监督样本（用当月已知滞后预测下一月）。"""
    rows = []
    for city, g in df.sort_values('period').groupby('city'):
        g = g.reset_index(drop=True)
        for i in range(len(g) - 1):
            base = g.iloc[i]
            tgt = g.iloc[i + 1]
            if pd.isna(base.get('rho')) or pd.isna(tgt.get('rho')):
                continue
            rows.append({
                'city': city,
                'city_id': int(base['city_id']),
                'origin_ym': base['ym'],
                'target_ym': tgt['ym'],
                'horizon': 1,
                'month': int(tgt['month']),
                'sin_m': np.sin(2 * np.pi * tgt['month'] / 12),
                'cos_m': np.cos(2 * np.pi * tgt['month'] / 12),
                'is_spring': _spring_flag(int(tgt['year']), int(tgt['month'])),
                'n_lines': base['n_lines'],
                'log_mileage': base['log_mileage'],
                'age_years': (
                    float(base['age_years']) + 1 / 12.0 if pd.notna(base['age_years']) else np.nan
                ),
                'log_pop': base['log_pop'],
                'log_density': base['log_density'],
                'lag1': base['rho'],
                'lag2': base['lag1'],
                'lag3': base['lag2'],
                'lag6': base['lag6'],
                'lag12': base['lag12'],
                'roll3': base['roll3'],
                'roll6': base['roll6'],
                'roll12': base['roll12'],
                'yoy': base['yoy'],
                'mom': base['mom'],
                'y': float(np.log(max(tgt['rho'], config.RHO_FLOOR))),
                'rho_true': float(tgt['rho']),
                'origin_period': base['period'],
                'target_period': tgt['period'],
            })
    return _sanitize(pd.DataFrame(rows))


def forecast_feature_rows(hist: pd.DataFrame, targets: list[str], mapping: dict[str, int]) -> pd.DataFrame:
    """直接多步：从 hist 末态冻结滞后，对目标月展开 horizon。"""
    state = last_known_state(hist)
    rows = []
    target_periods = [pd.Period(t, freq='M') for t in targets]
    for city, st in state.iterrows():
        for h, tp in enumerate(target_periods, start=1):
            age = st['age_years']
            if pd.notna(age):
                age = float(age) + (tp - st['period']).n / 12.0
            rows.append({
                'city': city,
                'city_id': mapping[city],
                'horizon': h,
                'month': int(tp.month),
                'sin_m': np.sin(2 * np.pi * tp.month / 12),
                'cos_m': np.cos(2 * np.pi * tp.month / 12),
                'is_spring': _spring_flag(int(tp.year), int(tp.month)),
                'n_lines': st['n_lines'],
                'log_mileage': st['log_mileage'],
                'age_years': age,
                'log_pop': st['log_pop'],
                'log_density': st['log_density'],
                'lag1': st['rho'],
                'lag2': st['lag1'],
                'lag3': st['lag2'],
                'lag6': st['lag6'],
                'lag12': st['lag12'],
                'roll3': st['roll3'],
                'roll6': st['roll6'],
                'roll12': st['roll12'],
                'yoy': st['yoy'],
                'mom': st['mom'],
                'target_ym': period_str(tp),
                'target_period': tp,
            })
    return _sanitize(pd.DataFrame(rows))


def calendar_exog_row(st: pd.Series, tp: pd.Period, city_id: int) -> dict:
    age = st['age_years']
    if pd.notna(age):
        age = float(age) + (tp - st['period']).n / 12.0
    return dict(
        city_id=city_id,
        month=int(tp.month),
        sin_m=np.sin(2 * np.pi * tp.month / 12),
        cos_m=np.cos(2 * np.pi * tp.month / 12),
        is_spring=_spring_flag(int(tp.year), int(tp.month)),
        n_lines=st['n_lines'],
        log_mileage=st['log_mileage'],
        age_years=age,
        log_pop=st['log_pop'],
        log_density=st['log_density'],
    )
