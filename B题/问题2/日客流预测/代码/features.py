"""构建问题二日度特征表（日历 / 滞后 / 气候态 / 节假日相位）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config

sys.path.insert(0, str(config.HOLIDAY_CAL_MODULE))
from holiday_calendar import (  # noqa: E402
    classify_day_types,
    named_holiday_windows,
    spring_festival_windows,
)


def load_clean_daily() -> pd.DataFrame:
    df = pd.read_csv(config.CLEAN_DAILY, low_memory=False)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['city', 'date']).reset_index(drop=True)
    df['pax_final'] = pd.to_numeric(df['pax_final'], errors='coerce')
    df['pax_raw'] = pd.to_numeric(df['pax_raw'], errors='coerce')
    df['km'] = pd.to_numeric(df['km'], errors='coerce')
    df['stations'] = pd.to_numeric(df['stations'], errors='coerce')
    df['precip'] = pd.to_numeric(df.get('precip'), errors='coerce')
    df['temp_min'] = pd.to_numeric(df.get('temp_min'), errors='coerce')
    df['temp_max'] = pd.to_numeric(df.get('temp_max'), errors='coerce')
    df['temp_mean'] = (df['temp_min'] + df['temp_max']) / 2.0
    return df


def _phase_map(windows, before=7, after=7):
    """date -> phase label: 节前/节中/节后; ordinary -> 普通日."""
    mapping = {}
    for start, end in windows:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        for d in pd.date_range(s - pd.Timedelta(days=before), s - pd.Timedelta(days=1)):
            mapping[d] = '节前'
        for d in pd.date_range(s, e):
            mapping[d] = '节中'
        for d in pd.date_range(e + pd.Timedelta(days=1), e + pd.Timedelta(days=after)):
            mapping[d] = '节后'
    return mapping


def holiday_phase_columns(dates: pd.Series) -> pd.DataFrame:
    spring = list(spring_festival_windows().values())
    labor = named_holiday_windows('劳动')
    national = named_holiday_windows('国庆')
    maps = {
        '春节相位': _phase_map(spring, 7, 7),
        '五一相位': _phase_map(labor, 7, 7),
        '国庆相位': _phase_map(national, 7, 7),
    }
    out = pd.DataFrame(index=dates.index)
    for col, mp in maps.items():
        out[col] = dates.map(lambda d, m=mp: m.get(pd.Timestamp(d), '普通日'))
    return out


def climate_normals(df: pd.DataFrame) -> pd.DataFrame:
    """同城同月同旬气候态（训练期可用历史均值；对全日表先算再对齐）。"""
    work = df[['city', 'date', 'precip', 'temp_mean']].copy()
    work['month'] = work['date'].dt.month.astype('int64')
    work['xun'] = ((work['date'].dt.day - 1) // 10).astype('int64')
    grp = (
        work.dropna(subset=['precip', 'temp_mean'])
        .groupby(['city', 'month', 'xun'], as_index=False)
        .agg(clim_precip=('precip', 'mean'), clim_temp=('temp_mean', 'mean'))
    )
    grp['month'] = grp['month'].astype('int64')
    grp['xun'] = grp['xun'].astype('int64')
    merged = work.merge(grp, on=['city', 'month', 'xun'], how='left')
    return merged[['clim_precip', 'clim_temp']]


def build_base_frame(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = load_clean_daily()
    base = df.copy()
    base['weekday'] = base['date'].dt.weekday
    base['is_weekend'] = (base['weekday'] >= 5).astype(int)
    base['month'] = base['date'].dt.month
    base['doy'] = base['date'].dt.dayofyear
    base['dom'] = base['date'].dt.day
    base['days_to_month_end'] = (
        base['date'] + pd.offsets.MonthEnd(0) - base['date']
    ).dt.days
    raw_types = classify_day_types(base['date'])
    base['day_type_detail'] = raw_types.values
    base['day_type'] = raw_types.replace({'调休上班': '工作日'}).values
    phases = holiday_phase_columns(base['date'])
    base = pd.concat([base, phases], axis=1)
    clim = climate_normals(base)
    base['clim_precip'] = clim['clim_precip'].values
    base['clim_temp'] = clim['clim_temp'].values

    # 序列特征：用 pax_final 填滞后（含补值）；标签另算
    g = base.groupby('city', group_keys=False)
    for k in (1, 2, 7, 14, 28, 365):
        base[f'lag{k}'] = g['pax_final'].shift(k)
    base['roll7_mean'] = g['pax_final'].transform(
        lambda s: s.shift(1).rolling(7, min_periods=3).mean()
    )
    base['roll7_med'] = g['pax_final'].transform(
        lambda s: s.shift(1).rolling(7, min_periods=3).median()
    )
    base['roll28_mean'] = g['pax_final'].transform(
        lambda s: s.shift(1).rolling(28, min_periods=7).mean()
    )
    base['roll28_med'] = g['pax_final'].transform(
        lambda s: s.shift(1).rolling(28, min_periods=7).median()
    )
    base['lag365_missing'] = base['lag365'].isna().astype(int)
    base['lag365'] = base['lag365'].fillna(base['roll28_med'])

    if config.LABEL_POLICY == 'observed_only':
        label = np.where(base['source'].eq(config.OBSERVED_SOURCE), base['pax_raw'], np.nan)
    else:
        label = base['pax_final'].to_numpy(dtype=float)
    base['y_pax'] = label
    base['y'] = np.log1p(np.clip(label.astype(float), 0, None))
    base['is_label'] = np.isfinite(base['y'])

    # 城市编码
    cities = sorted(base['city'].unique())
    city_to_id = {c: i for i, c in enumerate(cities)}
    base['city_id'] = base['city'].map(city_to_id).astype(int)
    base.attrs['city_to_id'] = city_to_id
    base.attrs['id_to_city'] = {i: c for c, i in city_to_id.items()}
    return base


CALENDAR_COLS = [
    'weekday', 'is_weekend', 'month', 'doy', 'dom', 'days_to_month_end',
]
CAT_COLS_GLOBAL = ['city_id', 'day_type', '春节相位', '五一相位', '国庆相位']
CAT_COLS_LOCAL = ['day_type', '春节相位', '五一相位', '国庆相位']
HIST_COLS = [
    'lag7', 'lag14', 'lag28', 'lag365', 'lag365_missing',
    'roll7_mean', 'roll7_med', 'roll28_mean', 'roll28_med',
]
NET_COLS = ['km', 'stations']
WEATHER_COLS = ['clim_precip', 'clim_temp']
RECURSIVE_EXTRA = ['lag1', 'lag2']


def feature_columns(mode: str, family: str, use_weather: bool = True) -> list[str]:
    """mode: direct|recursive; family: global|per_city|local."""
    cols = list(CALENDAR_COLS) + list(HIST_COLS) + list(NET_COLS)
    if use_weather:
        cols += list(WEATHER_COLS)
    if family == 'global':
        cols = ['city_id'] + cols + ['day_type', '春节相位', '五一相位', '国庆相位']
    elif family in ('per_city', 'local'):
        cols = cols + ['day_type', '春节相位', '五一相位', '国庆相位']
    if mode == 'direct':
        cols = cols + ['days_ahead']
    if mode == 'recursive':
        cols = cols + list(RECURSIVE_EXTRA)
    if family == 'local':
        cols = cols + ['global_pred', 'resid_roll7']
        # local 不用深层 hist lags 中过重的，仍保留日历与浅层
    # dedupe keep order
    seen = set()
    out = []
    for c in cols:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def freeze_history_at_origin(frame: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """直接多步：把滞后/滚动特征冻结为 origin 当日（含）以前最后一行的值。"""
    out = frame.copy()
    hist = [c for c in (HIST_COLS + RECURSIVE_EXTRA) if c in out.columns]
    for _city, sub in out.groupby('city'):
        past = sub[sub['date'] <= origin]
        if past.empty:
            continue
        last = past.iloc[-1]
        fut_idx = sub.index[sub['date'] > origin]
        if len(fut_idx) == 0:
            continue
        for col in hist:
            out.loc[fut_idx, col] = last[col]
    return out


def attach_days_ahead(frame: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    out = frame.copy()
    out['days_ahead'] = (out['date'] - origin).dt.days.clip(lower=0)
    out.loc[out['date'] <= origin, 'days_ahead'] = 0
    return out


def hold_network_flat(frame: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    out = frame.copy()
    for city, idx in out.groupby('city').groups.items():
        sub = out.loc[list(idx)]
        past = sub[sub['date'] <= origin]
        if past.empty:
            continue
        last_km = past.iloc[-1]['km']
        last_st = past.iloc[-1]['stations']
        fut = sub['date'] > origin
        out.loc[sub.index[fut], 'km'] = last_km
        out.loc[sub.index[fut], 'stations'] = last_st
    return out


def prepare_panel_for_horizon(
    base: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_end: pd.Timestamp,
    mode: str,
) -> pd.DataFrame:
    """截取至 horizon_end，网络持平；direct 冻结历史并加 days_ahead。"""
    panel = base[base['date'] <= horizon_end].copy()
    panel = hold_network_flat(panel, origin)
    if mode == 'direct':
        panel = freeze_history_at_origin(panel, origin)
        panel = attach_days_ahead(panel, origin)
    else:
        panel['days_ahead'] = 0
    return panel


def encode_categoricals(df: pd.DataFrame, cat_cols: list[str], maps: dict | None = None):
    """字符串类别 -> 整数码；返回编码后 df 与 maps。"""
    maps = {} if maps is None else dict(maps)
    out = df.copy()
    for col in cat_cols:
        if col not in out.columns:
            continue
        if col == 'city_id':
            continue
        series = out[col]
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
            out = out.loc[:, ~out.columns.duplicated()].copy()
            series = out[col]
        if col not in maps:
            levels = sorted(pd.Series(series).astype(str).unique())
            maps[col] = {v: i for i, v in enumerate(levels)}
        out[col] = pd.Series(series).astype(str).map(maps[col]).fillna(-1).astype(int)
    return out, maps


def matrix_xy(
    df: pd.DataFrame,
    cols: list[str],
    label_mask: pd.Series | None = None,
):
    use = df if label_mask is None else df.loc[label_mask]
    X = use[cols].astype(float)
    y = use['y'].astype(float) if 'y' in use.columns else None
    return X, y, use.index


if __name__ == '__main__':
    b = build_base_frame()
    print(b.shape, b['city'].nunique(), b['is_label'].sum())
    print(b[['city', 'date', 'y_pax', 'lag7', 'day_type']].head())
    config.OUT.mkdir(parents=True, exist_ok=True)
    b.head(100).to_csv(config.OUT / 'feature_sample.csv', index=False, encoding='utf-8-sig')
