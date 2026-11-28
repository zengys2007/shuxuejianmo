"""按胜者管线重训并生成 2026-11 预测。"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import config
from features import build_base_frame, climate_normals, holiday_phase_columns
from global_model import run_global_pipeline
from local_adapt import run_global_local_pipeline
from per_city_model import run_per_city_pipeline


def _rebuild_features(df: pd.DataFrame) -> pd.DataFrame:
    sys.path.insert(0, str(config.HOLIDAY_CAL_MODULE))
    from holiday_calendar import classify_day_types

    base = df.sort_values(['city', 'date']).reset_index(drop=True)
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
    base = pd.concat([base.reset_index(drop=True), phases.reset_index(drop=True)], axis=1)
    clim = climate_normals(base)
    base['clim_precip'] = clim['clim_precip'].values
    base['clim_temp'] = clim['clim_temp'].values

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
        label = pd.to_numeric(base['pax_final'], errors='coerce').to_numpy(dtype=float)
    base['y_pax'] = label
    y_num = pd.to_numeric(base['y_pax'], errors='coerce').astype(float)
    base['y'] = np.log1p(np.clip(y_num, 0, None))
    base['is_label'] = np.isfinite(base['y'])

    cities = sorted(base['city'].dropna().unique())
    city_to_id = {c: i for i, c in enumerate(cities)}
    base['city_id'] = base['city'].map(city_to_id).astype(int)
    return base


def _extend_to_forecast(base: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    keep = [
        'city', 'date', 'pax_final', 'pax_raw', 'source',
        'km', 'stations', 'precip', 'temp_min', 'temp_max', 'temp_mean',
    ]
    for c in keep:
        if c not in base.columns:
            base[c] = np.nan
    core = base[keep].copy()
    pieces = [core]
    for city, g in core.groupby('city'):
        last = g.sort_values('date').iloc[-1]
        start = last['date'] + pd.Timedelta(days=1)
        if start > end:
            continue
        dates = pd.date_range(start, end, freq='D')
        if len(dates) == 0:
            continue
        extra = pd.DataFrame({
            'city': city,
            'date': dates,
            'pax_final': np.nan,
            'pax_raw': np.nan,
            'source': 'forecast_placeholder',
            'km': last['km'],
            'stations': last['stations'],
            'precip': np.nan,
            'temp_min': np.nan,
            'temp_max': np.nan,
            'temp_mean': np.nan,
        })
        pieces.append(extra)
    ext = pd.concat(pieces, ignore_index=True)
    return _rebuild_features(ext)


def run_forecast(winner: dict | None = None) -> pd.DataFrame:
    config.OUT.mkdir(parents=True, exist_ok=True)
    if winner is None:
        record = json.loads((config.OUT / '选模记录.json').read_text(encoding='utf-8'))
        winner = record['winner']

    base = build_base_frame()
    origin = pd.Timestamp('2026-10-31')
    horizon_end = pd.Timestamp(config.FORECAST_END)
    base = _extend_to_forecast(base, horizon_end)

    family = winner['family']
    library = winner['library']
    mode = winner['mode']
    use_weather = True

    if family == 'global':
        pred, _ = run_global_pipeline(base, origin, horizon_end, library, mode, use_weather)
    elif family == 'global_local':
        pred, *_rest = run_global_local_pipeline(base, origin, horizon_end, library, mode, use_weather)
    elif family == 'per_city':
        pred, *_r = run_per_city_pipeline(base, origin, horizon_end, library, mode, use_weather)
    else:
        raise ValueError(f'unexpected winner family {family}')

    pred = pred[(pred['date'] >= config.FORECAST_START) & (pred['date'] <= config.FORECAST_END)].copy()
    pred.to_csv(config.OUT / '预测_2026-11.csv', index=False, encoding='utf-8-sig')

    table = pred[pred['date'].isin(pd.to_datetime(['2026-11-28', '2026-11-29', '2026-11-30']))].copy()
    pivot = table.pivot_table(index='city', columns='date', values='y_pred_pax', aggfunc='first')
    pivot = pivot.reindex(config.RESULT1_CITIES)
    pivot.columns = [pd.Timestamp(c).strftime('%Y-%m-%d') for c in pivot.columns]
    pivot.to_csv(config.OUT / '表1_1128-30.csv', encoding='utf-8-sig')
    return pred


if __name__ == '__main__':
    run_forecast()
