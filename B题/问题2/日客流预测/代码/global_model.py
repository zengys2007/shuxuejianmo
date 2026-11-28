"""全局共用树：直接 / 递归预测。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from features import (
    CAT_COLS_GLOBAL,
    encode_categoricals,
    feature_columns,
    prepare_panel_for_horizon,
)
from metrics_util import to_pax
from tree_fit import FittedTree, fit_tree, split_tail_valid


def _cat_for(family_cols: list[str]) -> list[str]:
    return [c for c in CAT_COLS_GLOBAL if c in family_cols or c == 'city_id']


GLOBAL_CATS = ['day_type', '春节相位', '五一相位', '国庆相位']


def fit_global(
    panel: pd.DataFrame,
    origin: pd.Timestamp,
    library: str,
    mode: str,
    use_weather: bool = True,
) -> tuple[FittedTree, dict]:
    cols = feature_columns(mode, 'global', use_weather=use_weather)
    work, maps = encode_categoricals(panel, [c for c in GLOBAL_CATS if c in cols])

    train_df, valid_df = split_tail_valid(work, origin)
    # direct 训练期 days_ahead=0（单步监督）；递归用真实 lag1/2
    if mode == 'direct':
        train_df = train_df.copy()
        valid_df = valid_df.copy()
        train_df['days_ahead'] = 0
        if len(valid_df):
            valid_df['days_ahead'] = 0

    cat = [c for c in ['city_id', 'day_type', '春节相位', '五一相位', '国庆相位'] if c in cols]
    model = fit_tree(
        library,
        train_df[cols], train_df['y'],
        valid_df[cols] if len(valid_df) else None,
        valid_df['y'] if len(valid_df) else None,
        feature_cols=cols,
        cat_features=cat if library == 'lgbm' else [],
        param_set='global',
    )
    model.maps = maps
    return model, maps


def predict_global_direct(
    model: FittedTree,
    base: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_end: pd.Timestamp,
    use_weather: bool = True,
) -> pd.DataFrame:
    panel = prepare_panel_for_horizon(base, origin, horizon_end, 'direct')
    cols = model.feature_cols
    work, _ = encode_categoricals(panel, [c for c in GLOBAL_CATS if c in cols], model.maps)
    fut = work[(work['date'] > origin) & (work['date'] <= horizon_end)].copy()
    log_hat = model.predict(fut[cols])
    fut['y_pred_log'] = log_hat
    fut['y_pred_pax'] = to_pax(log_hat)
    return fut[['city', 'date', 'y_pred_log', 'y_pred_pax', 'y', 'y_pax', 'is_label']]


def predict_global_recursive(
    model: FittedTree,
    base: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_end: pd.Timestamp,
    use_weather: bool = True,
) -> pd.DataFrame:
    panel = prepare_panel_for_horizon(base, origin, horizon_end, 'recursive')
    cols = model.feature_cols
    work, _ = encode_categoricals(panel, [c for c in GLOBAL_CATS if c in cols], model.maps)
    work = work.sort_values(['city', 'date']).reset_index(drop=True)

    # 可变序列：pax 水平（用于更新 lag）
    series = {
        city: g.set_index('date')['pax_final'].astype(float).copy()
        for city, g in work.groupby('city')
    }
    # 用预测覆盖未来前，保留 origin 及以前
    rows = []
    dates = pd.date_range(origin + pd.Timedelta(days=1), horizon_end, freq='D')
    for city, g in work.groupby('city'):
        s = series[city]
        for dt in dates:
            if dt not in g['date'].values:
                continue
            row = g[g['date'] == dt].iloc[0].copy()
            # 刷新 lag
            for k, name in ((1, 'lag1'), (2, 'lag2'), (7, 'lag7'), (14, 'lag14'), (28, 'lag28')):
                if name in cols:
                    prev = dt - pd.Timedelta(days=k)
                    row[name] = float(s.loc[prev]) if prev in s.index and np.isfinite(s.loc[prev]) else np.nan
            # roll features from series up to yesterday
            hist = s.loc[: dt - pd.Timedelta(days=1)].dropna()
            if 'roll7_mean' in cols:
                row['roll7_mean'] = hist.tail(7).mean() if len(hist) else np.nan
            if 'roll7_med' in cols:
                row['roll7_med'] = hist.tail(7).median() if len(hist) else np.nan
            if 'roll28_mean' in cols:
                row['roll28_mean'] = hist.tail(28).mean() if len(hist) else np.nan
            if 'roll28_med' in cols:
                row['roll28_med'] = hist.tail(28).median() if len(hist) else np.nan
            x = pd.DataFrame([row[cols]])
            log_hat = float(model.predict(x)[0])
            pax_hat = float(to_pax(np.array([log_hat]))[0])
            s.loc[dt] = pax_hat
            rows.append(dict(
                city=city, date=dt, y_pred_log=log_hat, y_pred_pax=pax_hat,
                y=row.get('y', np.nan), y_pax=row.get('y_pax', np.nan),
                is_label=bool(row.get('is_label', False)),
            ))
    return pd.DataFrame(rows)


def run_global_pipeline(
    base: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_end: pd.Timestamp,
    library: str,
    mode: str,
    use_weather: bool = True,
) -> tuple[pd.DataFrame, FittedTree]:
    panel = prepare_panel_for_horizon(base, origin, horizon_end, mode)
    model, _ = fit_global(panel, origin, library, mode, use_weather=use_weather)
    if mode == 'direct':
        pred = predict_global_direct(model, base, origin, horizon_end, use_weather)
    else:
        pred = predict_global_recursive(model, base, origin, horizon_end, use_weather)
    return pred, model
