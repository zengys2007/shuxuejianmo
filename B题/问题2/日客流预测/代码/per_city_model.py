"""单城独立树模型。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from features import encode_categoricals, feature_columns, prepare_panel_for_horizon
from metrics_util import to_pax
from tree_fit import FittedTree, fit_tree, split_tail_valid


def fit_per_city(
    panel: pd.DataFrame,
    origin: pd.Timestamp,
    library: str,
    mode: str,
    use_weather: bool = True,
) -> tuple[dict[str, FittedTree], dict, pd.DataFrame]:
    cols = feature_columns(mode, 'per_city', use_weather=use_weather)
    maps = {}
    models = {}
    rounds = []
    for city, g in panel.groupby('city'):
        g = g.copy()
        if mode == 'direct':
            g['days_ahead'] = np.where(g['date'] > origin, (g['date'] - origin).dt.days, 0)
        enc, maps = encode_categoricals(
            g, [c for c in ('day_type', '春节相位', '五一相位', '国庆相位') if c in cols], maps
        )
        train_df, valid_df = split_tail_valid(enc, origin)
        if mode == 'direct':
            train_df = train_df.copy()
            train_df['days_ahead'] = 0
            if len(valid_df):
                valid_df = valid_df.copy()
                valid_df['days_ahead'] = 0
        if len(train_df) < 90:
            continue
        model = fit_tree(
            library,
            train_df[cols], train_df['y'],
            valid_df[cols] if len(valid_df) else None,
            valid_df['y'] if len(valid_df) else None,
            feature_cols=cols,
            cat_features=[c for c in ('day_type', '春节相位', '五一相位', '国庆相位') if c in cols and library == 'lgbm'],
            param_set='global',
        )
        model.maps = maps
        models[city] = model
        rounds.append(dict(city=city, best_iteration=model.best_iteration, n_train=len(train_df)))
    return models, maps, pd.DataFrame(rounds)


def predict_per_city_direct(
    models: dict[str, FittedTree],
    maps: dict,
    base: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_end: pd.Timestamp,
    use_weather: bool = True,
) -> pd.DataFrame:
    panel = prepare_panel_for_horizon(base, origin, horizon_end, 'direct')
    fut = panel[(panel['date'] > origin) & (panel['date'] <= horizon_end)].copy()
    rows = []
    for city, g in fut.groupby('city'):
        model = models.get(city)
        if model is None:
            continue
        enc, _ = encode_categoricals(
            g, [c for c in ('day_type', '春节相位', '五一相位', '国庆相位') if c in model.feature_cols], maps
        )
        log_hat = model.predict(enc[model.feature_cols])
        for i, (_, row) in enumerate(enc.iterrows()):
            rows.append(dict(
                city=city, date=row['date'],
                y_pred_log=float(log_hat[i]),
                y_pred_pax=float(to_pax(np.array([log_hat[i]]))[0]),
                y=row.get('y', np.nan), y_pax=row.get('y_pax', np.nan),
                is_label=bool(row.get('is_label', False)),
            ))
    return pd.DataFrame(rows)


def predict_per_city_recursive(
    models: dict[str, FittedTree],
    maps: dict,
    base: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_end: pd.Timestamp,
    use_weather: bool = True,
) -> pd.DataFrame:
    panel = prepare_panel_for_horizon(base, origin, horizon_end, 'recursive')
    rows = []
    dates = pd.date_range(origin + pd.Timedelta(days=1), horizon_end, freq='D')
    for city, g in panel.groupby('city'):
        model = models.get(city)
        if model is None:
            continue
        enc, _ = encode_categoricals(
            g, [c for c in ('day_type', '春节相位', '五一相位', '国庆相位') if c in model.feature_cols], maps
        )
        enc = enc.sort_values('date')
        s = enc.set_index('date')['pax_final'].astype(float).copy()
        cols = model.feature_cols
        for dt in dates:
            if dt not in enc['date'].values:
                continue
            row = enc[enc['date'] == dt].iloc[0].copy()
            for k, name in ((1, 'lag1'), (2, 'lag2'), (7, 'lag7'), (14, 'lag14'), (28, 'lag28')):
                if name in cols:
                    prev = dt - pd.Timedelta(days=k)
                    row[name] = float(s.loc[prev]) if prev in s.index and np.isfinite(s.loc[prev]) else np.nan
            hist = s.loc[: dt - pd.Timedelta(days=1)].dropna()
            if 'roll7_mean' in cols:
                row['roll7_mean'] = hist.tail(7).mean() if len(hist) else np.nan
            if 'roll7_med' in cols:
                row['roll7_med'] = hist.tail(7).median() if len(hist) else np.nan
            if 'roll28_mean' in cols:
                row['roll28_mean'] = hist.tail(28).mean() if len(hist) else np.nan
            if 'roll28_med' in cols:
                row['roll28_med'] = hist.tail(28).median() if len(hist) else np.nan
            log_hat = float(model.predict(pd.DataFrame([row[cols]]))[0])
            pax_hat = float(to_pax(np.array([log_hat]))[0])
            s.loc[dt] = pax_hat
            rows.append(dict(
                city=city, date=dt, y_pred_log=log_hat, y_pred_pax=pax_hat,
                y=row.get('y', np.nan), y_pax=row.get('y_pax', np.nan),
                is_label=bool(row.get('is_label', False)),
            ))
    return pd.DataFrame(rows)


def run_per_city_pipeline(
    base: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_end: pd.Timestamp,
    library: str,
    mode: str,
    use_weather: bool = True,
):
    panel = prepare_panel_for_horizon(base, origin, horizon_end, mode)
    models, maps, rounds = fit_per_city(panel, origin, library, mode, use_weather)
    if mode == 'direct':
        pred = predict_per_city_direct(models, maps, base, origin, horizon_end, use_weather)
    else:
        pred = predict_per_city_recursive(models, maps, base, origin, horizon_end, use_weather)
    return pred, models, rounds
