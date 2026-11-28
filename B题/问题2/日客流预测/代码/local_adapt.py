"""城级局部残差自适应。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from features import encode_categoricals, feature_columns
from metrics_util import to_pax
from tree_fit import FittedTree, fit_tree


LOCAL_FEATS_BASE = [
    'weekday', 'is_weekend', 'month', 'dom', 'days_to_month_end',
    'day_type', '春节相位', '五一相位', '国庆相位',
    'global_pred', 'resid_roll7',
]


def _encode(df: pd.DataFrame, maps: dict | None = None):
    cats = ['day_type', '春节相位', '五一相位', '国庆相位']
    return encode_categoricals(df, cats, maps)


def fit_local_models(
    train_panel: pd.DataFrame,
    global_pred_train: pd.DataFrame,
    origin: pd.Timestamp,
    library: str,
) -> tuple[dict[str, FittedTree], dict, pd.DataFrame]:
    """
    train_panel: 含标签的历史 panel（date<=origin）
    global_pred_train: city,date,y_pred_log on training labeled days (in-sample or OOF-ish)
    """
    g = global_pred_train.rename(columns={'y_pred_log': 'global_pred'})[
        ['city', 'date', 'global_pred']
    ]
    merged = train_panel.merge(g, on=['city', 'date'], how='inner')
    merged = merged[merged['is_label']].copy()
    merged['resid'] = merged['y'] - merged['global_pred']
    merged = merged.sort_values(['city', 'date'])
    merged['resid_roll7'] = (
        merged.groupby('city')['resid']
        .transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
    )

    maps = {}
    models: dict[str, FittedTree] = {}
    rounds = []
    cols = [c for c in LOCAL_FEATS_BASE]
    for city, gcity in merged.groupby('city'):
        gcity = gcity.dropna(subset=['resid']).copy()
        if len(gcity) < 60:
            continue
        enc, maps = _encode(gcity, maps)
        vmax = enc['date'].max()
        vstart = vmax - pd.Timedelta(days=config.VALID_DAYS - 1)
        valid = enc[enc['date'] >= vstart]
        train = enc[enc['date'] < vstart]
        if len(train) < 40:
            train, valid = enc, enc.iloc[0:0]
        model = fit_tree(
            library,
            train[cols], train['resid'],
            valid[cols] if len(valid) else None,
            valid['resid'] if len(valid) else None,
            feature_cols=cols,
            cat_features=[c for c in ['day_type', '春节相位', '五一相位', '国庆相位'] if library == 'lgbm'],
            param_set='local',
        )
        model.maps = maps
        models[city] = model
        rounds.append(dict(city=city, best_iteration=model.best_iteration, n_train=len(train)))
    return models, maps, pd.DataFrame(rounds)


def in_sample_global_predictions(
    model: FittedTree,
    panel: pd.DataFrame,
    origin: pd.Timestamp,
) -> pd.DataFrame:
    """用已拟合全局模型对 origin 及以前有标签日打分（供残差训练）。"""
    from global_model import GLOBAL_CATS

    work, _ = encode_categoricals(
        panel[panel['date'] <= origin],
        [c for c in GLOBAL_CATS if c in model.feature_cols],
        model.maps,
    )
    labeled = work[work['is_label']].copy()
    if 'days_ahead' in model.feature_cols:
        labeled['days_ahead'] = 0
    log_hat = model.predict(labeled[model.feature_cols])
    return pd.DataFrame({
        'city': labeled['city'].values,
        'date': labeled['date'].values,
        'y_pred_log': log_hat,
    })


def apply_local(
    global_pred: pd.DataFrame,
    hist_resid: pd.DataFrame,
    local_models: dict[str, FittedTree],
    maps: dict,
    base_future_rows: pd.DataFrame,
) -> pd.DataFrame:
    """
    global_pred: horizon 上的全局预测 city,date,y_pred_log,y_pred_pax,...
    hist_resid: 训练期 city,date,resid（用于 roll）
    base_future_rows: horizon 行的日历特征
    """
    out_rows = []
    hist = hist_resid.sort_values(['city', 'date'])
    fut_feat = base_future_rows.copy()
    fut_feat, _ = _encode(fut_feat, maps)
    cols = LOCAL_FEATS_BASE

    for city, gpred in global_pred.groupby('city'):
        model = local_models.get(city)
        h = hist[hist['city'] == city].copy()
        resid_series = h.set_index('date')['resid'] if len(h) else pd.Series(dtype=float)
        for _, row in gpred.sort_values('date').iterrows():
            dt = row['date']
            feat_row = fut_feat[(fut_feat['city'] == city) & (fut_feat['date'] == dt)]
            if feat_row.empty or model is None:
                y_log = float(row['y_pred_log'])
            else:
                fr = feat_row.iloc[0].copy()
                fr['global_pred'] = float(row['y_pred_log'])
                past = resid_series.loc[: dt - pd.Timedelta(days=1)] if len(resid_series) else pd.Series(dtype=float)
                fr['resid_roll7'] = past.tail(7).mean() if len(past) else 0.0
                x = pd.DataFrame([{c: fr.get(c, np.nan) for c in cols}])
                r_hat = float(model.predict(x)[0])
                y_log = float(row['y_pred_log']) + r_hat
                # 滚动写入预测残差，供后续日
                resid_series.loc[dt] = r_hat
            out_rows.append(dict(
                city=city,
                date=dt,
                y_pred_log=y_log,
                y_pred_pax=float(to_pax(np.array([y_log]))[0]),
                y=row.get('y', np.nan),
                y_pax=row.get('y_pax', np.nan),
                is_label=row.get('is_label', False),
                y_pred_log_global=float(row['y_pred_log']),
            ))
    return pd.DataFrame(out_rows)


def run_global_local_pipeline(
    base: pd.DataFrame,
    origin: pd.Timestamp,
    horizon_end: pd.Timestamp,
    library: str,
    mode: str,
    use_weather: bool = True,
):
    from features import prepare_panel_for_horizon
    from global_model import fit_global, predict_global_direct, predict_global_recursive

    panel = prepare_panel_for_horizon(base, origin, horizon_end, mode)
    model, _maps_g = fit_global(panel, origin, library, mode, use_weather=use_weather)

    train_panel = panel[panel['date'] <= origin].copy()
    if mode == 'direct' and 'days_ahead' in model.feature_cols:
        train_panel['days_ahead'] = 0
    g_in = in_sample_global_predictions(model, train_panel, origin)

    local_models, maps_l, rounds = fit_local_models(train_panel, g_in, origin, library)

    tmp = g_in.merge(
        train_panel[['city', 'date', 'y', 'is_label']], on=['city', 'date'], how='left'
    )
    tmp = tmp[tmp['is_label']].copy()
    tmp['resid'] = tmp['y'] - tmp['y_pred_log']
    hist_resid = tmp[['city', 'date', 'resid']]

    if mode == 'direct':
        g_fut = predict_global_direct(model, base, origin, horizon_end, use_weather)
    else:
        g_fut = predict_global_recursive(model, base, origin, horizon_end, use_weather)

    fut_rows = prepare_panel_for_horizon(base, origin, horizon_end, mode)
    fut_rows = fut_rows[(fut_rows['date'] > origin) & (fut_rows['date'] <= horizon_end)]
    combined = apply_local(g_fut, hist_resid, local_models, maps_l, fut_rows)
    return combined, g_fut, model, local_models, rounds
