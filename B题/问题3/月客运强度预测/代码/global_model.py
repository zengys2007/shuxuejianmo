"""全局共用树：直接 / 递归（月度，对齐问题二）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from features import (
    FEATURE_COLS_DIRECT,
    FEATURE_COLS_RECURSIVE,
    build_horizon_train,
    build_onestep_train,
    calendar_exog_row,
    forecast_feature_rows,
    last_known_state,
)
from load_panel import period_str
from metrics_util import from_log
from tree_models import fit_tree, split_tail_valid


def fit_global(hist: pd.DataFrame, library: str, mode: str):
    if mode == 'direct':
        train_all = build_horizon_train(hist, max_h=config.HORIZON)
        cols = FEATURE_COLS_DIRECT
    else:
        train_all = build_onestep_train(hist)
        cols = FEATURE_COLS_RECURSIVE
    tr, va = split_tail_valid(train_all, 'origin_period')
    model = fit_tree(
        library, tr, y_col='y', valid=va if len(va) else None,
        feature_cols=cols, cat_features=['city_id', 'month'], param_set='global',
    )
    return model


def predict_global_direct(
    model,
    hist: pd.DataFrame,
    targets: list[str],
    mapping: dict[str, int],
) -> pd.DataFrame:
    feat = forecast_feature_rows(hist, targets, mapping)
    out = feat[['city', 'target_ym', 'horizon']].copy()
    out['y_pred_log'] = model.predict(feat)
    out['rho_pred'] = from_log(out['y_pred_log'].to_numpy())
    return out


def predict_global_recursive(
    model,
    hist: pd.DataFrame,
    targets: list[str],
    mapping: dict[str, int],
) -> pd.DataFrame:
    """逐月滚动：用预测回填 lag / roll。"""
    state = last_known_state(hist)
    target_periods = [pd.Period(t, freq='M') for t in targets]
    cols = model.feature_cols
    rows = []

    for city, st0 in state.iterrows():
        # 历史 ρ 序列（可追加预测）
        hist_city = hist[hist['city'] == city].dropna(subset=['rho']).sort_values('period')
        series = {
            r.period: float(r.rho)
            for r in hist_city.itertuples()
        }
        st = st0.copy()
        for h, tp in enumerate(target_periods, start=1):
            # 从 series 刷新滞后
            periods_sorted = sorted(series.keys())
            def _get(offset):
                key = tp - offset
                return series.get(key, np.nan)

            lag1 = _get(1)
            lag2 = _get(2)
            lag3 = _get(3)
            lag6 = _get(6)
            lag12 = _get(12)
            past = [series[p] for p in periods_sorted if p < tp]
            roll3 = float(np.mean(past[-3:])) if past else np.nan
            roll6 = float(np.mean(past[-6:])) if past else np.nan
            roll12 = float(np.mean(past[-12:])) if past else np.nan
            yoy = (lag1 / lag12 - 1.0) if (np.isfinite(lag1) and np.isfinite(lag12) and lag12 > 0) else np.nan
            mom = (lag1 / lag2 - 1.0) if (np.isfinite(lag1) and np.isfinite(lag2) and lag2 > 0) else np.nan

            feat = calendar_exog_row(st, tp, mapping[city])
            feat.update(dict(
                lag1=lag1, lag2=lag2, lag3=lag3, lag6=lag6, lag12=lag12,
                roll3=roll3, roll6=roll6, roll12=roll12, yoy=yoy, mom=mom,
            ))
            x = pd.DataFrame([feat])
            for c in cols:
                if c not in x.columns:
                    x[c] = np.nan
            log_hat = float(model.predict(x)[0])
            rho_hat = float(from_log(np.array([log_hat]))[0])
            series[tp] = rho_hat
            rows.append(dict(
                city=city, target_ym=period_str(tp), horizon=h,
                y_pred_log=log_hat, rho_pred=rho_hat,
            ))
            # 外生年龄随月推进（持平里程）
            if pd.notna(st.get('age_years')):
                st['age_years'] = float(st['age_years']) + 1 / 12.0
            st['period'] = tp
    return pd.DataFrame(rows)


def run_global_pipeline(
    hist: pd.DataFrame,
    targets: list[str],
    mapping: dict[str, int],
    library: str,
    mode: str,
) -> tuple[pd.DataFrame, object]:
    model = fit_global(hist, library, mode)
    if mode == 'direct':
        pred = predict_global_direct(model, hist, targets, mapping)
    else:
        pred = predict_global_recursive(model, hist, targets, mapping)
    pred['family'] = 'global'
    pred['library'] = library
    pred['mode'] = mode
    return pred, model
