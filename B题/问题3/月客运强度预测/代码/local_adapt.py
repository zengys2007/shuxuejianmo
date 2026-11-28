"""城级局部残差自适应（月度，对齐问题二）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from features import FEATURE_COLS_DIRECT, FEATURE_COLS_RECURSIVE, build_horizon_train, build_onestep_train
from global_model import fit_global, predict_global_direct, predict_global_recursive
from metrics_util import from_log
from tree_models import FittedTree, fit_tree

LOCAL_FEATS = [
    'month', 'sin_m', 'cos_m', 'is_spring', 'horizon',
    'global_pred', 'resid_roll3',
]


def _in_sample_global_log(
    model: FittedTree,
    hist: pd.DataFrame,
    mode: str,
) -> pd.DataFrame:
    """用全局模型对训练样本打分，构造残差。"""
    if mode == 'direct':
        samples = build_horizon_train(hist, max_h=config.HORIZON)
        # 仅用 horizon=1 作局部残差更稳；也可全 horizon
        samples = samples[samples['horizon'] == 1].copy()
    else:
        samples = build_onestep_train(hist)
    if samples.empty:
        return samples
    samples['global_pred'] = model.predict(samples)
    samples['resid'] = samples['y'] - samples['global_pred']
    samples = samples.sort_values(['city', 'target_period'])
    samples['resid_roll3'] = (
        samples.groupby('city')['resid']
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )
    return samples


def fit_local_models(resid_df: pd.DataFrame, library: str) -> tuple[dict[str, FittedTree], pd.DataFrame]:
    models: dict[str, FittedTree] = {}
    rounds = []
    cols = [c for c in LOCAL_FEATS if c in resid_df.columns or c in ('global_pred', 'resid_roll3', 'month', 'sin_m', 'cos_m', 'is_spring', 'horizon')]
    # 保证列存在
    work = resid_df.copy()
    if 'horizon' not in work.columns:
        work['horizon'] = 1
    for city, g in work.groupby('city'):
        g = g.dropna(subset=['resid', 'global_pred']).copy()
        if len(g) < 18:
            continue
        g = g.sort_values('target_period')
        n_valid = min(config.VALID_MONTHS, max(2, len(g) // 5))
        valid = g.tail(n_valid)
        train = g.iloc[:-n_valid] if len(g) > n_valid + 8 else g
        if len(train) < 12:
            continue
        model = fit_tree(
            library, train, y_col='resid', valid=valid if len(valid) else None,
            feature_cols=cols, cat_features=['month'] if library == 'lgbm' else [],
            param_set='local',
        )
        models[city] = model
        rounds.append(dict(city=city, best_iteration=model.best_iteration, n_train=len(train)))
    return models, pd.DataFrame(rounds)


def apply_local(
    global_pred: pd.DataFrame,
    resid_hist: pd.DataFrame,
    local_models: dict[str, FittedTree],
    hist: pd.DataFrame,
) -> pd.DataFrame:
    """在全局预测上叠加局部残差修正。"""
    out = global_pred.copy()
    # 各城历史残差尾部，供 roll
    last_resid = {}
    if resid_hist is not None and len(resid_hist):
        for city, g in resid_hist.groupby('city'):
            g = g.sort_values('target_period')
            last_resid[city] = g['resid'].dropna().tolist()

    # 日历特征：从 hist 取 month 等已在 global_pred 侧需要补
    # global_pred 应含 city,target_ym,horizon,y_pred_log,rho_pred
    cal = hist.drop_duplicates('city').set_index('city')

    corr_logs = []
    for i, row in out.iterrows():
        city = row['city']
        glog = float(row['y_pred_log'])
        if city not in local_models:
            corr_logs.append(glog)
            continue
        tp = pd.Period(row['target_ym'], freq='M')
        hist_r = last_resid.get(city, [])
        resid_roll3 = float(np.mean(hist_r[-3:])) if hist_r else 0.0
        feat = {
            'month': int(tp.month),
            'sin_m': np.sin(2 * np.pi * tp.month / 12),
            'cos_m': np.cos(2 * np.pi * tp.month / 12),
            'is_spring': int((tp.year, tp.month) in {
                (2019, 2), (2020, 1), (2021, 2), (2022, 1), (2023, 1),
                (2024, 2), (2025, 1), (2026, 2), (2027, 2),
            }),
            'horizon': int(row.get('horizon', 1)),
            'global_pred': glog,
            'resid_roll3': resid_roll3,
        }
        model = local_models[city]
        x = pd.DataFrame([feat])
        for c in model.feature_cols:
            if c not in x.columns:
                x[c] = np.nan
        resid_hat = float(model.predict(x)[0])
        corr = glog + resid_hat
        corr_logs.append(corr)
        hist_r = hist_r + [resid_hat]
        last_resid[city] = hist_r

    out['y_pred_log'] = corr_logs
    out['rho_pred'] = from_log(np.asarray(corr_logs, dtype=float))
    out['family'] = 'global_local'
    return out


def run_global_local_pipeline(
    hist: pd.DataFrame,
    targets: list[str],
    mapping: dict[str, int],
    library: str,
    mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame, object, dict, pd.DataFrame]:
    g_model = fit_global(hist, library, mode)
    if mode == 'direct':
        g_pred = predict_global_direct(g_model, hist, targets, mapping)
    else:
        g_pred = predict_global_recursive(g_model, hist, targets, mapping)
    g_pred['family'] = 'global'
    g_pred['library'] = library
    g_pred['mode'] = mode

    resid_df = _in_sample_global_log(g_model, hist, mode)
    local_models, rounds = fit_local_models(resid_df, library)
    gl_pred = apply_local(g_pred, resid_df, local_models, hist)
    gl_pred['library'] = library
    gl_pred['mode'] = mode
    return gl_pred, g_pred, g_model, local_models, rounds
