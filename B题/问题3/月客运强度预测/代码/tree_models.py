"""LightGBM / XGBoost 统一拟合（全局 / 局部参数集）。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from features import CAT_FEATURES, FEATURE_COLS_DIRECT
from metrics_util import from_log

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None


@dataclass
class FittedTree:
    library: str
    model: object
    feature_cols: list[str]
    cat_features: list[str] = field(default_factory=list)
    best_iteration: int | None = None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xp = X[self.feature_cols]
        if self.library == 'lgbm':
            return self.model.predict(Xp, num_iteration=self.best_iteration)
        return self.model.predict(Xp)

    def predict_rho(self, X: pd.DataFrame) -> np.ndarray:
        return from_log(self.predict(X))


def fit_tree(
    library: str,
    train: pd.DataFrame,
    y_col: str = 'y',
    valid: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
    cat_features: list[str] | None = None,
    param_set: str = 'global',
) -> FittedTree:
    feature_cols = list(feature_cols or FEATURE_COLS_DIRECT)
    cats = [c for c in (cat_features if cat_features is not None else CAT_FEATURES) if c in feature_cols]
    params = dict(config.GLOBAL_PARAMS[library] if param_set == 'global' else config.LOCAL_PARAMS[library])

    need = [y_col] + feature_cols
    train = train.replace([np.inf, -np.inf], np.nan).dropna(subset=need)
    if valid is not None and len(valid):
        valid = valid.replace([np.inf, -np.inf], np.nan).dropna(subset=need)
    else:
        valid = None

    X_tr = train[feature_cols]
    y_tr = train[y_col].to_numpy(dtype=float)

    if library == 'lgbm':
        if lgb is None:
            raise ImportError('lightgbm 未安装')
        model = lgb.LGBMRegressor(**params)
        fit_kw: dict = {}
        if valid is not None and len(valid):
            fit_kw['eval_set'] = [(valid[feature_cols], valid[y_col].to_numpy(dtype=float))]
            fit_kw['callbacks'] = [
                lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False),
                lgb.log_evaluation(period=0),
            ]
        if cats:
            fit_kw['categorical_feature'] = cats
        try:
            model.fit(X_tr, y_tr, **fit_kw)
        except TypeError:
            fit_kw.pop('callbacks', None)
            model.fit(X_tr, y_tr, **fit_kw)
        best = getattr(model, 'best_iteration_', None)
        return FittedTree('lgbm', model, feature_cols, cats, best)

    if library == 'xgb':
        if xgb is None:
            raise ImportError('xgboost 未安装')
        model = xgb.XGBRegressor(**params)
        fit_kw = {}
        if valid is not None and len(valid):
            fit_kw['eval_set'] = [(valid[feature_cols], valid[y_col].to_numpy(dtype=float))]
            fit_kw['verbose'] = False
            try:
                model.set_params(early_stopping_rounds=config.EARLY_STOPPING_ROUNDS)
            except Exception:
                pass
        model.fit(X_tr, y_tr, **fit_kw)
        best = getattr(model, 'best_iteration', None)
        return FittedTree('xgb', model, feature_cols, cats, best)

    raise ValueError(library)


def split_tail_valid(train_df: pd.DataFrame, period_col: str = 'origin_period') -> tuple[pd.DataFrame, pd.DataFrame]:
    if period_col not in train_df.columns or train_df.empty:
        return train_df, train_df.iloc[0:0]
    periods = sorted(train_df[period_col].unique())
    if len(periods) <= config.VALID_MONTHS + 2:
        return train_df, train_df.iloc[0:0]
    valid_set = set(periods[-config.VALID_MONTHS:])
    tr = train_df[~train_df[period_col].isin(valid_set)]
    va = train_df[train_df[period_col].isin(valid_set)]
    if len(tr) < 80:
        return train_df, train_df.iloc[0:0]
    return tr, va
