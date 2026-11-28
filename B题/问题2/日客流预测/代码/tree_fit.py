"""LightGBM / XGBoost 统一拟合与预测接口。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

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
    maps: dict = field(default_factory=dict)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.feature_cols]
        if self.library == 'lgbm':
            return self.model.predict(X, num_iteration=self.best_iteration)
        return self.model.predict(X)


def fit_tree(
    library: str,
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_valid: pd.DataFrame | None = None,
    y_valid: pd.Series | np.ndarray | None = None,
    feature_cols: list[str] | None = None,
    cat_features: list[str] | None = None,
    param_set: str = 'global',
) -> FittedTree:
    feature_cols = list(feature_cols or X_train.columns)
    cat_features = [c for c in (cat_features or []) if c in feature_cols]
    params = dict(
        config.GLOBAL_PARAMS[library] if param_set == 'global' else config.LOCAL_PARAMS[library]
    )
    X_tr = X_train[feature_cols]
    y_tr = np.asarray(y_train, dtype=float)

    if library == 'lgbm':
        if lgb is None:
            raise ImportError('lightgbm 未安装')
        model = lgb.LGBMRegressor(**params)
        fit_kw = {}
        if X_valid is not None and y_valid is not None and len(X_valid):
            fit_kw['eval_X'] = X_valid[feature_cols]
            fit_kw['eval_y'] = np.asarray(y_valid, dtype=float)
            fit_kw['callbacks'] = [
                lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False),
                lgb.log_evaluation(period=0),
            ]
        if cat_features:
            fit_kw['categorical_feature'] = cat_features
        try:
            model.fit(X_tr, y_tr, **fit_kw)
        except TypeError:
            # 旧版 lightgbm 无 eval_X
            fit_kw.pop('eval_X', None)
            fit_kw.pop('eval_y', None)
            if X_valid is not None and y_valid is not None and len(X_valid):
                fit_kw['eval_set'] = [(X_valid[feature_cols], np.asarray(y_valid, dtype=float))]
            model.fit(X_tr, y_tr, **fit_kw)
        best = getattr(model, 'best_iteration_', None)
        return FittedTree('lgbm', model, feature_cols, cat_features, best)

    if library == 'xgb':
        if xgb is None:
            raise ImportError('xgboost 未安装')
        # xgboost 3.x: early_stopping via fit
        model = xgb.XGBRegressor(**params)
        fit_kw = {}
        if X_valid is not None and y_valid is not None and len(X_valid):
            fit_kw['eval_set'] = [(X_valid[feature_cols], np.asarray(y_valid, dtype=float))]
            fit_kw['verbose'] = False
            try:
                model.set_params(early_stopping_rounds=config.EARLY_STOPPING_ROUNDS)
            except Exception:
                pass
        model.fit(X_tr, y_tr, **fit_kw)
        best = getattr(model, 'best_iteration', None)
        return FittedTree('xgb', model, feature_cols, cat_features, best)

    raise ValueError(f'unknown library {library}')


def split_tail_valid(df: pd.DataFrame, origin: pd.Timestamp, valid_days: int = config.VALID_DAYS):
    """训练标签行中，origin 前 valid_days 作验证，更早作训练。"""
    labeled = df[df['is_label'] & (df['date'] <= origin)].copy()
    if labeled.empty:
        return labeled.iloc[0:0], labeled.iloc[0:0]
    vmax = labeled['date'].max()
    vstart = vmax - pd.Timedelta(days=valid_days - 1)
    valid = labeled[labeled['date'] >= vstart]
    train = labeled[labeled['date'] < vstart]
    if train.empty:
        # 样本过短则不分
        return labeled, labeled.iloc[0:0]
    return train, valid
