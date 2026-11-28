"""复用问题三截面与升降期，拼 6 指标城级表。"""

from __future__ import annotations

import pandas as pd

import config


def load_city_features(
    cross_path=None,
    rise_path=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (入模表, 缺口/剔除表)。入模表含 city + FEATURE_COLS + phase(可选)。"""
    cross = pd.read_csv(cross_path or config.CROSS_SECTION)
    rise = pd.read_csv(rise_path or config.RISE_FALL)

    need_cross = ['city', 'rho', 'mileage', 'pop', 'age_years', 'density']
    need_rise = ['city', 'avg_growth', 'phase']
    for c in need_cross:
        if c not in cross.columns:
            raise KeyError(f'截面缺少列: {c}')
    for c in need_rise:
        if c not in rise.columns:
            raise KeyError(f'升降期缺少列: {c}')

    df = cross[need_cross].merge(rise[need_rise], on='city', how='outer')
    feat = config.FEATURE_COLS
    missing_mask = df[feat].isna().any(axis=1)
    dropped = df.loc[missing_mask].copy()
    dropped['drop_reason'] = '特征缺失'
    kept = df.loc[~missing_mask, ['city', *feat, 'phase']].copy()
    kept = kept.sort_values('city').reset_index(drop=True)
    return kept, dropped


if __name__ == '__main__':
    kept, dropped = load_city_features()
    print('kept', len(kept), 'dropped', len(dropped))
    print(kept.head())
    if len(dropped):
        print(dropped[['city', 'drop_reason']])
