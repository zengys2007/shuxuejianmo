"""读取附件 2/3/4，拼月度面板（排除珠海）。"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

import config


def parse_ym_label(s) -> pd.Period:
    s = str(s)
    m = re.match(r'(\d{4})年(\d{1,2})月', s)
    if not m:
        raise ValueError(f'无法解析年月: {s}')
    return pd.Period(year=int(m.group(1)), month=int(m.group(2)), freq='M')


def ym_to_label(p: pd.Period) -> str:
    return f'{p.year}年{p.month}月'


def period_str(p: pd.Period) -> str:
    return f'{p.year:04d}-{p.month:02d}'


def load_monthly() -> pd.DataFrame:
    raw = pd.read_excel(config.ATT2)
    rename = {
        '城市': 'city',
        '年月': 'ym_label',
        '运营线路条数': 'n_lines',
        '运营里程（公里）': 'mileage',
        '客运量（万人次）': 'pax',
        '进站量（万人次）': 'entries',
        '客运强度（万人次每公里日）': 'rho',
    }
    df = raw.rename(columns=rename)[list(rename.values())].copy()
    for c in ['n_lines', 'mileage', 'pax', 'entries', 'rho']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df[~df['city'].isin(config.EXCLUDE_CITIES)].copy()
    df['period'] = df['ym_label'].map(parse_ym_label)
    df['year'] = df['period'].dt.year
    df['month'] = df['period'].dt.month
    df['ym'] = df['period'].map(period_str)
    df = df.sort_values(['city', 'period']).reset_index(drop=True)

    # 口径核对：ρ ≈ N/(S·T)
    days = df['period'].dt.days_in_month.astype(float)
    calc = df['pax'] / (df['mileage'] * days)
    ok = df['rho'].notna() & calc.notna() & (df['mileage'] > 0)
    df['rho_check_abs'] = np.where(ok, (df['rho'] - calc).abs(), np.nan)
    return df


def load_open_year() -> pd.DataFrame:
    a3 = pd.read_excel(config.ATT3)
    out = a3.rename(columns={'城市名称': 'city', '轨道交通始运营时间': 'open_ym'})[
        ['city', 'open_ym']
    ].copy()
    out = out[~out['city'].isin(config.EXCLUDE_CITIES)]
    out['open_period'] = pd.PeriodIndex(
        out['open_ym'].astype(str).str.replace('/', '-'), freq='M'
    )
    return out


def load_population_long() -> pd.DataFrame:
    a4 = pd.read_excel(config.ATT4)
    a4 = a4.rename(columns={'城市名称': 'city'})
    a4 = a4[~a4['city'].isin(config.EXCLUDE_CITIES)]
    year_cols = [c for c in a4.columns if c != 'city']
    long = a4.melt(id_vars='city', value_vars=year_cols, var_name='year_label', value_name='pop')
    long['year'] = long['year_label'].astype(str).str.extract(r'(\d{4})').astype(int)
    long['pop'] = pd.to_numeric(long['pop'], errors='coerce')
    return long[['city', 'year', 'pop']]


def attach_exogenous(monthly: pd.DataFrame) -> pd.DataFrame:
    """挂开通年限与人口（按年匹配；预测年用持平人口）。"""
    open_df = load_open_year()
    pop = load_population_long()
    df = monthly.merge(open_df[['city', 'open_period']], on='city', how='left')
    # 运营年限（月）
    df['age_months'] = (df['period'] - df['open_period']).apply(
        lambda x: int(x.n) if pd.notna(x) else np.nan
    )
    df['age_years'] = df['age_months'] / 12.0

    # 人口：当年值；若无则向前填；2026+ 持平 POP_HOLD_YEAR
    pop_map = pop.set_index(['city', 'year'])['pop']
    hold = pop[pop['year'] == config.POP_HOLD_YEAR].set_index('city')['pop']

    def pop_for_row(r):
        y = int(r['year'])
        if y >= config.POP_HOLD_YEAR + 1:
            return hold.get(r['city'], np.nan)
        v = pop_map.get((r['city'], y), np.nan)
        if pd.isna(v):
            # 向前找最近年份
            hist = pop[(pop['city'] == r['city']) & (pop['year'] <= y)].sort_values('year')
            if len(hist):
                return float(hist.iloc[-1]['pop'])
        return float(v) if pd.notna(v) else np.nan

    df['pop'] = df.apply(pop_for_row, axis=1)
    df['log_pop'] = np.log(df['pop'].clip(lower=1.0))
    df['log_mileage'] = np.log(df['mileage'].clip(lower=1e-3))
    areas = pd.read_csv(config.DATA / '行政面积.csv').set_index('city', verify_integrity=True)['area_km2']
    official = pd.read_csv(config.DATA / '官方面积校正.csv').set_index('city', verify_integrity=True)['area_km2']
    areas.update(official)
    df['area_km2'] = df['city'].map(areas)
    if not (np.isfinite(df['area_km2']) & df['area_km2'].gt(0)).all():
        raise ValueError('行政面积缺失或无效')
    df['density'] = df['pop'] * 10000 / df['area_km2']  # 人/平方公里
    df['log_density'] = np.log(df['density'].clip(lower=1e-6))
    df['maturity'] = df['age_years']  # 成熟度主代理：运营年限
    return df


def result2_cities() -> list[str]:
    r2 = pd.read_excel(config.RESULT2_TEMPLATE)
    return r2.iloc[:, 0].astype(str).tolist()


def build_panel() -> pd.DataFrame:
    return attach_exogenous(load_monthly())


if __name__ == '__main__':
    p = build_panel()
    print(p.shape, p['city'].nunique(), p['ym'].min(), p['ym'].max())
    print('rho check median abs', p['rho_check_abs'].median())
    print(p.head(2).to_string())
