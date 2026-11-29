"""读取问题 1–4 上游结果。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import config


def _effects_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    name_col = df.columns[0]
    return df.rename(columns={name_col: '变量'})


def load_effects() -> pd.DataFrame:
    return _effects_table(config.Q1_EFFECTS)


def load_event_breakdown() -> pd.DataFrame:
    return pd.read_csv(config.Q1_EVENT_BREAKDOWN, usecols=['赛事', '城市年月固定效应%']).rename(
        columns={'城市年月固定效应%': '效应%'}
    )


def effect_lookup(df: pd.DataFrame, key: str) -> dict:
    row = df.loc[df['变量'] == key]
    if row.empty:
        raise KeyError(key)
    r = row.iloc[0]
    return {
        '变量': key,
        '效应%': float(r['效应%']),
        '下限%': float(r['下限%']),
        '上限%': float(r['上限%']),
        'p值': float(r['p值']),
        '倍率': 1.0 + float(r['效应%']) / 100.0,
    }


def load_select_metrics() -> dict:
    q2 = json.loads(config.Q2_SELECT.read_text(encoding='utf-8'))
    q3 = json.loads(config.Q3_SELECT.read_text(encoding='utf-8'))
    return {
        'daily_mape': float(q2['winner']['mape']),
        'daily_nmae': float(q2['winner']['nmae']),
        'daily_worst3': q2['winner']['worst3'],
        'daily_winner': q2['winner'],
        'monthly_nmae': float(q3['winner']['nmae']),
        'monthly_mape': float(q3['winner']['mape']),
        'monthly_worst3': q3['winner']['worst3'],
        'monthly_winner': q3['winner'],
    }


def load_q2_forecast() -> pd.DataFrame:
    return pd.read_csv(config.Q2_PRED, parse_dates=['date'])


def load_daily_panel() -> pd.DataFrame:
    return pd.read_csv(
        config.Q1_DAILY, usecols=['city', 'date', 'pax_raw'], parse_dates=['date']
    )


def load_typing() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(config.Q4_ROSTER), pd.read_csv(config.Q4_CENTERS)


def load_rise_fall() -> pd.DataFrame:
    return pd.read_csv(config.Q3_RISE_FALL)


def load_city_backtest_errors() -> pd.DataFrame:
    if not config.Q2_CITY_ERR.exists():
        return pd.DataFrame()
    return pd.read_csv(config.Q2_CITY_ERR)
