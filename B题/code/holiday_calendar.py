"""Shared State Council holiday / makeup calendar for Q1 attribution and Q2 day types.

Source file: 问题1/第1问_*/资料/外部事件日历.csv (类别 = 法定节假日 / 调休上班).
Day-type classification uses exact holiday ranges (no ±1 expansion).
Q1 anomaly attribution keeps its own ±1 expansion inside q1_audit.load_events.
"""

from pathlib import Path

import numpy as np
import pandas as pd

EVENT_FILE = (
    Path(__file__).resolve().parents[1]
    / '问题1' / '第1问_数据质量诊断与清洗' / '资料' / '外部事件日历.csv'
)


def load_holiday_events(path=EVENT_FILE):
    events = pd.read_csv(path, dtype=str, keep_default_na=False)
    events = events[events['类别'].isin(['法定节假日', '调休上班'])].copy()
    events['起'] = pd.to_datetime(events['起'])
    events['止'] = pd.to_datetime(events['止'])
    assert (events['止'] >= events['起']).all()
    return events.reset_index(drop=True)


def _date_set(events, category):
    days = []
    for row in events[events['类别'].eq(category)].itertuples():
        days.extend(pd.date_range(row.起, row.止, freq='D'))
    return set(pd.to_datetime(days))


def holiday_and_makeup_sets(path=EVENT_FILE):
    events = load_holiday_events(path)
    return _date_set(events, '法定节假日'), _date_set(events, '调休上班')


def classify_day_types(dates, path=EVENT_FILE):
    """法定节假日 > 调休上班 > 周末 > 工作日 (exact State Council days)."""
    holidays, makeup = holiday_and_makeup_sets(path)
    index = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)))
    weekday = index.weekday
    out = np.full(len(index), '工作日', dtype=object)
    out[weekday >= 5] = '周末'
    out[index.isin(makeup)] = '调休上班'
    out[index.isin(holidays)] = '法定节假日'
    return pd.Series(out, index=getattr(dates, 'index', None))


def day_type_for_problem(dates, path=EVENT_FILE):
    """题面三类：法定节假日 / 周末 / 工作日；调休并入工作日。"""
    raw = classify_day_types(dates, path)
    return raw.replace({'调休上班': '工作日'})


def spring_festival_windows(path=EVENT_FILE):
    """year -> (start, end) for 春节 rows in the event calendar."""
    events = load_holiday_events(path)
    spring = events[events['类别'].eq('法定节假日') & events['事件'].str.contains('春节')]
    out = {}
    for row in spring.itertuples():
        year = int(row.起.year if row.起.month <= 6 else row.止.year)
        out[year] = (row.起.strftime('%Y-%m-%d'), row.止.strftime('%Y-%m-%d'))
    return out


def named_holiday_windows(*names, path=EVENT_FILE):
    """List of (start, end) for holidays whose 事件 contains any of the names."""
    events = load_holiday_events(path)
    holidays = events[events['类别'].eq('法定节假日')]
    rows = []
    for row in holidays.itertuples():
        if any(name in row.事件 for name in names):
            rows.append((row.起.strftime('%Y-%m-%d'), row.止.strftime('%Y-%m-%d')))
    return rows
