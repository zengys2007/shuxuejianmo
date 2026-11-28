from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

Q = Path(__file__).resolve().parents[2]
ROOT = Q.parent
OUT = Path(__file__).resolve().parents[1] / '结果'
sys.path.insert(0, str(ROOT / 'code'))
from holiday_calendar import day_type_for_problem, classify_day_types


def load():
    d = pd.read_csv(next(Q.glob('第1问*/结果/日度客流及质量标记.csv')), parse_dates=['date'], low_memory=False)
    d['year'] = d.date.dt.year
    d['month'] = d.date.dt.month
    d['weekday'] = d.date.dt.weekday
    # Prefer panel columns written by q1_audit; fall back to shared calendar.
    if 'day_type' in d.columns and d['day_type'].notna().any():
        d['daytype'] = d['day_type']
    else:
        d['daytype'] = day_type_for_problem(d['date'])
    if 'day_type_detail' in d.columns and d['day_type_detail'].notna().any():
        d['daytype_detail'] = d['day_type_detail']
    else:
        d['daytype_detail'] = classify_day_types(d['date'])
    return d


def save(table, name):
    table.to_csv(OUT / (name + '.csv'), encoding='utf-8-sig')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    x = d.dropna(subset=['pax_raw']).copy()
    g = x.groupby('city').pax_raw
    summary = g.agg(['count', 'mean', 'std', 'skew', pd.Series.kurt])
    summary = summary.join(g.quantile([.05, .25, .5, .75, .95]).unstack())
    summary['CV'] = summary['std'] / summary['mean']
    summary['含插补均值'] = d.groupby('city').pax_final.mean()
    high = summary['mean'] >= summary['mean'].median()
    stable = summary.CV <= summary.CV.median()
    summary['类型'] = np.select(
        [high & stable, ~high & ~stable, high],
        ['高客流低波动', '低客流高波动', '高客流高波动'],
        '低客流低波动')
    save(summary, '城市分布与波动')
    day = (x.groupby(['city', 'daytype']).pax_raw
           .agg(['count', 'mean', 'median', 'std',
                 lambda v: v.quantile(.25), lambda v: v.quantile(.75)])
           .rename(columns={'<lambda_0>': 'P25', '<lambda_1>': 'P75'}))
    save(day, '日期类型分布')
    detail = (x.groupby(['city', 'daytype_detail']).pax_raw
              .agg(['count', 'mean', 'median', 'std',
                    lambda v: v.quantile(.25), lambda v: v.quantile(.75)])
              .rename(columns={'<lambda_0>': 'P25', '<lambda_1>': 'P75'}))
    save(detail, '日期类型分布_含调休明细')
    x['年月'] = x.date.dt.to_period('M')
    m = x.groupby(['city', '年月']).pax_raw.agg(['mean', 'count'])
    m['覆盖率'] = m['count'] / m.index.get_level_values(1).days_in_month
    save(m, '月度轨迹')
    good = m[m['覆盖率'] >= .8].reset_index()
    good['year'] = good['年月'].dt.year
    good['month'] = good['年月'].dt.month
    full = good.groupby(['city', 'year'])['mean'].transform('size').eq(12)
    seasonal = good[full].copy()
    seasonal['指数'] = 100 * seasonal['mean'] / seasonal.groupby(['city', 'year'])['mean'].transform('mean')
    season = seasonal.groupby(['city', 'month'])['指数'].mean().unstack()
    save(season, '月度季节指数')
    annual = good.groupby(['city', 'year'])['mean'].agg(['mean', 'count'])
    save(annual, '年度月均轨迹')
    breaks = d.loc[d.shift_candidate.eq(True),
                   ['city', 'date', 'shift_change', 'signal', 'km_delta', 'stations_delta']].copy()
    save(breaks.set_index(['city', 'date']), '结构变化候选')
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
    fig, axes = plt.subplots(6, 4, figsize=(15, 15), sharex=True, constrained_layout=True)
    for ax, (c, t) in zip(axes.flat, good.groupby('city')):
        line = t.set_index('年月')['mean'].reindex(pd.period_range('2019-01', '2026-10', freq='M'))
        ax.plot(line.index.to_timestamp(), line, color='#13665e', lw=1.4)
        ax.set_title(c)
        ax.grid(alpha=.2)
    fig.suptitle('各城市实测日客流的月均值（万人次，各面板纵轴独立）')
    fig.savefig(OUT / '24城长期趋势.png', dpi=145)
    plt.close(fig)
    assert len(summary) == 24 and summary['count'].sum() == 67532
    print(summary.groupby('类型').apply(lambda t: '、'.join(t.index), include_groups=False))
    print(season.median().round(1))
    print(annual['mean'].unstack().median().round(1))
    print(len(breaks))
    cross = (x.groupby(['city', 'daytype']).pax_raw.median()
             .groupby('daytype').median().reindex(['工作日', '周末', '法定节假日']))
    print(cross.round(2))


if __name__ == '__main__':
    main()
