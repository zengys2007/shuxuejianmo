from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
from scipy.stats import t

ITEM = Path(__file__).resolve().parents[1]
Q = ITEM.parent
sys.path.insert(0, str(next(Q.glob('第2问*/代码'))))
from distributions import load as load_daily, ROOT
from q1_data_cleaning import HOLIDAYS_OTHER, PANDEMIC_PHASES, SPRING_FESTIVAL
from event_sensitivity import HEADERS, comparison_note, comparison_rows

EVENT_CALENDAR = ITEM / '资料' / '赛事日历.csv'


def load():
    d = load_daily()
    if 'phase' in d:
        return d
    d['phase'] = '普通日'
    holidays = {'春节': SPRING_FESTIVAL.values(), **HOLIDAYS_OTHER}
    week = pd.Timedelta(days=7)
    for name, windows in holidays.items():
        for start, stop in windows:
            start, stop = pd.Timestamp(start), pd.Timestamp(stop)
            d.loc[d.date.ge(start - week) & d.date.lt(start), 'phase'] = name + '节前'
            d.loc[d.date.between(start, stop), 'phase'] = name + '节中'
            d.loc[d.date.gt(stop) & d.date.le(stop + week), 'phase'] = name + '节后'
    return d


def load_events():
    events = pd.read_csv(EVENT_CALENDAR, parse_dates=['赛期起', '赛期止'])
    assert list(events['主办城']) == ['武汉', '西安', '北京', '杭州']
    return events


def attach_events(frame, events=None):
    d = frame.copy()
    events = load_events() if events is None else events
    d['体育赛事阶段'] = '非赛事窗口'
    d['体育赛事分项'] = '非赛事窗口'
    for _, row in events.iterrows():
        host = row['主办城']
        start, stop = row['赛期起'], row['赛期止']
        host_days = d.city.eq(host)
        pre = host_days & d.date.between(start - pd.Timedelta(days=7), start - pd.Timedelta(days=1))
        mid = host_days & d.date.between(start, stop)
        post = host_days & d.date.between(stop + pd.Timedelta(days=1), stop + pd.Timedelta(days=7))
        d.loc[pre, '体育赛事阶段'] = '体育赛事赛前'
        d.loc[mid, '体育赛事阶段'] = '体育赛事赛中'
        d.loc[post, '体育赛事阶段'] = '体育赛事赛后'
        d.loc[mid, '体育赛事分项'] = row['赛事']
    return d


def regression(y, design, groups=None):
    y = np.asarray(y, dtype=float)
    X = design.to_numpy(dtype=float)
    n, p = X.shape
    b, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    assert rank == p
    e = y - X @ b
    bread = np.linalg.inv(X.T @ X)
    scores = X * e[:, None]
    if groups is None:
        leverage = ((X @ bread) * X).sum(axis=1)
        scores /= 1 - leverage[:, None]
        df = n - p
        adjust = 1
    else:
        scores = pd.DataFrame(scores).groupby(np.asarray(groups)).sum().to_numpy()
        df = len(scores) - 1
        adjust = (df + 1) / df * (n - 1) / (n - p)
    se = np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread) * adjust)
    margin = t.ppf(.975, df) * se
    return pd.DataFrame({
        '系数': b,
        '效应%': 100 * np.expm1(b),
        '下限%': 100 * np.expm1(b - margin),
        '上限%': 100 * np.expm1(b + margin),
        'p值': 2 * t.sf(np.abs(b / se), df),
    }, index=design.columns)


def estimate_daily(frame, events=None):
    d = attach_events(frame, events)
    d['疫情阶段'] = '其他日期'
    for a, b, label in PANDEMIC_PHASES:
        d.loc[d.date.between(a, b), '疫情阶段'] = label
    X = pd.DataFrame({
        '常数': 1.,
        '雨': d.weather_raw.str.contains('雨'),
        '雪': d.weather_raw.str.contains('雪'),
        '降水每10毫米': d.precip / 10,
        '日均温代理每10度': (d.temp_min + d.temp_max) / 20,
        '最高温至少35度': d.temp_max >= 35,
        '最低温至多负10度': d.temp_min <= -10,
        '运营里程对数': np.log1p(d.km_raw),
    }, index=d.index)
    for name, reference in [
        ('weekday', 0),
        ('phase', '普通日'),
        ('体育赛事阶段', '非赛事窗口'),
        ('疫情阶段', '其他日期'),
        ('city', '上海'),
        ('year', 2019),
        ('month', 1),
    ]:
        block = pd.get_dummies(d[name]).drop(columns=reference).add_prefix(name + '_')
        X = X.join(block)
    return regression(np.log1p(d.pax_raw.to_numpy()), X, d.city), d


def event_design(frame, events):
    """Same controls, but replace pooled event phases with per-event mid-window dummies."""
    d = attach_events(frame, events)
    d['疫情阶段'] = '其他日期'
    for a, b, label in PANDEMIC_PHASES:
        d.loc[d.date.between(a, b), '疫情阶段'] = label
    X = pd.DataFrame({
        '常数': 1.,
        '雨': d.weather_raw.str.contains('雨'),
        '雪': d.weather_raw.str.contains('雪'),
        '降水每10毫米': d.precip / 10,
        '日均温代理每10度': (d.temp_min + d.temp_max) / 20,
        '最高温至少35度': d.temp_max >= 35,
        '最低温至多负10度': d.temp_min <= -10,
        '运营里程对数': np.log1p(d.km_raw),
    }, index=d.index)
    for name, reference in [
        ('weekday', 0),
        ('phase', '普通日'),
        ('体育赛事分项', '非赛事窗口'),
        ('疫情阶段', '其他日期'),
        ('city', '上海'),
        ('year', 2019),
        ('month', 1),
    ]:
        block = pd.get_dummies(d[name]).drop(columns=reference).add_prefix(name + '_')
        X = X.join(block)
    # Keep pre/post as pooled so the mid-event dummies are not absorbing adjacent holiday-like shifts alone.
    pre = d['体育赛事阶段'].eq('体育赛事赛前').astype(float).rename('体育赛事赛前')
    post = d['体育赛事阶段'].eq('体育赛事赛后').astype(float).rename('体育赛事赛后')
    X = X.join(pre).join(post)
    return d, X


def estimate_event_breakdown(frame, events):
    d, X = event_design(frame, events)
    return regression(np.log1p(d.pax_raw.to_numpy()), X, d.city)


def write_event_sensitivity(frame, events, out):
    d, X = event_design(frame, events)
    y = np.log1p(d.pax_raw)
    within = X.drop(columns=['常数', *[k for k in X if k.startswith(('city_', 'year_', 'month_'))]]).astype(float)
    keys = [d.city, d.year, d.month]
    within -= within.groupby(keys).transform('mean')
    within_y = y - y.groupby(keys).transform('mean')
    without_holiday = X.drop(columns=[k for k in X if k.startswith('phase_国庆')])
    event_columns = ['体育赛事分项_' + name for name in events['赛事']]

    def estimates(design, response):
        coefficients, _, rank, _ = np.linalg.lstsq(design.to_numpy(float), response, rcond=None)
        if rank != len(design.columns):
            raise ValueError('赛事分项复核设计矩阵不满秩')
        return pd.Series(100 * np.expm1(coefficients), index=design.columns)

    # Some controls are absorbed or collinear after demeaning. Partial out their
    # span first, then check that the four event coefficients are identified.
    controls = within.drop(columns=event_columns).to_numpy(float)
    targets = np.column_stack([within_y, within[event_columns].to_numpy()])
    fitted = controls @ np.linalg.lstsq(controls, targets, rcond=None)[0]
    residuals = targets - fitted
    within_estimates = estimates(pd.DataFrame(residuals[:, 1:], columns=event_columns), residuals[:, 0])

    local = d[d['体育赛事分项'].isin(events['赛事'])].groupby('体育赛事分项')[['pax_raw', 'baseline']].sum()
    result = pd.DataFrame({
        '重建节假日基准%': estimates(X, y),
        '城市年月固定效应%': within_estimates,
        '移除国庆控制%': estimates(without_holiday, y),
    }).loc[event_columns]
    result.index = events['赛事'].tolist()
    result['同星期局部基线偏离%'] = 100 * (local.pax_raw / local.baseline - 1)
    result.to_csv(out / '赛事分项基准复核.csv', encoding='utf-8-sig', index_label='赛事')


def write_report(effects, breakdown, exposure, events):
    def fmt(row):
        p = row['p值']
        ptext = 'p<0.001' if p < 0.001 else f'p={p:.3f}'
        return f"{row['效应%']:+.1f}%（95% CI {row['下限%']:.1f}% 至 {row['上限%']:.1f}%，{ptext}）"

    keys = {
        'weekday_4': '周五', 'weekday_5': '周六', 'weekday_6': '周日',
        'phase_春节节前': '春节节前', 'phase_春节节中': '春节节中', 'phase_春节节后': '春节节后',
        'phase_五一节前': '五一节前', 'phase_五一节中': '五一节中', 'phase_五一节后': '五一节后',
        'phase_国庆节前': '国庆节前', 'phase_国庆节中': '国庆节中', 'phase_国庆节后': '国庆节后',
        '体育赛事阶段_体育赛事赛前': '赛事赛前',
        '体育赛事阶段_体育赛事赛中': '赛事赛中',
        '体育赛事阶段_体育赛事赛后': '赛事赛后',
        '降水每10毫米': '降水', '雪': '有雪', '最高温至少35度': '高温',
        '疫情阶段_疫情第一波（武汉封城至解封）': '第一波',
        '疫情阶段_防控转段与感染高峰': '防控转段',
    }
    sport = (
        f"赛前 {fmt(effects.loc['体育赛事阶段_体育赛事赛前'])}；"
        f"赛中 {fmt(effects.loc['体育赛事阶段_体育赛事赛中'])}；"
        f"赛后 {fmt(effects.loc['体育赛事阶段_体育赛事赛后'])}"
    )
    per_event = '；'.join(
        f"{name} {fmt(breakdown.loc['体育赛事分项_' + name])}"
        for name in events['赛事']
    )
    counts = exposure.groupby('体育赛事分项').size()
    count_line = '、'.join(f'{name} {counts.get(name, 0)} 日' for name in events['赛事'])

    text = f'''# 影响日客流的七类因素

日模型使用 67,532 条实测城市日，以 log(1+客流) 为响应，加入城市、年份、月份、星期固定效应及线网里程、节日、**重大体育赛事窗口**、天气和疫情阶段变量。下表的日度百分比是 100×[exp(系数)−1]，表示其他条件相同时“1+客流”的相对差异。置信区间按城市聚类，采用 23 个自由度的 t 分布；显著性为未经多重比较校正的双侧检验。多个城市同期受到共同冲击，按城市聚类可能低估共同时间冲击的不确定性。模型支持条件关联，政策、赛事或天气的因果效应还需更强的识别设计。

| 因素 | 估计量级和方向 | 解释与显著性 |
|---|---|---|
| 星期 | 相对周一，周五 {effects.loc['weekday_4', '效应%']:+.1f}%，周六 {effects.loc['weekday_5', '效应%']:+.1f}%，周日 {effects.loc['weekday_6', '效应%']:+.1f}% | 普通周末客流较低，周五相对突出 |
| 三大节日 | 春节前七日 {effects.loc['phase_春节节前', '效应%']:+.1f}%，节中 {effects.loc['phase_春节节中', '效应%']:+.1f}%，节后七日 {effects.loc['phase_春节节后', '效应%']:+.1f}%；五一对应 {effects.loc['phase_五一节前', '效应%']:+.1f}% / {effects.loc['phase_五一节中', '效应%']:+.1f}% / {effects.loc['phase_五一节后', '效应%']:+.1f}%；国庆对应 {effects.loc['phase_国庆节前', '效应%']:+.1f}% / {effects.loc['phase_国庆节中', '效应%']:+.1f}% / {effects.loc['phase_国庆节后', '效应%']:+.1f}% | 参照为节前中后窗口以外的日期。窗口来自本地旧脚本，包含近似假期边界 |
| 重大体育赛事 | {sport} | 仅标记题面四场赛事的**主办城 × 公开赛期**（及赛前/后各 7 日）。暴露日数：{count_line}。分项赛中：{per_event}。来源与口径见[重大体育赛事日历](../资料/重大体育赛事日历.md) |
| 天气 | 降水每增加 10 毫米关联 {effects.loc['降水每10毫米', '效应%']:+.2f}%；有雪 {effects.loc['雪', '效应%']:+.1f}%；最高温至少 35℃ {effects.loc['最高温至少35度', '效应%']:+.1f}% | 同时控制降水量后的雨天标记与温度代理见系数表 |
| 疫情时期 | 第一波窗口 {effects.loc['疫情阶段_疫情第一波（武汉封城至解封）', '效应%']:+.1f}%；防控转段窗口 {effects.loc['疫情阶段_防控转段与感染高峰', '效应%']:+.1f}% | 采用项目已有统一日期窗口。附件没有逐城逐日政策暴露或强度 |
| 运营年限 | 见截面模型 | 24 城横截面，控制人口 |
| 人口规模 | 见截面模型 | 城际规模关系 |

**体育赛事识别。** 赛期取开闭幕式公开日期；冬奥仅标记北京（张家口不在 24 城）；十四运会仅标记西安。日历 CSV 与链接清单见资料目录。估计不能分离观赛出行、交通管制、假期重叠与自愿减少出行。

{event_comparison_markdown(ITEM / '结果')}

**人口与年限的估计口径。** 在城市和年份固定效应下，运营年限与开通时间及年份近乎共线。为独立展示城际差异，采用附件 4 最新可用完整人口年度 2025 年，回归 24 城日均客流的自然对数对人口对数与运营年限，使用 HC3 异方差稳健区间，残差自由度 21。人口按题末说明解释为含县和代管县级市的全市常住人口，运营年限从附件 3 开通月份首日计至年末。模型没有控制所有城际差异。

[日度模型全部系数、区间和 p 值](日度条件关联.csv) · [赛事分项系数](赛事分项条件关联.csv) · [人口与年限模型](城市规模与年限关联.csv) · [城市截面输入](2025城市截面.csv) · [赛事来源说明](../资料/重大体育赛事日历.md)
'''
    (ITEM / '结果' / '分析报告.md').write_text(text, encoding='utf-8')


def event_comparison_markdown(out):
    rows = ['| ' + ' | '.join(row) + ' |' for row in [HEADERS, ['---', '---:', '---:'], *comparison_rows(out)]]
    return '\n'.join(['## 赛事分项的基准复核', '', *rows, '', comparison_note(out), '',
                      '[复核数据](赛事分项基准复核.csv)'])


def main(event_sensitivity_only=False):
    out = ITEM / '结果'
    out.mkdir(parents=True, exist_ok=True)
    events = load_events()
    d = load().dropna(subset=['pax_raw', 'precip', 'temp_max', 'temp_min', 'weather_raw', 'km_raw']).copy()
    write_event_sensitivity(d, events, out)
    if event_sensitivity_only:
        return
    effects, exposure = estimate_daily(d, events)
    effects.to_csv(out / '日度条件关联.csv', encoding='utf-8-sig')
    breakdown = estimate_event_breakdown(d, events)
    breakdown.to_csv(out / '赛事分项条件关联.csv', encoding='utf-8-sig')
    exposure.loc[exposure['体育赛事阶段'].ne('非赛事窗口'), [
        'city', 'date', 'pax_raw', '体育赛事阶段', '体育赛事分项'
    ]].to_csv(out / '赛事暴露日明细.csv', index=False, encoding='utf-8-sig')

    pop = pd.read_excel(ROOT / '附件/附件4.xlsx').set_index('城市名称')
    starts = pd.read_excel(ROOT / '附件/附件3.xlsx').set_index('城市名称').iloc[:, 0]
    x = d[d.year.eq(2025)].groupby('city').pax_raw.agg(['mean', 'count'])
    x['人口万人'] = pop.iloc[:, -1].reindex(x.index)
    x['运营年限'] = (pd.Timestamp('2025-12-31') - pd.to_datetime(starts.reindex(x.index), format='%Y-%m')).dt.days / 365.25
    assert len(x) == 24 and x.notna().all().all()
    x.to_csv(out / '2025城市截面.csv', encoding='utf-8-sig')
    Z = pd.DataFrame({'常数': 1., '人口增加10%': np.log(x['人口万人']) / np.log(1.1), '运营年限增加5年': x['运营年限'] / 5})
    cross = regression(np.log(x['mean']), Z)
    cross.to_csv(out / '城市规模与年限关联.csv', encoding='utf-8-sig')
    write_report(effects, breakdown, exposure, events)
    sport = effects.loc[[
        '体育赛事阶段_体育赛事赛前', '体育赛事阶段_体育赛事赛中', '体育赛事阶段_体育赛事赛后'
    ], ['效应%', '下限%', '上限%', 'p值']]
    print(len(d))
    print(sport.round(3).to_string())
    print(breakdown.filter(like='体育赛事', axis=0)[['效应%', 'p值']].round(3).to_string())
    print(cross.round(3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--event-sensitivity-only', action='store_true', help='仅生成赛事分项基准复核表')
    main(parser.parse_args().event_sensitivity_only)
