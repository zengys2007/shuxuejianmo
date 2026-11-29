"""落盘分析要点与措施总表 Markdown。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config
from load_upstream import load_select_metrics
from multipliers import build_event_breakdown_table
from policy import build_policy_bullets


def write_measures_md(
    effects: pd.DataFrame,
    ratio_sum: pd.DataFrame,
    type_pol: pd.DataFrame,
    bands: pd.DataFrame,
    path: Path | None = None,
    *,
    event_multipliers: pd.DataFrame | None = None,
) -> Path:
    path = path or (config.OUT / '措施与量化依据.md')
    m = load_select_metrics()
    bullets = build_policy_bullets()
    if event_multipliers is None:
        event_multipliers = build_event_breakdown_table()
    event_display = event_multipliers.assign(
        **{
            '赛中客流条件关联': event_multipliers['效应%'].map('{:+.2f}%'.format),
            '需求倍率 m': event_multipliers['倍率m'].map('{:.4f}'.format),
        }
    )

    lines = [
        '# 问题五 · 可操作措施与量化依据（此外部分）',
        '',
        '> 概括段由正文自行撰写。本文件由 `代码/run_all.py` 根据问题1–4结果自动生成。',
        '> 组合：**运力 A+B；节假日/赛事 A；天气 C；线路协调与政策 D+E**。',
        '',
        r'**口径**：倍率 \(m=1+\mathrm{效应\%}/100\)；B 方案 \(r=\hat y/\bar y_{DOW}\)（近 '
        f'{config.BASELINE_WEEKS} 周同星期实测均值）；触发阈值取问题2 MAPE≈{m["daily_mape"]:.1%}。'
        '均为预案带宽，不作净因果断言。',
        '',
        '## 1. 效应倍率总表（A/C）',
        '',
        _md_table(
            effects,
            ['主题', '场景', '方案', '效应%', '倍率m', 'p值', '可操作措施', '触发条件', '作用对象'],
        ),
        '',
        '### 赛事分项需求倍率（方案 A）',
        '',
        '采用城市×年×月固定效应的赛中分项估计，按 m = 1 + 效应% / 100 换算，用于主办城赛期客流情景测算。',
        '',
        _md_table(event_display, ['赛事', '赛中客流条件关联', '需求倍率 m']),
        '',
        '## 2. 预测/常态比摘要（B，2026-11）',
        '',
        f'- 触发：`|r-1|≤{m["daily_mape"]:.1%}` 维持 A 档；'
        f'`<{config.BAND2:.0%}` 为 ±1 档；否则 ±2 档。',
        f'- 日回测 MAPE={m["daily_mape"]:.1%}；尾部城：{m["daily_worst3"]}。',
        '',
        _md_table(
            ratio_sum.head(24),
            ['city', '日数', 'r中位', 'r均值', '维持A档', '加一档', '加二档'],
        ),
        '',
        '明细见 `运力比_日度明细.csv`。',
        '',
        '## 3. 分型协调与政策（D）',
        '',
        _md_table(
            type_pol,
            ['类型', '城数', 'rho', 'mileage', 'avg_growth', '上升期', '下降期', '平稳', '协调规则', '政策要点'],
        ),
        '',
        '## 4. 预测使用边界（E）',
        '',
        _md_table(bands, ['对象', '带宽', '误差指标', '数值', '尾部城', '制度建议']),
        '',
        '## 5. 政策建议条目',
        '',
    ]
    for i, b in enumerate(bullets, 1):
        lines.append(f'{i}. {b}')
    lines.append('')
    lines.extend(['', '## 数据来源', '', '客运强度取附件 2，人口取附件 4。行政面积中 4 城采用政府发布值，50 城采用 DataV.GeoAtlas 边界估算。[人口密度定义与逐城面积出处](../../../问题3/月客运强度预测/资料/人口密度数据来源.md)'])
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def write_analysis_points(
    effects: pd.DataFrame,
    ratio_sum: pd.DataFrame,
    type_pol: pd.DataFrame,
    bands: pd.DataFrame,
) -> Path:
    m = load_select_metrics()
    fri = effects.loc[effects['场景'] == '星期·周五', '效应%']
    sun = effects.loc[effects['场景'] == '星期·周日', '效应%']
    spring = effects.loc[effects['场景'] == '春节节中', '效应%']
    snow = effects.loc[effects['场景'] == '雪', '效应%']
    event = effects.loc[effects['场景'] == '体育赛事赛中', '效应%']

    lines = [
        '# 问题五分析要点',
        '',
        '## 口径',
        '- 不新开预测/聚类模型；汇总问题1效应、问题2/3误差带、问题4分型。',
        '- 运力=A+B；节假日/赛事=A；天气=C；线路协调与政策=D+E。',
        f'- B 基准：预测日前 {config.BASELINE_WEEKS} 周同星期实测均值；MAPE 阈值='
        f'{m["daily_mape"]:.4f}。',
        '',
        '## 关键数字',
        f'- 周五/周日效应%：{float(fri.iloc[0]) if len(fri) else "NA"} / '
        f'{float(sun.iloc[0]) if len(sun) else "NA"}',
        f'- 春节节中效应%：{float(spring.iloc[0]) if len(spring) else "NA"}',
        f'- 赛中效应%：{float(event.iloc[0]) if len(event) else "NA"}',
        f'- 有雪效应%：{float(snow.iloc[0]) if len(snow) else "NA"}',
        f'- 日 MAPE / 月 NMAE：{m["daily_mape"]:.4f} / {m["monthly_nmae"]:.4f}',
        '',
        '## 交付',
        '- `效应倍率表.csv` / `赛事分项倍率.csv` / `运力比_日度明细.csv` / `运力比_分城摘要.csv`',
        '- `分型政策表.csv` / `城名单_政策.csv` / `预测带宽.csv`',
        '- `措施与量化依据.md` / `问题五决策看板.html`',
        '',
        '## 边界',
        '- 赛事分项需求倍率采用城市×年×月固定效应的赛中估计，供主办城赛期客流情景测算。B 的 r 落在 MAPE 内视为噪声。',
        '- 城级数据不支持线间 OD，协调规则落在类型→走廊优先级。',
        '',
    ]
    path = config.OUT / '分析要点.md'
    lines.extend(['', '## 数据来源', '', '客运强度取附件 2，人口取附件 4。行政面积中 4 城采用政府发布值，50 城采用 DataV.GeoAtlas 边界估算。[人口密度定义与逐城面积出处](../../../问题3/月客运强度预测/资料/人口密度数据来源.md)'])
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def _md_table(df: pd.DataFrame, cols: list[str]) -> str:
    use = [c for c in cols if c in df.columns]
    if not use or df.empty:
        return '_（无数据）_'
    sub = df[use].copy()
    head = '| ' + ' | '.join(use) + ' |'
    sep = '| ' + ' | '.join(['---'] * len(use)) + ' |'
    body = []
    for _, r in sub.iterrows():
        body.append('| ' + ' | '.join(str(r[c]) for c in use) + ' |')
    return '\n'.join([head, sep, *body])
