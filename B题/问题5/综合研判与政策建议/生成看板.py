"""生成问题五决策 HTML 看板（风格对齐问题三/四）。"""

from __future__ import annotations

import html
import io
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

Q = Path(__file__).resolve().parent
OUT = Q / '结果'
sys.path.insert(0, str(Q / '代码'))
sys.path.insert(0, str(Q.parents[1] / 'code'))
from event_sensitivity import comparison_html

plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei'],
    'axes.unicode_minus': False,
    'svg.fonttype': 'none',
    'font.size': 10,
})

COLORS = ['#2f6f5e', '#a25737', '#3d5a80', '#bc6c25', '#6b705c', '#9a031e']


def figure(ax, title):
    if hasattr(ax, 'spines') and 'top' in getattr(ax, 'spines', {}):
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=0.18)
    buf = io.StringIO()
    ax.figure.savefig(buf, format='svg', bbox_inches='tight')
    plt.close(ax.figure)
    svg = buf.getvalue().split('<svg', 1)[1]
    ids = re.findall(r' id="([^"]+)"', svg)
    prefix = f'{figure.serial}_'
    figure.serial += 1
    for i in ids:
        svg = (
            svg.replace(f'id="{i}"', f'id="{prefix}{i}"')
            .replace(f'#{i}"', f'#{prefix}{i}"')
            .replace(f'#{i})', f'#{prefix}{i})')
        )
    return f'<svg role="img" aria-label="{html.escape(title)}"' + svg


figure.serial = 0


def table(headers, rows):
    head = ''.join(f'<th>{html.escape(str(h))}</th>' for h in headers)
    body = ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(str(x))}</td>' for x in row) + '</tr>'
        for row in rows
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def page(path: Path, title: str, label: str, sections: dict, intro: str):
    opts = ''.join(
        f'<option value="{i}">{html.escape(k)}</option>' for i, k in enumerate(sections)
    )
    body = ''.join(
        f'<section id="p{i}"' + (' hidden' if i else '') + f'>{v}</section>'
        for i, v in enumerate(sections.values())
    )
    content = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f5f7f4;color:#20352f;font:16px/1.6 "Microsoft YaHei",sans-serif}}
main{{max-width:1040px;margin:auto;padding:clamp(14px,4vw,44px)}}
h1{{font-size:clamp(25px,5vw,36px);line-height:1.2}}
h2{{margin:24px 0 8px;font-size:20px}}
p{{margin:8px 0 16px}}
.meta{{color:#4a665c;font-size:14px}}
select{{font:inherit;padding:7px 14px;border:1px solid #79998e;border-radius:5px;background:white}}
svg{{display:block;width:100%;height:auto;background:white;margin:8px 0 18px}}
.scroll{{overflow:auto}}
table{{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}}
td,th{{padding:7px 10px;border-bottom:1px solid #dde5df;white-space:nowrap;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
th{{color:#31584b;background:#e8f0eb}}
.pill{{display:inline-block;padding:2px 10px;margin-right:6px;background:#dceae3;border-radius:999px;font-size:13px}}
ul{{padding-left:1.2em}}
</style>
<main>
<h1>{html.escape(title)}</h1>
<p>{intro}</p>
<label>{html.escape(label)} <select id="pick">{opts}</select></label>
{body}
</main>
<script>
const pick=document.querySelector('select');
pick.onchange=()=>document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==pick.selectedIndex);
pick.onchange();
</script>
</html>'''
    path.write_text(content, encoding='utf-8')


def sec_overview(effects, metrics, bands):
    fri = effects.loc[effects['场景'] == '星期·周五']
    sun = effects.loc[effects['场景'] == '星期·周日']
    spring = effects.loc[effects['场景'] == '春节节中']
    snow = effects.loc[effects['场景'] == '雪']
    event = effects.loc[effects['场景'] == '体育赛事赛中']

    def v(df, col='效应%'):
        return f'{float(df.iloc[0][col]):.1f}' if len(df) else '—'

    pills = (
        f'<span class="pill">周五 {v(fri)}%</span>'
        f'<span class="pill">周日 {v(sun)}%</span>'
        f'<span class="pill">春节中 {v(spring)}%</span>'
        f'<span class="pill">赛中 {v(event)}%</span>'
        f'<span class="pill">有雪 {v(snow)}%</span>'
        f'<span class="pill">日MAPE {metrics["daily_mape"]:.1%}</span>'
        f'<span class="pill">月NMAE {metrics["monthly_nmae"]:.1%}</span>'
    )
    rows = [
        [r['对象'], r['带宽'], r['尾部城'], r['制度建议']]
        for _, r in bands.iterrows()
    ]
    return (
        '<h2>组合口径</h2>'
        '<p class="meta">运力 A+B · 节假日/赛事 A · 天气 C · 线路协调与政策 D+E。概括段不在本看板。</p>'
        f'<p>{pills}</p>'
        '<h2>预测使用边界（E）</h2>'
        + table(['对象', '带宽', '尾部城', '制度建议'], rows)
    )


def sec_capacity(effects, ratio_sum, ratio):
    week = effects[effects['主题'] == '运力配置'].copy()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    labels = week['场景'].str.replace('星期·', '', regex=False).tolist()
    vals = week['效应%'].tolist()
    colors = [COLORS[0] if v >= 0 else COLORS[1] for v in vals]
    ax.bar(labels, vals, color=colors)
    ax.axhline(0, color='#333', lw=0.8)
    ax.set_ylabel('相对周一 效应%')
    ax.set_title('星期效应 → 基础运力档（方案 A）')
    svg1 = figure(ax, '星期效应')

    fig, ax = plt.subplots(figsize=(8, 4.2))
    top = ratio_sum.head(12)
    ax.barh(top['city'][::-1], top['r中位'][::-1], color=COLORS[2])
    ax.axvline(1.0, color='#333', lw=0.9, ls='--')
    mape = float(ratio['mape阈值'].iloc[0]) if len(ratio) else 0.07
    ax.axvline(1 - mape, color=COLORS[1], lw=0.8, ls=':')
    ax.axvline(1 + mape, color=COLORS[1], lw=0.8, ls=':')
    ax.set_xlabel('r 中位数（预测/近窗同星期均值）')
    ax.set_title('2026-11 运力比 r 中位 · 前12城（虚线=1，点线=±MAPE）')
    svg2 = figure(ax, '运力比')

    # 触发分布
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    vc = ratio['触发'].value_counts()
    ax.bar(vc.index.astype(str), vc.values, color=COLORS[3])
    ax.set_ylabel('城·日数')
    ax.set_title('B 方案触发档分布')
    svg3 = figure(ax, '触发分布')

    a_rows = [
        [r['场景'], f"{r['效应%']}%", r['倍率m'], r['可操作措施']]
        for _, r in week.iterrows()
    ]
    b_rows = [
        [
            r['city'],
            f"{r['r中位']:.3f}",
            int(r['维持A档']),
            int(r['加一档']),
            int(r['加二档']),
        ]
        for _, r in ratio_sum.iterrows()
    ]
    return (
        '<h2>方案 A · 星期基础档</h2>'
        + svg1
        + table(['场景', '效应%', '倍率m', '措施'], a_rows)
        + '<h2>方案 B · 预测/常态比</h2>'
        + svg2
        + svg3
        + table(['城市', 'r中位', '维持A', '±1档', '±2档'], b_rows)
    )


def sec_holiday_event(effects, event_br):
    hol = effects[effects['主题'] == '节假日预案']
    ev = effects[effects['主题'] == '赛事预案']

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(hol['场景'], hol['效应%'], color=[COLORS[0] if x >= 0 else COLORS[1] for x in hol['效应%']])
    ax.axhline(0, color='#333', lw=0.8)
    ax.tick_params(axis='x', rotation=30)
    ax.set_ylabel('效应%')
    ax.set_title('节假日窗口效应（方案 A）')
    svg1 = figure(ax, '节假日')

    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(ev['场景'].str.replace('体育赛事', ''), ev['效应%'], color=COLORS[2])
    ax.axhline(0, color='#333', lw=0.8)
    ax.set_ylabel('效应%')
    ax.set_title('主办城赛事窗口（方案 A）')
    svg2 = figure(ax, '赛事')

    rows = [
        [r['场景'], f"{r['效应%']}%", r['倍率m'], r['可操作措施'], r['触发条件']]
        for _, r in pd.concat([hol, ev]).iterrows()
    ]
    br_rows = []
    if len(event_br):
        for _, r in event_br.iterrows():
            br_rows.append([r['变量'], f"{r['效应%']}%", r['倍率m'], f"{r['p值']:.4f}"])

    html_br = ''
    if br_rows:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        lab = [str(x).replace('体育赛事分项_', '') for x in event_br['变量']]
        ax.bar(lab, event_br['效应%'], color=COLORS[5])
        ax.axhline(0, color='#333', lw=0.8)
        ax.set_ylabel('效应%')
        ax.set_title('赛中分项（主办城）')
        svg3 = figure(ax, '分项')
        html_br = '<h2>赛中分项（原报告）</h2>' + svg3 + table(['变量', '效应%', '倍率', 'p值'], br_rows)

    factors_out = next((Q.parents[1] / '问题1').glob('第3问*/结果'))

    return (
        '<h2>节假日与赛事预案</h2>'
        + svg1
        + svg2
        + table(['场景', '效应%', '倍率', '措施', '触发'], rows)
        + html_br
        + comparison_html(factors_out)
    )


def sec_weather(effects):
    w = effects[effects['主题'] == '极端天气']
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.bar(w['场景'], w['效应%'], color=COLORS[1])
    ax.axhline(0, color='#333', lw=0.8)
    ax.set_ylabel('效应%')
    ax.set_title('极端天气关联（方案 C）')
    svg = figure(ax, '天气')
    rows = [
        [r['场景'], f"{r['效应%']}%", r['倍率m'], r['可操作措施'], r['触发条件']]
        for _, r in w.iterrows()
    ]
    note = (
        '<p class="meta">雪天客流下降 ≠ 等比例减列：需求下压但故障与安全风险上升，'
        '<b>备班优先于减列</b>。</p>'
    )
    return '<h2>预警分级</h2>' + note + svg + table(['场景', '效应%', '倍率', '措施', '触发'], rows)


def sec_policy(type_pol, roster, bullets):
    fig, ax = plt.subplots(figsize=(7.2, 4))
    x = np.arange(len(type_pol))
    w = 0.35
    ax.bar(x - w / 2, type_pol['rho'], width=w, label='ρ', color=COLORS[0])
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, type_pol['avg_growth'], width=w, label='增长', color=COLORS[3])
    ax.set_xticks(x)
    ax.set_xticklabels(type_pol['类型'], rotation=15)
    ax.set_ylabel('ρ')
    ax2.set_ylabel('avg_growth')
    ax.set_title('四类中心：强度 vs 近窗增长（方案 D）')
    ax.legend(loc='upper left')
    ax2.legend(loc='upper right')
    svg = figure(ax, '分型')

    # 升降期堆叠
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bottom = np.zeros(len(type_pol))
    for i, ph in enumerate(['上升期', '平稳', '下降期']):
        vals = type_pol[ph].to_numpy(dtype=float)
        ax.bar(type_pol['类型'], vals, bottom=bottom, label=ph, color=COLORS[i])
        bottom += vals
    ax.legend()
    ax.set_ylabel('城数')
    ax.set_title('类内升降期构成')
    ax.tick_params(axis='x', rotation=15)
    svg2 = figure(ax, '升降期')

    rows = [
        [
            r['类型'],
            int(r['城数']),
            r['rho'],
            r['mileage'],
            f"{int(r['上升期'])}/{int(r['下降期'])}/{int(r['平稳'])}",
            r['政策要点'],
        ]
        for _, r in type_pol.iterrows()
    ]
    city_rows = [
        [r['city'], r['type_name'], r['phase']]
        for _, r in roster.sort_values(['type_name', 'city']).iterrows()
    ]
    ul = '<ul>' + ''.join(f'<li>{html.escape(b)}</li>' for b in bullets) + '</ul>'
    return (
        '<h2>分型协调与政策（D）</h2>'
        + svg
        + svg2
        + table(['类型', '城数', 'ρ', '里程', '升/降/平', '政策要点'], rows)
        + '<h2>政策建议条目（D+E）</h2>'
        + ul
        + '<h2>城名单</h2>'
        + table(['城市', '类型', '升降期'], city_rows)
    )


def sec_master(summary):
    rows = [
        [r['主题'], r['方案'], r['场景'], r['量化依据'], r['可操作措施'], r['触发条件']]
        for _, r in summary.iterrows()
    ]
    return '<h2>措施总表（论文粘贴）</h2>' + table(
        ['主题', '方案', '场景', '量化依据', '措施', '触发'], rows
    )


def main():
    effects = pd.read_csv(OUT / '效应倍率表.csv')
    event_br = pd.read_csv(OUT / '赛事分项倍率.csv')
    ratio = pd.read_csv(OUT / '运力比_日度明细.csv')
    ratio_sum = pd.read_csv(OUT / '运力比_分城摘要.csv')
    type_pol = pd.read_csv(OUT / '分型政策表.csv')
    roster = pd.read_csv(OUT / '城名单_政策.csv')
    bands = pd.read_csv(OUT / '预测带宽.csv')
    summary = pd.read_csv(OUT / '措施总表.csv')
    metrics = json.loads((OUT / '上游指标.json').read_text(encoding='utf-8'))
    bullets = json.loads((OUT / '政策建议条目.json').read_text(encoding='utf-8'))

    sections = {
        '总览': sec_overview(effects, metrics, bands),
        '运力配置 A+B': sec_capacity(effects, ratio_sum, ratio),
        '节假日与赛事 A': sec_holiday_event(effects, event_br),
        '极端天气 C': sec_weather(effects),
        '分型与政策 D+E': sec_policy(type_pol, roster, bullets),
        '措施总表': sec_master(summary),
    }
    page(
        OUT / '问题五决策看板.html',
        '问题五 · 决策措施与量化依据',
        '查看板块',
        sections,
        '围绕运力、节假日/赛事、极端天气、线路协调给出可操作措施；'
        '量化来自问题1效应%、问题2/3误差带与问题4分型。概括段请见论文正文。',
    )
    print('看板 →', OUT / '问题五决策看板.html')


if __name__ == '__main__':
    main()
