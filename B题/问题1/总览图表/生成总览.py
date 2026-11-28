"""Rebuild the offline visual overview from the results of question one."""
from html import escape
from math import ceil
from pathlib import Path
from string import Template

import pandas as pd
from 城市图 import render as cities
from 因素图 import render as factors

Q = Path(__file__).resolve().parents[1]
FIRST = next(Q.glob('第1问*/结果'))

COLORS=['#006b59','#ad571e','#4b60a4','#972f63']


def line_plot(frame, unit, ticks, step, title):
    left,right,top,bottom=52,523,24,192
    limit=max(step,ceil(float(frame.max().max())/step)*step)
    x=lambda i:left+(right-left)*i/(len(frame)-1)
    y=lambda value:bottom-(bottom-top)*value/limit
    svg=[f'<svg role="img" aria-label="{escape(title)}" viewBox="0 0 562 229" style="width:100%;height:auto"><text x="6" y="16">{unit}</text>']
    for value in range(0,limit+1,step):
        svg.append(f'<line x1="{left}" x2="{right}" y1="{y(value)}" y2="{y(value)}" stroke="#dde5df"/><text x="{left-5}" y="{y(value)+4}" text-anchor="end">{value}</text>')
    for i in ticks:
        svg.append(f'<text x="{x(i)}" y="216" text-anchor="middle">{escape(str(frame.index[i]))}</text>')
    legend=[]
    for col,color,dash in zip(frame.columns,COLORS,['','8 3','3 3','10 3 2 3']):
        points=' '.join(f'{x(i):.2f},{y(v):.2f}' for i,v in enumerate(frame[col]))
        svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" stroke-dasharray="{dash}" fill="none"/>')
        for i,v in enumerate(frame[col]):
            svg.append(f'<circle cx="{x(i):.2f}" cy="{y(v):.2f}" r="{3.4 if len(frame)<10 else 2}" fill="{color}"><title>{escape(str(frame.index[i]))} · {col}：{v:g}{unit}</title></circle>')
        legend.append(f'<span style="color:{color}">━ {col}</span>')
    return ''.join(svg)+'</svg><div class="linekeys">'+''.join(legend)+'</div>'


def gap_charts():
    daily = pd.read_csv(FIRST/'日度客流及质量标记.csv',usecols=['source','quality_note','date'])
    counts=daily.source.value_counts()
    observed=counts['附件1原值']
    missing=len(daily)-observed
    estimates=counts[counts.index.str.contains('模型估计')].sum()
    low=daily.quality_note.fillna('').str.contains('低置信').sum()
    source=daily.source.mask(daily.source.str.contains('模型估计'),'模型估计')
    monthly=pd.crosstab(daily.date.str[:7],source)[['模型估计','未运营期','月度为零推导','开通月内状态待核']]
    assert monthly.sum().sum()==missing
    timeline=line_plot(monthly,'城市日',[0,24,48,72,len(monthly)-1],20,'逐月缺少日记录的处理情况')
    scores=pd.read_csv(FIRST/'选模复核_分层.csv')
    bands=['1–3 天','4–14 天','15–30 天','31–60 天','61–90 天']
    subset=scores[scores.验证.eq('留一城市') & scores.缺口组.isin(bands)]
    graphs=[]
    for metric in ['平均NMAE','P90']:
        frame=subset.pivot(index='缺口组',columns='方案',values=metric).loc[bands,[f'固定M{i}' for i in range(4)]]
        frame.columns=['M0 线性','M1 傅里叶','M2 B 样条','M3 GAM']
        graphs.append(line_plot(frame,'%',range(5),5,metric+'随缺口长度变化'))
    return f'''<div class="panes"><article><h3>缺少日记录的处理情况 · 按月</h3><p>全期实测 {observed:,} 个城市日，缺少日记录 {missing:,} 个。横轴为年月。</p>
    {timeline}<small>{estimates} 天采用模型估计，其中 {low} 天已有低置信标记。</small></article>
    <article><h3>四模型误差 · 按内部缺口长度</h3><label>误差指标 <select id="error-view"><option>平均归一化误差</option><option>P90 归一化误差</option></select></label>
    <div id="avg-line">{graphs[0]}</div><div id="p90-line" hidden>{graphs[1]}</div>
    <small>点为各长度组的统计值。P90 表示九成区间的误差低于该值。首尾单侧缺口另见模型复核。</small></article></div>
    <script>document.querySelector('#error-view').onchange=function(){{document.querySelector('#avg-line').hidden=!!this.selectedIndex;document.querySelector('#p90-line').hidden=!this.selectedIndex}}</script>'''


def link(pattern,label):
    return f'<a href="{escape(next(Q.glob(pattern)).relative_to(Q).as_posix())}">{label}</a>'


def main():
    template=Template('''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>问题一 · 客流分析总览</title><style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f6f8f5;color:#172e28;font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:1150px;margin:auto;padding:clamp(14px,4vw,50px)}header{padding:12px 0 20px;border-bottom:2px solid #27564b}h1{font-size:clamp(30px,5vw,48px);line-height:1.17;margin:0 0 10px}
h2{font-size:clamp(23px,3.8vw,31px);margin:0 0 14px}h3{font-size:18px;margin:0 0 8px}p{margin:6px 0 14px}small{color:#485c55}
nav,.links{display:flex;gap:10px 20px;flex-wrap:wrap}a{color:#0d6053;text-underline-offset:4px}main>section{padding:26px 0;border-bottom:1px solid #cedbd3}
.panes{display:grid;grid-template-columns:1fr 1fr;gap:16px}.panes article{padding:20px;background:white;border:1px solid #dce5df;border-radius:7px;min-width:0}
.linekeys{display:flex;gap:4px 15px;flex-wrap:wrap;font-size:13px;margin:0 0 10px}.panes svg{font-size:13px;display:block;margin-top:12px}.links{margin-top:14px}
select{font:inherit;max-width:100%}svg{max-width:100%}@media(max-width:760px){.panes{grid-template-columns:1fr}.panes article{padding:14px}}
</style></head><body><main><header><h1>问题一 · 客流分析总览</h1><p>2019 年 1 月至 2026 年 10 月，24 座城市的轨道交通日客流。</p>
<nav><a href="#s1">清洗与选模</a><a href="#s2">城市分布与趋势</a><a href="#s3">客流影响因素</a></nav></header>
<section id="s1"><h2>清洗与模型选择</h2>$gap<div class="links">$audit $compare</div></section>
<section id="s2"><h2>24 城的规模、波动与趋势</h2>$city<div class="links">$citylink</div></section>
<section id="s3"><h2>影响客流的因素</h2>$factor<div class="links">$factorlink</div></section></main></body></html>''')
    result=template.substitute(gap=gap_charts(),city=cities(Q),factor=factors(Q),
        audit=link('第1问*/结果/异常诊断与插补对照.html','查看逐日实测与插补'),
        compare=link('问题一整体复核.html','查看清洗与模型复核'),
        citylink=link('第2问*/结果/客流分布与趋势.html','查看城市分位数与候选断点'),
        factorlink=link('第3问*/结果/客流影响因素.html','查看各因素模型明细'))
    (Q/'问题一图表总览.html').write_text(result,encoding='utf8')


if __name__=='__main__':
    main()
