"""生成问题二交互 HTML 看板。"""

from __future__ import annotations

import html
import io
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

Q = Path(__file__).resolve().parent
OUT = Q / '结果'
plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei'],
    'axes.unicode_minus': False,
    'svg.fonttype': 'none',
    'font.size': 10,
})

FAM_LABEL = {
    'global_local': '全局+局部',
    'global': '全局-only',
    'per_city': '单城独立',
    'M2': 'M2基线',
}


def figure(ax, title):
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


def load_history(days_back: int = 45) -> pd.DataFrame:
    """读取预测起点左侧近期实测客流。"""
    import sys

    sys.path.insert(0, str(Q / '代码'))
    import config

    hist = pd.read_csv(
        config.CLEAN_DAILY,
        usecols=['city', 'date', 'pax_raw', 'source'],
        low_memory=False,
    )
    hist['date'] = pd.to_datetime(hist['date'])
    hist = hist[hist['source'].eq('附件1原值')].copy()
    hist['pax'] = pd.to_numeric(hist['pax_raw'], errors='coerce')
    origin = pd.Timestamp('2026-10-31')
    start = origin - pd.Timedelta(days=int(days_back - 1))
    hist = hist[(hist['date'] >= start) & (hist['date'] <= origin)]
    return hist.dropna(subset=['pax'])


def build():
    summary = pd.read_csv(OUT / '回测对比.csv')
    city_err = pd.read_csv(OUT / '回测分城误差.csv')
    pred = pd.read_csv(OUT / '预测_2026-11.csv', parse_dates=['date'])
    table1 = pd.read_csv(OUT / '表1_1128-30.csv')
    record = json.loads((OUT / '选模记录.json').read_text(encoding='utf-8'))
    w = record['winner']
    history = load_history(45)

    summary = summary.copy()
    summary['label'] = (
        summary['family'].map(FAM_LABEL).fillna(summary['family'])
        + ' · ' + summary['library'].astype(str)
        + ' · ' + summary['mode'].astype(str)
    )
    summary = summary.sort_values('nmae')

    sections = {}

    # 总览
    ax = plt.subplots(figsize=(9.2, 4.2))[1]
    y = np.arange(len(summary))
    ax.barh(y, summary['nmae'] * 100, color='#2f6f5e')
    ax.set_yticks(y, summary['label'])
    ax.invert_yaxis()
    ax.set_xlabel('城等权 NMAE（%）')
    ax.axvline(w['nmae'] * 100, color='#a25737', ls='--', lw=1.2)
    v = (
        f'<h2>选模结果</h2>'
        f'<p><span class="pill">胜者：{html.escape(FAM_LABEL.get(w["family"], w["family"]))}</span>'
        f'<span class="pill">{html.escape(w["library"])}</span>'
        f'<span class="pill">{html.escape(w["mode"])}</span></p>'
        f'<p class="meta">主回测窗 {html.escape(record["backtest_start"])} ~ '
        f'{html.escape(record["backtest_end"])}；标签口径 {html.escape(record["label_policy"])}；'
        f'NMAE={w["nmae"]:.2%}，MAE={w["mae"]:.2f}，MAPE={w["mape"]:.2%}；'
        f'最差三城：{html.escape(str(w.get("worst3","")))}。</p>'
        + figure(ax, '回测 NMAE 对照')
        + '<h2>全部管线</h2>'
        + table(
            ['族', '库', '策略', 'MAE', 'MAPE', 'NMAE', '最差三城'],
            [
                [
                    FAM_LABEL.get(r.family, r.family),
                    r.library,
                    r.mode,
                    f'{r.mae:.2f}',
                    f'{r.mape:.2%}',
                    f'{r.nmae:.2%}',
                    r.worst3,
                ]
                for r in summary.itertuples()
            ],
        )
    )
    sections['总览·选模'] = v

    # 分城回测（胜者）
    win_city = city_err[
        (city_err['family'] == w['family'])
        & (city_err['library'] == w['library'])
        & (city_err['mode'] == w['mode'])
    ].sort_values('nmae', ascending=False)
    ax = plt.subplots(figsize=(9.2, 5.2))[1]
    y = np.arange(len(win_city))
    ax.barh(y, win_city['nmae'] * 100, color='#478579')
    ax.set_yticks(y, win_city['city'])
    ax.invert_yaxis()
    ax.set_xlabel('城级 NMAE（%）')
    v = (
        '<h2>胜者管线 · 分城误差</h2>'
        '<p>按 NMAE 从高到低排列，便于定位尾部城市。</p>'
        + figure(ax, '胜者分城 NMAE')
        + table(
            ['城市', 'MAE', 'MAPE', 'NMAE', '天数'],
            [
                [r.city, f'{r.mae:.2f}', f'{r.mape:.2%}', f'{r.nmae:.2%}', int(r.n)]
                for r in win_city.itertuples()
            ],
        )
    )
    sections['分城回测'] = v

    # 三族对比（取各族最优）
    best = summary.loc[summary.groupby('family')['nmae'].idxmin()].sort_values('nmae')
    ax = plt.subplots(figsize=(7.5, 3.2))[1]
    labels = [FAM_LABEL.get(f, f) for f in best['family']]
    ax.bar(labels, best['nmae'] * 100, color=['#2f6f5e', '#508777', '#7aa394', '#a3b8af'][: len(best)])
    ax.set_ylabel('最优 NMAE（%）')
    v = (
        '<h2>三族 + M2 最优对照</h2>'
        '<p>各族在库×策略组合中取 NMAE 最低者。</p>'
        + figure(ax, '族级最优 NMAE')
        + table(
            ['族', '库', '策略', 'NMAE', 'MAE', 'MAPE'],
            [
                [
                    FAM_LABEL.get(r.family, r.family),
                    r.library,
                    r.mode,
                    f'{r.nmae:.2%}',
                    f'{r.mae:.2f}',
                    f'{r.mape:.2%}',
                ]
                for r in best.itertuples()
            ],
        )
    )
    sections['族级对照'] = v

    # 表1
    t1 = table1.copy()
    date_cols = [c for c in t1.columns if c != 'city']
    v = (
        '<h2>论文表 1 · 11/28–30</h2>'
        '<p>单位：万人次。来自胜者管线正式预测。</p>'
        + table(
            ['城市'] + date_cols,
            [
                [row['city']]
                + [
                    f'{float(row[c]):.2f}' if pd.notna(row[c]) else ''
                    for c in date_cols
                ]
                for _, row in t1.iterrows()
            ],
        )
    )
    sections['表1'] = v

    # 各城 11 月预测曲线
    cities = list(dict.fromkeys(pred['city'].tolist()))
    # keep result1 order if possible
    order_path = OUT / 'result1.xlsx'
    try:
        from openpyxl import load_workbook

        ws = load_workbook(order_path).active
        order = [ws.cell(i, 1).value for i in range(2, 26)]
        cities = [c for c in order if c in set(cities)] + [c for c in cities if c not in order]
    except Exception:
        pass

    forecast_start = pd.Timestamp('2026-11-01')
    for city in cities:
        g = pred[pred['city'] == city].sort_values('date')
        h = history[history['city'] == city].sort_values('date')
        ax = plt.subplots(figsize=(9.0, 3.0))[1]

        # 左侧实测 + 右侧预测；接点用末观测接到首预测，便于连续阅读
        if len(h):
            ax.plot(
                h['date'], h['pax'],
                color='#215c49', lw=1.7, label='近期实测', zorder=2,
            )
            # 衔接段：最后实测 → 首日预测
            ax.plot(
                [h['date'].iloc[-1], g['date'].iloc[0]],
                [h['pax'].iloc[-1], g['y_pred_pax'].iloc[0]],
                color='#9aa89f', lw=1.2, ls=':', zorder=1,
            )
        ax.plot(
            g['date'], g['y_pred_pax'],
            color='#b85c38', lw=1.9, label='11 月预测', zorder=3,
        )
        if 'y_pred_log_global' in g.columns:
            ax.plot(
                g['date'],
                np.expm1(g['y_pred_log_global']),
                color='#d4a08c',
                lw=1.1,
                ls='--',
                label='全局分量',
                zorder=2,
            )
        ax.axvline(forecast_start, color='#6b7c74', ls='--', lw=1.0, alpha=0.85)
        ax.set_ylabel('万人次')
        ax.legend(frameon=False, loc='upper right', ncol=2)
        mark = g[g['date'].isin(pd.to_datetime(['2026-11-28', '2026-11-29', '2026-11-30']))]
        ax.scatter(mark['date'], mark['y_pred_pax'], color='#7a2e14', zorder=4, s=30)
        rows = [
            [d.strftime('%m-%d'), f'{p:.2f}']
            for d, p in zip(mark['date'], mark['y_pred_pax'])
        ]
        sections[city] = (
            f'<h2>{html.escape(city)} · 实测衔接 + 11 月预测</h2>'
            f'<p><span class="pill" style="background:#dceae3;color:#215c49">绿：近 45 日实测</span>'
            f'<span class="pill" style="background:#f3e0d6;color:#7a2e14">橙：11 月预测</span>'
            f'虚线竖线为 11/1；深橙点为表 1 三天。</p>'
            + figure(ax, f'{city} 实测与预测')
            + '<h2>表1摘录</h2>'
            + table(['日期', '预测客运量'], rows)
            + '<details><summary>查看该城全部 30 日预测</summary>'
            + table(
                ['日期', '预测', '全局分量'],
                [
                    [
                        r.date.strftime('%Y-%m-%d'),
                        f'{r.y_pred_pax:.2f}',
                        f'{float(np.expm1(r.y_pred_log_global)):.2f}'
                        if hasattr(r, 'y_pred_log_global') and pd.notna(r.y_pred_log_global)
                        else '',
                    ]
                    for r in g.itertuples()
                ],
            )
            + '</details>'
        )

    out_html = OUT / '问题二预测看板.html'
    page(
        out_html,
        '问题二 · 日客流预测看板',
        '选择视图',
        sections,
        '对照全局 / 全局+局部 / 单城 / M2 的回测结果，并检查 2026-11 正式预测与表 1。',
    )
    print('wrote', out_html)
    return out_html


if __name__ == '__main__':
    build()
