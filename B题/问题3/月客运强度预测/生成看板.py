"""生成问题三交互 HTML 看板（结构对齐问题二）。"""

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

plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei'],
    'axes.unicode_minus': False,
    'svg.fonttype': 'none',
    'font.size': 10,
})

FAM_LABEL = {
    'global_local': '全局+局部',
    'global': '全局-only',
    'seasonal': '季节基线',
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
<p>客运强度取附件 2，人口取附件 4。行政面积中 4 城采用政府发布值，50 城采用 DataV.GeoAtlas 边界估算。<a href="../资料/人口密度数据来源.md">人口密度定义与逐城面积出处</a></p>
</main>
<script>
const pick=document.querySelector('select');
pick.onchange=()=>document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==pick.selectedIndex);
pick.onchange();
</script>
</html>'''
    path.write_text(content, encoding='utf-8')


def load_history(months_back: int = 18) -> pd.DataFrame:
    """预测起点左侧近期实测强度。"""
    from features import make_feature_frame

    panel, _ = make_feature_frame()
    end = pd.Period('2026-10', freq='M')
    start = end - (months_back - 1)
    hist = panel[(panel['period'] >= start) & (panel['period'] <= end)].copy()
    hist = hist.dropna(subset=['rho'])
    hist['date'] = hist['period'].dt.to_timestamp()
    return hist[['city', 'date', 'period', 'rho', 'ym']]


def ym_label(ym: str) -> str:
    y, m = ym.split('-')
    return f'{y}-{int(m):02d}'


def build():
    summary = pd.read_csv(OUT / '回测对比.csv')
    city_err = pd.read_csv(OUT / '回测分城误差.csv')
    pred = pd.read_csv(OUT / '预测_2026-11_2027-04.csv')
    table2 = pd.read_csv(OUT / '表2_12城.csv')
    record = json.loads((OUT / '选模记录.json').read_text(encoding='utf-8'))
    w = record['winner']
    history = load_history(18)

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
    cut = record.get('cut', '2026-04')
    months = '、'.join(record.get('backtest_months', []))
    v = (
        f'<h2>选模结果</h2>'
        f'<p><span class="pill">胜者：{html.escape(FAM_LABEL.get(w["family"], w["family"]))}</span>'
        f'<span class="pill">{html.escape(str(w["library"]))}</span>'
        f'<span class="pill">{html.escape(str(w["mode"]))}</span></p>'
        f'<p class="meta">截断 {html.escape(str(cut))}；回测窗 {html.escape(months)}；'
        f'方法复用问题二（全局/全局+局部 × LGBM/XGB × 直接/递归）；'
        f'NMAE={w["nmae"]:.2%}，MAE={w["mae"]:.4f}，MAPE={w["mape"]:.2%}；'
        f'最差三城：{html.escape(str(w.get("worst3","")))}；'
        f'优于季节基线：{html.escape(str(w.get("beat_seasonal","")))}。</p>'
        + figure(ax, '回测 NMAE 对照')
        + '<h2>全部管线</h2>'
        + table(
            ['族', '库', '策略', 'MAE', 'MAPE', 'NMAE', '最差三城'],
            [
                [
                    FAM_LABEL.get(r.family, r.family),
                    r.library,
                    r.mode,
                    f'{r.mae:.4f}',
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
        & (city_err['library'].astype(str) == str(w['library']))
        & (city_err['mode'].astype(str) == str(w['mode']))
    ].sort_values('nmae', ascending=False)
    ax = plt.subplots(figsize=(9.2, 7.5))[1]
    y = np.arange(len(win_city))
    ax.barh(y, win_city['nmae'] * 100, color='#478579')
    ax.set_yticks(y, win_city['city'], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('城级 NMAE（%）')
    v = (
        '<h2>胜者管线 · 分城误差</h2>'
        '<p>按 NMAE 从高到低排列，便于定位尾部城市。</p>'
        + figure(ax, '胜者分城 NMAE')
        + table(
            ['城市', 'MAE', 'MAPE', 'NMAE', '月数'],
            [
                [r.city, f'{r.mae:.4f}', f'{r.mape:.2%}', f'{r.nmae:.2%}', int(r.n)]
                for r in win_city.itertuples()
            ],
        )
    )
    sections['分城回测'] = v

    # 族级对照
    best = summary.loc[summary.groupby('family')['nmae'].idxmin()].sort_values('nmae')
    ax = plt.subplots(figsize=(7.5, 3.2))[1]
    labels = [FAM_LABEL.get(f, f) for f in best['family']]
    colors = ['#2f6f5e', '#508777', '#7aa394', '#a3b8af'][: len(best)]
    ax.bar(labels, best['nmae'] * 100, color=colors)
    ax.set_ylabel('最优 NMAE（%）')
    v = (
        '<h2>族级最优对照</h2>'
        '<p>各族在库×策略组合中取 NMAE 最低者；季节基线仅对照。</p>'
        + figure(ax, '族级最优 NMAE')
        + table(
            ['族', '库', '策略', 'NMAE', 'MAE', 'MAPE'],
            [
                [
                    FAM_LABEL.get(r.family, r.family),
                    r.library,
                    r.mode,
                    f'{r.nmae:.2%}',
                    f'{r.mae:.4f}',
                    f'{r.mape:.2%}',
                ]
                for r in best.itertuples()
            ],
        )
    )
    sections['族级对照'] = v

    # 表2
    t2 = table2.copy()
    date_cols = [c for c in t2.columns if c != '城市名称']
    v = (
        '<h2>论文表 2 · 12 城半年强度</h2>'
        '<p>单位：万人次/(公里·日)。来自胜者管线正式预测。</p>'
        + table(
            ['城市'] + date_cols,
            [
                [row['城市名称']]
                + [
                    f'{float(row[c]):.4f}' if pd.notna(row[c]) else ''
                    for c in date_cols
                ]
                for _, row in t2.iterrows()
            ],
        )
    )
    sections['表2'] = v

    # 升降期摘要（问题三特有，但放在表2后、分城曲线前，便于总览）
    phase_path = OUT / '升降期名单.csv'
    if phase_path.exists():
        phase = pd.read_csv(phase_path)
        counts = phase['phase'].value_counts()
        ax = plt.subplots(figsize=(6.5, 3.2))[1]
        order = ['上升期', '下降期', '平稳', '数据不足']
        vals = [int(counts.get(k, 0)) for k in order]
        ax.bar(order, vals, color=['#2f6f5e', '#a25737', '#7aa394', '#b0b8b4'])
        ax.set_ylabel('城市数')
        phase_sorted = phase.sort_values(['phase', 'avg_growth'], ascending=[True, False])
        v = (
            '<h2>升降期判定</h2>'
            '<p>主：近 6 月环比平均增长率；辅：增长方向持续性（主判平稳时启用）。</p>'
            + figure(ax, '升降期分布')
            + table(
                ['城市', '平均增长率', '正向持续', '负向持续', '主判', '辅判', '合成'],
                [
                    [
                        r.city,
                        f'{r.avg_growth:+.2%}' if pd.notna(r.avg_growth) else '',
                        f'{r.persist_up:.0%}' if pd.notna(r.persist_up) else '',
                        f'{r.persist_down:.0%}' if pd.notna(r.persist_down) else '',
                        r.primary,
                        r.auxiliary,
                        r.phase,
                    ]
                    for r in phase_sorted.itertuples()
                ],
            )
        )
        sections['升降期'] = v

    # 各城预测曲线（result2 顺序）
    cities = list(dict.fromkeys(pred['city'].tolist()))
    try:
        from openpyxl import load_workbook

        ws = load_workbook(OUT / 'result2.xlsx').active
        order = [ws.cell(i, 1).value for i in range(2, ws.max_row + 1)]
        cities = [c for c in order if c in set(cities)] + [c for c in cities if c not in order]
    except Exception:
        pass

    pred = pred.copy()
    pred['date'] = pred['target_ym'].map(lambda s: pd.Period(s, freq='M').to_timestamp())
    forecast_start = pd.Timestamp('2026-11-01')
    table2_set = set(table2['城市名称'].tolist()) if '城市名称' in table2.columns else set()

    for city in cities:
        g = pred[pred['city'] == city].sort_values('date')
        h = history[history['city'] == city].sort_values('date')
        ax = plt.subplots(figsize=(9.0, 3.0))[1]

        if len(h):
            ax.plot(
                h['date'], h['rho'],
                color='#215c49', lw=1.7, label='近期实测', zorder=2,
            )
            ax.plot(
                [h['date'].iloc[-1], g['date'].iloc[0]],
                [h['rho'].iloc[-1], g['rho_pred'].iloc[0]],
                color='#9aa89f', lw=1.2, ls=':', zorder=1,
            )
        ax.plot(
            g['date'], g['rho_pred'],
            color='#b85c38', lw=1.9, marker='o', markersize=4,
            label='半年预测', zorder=3,
        )
        ax.axvline(forecast_start, color='#6b7c74', ls='--', lw=1.0, alpha=0.85)
        ax.set_ylabel('客运强度')
        ax.legend(frameon=False, loc='upper right', ncol=2)

        mark_note = ''
        if city in table2_set:
            ax.scatter(g['date'], g['rho_pred'], color='#7a2e14', zorder=4, s=36)
            mark_note = '；深橙点表示该城列入表 2'

        rows = [
            [ym_label(r.target_ym), f'{r.rho_pred:.4f}']
            for r in g.itertuples()
        ]
        sections[city] = (
            f'<h2>{html.escape(city)} · 实测衔接 + 半年预测</h2>'
            f'<p><span class="pill" style="background:#dceae3;color:#215c49">绿：近 18 月实测</span>'
            f'<span class="pill" style="background:#f3e0d6;color:#7a2e14">橙：2026-11～2027-04 预测</span>'
            f'虚线竖线为 2026-11{mark_note}。</p>'
            + figure(ax, f'{city} 实测与预测')
            + '<h2>半年预测摘录</h2>'
            + table(['年月', '预测强度'], rows)
        )

    out_html = OUT / '问题三预测看板.html'
    page(
        out_html,
        '问题三 · 月客运强度预测看板',
        '选择视图',
        sections,
        '对照全局 / 全局+局部 / 季节基线的回测结果，并检查 2026-11～2027-04 正式预测与表 2。',
    )
    print('wrote', out_html)
    return out_html


if __name__ == '__main__':
    build()
