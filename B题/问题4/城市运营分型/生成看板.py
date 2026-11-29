"""生成问题四分类 HTML 看板（风格对齐问题三）。"""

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
from scipy.cluster.hierarchy import dendrogram
from sklearn.decomposition import PCA

Q = Path(__file__).resolve().parent
OUT = Q / '结果'
sys.path.insert(0, str(Q / '代码'))

plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei'],
    'axes.unicode_minus': False,
    'svg.fonttype': 'none',
    'font.size': 10,
})

COLORS = ['#2f6f5e', '#a25737', '#3d5a80', '#bc6c25', '#6b705c', '#9a031e', '#0077b6', '#5c4d7a']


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
</style>
<main>
<h1>{html.escape(title)}</h1>
<p>{intro}</p>
<label>{html.escape(label)} <select id="pick">{opts}</select></label>
{body}
<p>客运强度取附件 2，人口取附件 4。行政面积中 4 城采用政府发布值，50 城采用 DataV.GeoAtlas 边界估算。<a href="../../../问题3/月客运强度预测/资料/人口密度数据来源.md">人口密度定义与逐城面积出处</a></p>
</main>
<script>
const pick=document.querySelector('select');
pick.onchange=()=>document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==pick.selectedIndex);
pick.onchange();
</script>
</html>'''
    path.write_text(content, encoding='utf-8')


def fmt(x, nd=3):
    if pd.isna(x):
        return '—'
    if isinstance(x, (float, np.floating)):
        return f'{x:.{nd}f}'
    return str(x)


def build():
    metrics = pd.read_csv(OUT / '选K_指标.csv')
    record = json.loads((OUT / '定K记录.json').read_text(encoding='utf-8'))
    roster = pd.read_csv(OUT / '分型名单.csv')
    centers = pd.read_csv(OUT / '聚类中心.csv')
    z_centers = pd.read_csv(OUT / '聚类中心_zscore.csv')
    summary = pd.read_csv(OUT / '稳健性_摘要.csv').iloc[0]
    pert = pd.read_csv(OUT / '稳健性_扰动.csv')
    loo = pd.read_csv(OUT / '稳健性_留一.csv')
    sub = pd.read_csv(OUT / '稳健性_子集.csv')
    meta = json.loads((OUT / '矩阵元数据.json').read_text(encoding='utf-8'))
    X = np.load(OUT / 'X_std.npy')
    Z = pd.read_csv(OUT / 'ward_linkage.csv').to_numpy()
    cities = meta['cities']
    cols = meta['kept_cols']
    k = int(record['k'])
    labels = roster.set_index('city').loc[cities, 'cluster'].to_numpy()

    sections = {}

    # —— 总览 / 选 K ——
    km = metrics[metrics['model'] == 'kmeans++'].sort_values('k')
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.2))
    pairs = [
        (axes[0, 0], 'silhouette', 'Silhouette ↑', '#2f6f5e'),
        (axes[0, 1], 'sse', 'SSE ↓', '#a25737'),
        (axes[1, 0], 'ch', 'CH ↑', '#3d5a80'),
        (axes[1, 1], 'db', 'DB ↓', '#bc6c25'),
    ]
    for ax, col, title, color in pairs:
        ax.plot(km['k'], km[col], 'o-', color=color, lw=1.6)
        ax.axvline(k, color='#666', ls='--', lw=1)
        ax.set_title(title)
        ax.set_xlabel('K')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=0.18)
    fig.tight_layout()
    buf = io.StringIO()
    fig.savefig(buf, format='svg', bbox_inches='tight')
    plt.close(fig)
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
    sel_svg = f'<svg role="img" aria-label="选K指标"' + svg

    type_counts = roster.groupby(['cluster', 'type_name']).size().reset_index(name='n')
    pills = ''.join(
        f'<span class="pill">类型{int(r.cluster)} {html.escape(str(r.type_name))} · {int(r.n)}城</span>'
        for _, r in type_counts.iterrows()
    )
    sections['选K与总览'] = (
        f'<h2>定 K</h2>'
        f'<p><span class="pill">K={k}</span>'
        f'<span class="pill">主模型 K-means++</span>'
        f'<span class="pill">Ward ARI={summary["ari"]:.3f}</span></p>'
        f'<p class="meta">{html.escape(record["rule"])}；'
        f'sil最优K={record["best_silhouette_k"]}，CH={record["best_ch_k"]}，'
        f'DB={record["best_db_k"]}，SSE肘≈{record["elbow_sse_k"]}；'
        f'特征：{", ".join(cols)}（已去冗余）。</p>'
        f'<p>{pills}</p>'
        + sel_svg
        + '<h2>选 K 指标表（K-means++）</h2>'
        + table(
            ['K', 'Silhouette', 'SSE', 'CH', 'DB'],
            [[int(r.k), fmt(r.silhouette), fmt(r.sse, 1), fmt(r.ch, 1), fmt(r.db)]
             for _, r in km.iterrows()],
        )
    )

    # —— PCA ——
    pca = PCA(n_components=2, random_state=20261128)
    xy = pca.fit_transform(X)
    ax = plt.subplots(figsize=(9.2, 6.0))[1]
    for cid in sorted(set(labels)):
        m = labels == cid
        name = roster.loc[roster['cluster'] == cid, 'type_name'].iloc[0]
        ax.scatter(
            xy[m, 0], xy[m, 1],
            c=COLORS[int(cid) % len(COLORS)],
            s=42, label=f'{cid} {name}', alpha=0.85, edgecolors='white', lw=0.4,
        )
        for i in np.where(m)[0]:
            ax.annotate(cities[i], (xy[i, 0], xy[i, 1]), fontsize=7, alpha=0.75)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.legend(frameon=False, fontsize=9)
    sections['PCA散点'] = (
        '<h2>PCA 二维投影（标准化特征）</h2>'
        '<p class="meta">点色=K-means++ 类型；标注为城市名。</p>'
        + figure(ax, 'PCA散点')
    )

    # —— 树状图 ——
    ax = plt.subplots(figsize=(10, 5.5))[1]
    dendrogram(
        Z, labels=cities, leaf_rotation=90, leaf_font_size=7,
        color_threshold=Z[-(k - 1), 2] if len(Z) >= k - 1 else 0,
        ax=ax,
    )
    ax.set_ylabel('Ward 距离')
    sections['Ward树状图'] = (
        f'<h2>Ward 层次聚类树状图</h2>'
        f'<p class="meta">色阈按 K={k} 截断示意；正式分型以 K-means++ 为准。</p>'
        + figure(ax, '树状图')
    )

    # —— 雷达图 ——
    zc = z_centers.sort_values('cluster')
    angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False).tolist()
    angles += angles[:1]
    ax = plt.subplots(figsize=(7.2, 7.2), subplot_kw=dict(polar=True))[1]
    for _, r in zc.iterrows():
        vals = [float(r[c]) for c in cols] + [float(r[cols[0]])]
        cid = int(r['cluster'])
        ax.plot(angles, vals, color=COLORS[cid % len(COLORS)], lw=1.8, label=f'{cid} {r["type_name"]}')
        ax.fill(angles, vals, color=COLORS[cid % len(COLORS)], alpha=0.08)
    ax.set_xticks(angles[:-1], cols)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), frameon=False, fontsize=9)
    sections['雷达图与中心'] = (
        '<h2>类中心雷达图（z-score）</h2>'
        '<p class="meta">表格为原始尺度中心，便于论文解释。</p>'
        + figure(ax, '雷达图')
        + '<h2>聚类中心（原始尺度）</h2>'
        + table(
            ['类型', '名称', *cols],
            [
                [int(r.cluster), r.type_name, *[fmt(r[c], 4) for c in cols]]
                for _, r in centers.sort_values('cluster').iterrows()
            ],
        )
    )

    # —— 名单 ——
    sections['分型名单'] = (
        '<h2>54 城分型名单（入模）</h2>'
        '<p class="meta">phase 来自问题三升降期，不参与聚类。</p>'
        + table(
            ['城市', '类型', '名称', '升降期', 'Ward对齐类'],
            [
                [r.city, int(r.cluster), r.type_name, r.get('phase', '—'), int(r.ward_cluster)]
                for _, r in roster.iterrows()
            ],
        )
    )

    # —— 稳健性 ——
    ax = plt.subplots(figsize=(8.5, 3.6))[1]
    ax.hist(pert['agree'], bins=10, color='#2f6f5e', edgecolor='white')
    ax.set_xlabel('与主标签一致率')
    ax.set_ylabel('次数')
    sections['稳健性'] = (
        '<h2>稳健性摘要</h2>'
        f'<p><span class="pill">扰动均值一致率 {summary["perturb_mean_agree"]:.3f}</span>'
        f'<span class="pill">扰动均值 ARI {summary["perturb_mean_ari"]:.3f}</span>'
        f'<span class="pill">vs Ward ARI {summary["ari"]:.3f}</span></p>'
        + figure(ax, '扰动一致率')
        + '<h2>留一特征</h2>'
        + table(
            ['剔除特征', 'ARI', '一致率'],
            [[r.dropped, fmt(r.ari), fmt(r.agree)] for _, r in loo.iterrows()],
        )
        + '<h2>指标子集</h2>'
        + table(
            ['子集', 'ARI', '一致率', '保留列'],
            [[r.subset, fmt(r.ari), fmt(r.agree), r.note] for _, r in sub.iterrows()],
        )
    )

    intro = (
        f'复用问题三 6 指标（去冗余后 {len(cols)} 列），K-means++ 主分型 + Ward 对照；'
        f'入模 {len(cities)} 城，K={k}。'
    )
    page(OUT / '问题四分类看板.html', '问题四 · 城市运营分型', '板块', sections, intro)
    print('wrote', OUT / '问题四分类看板.html')


if __name__ == '__main__':
    build()
