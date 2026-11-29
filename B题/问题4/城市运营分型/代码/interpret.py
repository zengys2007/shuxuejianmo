"""类中心、类型命名草稿与分析要点。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def cluster_centers(
    raw: pd.DataFrame,
    labels: np.ndarray,
    cols: list[str],
    X: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回原始尺度中心、z-score 尺度中心。"""
    work = raw[['city', *cols]].copy()
    work['cluster'] = labels
    raw_c = work.groupby('cluster')[cols].mean().reset_index()
    z = pd.DataFrame(X, columns=cols)
    z['cluster'] = labels
    z_c = z.groupby('cluster')[cols].mean().reset_index()
    return raw_c, z_c


def suggest_names(
    raw_centers: pd.DataFrame,
    cols: list[str],
    raw_cities: pd.DataFrame | None = None,
) -> dict[int, str]:
    """依据聚类中心的强度、规模、增长与人口密度命名。"""
    del raw_cities  # 保留签名兼容
    c = raw_centers.set_index('cluster')
    # 成熟高效：强度×年限×里程综合最高
    mature_score = (
        c.get('rho', 0).rank(pct=True)
        + c.get('age_years', 0).rank(pct=True)
        + c.get('mileage', 0).rank(pct=True)
    )
    mature_id = int(mature_score.idxmax())
    remain = [i for i in c.index.astype(int).tolist() if i != mature_id]
    # 快速成长：剩余中 avg_growth 最高
    growth = c.loc[remain, 'avg_growth'] if 'avg_growth' in c.columns else pd.Series(0, index=remain)
    growth_id = int(growth.idxmax())
    remain = [i for i in remain if i != growth_id]
    # 低强度运营：剩余中 rho 最低
    rho = c.loc[remain, 'rho'] if 'rho' in c.columns else pd.Series(0, index=remain)
    low_id = int(rho.idxmin())
    remain = [i for i in remain if i != low_id]
    dense_id = None
    if len(remain) > 1:
        dense_id = int(c.loc[remain, 'density'].idxmax())
        remain.remove(dense_id)
    mid_id = int(remain[0]) if remain else -1
    out = {
        mature_id: '成熟高效型',
        growth_id: '快速成长型',
        low_id: '低强度运营型',
    }
    if mid_id >= 0:
        out[mid_id] = '较大线网型'
    if dense_id is not None:
        out[dense_id] = '高人口密度型'
    return out


def build_roster(
    raw: pd.DataFrame,
    labels: np.ndarray,
    names: dict[int, str],
) -> pd.DataFrame:
    out = raw[['city']].copy()
    if 'phase' in raw.columns:
        out['phase'] = raw['phase'].values
    out['cluster'] = labels
    out['type_name'] = out['cluster'].map(names)
    return out.sort_values(['cluster', 'city']).reset_index(drop=True)


def mechanism_notes(raw_centers: pd.DataFrame, names: dict[int, str], cols: list[str]) -> list[str]:
    lines = []
    for _, r in raw_centers.iterrows():
        cid = int(r['cluster'])
        name = names.get(cid, str(cid))
        bits = [f'{c}={r[c]:.4g}' for c in cols]
        lines.append(f'### 类型 {cid} · {name}')
        lines.append(f'- 中心：' + '；'.join(bits))
        rho = r.get('rho', np.nan)
        mile = r.get('mileage', np.nan)
        age = r.get('age_years', np.nan)
        g = r.get('avg_growth', np.nan)
        den = r.get('density', np.nan)
        med_m = raw_centers['mileage'].median() if 'mileage' in raw_centers else np.nan
        med_r = raw_centers['rho'].median() if 'rho' in raw_centers else np.nan
        med_a = raw_centers['age_years'].median() if 'age_years' in raw_centers else np.nan
        med_g = raw_centers['avg_growth'].median() if 'avg_growth' in raw_centers else np.nan
        med_d = raw_centers['density'].median() if 'density' in raw_centers else np.nan
        if pd.notna(rho) and pd.notna(age) and rho >= med_r and age >= med_a:
            lines.append('- 机理：高强度 + 较成熟网络 → 需求接近饱和，瓶颈在可靠度与高峰运力。')
            lines.append('- 建议：保正点与换乘效率；高峰增能、节假日预案；新线重走廊补强。')
        elif pd.notna(mile) and pd.notna(rho) and mile >= med_m and rho < med_r and pd.notna(g) and g >= med_g:
            lines.append('- 机理：网络已具规模且近窗强度上行 → 供给扩张后需求正在跟上。')
            lines.append('- 建议：巩固接驳与沿线开发；用强度考核约束纯里程扩张，延长爬坡期。')
        elif pd.notna(mile) and pd.notna(rho) and mile >= med_m and rho < med_r:
            lines.append('- 机理：供给（里程）相对超前，客运强度偏低 → 需求培育与接驳短板更突出。')
            lines.append('- 建议：控新线节奏、加密接驳与沿线开发；考核侧重强度爬坡而非纯里程。')
        elif pd.notna(mile) and pd.notna(den) and mile < med_m and den >= med_d:
            lines.append('- 机理：线网里程较短，全域人口密度相对较高。应结合站点覆盖人口和走廊客流判断扩容需求。')
            lines.append('- 建议：做精既有线服务与接驳；新线审慎、优先补走廊；培育通勤粘性。')
        elif pd.notna(g) and g >= med_g:
            lines.append('- 机理：近窗强度上行 → 供需匹配改善或网络效应显现。')
            lines.append('- 建议：巩固接驳与票制一体化；配套土地与公交喂给，延长上升期。')
        else:
            lines.append('- 机理：规模/强度/年限组合处于中间带，城际差异大，需结合名单个案核对。')
            lines.append('- 建议：差异化运力与宣传；监测强度与里程是否同步。')
        lines.append('')
    return lines


def write_analysis(
    path: Path,
    k_record: dict,
    kept_cols: list[str],
    redundancy_notes: list[dict],
    roster: pd.DataFrame,
    raw_centers: pd.DataFrame,
    names: dict[int, str],
    method_ari: float,
    perturb_mean_agree: float,
):
    lines = [
        '# 问题四分析要点',
        '',
        '## 口径',
        f'- 入模特征：{", ".join(kept_cols)}（Z-score；density 为全域人口密度，人/平方公里；来自问题三截面+升降期）。',
        f'- 定 K：K={k_record["k"]}；{k_record["rule"]}。',
        f'- 主模型：K-means++；对照 Ward ARI={method_ari:.3f}；扰动平均一致率={perturb_mean_agree:.3f}。',
        '',
        '## 冗余处理',
    ]
    if not redundancy_notes:
        lines.append('- 无 |r|≥0.85 特征对，保留全部入选列。')
    else:
        for n in redundancy_notes:
            lines.append(f'- 剔除 `{n["dropped"]}`（与 `{n["kept"]}`，{n["reason"]}）')
    lines += ['', '## 类型规模', '']
    counts = roster.groupby(['cluster', 'type_name']).size().reset_index(name='n')
    for _, r in counts.iterrows():
        lines.append(f'- 类型 {int(r["cluster"])} {r["type_name"]}：{int(r["n"])} 城')
    if 'phase' in roster.columns:
        lines += ['', '## 类内升降期占比', '']
        for cid, g in roster.groupby('cluster'):
            vc = g['phase'].value_counts(normalize=True)
            bits = ', '.join(f'{i} {v:.0%}' for i, v in vc.items())
            lines.append(f'- 类型 {int(cid)}：{bits}')
    lines += ['', '## 聚类中心与供需机理', '']
    lines.extend(mechanism_notes(raw_centers, names, kept_cols))
    lines.extend(['', '## 数据来源', '', '客运强度取附件 2，人口取附件 4。行政面积中 4 城采用政府发布值，50 城采用 DataV.GeoAtlas 边界估算。[人口密度定义与逐城面积出处](../../../问题3/月客运强度预测/资料/人口密度数据来源.md)'])
    path.write_text('\n'.join(lines), encoding='utf-8')
