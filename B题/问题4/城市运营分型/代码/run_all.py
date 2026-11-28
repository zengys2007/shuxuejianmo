"""问题四一键：特征 → 聚类 → 选K → 稳健性 → 解释落盘。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from cluster_models import ari_and_agree, scan_kmeans, scan_ward
from interpret import (
    build_roster,
    cluster_centers,
    suggest_names,
    write_analysis,
)
from load_features import load_city_features
from preprocess import prepare_matrix
from robustness import leave_one_out, method_compare, perturb_consistency, subset_runs
from select_k import save_k_record, select_k


def main():
    config.OUT.mkdir(parents=True, exist_ok=True)
    config.DATA.mkdir(parents=True, exist_ok=True)

    raw, dropped = load_city_features()
    raw.to_csv(config.OUT / '特征_截面.csv', index=False, encoding='utf-8-sig')
    if len(dropped):
        dropped.to_csv(config.OUT / '特征_缺口城.csv', index=False, encoding='utf-8-sig')

    prep = prepare_matrix(raw)
    kept_cols = prep['kept_cols']
    X = prep['X']
    cities = prep['cities']

    prep['corr'].to_csv(config.OUT / '相关矩阵.csv', encoding='utf-8-sig')
    red_lines = ['# 冗余处理说明', '']
    if not prep['redundancy_notes']:
        red_lines.append(f'无 |r|≥{config.CORR_THRESHOLD} 的特征对，保留：{", ".join(kept_cols)}。')
    else:
        for n in prep['redundancy_notes']:
            red_lines.append(f'- {n["reason"]}')
        red_lines.append(f'- 最终特征：{", ".join(kept_cols)}')
    (config.OUT / '冗余处理说明.md').write_text('\n'.join(red_lines), encoding='utf-8')

    km_met, km_labels = scan_kmeans(X)
    ward_met, ward_labels, Z = scan_ward(X)
    metrics = pd.concat([km_met, ward_met], ignore_index=True)
    metrics.to_csv(config.OUT / '选K_指标.csv', index=False, encoding='utf-8-sig')

    k_record = select_k(metrics)
    save_k_record(k_record, config.OUT / '定K记录.json')
    k = int(k_record['k'])

    labels = km_labels[k]
    ward_lab = ward_labels[k]
    method = method_compare(labels, ward_lab)

    # linkage 存为 csv（scipy 格式）
    pd.DataFrame(Z, columns=['left', 'right', 'dist', 'count']).to_csv(
        config.OUT / 'ward_linkage.csv', index=False, encoding='utf-8-sig'
    )
    np.save(config.OUT / 'X_std.npy', X)
    meta = {
        'cities': cities,
        'kept_cols': kept_cols,
        'k': k,
        'mu': prep['mu'].to_dict(),
        'sigma': prep['sigma'].to_dict(),
    }
    (config.OUT / '矩阵元数据.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    raw_c, z_c = cluster_centers(raw, labels, kept_cols, X)
    names = suggest_names(raw_c, kept_cols, raw_cities=raw)
    raw_c['type_name'] = raw_c['cluster'].map(names)
    z_c['type_name'] = z_c['cluster'].map(names)
    raw_c.to_csv(config.OUT / '聚类中心.csv', index=False, encoding='utf-8-sig')
    z_c.to_csv(config.OUT / '聚类中心_zscore.csv', index=False, encoding='utf-8-sig')

    roster = build_roster(raw, labels, names)
    roster['ward_cluster'] = method['ward_aligned']
    roster.to_csv(config.OUT / '分型名单.csv', index=False, encoding='utf-8-sig')

    pert = perturb_consistency(X, labels, k)
    pert.to_csv(config.OUT / '稳健性_扰动.csv', index=False, encoding='utf-8-sig')
    loo = leave_one_out(X, kept_cols, labels, k)
    loo.to_csv(config.OUT / '稳健性_留一.csv', index=False, encoding='utf-8-sig')
    sub = subset_runs(X, kept_cols, labels, k)
    sub.to_csv(config.OUT / '稳健性_子集.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame([{
        'compare': 'kmeans++_vs_ward',
        'ari': method['ari'],
        'agree': method['agree'],
        'perturb_mean_ari': float(pert['ari'].mean()),
        'perturb_mean_agree': float(pert['agree'].mean()),
    }]).to_csv(config.OUT / '稳健性_摘要.csv', index=False, encoding='utf-8-sig')

    write_analysis(
        config.OUT / '分析要点.md',
        k_record,
        kept_cols,
        prep['redundancy_notes'],
        roster,
        raw_c,
        names,
        method['ari'],
        float(pert['agree'].mean()),
    )

    # 口径说明
    cal = [
        '# 问题四口径说明',
        '',
        '## 特征（复用问题三）',
        '- 截面窗：2025-11～2026-10 月均（`关联_截面样本.csv`）',
        '- 增长：近 6 月环比平均增长率 `avg_growth`（`升降期名单.csv`）',
        f'- 入模列：{", ".join(kept_cols)}',
        f'- Z-score；相关剔除阈值 |r|≥{config.CORR_THRESHOLD}',
        '',
        '## 模型',
        f'- 主：K-means++，K={k}（{k_record["rule"]}）',
        '- 对照：Ward；标签匈牙利对齐后算 ARI/一致率',
        f'- 扰动：N(0,{config.NOISE_SIGMA}^2)×{config.N_PERTURB} 次',
        '',
        f'- 入模城市数：{len(raw)}；缺口：{len(dropped)}',
    ]
    (config.DATA / '口径说明.md').write_text('\n'.join(cal), encoding='utf-8')

    print('done', 'n=', len(raw), 'k=', k, 'ari_ward=', round(method['ari'], 3))
    print('types', names)


if __name__ == '__main__':
    main()
