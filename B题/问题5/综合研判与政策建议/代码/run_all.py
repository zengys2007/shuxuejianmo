"""问题五一键：抽取上游 → A/B/C/D/E 表 → 落盘。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from capacity_ratio import build_capacity_ratio, summarize_ratio
from load_upstream import load_select_metrics
from multipliers import build_effect_multipliers, build_event_breakdown_table
from policy import (
    build_city_roster_enriched,
    build_forecast_band,
    build_policy_bullets,
    build_type_policy,
)
from write_outputs import write_analysis_points, write_measures_md


def main():
    config.OUT.mkdir(parents=True, exist_ok=True)
    config.DATA.mkdir(parents=True, exist_ok=True)

    metrics = load_select_metrics()
    effects = build_effect_multipliers()
    event_br = build_event_breakdown_table()
    ratio = build_capacity_ratio()
    ratio_sum = summarize_ratio(ratio)
    type_pol = build_type_policy()
    roster = build_city_roster_enriched()
    bands = build_forecast_band()
    bullets = build_policy_bullets()

    effects.to_csv(config.OUT / '效应倍率表.csv', index=False, encoding='utf-8-sig')
    event_br.to_csv(config.OUT / '赛事分项倍率.csv', index=False, encoding='utf-8-sig')
    ratio.to_csv(config.OUT / '运力比_日度明细.csv', index=False, encoding='utf-8-sig')
    ratio_sum.to_csv(config.OUT / '运力比_分城摘要.csv', index=False, encoding='utf-8-sig')
    type_pol.to_csv(config.OUT / '分型政策表.csv', index=False, encoding='utf-8-sig')
    roster.to_csv(config.OUT / '城名单_政策.csv', index=False, encoding='utf-8-sig')
    bands.to_csv(config.OUT / '预测带宽.csv', index=False, encoding='utf-8-sig')

    (config.OUT / '政策建议条目.json').write_text(
        json.dumps(bullets, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    (config.OUT / '上游指标.json').write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    write_measures_md(effects, ratio_sum, type_pol, bands, event_multipliers=event_br)
    write_analysis_points(effects, ratio_sum, type_pol, bands)

    # 措施总表扁平行（看板/论文粘贴）
    summary_rows = []
    for _, r in effects.iterrows():
        summary_rows.append(
            {
                '主题': r['主题'],
                '方案': r['方案'],
                '场景': r['场景'],
                '量化依据': f"效应{r['效应%']}% → 倍率{r['倍率m']}",
                '可操作措施': r['可操作措施'],
                '触发条件': r['触发条件'],
                '作用对象': r['作用对象'],
            }
        )
    summary_rows.append(
        {
            '主题': '运力配置',
            '方案': 'B',
            '场景': '预测/同星期常态比',
            '量化依据': f"r=预测/近{config.BASELINE_WEEKS}周同星期均值；MAPE={metrics['daily_mape']:.1%}",
            '可操作措施': '|r-1|超 MAPE 则在 A 档上 ±1/±2 档微调',
            '触发条件': f"|r-1|>{metrics['daily_mape']:.1%}（二档≥{config.BAND2:.0%}）",
            '作用对象': '问题2预测窗各城各日',
        }
    )
    for _, r in type_pol.iterrows():
        summary_rows.append(
            {
                '主题': '线路协调',
                '方案': 'D',
                '场景': r['类型'],
                '量化依据': f"ρ={r['rho']}；里程={r['mileage']}；升/降/平={r['上升期']}/{r['下降期']}/{r['平稳']}",
                '可操作措施': r['协调规则'],
                '触发条件': f"问题4判为「{r['类型']}」",
                '作用对象': f"{r['城数']} 城",
            }
        )
    for _, r in bands.iterrows():
        summary_rows.append(
            {
                '主题': '政策使用',
                '方案': 'E',
                '场景': r['对象'],
                '量化依据': f"{r['误差指标']}={r['数值']} → {r['带宽']}",
                '可操作措施': r['制度建议'],
                '触发条件': '编制运力/物资计划时',
                '作用对象': f"尾部关注：{r['尾部城']}",
            }
        )
    pd_summary = __import__('pandas').DataFrame(summary_rows)
    pd_summary.to_csv(config.OUT / '措施总表.csv', index=False, encoding='utf-8-sig')

    print('问题五完成：', config.OUT)
    print('效应行数', len(effects), '| 运力比', len(ratio), '| 类型', len(type_pol))


if __name__ == '__main__':
    main()
