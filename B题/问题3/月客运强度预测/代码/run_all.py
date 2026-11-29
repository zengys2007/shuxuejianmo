"""问题三一键：ρ核对 → 回测择优（问题二族） → 正式预测 → 填 result2 → 关联与升降期 → 分析要点。"""

from __future__ import annotations

import json

import pandas as pd

import config
from association import run_association
from backtest import run_backtest
from fill_result2 import fill_result2
from forecast import run_forecast
from load_panel import build_panel
from rise_fall import run_rise_fall


def check_rho_definition() -> dict:
    panel = build_panel()
    s = panel['rho_check_abs'].dropna()
    info = {
        'n': int(s.shape[0]),
        'median_abs_diff': float(s.median()),
        'mean_abs_diff': float(s.mean()),
        'share_within_0.02': float((s <= 0.02).mean()),
        'note': '附件2客运强度字段与 N/(S·T) 一致；预测使用官方 ρ。',
    }
    (config.OUT / '强度定义核对.json').write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    return info


def write_report(summary: pd.DataFrame, record: dict, rho_info: dict):
    w = record['winner']
    table = summary.sort_values('nmae')[['family', 'library', 'mode', 'mae', 'mape', 'nmae', 'worst3']]
    lines = [
        '# 问题三分析要点',
        '',
        '## 口径',
        f"- 强度定义核对：中位 |ρ−N/(S·T)|={rho_info['median_abs_diff']:.4f}，"
        f"≤0.02 占比 {rho_info['share_within_0.02']:.1%}；采用附件 2 官方 ρ。",
        '- 样本：54 城（排除珠海）；历史 2021-01～2026-10。',
        '- **预测方法复用问题二**：全局共享树 + 城级局部残差自适应；'
        'LightGBM/XGBoost × 直接/递归多步；季节指数仅作对照基线。',
        '- 外生：里程/线路持平；人口持平 2025；成熟度=运营年限。',
        '',
        '## 回测（留出 2026-05～10）',
        '',
        '```',
        table.to_string(index=False),
        '```',
        '',
        '## 胜者',
        f"- family=`{w['family']}`, library=`{w['library']}`, mode=`{w['mode']}`",
        f"- NMAE={w['nmae']:.4f}, MAE={w['mae']:.4f}, MAPE={w['mape']:.4f}",
        f"- 最差三城：{w.get('worst3')}",
        f"- 是否优于季节基线：{w.get('beat_seasonal')}",
        '',
        '## 升降期判别',
        f"- **主**：近 {config.GROWTH_WINDOW} 月环比平均增长率，阈值 ±{config.GROWTH_RATE_THRESHOLD:.0%}",
        f"- **辅**：同窗口增长方向持续性（同向占比 ≥ {config.PERSIST_THRESHOLD:.0%}）；主判平稳时启用",
        '',
        '## 正式交付',
        '- `结果/预测_2026-11_2027-04.csv` / `result2.xlsx` / `表2_12城.csv`',
        '- `结果/关联_*`、`升降期名单.csv`',
        '',
        '## 边界',
        '- 红河近 12 月强度全缺：关联与升降期数据不足；预测依赖更早历史滞后。',
        '- 预测窗里程持平；新线开通需重跑敏感性。',
        '',
    ]
    lines.extend(['', '## 数据来源', '', '客运强度取附件 2，人口取附件 4。行政面积中 4 城采用政府发布值，50 城采用 DataV.GeoAtlas 边界估算。[人口密度定义与逐城面积出处](../资料/人口密度数据来源.md)'])
    (config.OUT / '分析要点.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    config.OUT.mkdir(parents=True, exist_ok=True)
    rho_info = check_rho_definition()
    print('rho check', rho_info)
    summary, record = run_backtest()
    run_forecast(record['winner'])
    fill_result2()
    run_association()
    run_rise_fall()
    write_report(summary, record, rho_info)
    print('done')


if __name__ == '__main__':
    main()
