"""问题二一键：回测择优 → 正式预测 → 填 result1 → 写分析要点。"""

from __future__ import annotations

import json

import pandas as pd

import config
from backtest import run_backtest
from fill_result1 import fill_result1
from forecast import run_forecast


def write_report(summary: pd.DataFrame, record: dict):
    w = record['winner']
    table = summary.sort_values('nmae')[
        ['family', 'library', 'mode', 'mae', 'mape', 'nmae', 'worst3']
    ]
    lines = [
        '# 问题二分析要点',
        '',
        '## 口径',
        f"- 标签：`{record['label_policy']}`（实测为训练目标；补值仅填滞后）",
        f"- 主回测窗：{record['backtest_start']} ~ {record['backtest_end']}",
        f"- 目标变换：log1p(客运量)；天气：同月同旬气候态（`use_weather={record['use_weather']}`）",
        '',
        '## 对照族',
        '- 全局-only / 全局+局部自适应 / 单城独立；均展开 LightGBM、XGBoost × 直接、递归',
        '- M2 尾端外推作问题一同源基线',
        '',
        '## 回测摘要（城等权）',
        '',
        '```',
        table.to_string(index=False),
        '```',
        '',
        '## 胜者',
        f"- family=`{w['family']}`, library=`{w['library']}`, mode=`{w['mode']}`",
        f"- NMAE={w['nmae']:.4f}, MAE={w['mae']:.2f}, MAPE={w['mape']:.4f}",
        f"- 最差三城：{w.get('worst3')}",
        '',
        '## 正式交付',
        '- `结果/预测_2026-11.csv`：24 城 × 11/1–30',
        '- `结果/表1_1128-30.csv`：11/28–30',
        '- `结果/result1.xlsx`：按附件 5 模板填写',
        '',
        '## 边界',
        '- 2026-11 无法定节假日/调休；里程持平至 2026-10-31',
        '- 未来天气为气候态，非逐日实测',
        '',
    ]
    (config.OUT / '分析要点.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    config.OUT.mkdir(parents=True, exist_ok=True)
    summary, record = run_backtest()
    run_forecast(record['winner'])
    fill_result1()
    write_report(summary, record)
    print('done')


if __name__ == '__main__':
    main()
