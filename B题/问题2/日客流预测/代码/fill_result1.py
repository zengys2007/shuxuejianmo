"""将 11 月预测写入 result1.xlsx。"""

from __future__ import annotations

import shutil

import pandas as pd
from openpyxl import load_workbook

import config


def fill_result1(pred_csv: str | None = None, out_path=None):
    pred_path = config.OUT / '预测_2026-11.csv' if pred_csv is None else pred_csv
    pred = pd.read_csv(pred_path, parse_dates=['date'])
    out_path = out_path or (config.OUT / 'result1.xlsx')
    shutil.copy(config.RESULT1_TEMPLATE, out_path)
    wb = load_workbook(out_path)
    ws = wb.active

    wide = pred.pivot_table(index='city', columns='date', values='y_pred_pax', aggfunc='first')
    for r in range(2, ws.max_row + 1):
        city = ws.cell(r, 1).value
        if city is None or city not in wide.index:
            continue
        for day in range(1, 31):
            dt = pd.Timestamp(2026, 11, day)
            if dt in wide.columns:
                val = wide.at[city, dt]
                ws.cell(r, day + 1).value = None if pd.isna(val) else round(float(val), 2)
    wb.save(out_path)
    print('wrote', out_path)
    return out_path


if __name__ == '__main__':
    fill_result1()
