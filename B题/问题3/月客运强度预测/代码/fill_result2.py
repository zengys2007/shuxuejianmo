"""将半年预测写入 result2.xlsx。"""

from __future__ import annotations

import shutil

import pandas as pd
from openpyxl import load_workbook

import config


COL_MAP = {
    '2026-11': 2,
    '2026-12': 3,
    '2027-01': 4,
    '2027-02': 5,
    '2027-03': 6,
    '2027-04': 7,
}


def fill_result2(pred_csv=None, out_path=None):
    pred_path = config.OUT / '预测_2026-11_2027-04.csv' if pred_csv is None else pred_csv
    pred = pd.read_csv(pred_path)
    out_path = out_path or (config.OUT / 'result2.xlsx')
    shutil.copy(config.RESULT2_TEMPLATE, out_path)
    wb = load_workbook(out_path)
    ws = wb.active

    wide = pred.pivot_table(index='city', columns='target_ym', values='rho_pred', aggfunc='first')
    for r in range(2, ws.max_row + 1):
        city = ws.cell(r, 1).value
        if city is None or city not in wide.index:
            continue
        for ym, col in COL_MAP.items():
            if ym in wide.columns:
                val = wide.at[city, ym]
                ws.cell(r, col).value = None if pd.isna(val) else round(float(val), 4)
    wb.save(out_path)
    print('wrote', out_path)
    return out_path


if __name__ == '__main__':
    fill_result2()
