"""按胜者重训并生成 2026-11～2027-04 预测。"""

from __future__ import annotations

import json

import pandas as pd

import config
from features import make_feature_frame
from global_model import run_global_pipeline
from local_adapt import run_global_local_pipeline


def run_forecast(winner: dict | None = None) -> pd.DataFrame:
    config.OUT.mkdir(parents=True, exist_ok=True)
    if winner is None:
        record = json.loads((config.OUT / '选模记录.json').read_text(encoding='utf-8'))
        winner = record['winner']

    panel, mapping = make_feature_frame()
    targets = list(config.FORECAST_MONTHS)
    family = winner['family']
    library = winner['library']
    mode = winner['mode']

    if family == 'global_local':
        pred, *_ = run_global_local_pipeline(panel, targets, mapping, library, mode)
    elif family == 'global':
        pred, _ = run_global_pipeline(panel, targets, mapping, library, mode)
    else:
        raise ValueError(f'正式预测仅使用树族胜者，收到 family={family}')

    pred = pred.copy()
    pred['rho_pred'] = pred['rho_pred'].clip(lower=0.0)
    pred.to_csv(config.OUT / '预测_2026-11_2027-04.csv', index=False, encoding='utf-8-sig')

    wide = pred.pivot_table(index='city', columns='target_ym', values='rho_pred', aggfunc='first')
    cols = list(config.FORECAST_MONTHS)
    table2 = wide.reindex(config.TABLE2_CITIES)[cols].reset_index()
    table2.columns = ['城市名称'] + [f'{c[:4]}年{int(c[5:])}月' for c in cols]
    table2.to_csv(config.OUT / '表2_12城.csv', index=False, encoding='utf-8-sig')
    print('forecast', family, library, mode, 'rows=', len(pred))
    return pred


if __name__ == '__main__':
    run_forecast()
