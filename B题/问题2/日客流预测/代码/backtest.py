"""三族对照回测与择优。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from features import build_base_frame
from global_model import run_global_pipeline
from local_adapt import run_global_local_pipeline
from metrics_util import city_metrics, summarize_cities
from m2_baseline import run_m2_baseline
from per_city_model import run_per_city_pipeline


def _eval_pred(pred: pd.DataFrame, tag: dict) -> tuple[dict, pd.DataFrame]:
    scored = pred.copy()
    scored['y_true_pax'] = scored['y_pax']
    # 仅评分有实测标签的日
    scored = scored[scored['is_label'] | scored['y_true_pax'].notna()].copy()
    scored = scored[np.isfinite(scored['y_true_pax'].astype(float))]
    city_df = city_metrics(scored)
    summary = summarize_cities(city_df)
    summary.update(tag)
    return summary, city_df


def run_backtest(
    start: str = config.BACKTEST_START,
    end: str = config.BACKTEST_END,
    use_weather: bool = True,
    libraries: tuple[str, ...] = ('lgbm', 'xgb'),
    modes: tuple[str, ...] = ('direct', 'recursive'),
) -> tuple[pd.DataFrame, dict]:
    config.OUT.mkdir(parents=True, exist_ok=True)
    base = build_base_frame()
    origin = pd.Timestamp(start) - pd.Timedelta(days=1)
    horizon_end = pd.Timestamp(end)

    summaries = []
    city_detail = []
    local_rounds_all = []
    per_city_rounds_all = []

    # M2
    print('M2 baseline...')
    m2 = run_m2_baseline(base, origin, horizon_end)
    s, c = _eval_pred(m2, dict(family='M2', library='-', mode='tail', use_weather=False))
    summaries.append(s)
    c = c.assign(family='M2', library='-', mode='tail')
    city_detail.append(c)

    for library in libraries:
        for mode in modes:
            print(f'global {library} {mode}...')
            g_pred, _ = run_global_pipeline(base, origin, horizon_end, library, mode, use_weather)
            s, c = _eval_pred(g_pred, dict(family='global', library=library, mode=mode, use_weather=use_weather))
            summaries.append(s)
            city_detail.append(c.assign(family='global', library=library, mode=mode))

            print(f'global+local {library} {mode}...')
            gl_pred, g_only, _m, _lm, rounds = run_global_local_pipeline(
                base, origin, horizon_end, library, mode, use_weather
            )
            s, c = _eval_pred(
                gl_pred, dict(family='global_local', library=library, mode=mode, use_weather=use_weather)
            )
            summaries.append(s)
            city_detail.append(c.assign(family='global_local', library=library, mode=mode))
            rounds = rounds.assign(library=library, mode=mode)
            local_rounds_all.append(rounds)

            print(f'per_city {library} {mode}...')
            pc_pred, _models, pc_rounds = run_per_city_pipeline(
                base, origin, horizon_end, library, mode, use_weather
            )
            s, c = _eval_pred(
                pc_pred, dict(family='per_city', library=library, mode=mode, use_weather=use_weather)
            )
            summaries.append(s)
            city_detail.append(c.assign(family='per_city', library=library, mode=mode))
            per_city_rounds_all.append(pc_rounds.assign(library=library, mode=mode))

    summary_df = pd.DataFrame(summaries)
    city_df = pd.concat(city_detail, ignore_index=True)

    # 择优：等权 NMAE；并列 direct > recursive；global_local > per_city > global
    cand = summary_df[summary_df['family'] != 'M2'].copy()
    mode_rank = {'direct': 0, 'recursive': 1, 'tail': 2}
    fam_rank = {'global_local': 0, 'per_city': 1, 'global': 2}
    cand['mode_r'] = cand['mode'].map(mode_rank)
    cand['fam_r'] = cand['family'].map(fam_rank)
    cand = cand.sort_values(['nmae', 'mode_r', 'fam_r', 'library'])
    winner = cand.iloc[0].to_dict()

    summary_path = config.OUT / '回测对比.csv'
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    city_df.to_csv(config.OUT / '回测分城误差.csv', index=False, encoding='utf-8-sig')
    if local_rounds_all:
        pd.concat(local_rounds_all, ignore_index=True).to_csv(
            config.OUT / '分城局部轮数.csv', index=False, encoding='utf-8-sig'
        )
    if per_city_rounds_all:
        pd.concat(per_city_rounds_all, ignore_index=True).to_csv(
            config.OUT / '单城停止轮数.csv', index=False, encoding='utf-8-sig'
        )

    record = {
        'backtest_start': start,
        'backtest_end': end,
        'primary_metric': config.PRIMARY_METRIC,
        'winner': {
            'family': winner['family'],
            'library': winner['library'],
            'mode': winner['mode'],
            'nmae': winner['nmae'],
            'mae': winner['mae'],
            'mape': winner['mape'],
            'worst3': winner.get('worst3'),
        },
        'label_policy': config.LABEL_POLICY,
        'use_weather': use_weather,
    }
    (config.OUT / '选模记录.json').write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('Winner:', record['winner'])
    return summary_df, record


if __name__ == '__main__':
    run_backtest()
