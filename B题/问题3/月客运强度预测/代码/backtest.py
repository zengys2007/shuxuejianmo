"""对照回测与择优（对齐问题二：global / global_local × lgbm/xgb × direct/recursive + 季节基线）。"""

from __future__ import annotations

import json

import pandas as pd

import config
from baselines import seasonal_index_level
from features import make_feature_frame
from global_model import run_global_pipeline
from local_adapt import run_global_local_pipeline
from metrics_util import city_metrics, summarize_cities


def _truth(panel: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    sub = panel[panel['ym'].isin(targets)][['city', 'ym', 'rho']].dropna()
    return sub.rename(columns={'ym': 'target_ym', 'rho': 'rho_true'})


def _eval(pred: pd.DataFrame, truth: pd.DataFrame, tag: dict) -> tuple[dict, pd.DataFrame]:
    scored = pred.merge(truth, on=['city', 'target_ym'], how='inner')
    city = city_metrics(scored)
    summary = summarize_cities(city)
    summary.update(tag)
    city = city.assign(**tag)
    return summary, city


def run_backtest() -> tuple[pd.DataFrame, dict]:
    config.OUT.mkdir(parents=True, exist_ok=True)
    panel, mapping = make_feature_frame()
    cut = pd.Period('2026-04', freq='M')
    targets = list(config.BACKTEST_MONTHS)
    hist = panel[panel['period'] <= cut].copy()
    truth = _truth(panel, targets)

    summaries = []
    city_detail = []
    local_rounds = []

    # 季节基线（对照，类似问题二 M2）
    print('baseline seasonal_index...')
    base_pred = seasonal_index_level(hist, targets)
    s, c = _eval(base_pred, truth, dict(family='seasonal', library='-', mode='index'))
    summaries.append(s)
    city_detail.append(c)
    print(f'  NMAE={s["nmae"]:.4f}')

    for library in ('lgbm', 'xgb'):
        for mode in ('direct', 'recursive'):
            print(f'global {library} {mode}...')
            g_pred, _ = run_global_pipeline(hist, targets, mapping, library, mode)
            s, c = _eval(g_pred, truth, dict(family='global', library=library, mode=mode))
            summaries.append(s)
            city_detail.append(c)
            print(f'  NMAE={s["nmae"]:.4f}')

            print(f'global+local {library} {mode}...')
            gl_pred, _g, _m, _lm, rounds = run_global_local_pipeline(
                hist, targets, mapping, library, mode
            )
            s, c = _eval(gl_pred, truth, dict(family='global_local', library=library, mode=mode))
            summaries.append(s)
            city_detail.append(c)
            local_rounds.append(rounds.assign(library=library, mode=mode))
            print(f'  NMAE={s["nmae"]:.4f}')

    summary_df = pd.DataFrame(summaries)
    city_df = pd.concat(city_detail, ignore_index=True)

    # 择优：树族内选；城等权 NMAE；并列 direct > recursive；global_local > global
    cand = summary_df[summary_df['family'].isin(['global', 'global_local'])].copy()
    mode_rank = {'direct': 0, 'recursive': 1, 'index': 2}
    fam_rank = {'global_local': 0, 'global': 1, 'seasonal': 2}
    cand['mode_r'] = cand['mode'].map(mode_rank)
    cand['fam_r'] = cand['family'].map(fam_rank)
    cand = cand.sort_values(['nmae', 'mode_r', 'fam_r', 'library'])
    winner = cand.iloc[0].to_dict()

    # 也记录相对季节基线是否更优
    seasonal_nmae = float(summary_df.loc[summary_df['family'] == 'seasonal', 'nmae'].iloc[0])
    winner['beat_seasonal'] = bool(winner['nmae'] <= seasonal_nmae)

    record = {
        'backtest_months': targets,
        'cut': '2026-04',
        'winner': {k: (None if pd.isna(v) else v) for k, v in winner.items()},
        'ranking': summary_df.sort_values('nmae').to_dict(orient='records'),
        'seasonal_nmae': seasonal_nmae,
        'primary_metric': config.PRIMARY_METRIC,
        'note': '预测族复用问题二：全局树 + 局部残差；季节指数仅作对照基线',
    }

    summary_df.sort_values('nmae').to_csv(config.OUT / '回测对比.csv', index=False, encoding='utf-8-sig')
    city_df.to_csv(config.OUT / '回测分城误差.csv', index=False, encoding='utf-8-sig')
    if local_rounds:
        pd.concat(local_rounds, ignore_index=True).to_csv(
            config.OUT / '分城局部轮数.csv', index=False, encoding='utf-8-sig'
        )
    (config.OUT / '选模记录.json').write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding='utf-8'
    )
    print('winner', winner)
    return summary_df, record


if __name__ == '__main__':
    run_backtest()
