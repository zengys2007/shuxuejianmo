"""升降期判定：主=时间窗口平均增长率；辅=增长方向持续性。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
from features import make_feature_frame


def _mom_growth(rho: pd.Series) -> pd.Series:
    prev = rho.shift(1)
    g = rho / prev - 1.0
    return g.replace([np.inf, -np.inf], np.nan)


def classify_city(g: pd.DataFrame, end: pd.Period) -> dict:
    g = g.dropna(subset=['rho']).sort_values('period')
    win_start = end - (config.GROWTH_WINDOW - 1)
    win = g[(g['period'] >= win_start) & (g['period'] <= end)].copy()
    if len(win) < max(3, config.GROWTH_WINDOW // 2):
        return dict(
            city=g['city'].iloc[0] if len(g) else None,
            avg_growth=np.nan, persist_up=np.nan, persist_down=np.nan,
            n_mom=0, phase='数据不足', primary='数据不足', auxiliary='—',
        )

    # 需要窗口内环比：用窗口起点前一个月作分母，故再并入前一月
    pre = g[g['period'] == win_start - 1]
    series = pd.concat([pre, win]).drop_duplicates('period').sort_values('period')
    mom = _mom_growth(series.set_index('period')['rho'])
    # 只取窗口内各月的环比
    mom_win = mom.loc[[p for p in win['period'] if p in mom.index]].dropna()
    n_mom = int(len(mom_win))
    if n_mom == 0:
        return dict(
            city=win['city'].iloc[0],
            avg_growth=np.nan, persist_up=np.nan, persist_down=np.nan,
            n_mom=0, phase='数据不足', primary='数据不足', auxiliary='—',
        )

    avg_g = float(mom_win.mean())
    persist_up = float((mom_win > 0).mean())
    persist_down = float((mom_win < 0).mean())

    thr = config.GROWTH_RATE_THRESHOLD
    # —— 主判：窗口平均增长率 ——
    if avg_g >= thr:
        primary = '上升期'
    elif avg_g <= -thr:
        primary = '下降期'
    else:
        primary = '平稳'

    # —— 辅判：增长方向持续性 ——
    pthr = config.PERSIST_THRESHOLD
    if persist_up >= pthr:
        auxiliary = '上升期'
    elif persist_down >= pthr:
        auxiliary = '下降期'
    else:
        auxiliary = '平稳'

    # 合成：主判优先；主判平稳时用辅判
    if primary in ('上升期', '下降期'):
        phase = primary
    else:
        phase = auxiliary

    return dict(
        city=win['city'].iloc[0],
        avg_growth=avg_g,
        persist_up=persist_up,
        persist_down=persist_down,
        n_mom=n_mom,
        rho_start=float(series['rho'].iloc[0]),
        rho_end=float(win['rho'].iloc[-1]),
        primary=primary,
        auxiliary=auxiliary,
        phase=phase,
    )


def run_rise_fall(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    config.OUT.mkdir(parents=True, exist_ok=True)
    if panel is None:
        panel, _ = make_feature_frame()

    end = pd.Period('2026-10', freq='M')
    rows = [classify_city(g, end) for _, g in panel.groupby('city')]
    out = pd.DataFrame(rows).sort_values(['phase', 'avg_growth'], ascending=[True, False])
    out.to_csv(config.OUT / '升降期名单.csv', index=False, encoding='utf-8-sig')

    counts = out['phase'].value_counts().to_dict()
    lines = [
        '# 升降期判定',
        '',
        f'**主指标**：近 {config.GROWTH_WINDOW} 个月环比增长率的算术平均；'
        f'|平均增长率| ≥ {config.GROWTH_RATE_THRESHOLD:.0%} → 升/降，否则记平稳。',
        f'**辅指标**：同窗口内增长方向持续性——正向（或负向）环比月占比 ≥ {config.PERSIST_THRESHOLD:.0%}。',
        '**合成**：主判为升/降时直接采用；主判平稳时以辅判结果落地。',
        '',
        f'上升期 {counts.get("上升期", 0)} 城；下降期 {counts.get("下降期", 0)} 城；'
        f'平稳 {counts.get("平稳", 0)} 城；数据不足 {counts.get("数据不足", 0)}。',
        '',
        '## 上升期（按平均增长率）',
    ]
    for _, r in out[out['phase'] == '上升期'].iterrows():
        lines.append(
            f"- {r['city']}: 均增 {r['avg_growth']:+.2%}；"
            f"正向持续 {r['persist_up']:.0%} / 负向 {r['persist_down']:.0%}；"
            f"主={r['primary']} 辅={r['auxiliary']}"
        )
    lines.append('')
    lines.append('## 下降期（按平均增长率）')
    for _, r in out[out['phase'] == '下降期'].sort_values('avg_growth').iterrows():
        lines.append(
            f"- {r['city']}: 均增 {r['avg_growth']:+.2%}；"
            f"正向持续 {r['persist_up']:.0%} / 负向 {r['persist_down']:.0%}；"
            f"主={r['primary']} 辅={r['auxiliary']}"
        )
    lines.append('')
    lines.append('## 由辅判从平稳改入升/降')
    flipped = out[(out['primary'] == '平稳') & (out['phase'] != '平稳') & (out['phase'] != '数据不足')]
    if flipped.empty:
        lines.append('- （无）')
    else:
        for _, r in flipped.iterrows():
            lines.append(
                f"- {r['city']}: 主=平稳（均增 {r['avg_growth']:+.2%}）→ 辅={r['auxiliary']} "
                f"（正 {r['persist_up']:.0%} / 负 {r['persist_down']:.0%}）"
            )
    (config.OUT / '升降期摘要.md').write_text('\n'.join(lines), encoding='utf-8')
    print('rise/fall', counts, 'aux_flip', len(flipped))
    return out


if __name__ == '__main__':
    run_rise_fall()
