"""客运强度与规模 / 成熟度 / 密度的截面关联。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import config
from features import make_feature_frame


def _ols(y: np.ndarray, X: np.ndarray, names: list[str]) -> pd.DataFrame:
    """简单 OLS + HC1 近似标准误（对角稳健）。"""
    n, k = X.shape
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    # HC1
    xtx_inv = np.linalg.pinv(X.T @ X)
    meat = X.T @ (X * (resid**2)[:, None])
    cov = (n / max(n - k, 1)) * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tstat = beta / np.where(se > 0, se, np.nan)
    pval = 2 * stats.t.sf(np.abs(tstat), df=max(n - k, 1))
    rows = []
    for i, name in enumerate(names):
        rows.append(dict(
            term=name, coef=float(beta[i]), se=float(se[i]),
            t=float(tstat[i]), p=float(pval[i]),
        ))
    return pd.DataFrame(rows)


def run_association(panel: pd.DataFrame | None = None) -> dict:
    config.OUT.mkdir(parents=True, exist_ok=True)
    if panel is None:
        panel, _ = make_feature_frame()

    # 截面：2025-11～2026-10 近 12 月均值
    end = pd.Period('2026-10', freq='M')
    start = end - 11
    sub = panel[(panel['period'] >= start) & (panel['period'] <= end)].dropna(
        subset=['rho', 'pop', 'mileage', 'age_years']
    )
    agg = sub.groupby('city').agg(
        rho=('rho', 'mean'),
        pop=('pop', 'mean'),
        area_km2=('area_km2', 'first'),
        density=('density', 'mean'),
        mileage=('mileage', 'mean'),
        age_years=('age_years', 'mean'),
        n_lines=('n_lines', 'mean'),
    ).reset_index()
    agg['log_rho'] = np.log(agg['rho'].clip(lower=config.RHO_FLOOR))
    agg['log_pop'] = np.log(agg['pop'].clip(lower=1.0))
    agg['log_mileage'] = np.log(agg['mileage'].clip(lower=1e-3))
    agg['log_density'] = np.log(agg['density'].clip(lower=1e-6))

    # 相关
    corr_vars = ['rho', 'pop', 'mileage', 'age_years', 'density']
    corr = agg[corr_vars].corr()
    corr.to_csv(config.OUT / '关联_相关矩阵.csv', encoding='utf-8-sig')

    # 主回归：logρ ~ log人口 + 年限 + log里程
    y = agg['log_rho'].to_numpy()
    X = np.column_stack([
        np.ones(len(agg)),
        agg['log_pop'].to_numpy(),
        agg['age_years'].to_numpy(),
        agg['log_mileage'].to_numpy(),
    ])
    reg1 = _ols(y, X, ['const', 'log_pop', 'age_years', 'log_mileage'])
    reg1['spec'] = 'A_规模成熟度'

    # 对照：用人口密度替代里程
    X2 = np.column_stack([
        np.ones(len(agg)),
        agg['log_pop'].to_numpy(),
        agg['age_years'].to_numpy(),
        agg['log_density'].to_numpy(),
    ])
    reg2 = _ols(y, X2, ['const', 'log_pop', 'age_years', 'log_density'])
    reg2['spec'] = 'B_规模密度'

    regs = pd.concat([reg1, reg2], ignore_index=True)
    regs.to_csv(config.OUT / '关联_回归.csv', index=False, encoding='utf-8-sig')
    agg.to_csv(config.OUT / '关联_截面样本.csv', index=False, encoding='utf-8-sig')

    # 简要文字行
    def star(p):
        return '***' if p < 0.01 else '**' if p < 0.05 else '*' if p < 0.1 else ''

    lines = ['# 关联分析摘要', '']
    lines.append(f'有效截面样本：{len(agg)} 城，2025-11～2026-10 月均强度与外生指标。')
    lines.append('')
    lines.append('## 回归 A：logρ ~ log人口 + 运营年限 + log里程')
    for _, r in reg1.iterrows():
        if r['term'] == 'const':
            continue
        lines.append(
            f"- {r['term']}: coef={r['coef']:.4f} (se={r['se']:.4f}, p={r['p']:.3f}){star(r['p'])}"
        )
    lines.append('')
    lines.append('## 回归 B：logρ ~ log人口 + 运营年限 + log(人口密度)')
    for _, r in reg2.iterrows():
        if r['term'] == 'const':
            continue
        lines.append(
            f"- {r['term']}: coef={r['coef']:.4f} (se={r['se']:.4f}, p={r['p']:.3f}){star(r['p'])}"
        )
    lines.append('')
    lines.append('成熟度代理=运营年限；人口密度=全域常住人口（人）/对应行政面积（平方公里）。面积来源与估算方法见资料目录。')
    (config.OUT / '关联分析摘要.md').write_text('\n'.join(lines), encoding='utf-8')
    print('association done, n=', len(agg))
    return {'n': len(agg), 'reg': regs, 'corr': corr}


if __name__ == '__main__':
    run_association()
