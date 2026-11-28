"""问题四路径与聚类口径。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # B题
Q4 = Path(__file__).resolve().parents[1]
CODE = Q4 / '代码'
DATA = Q4 / '资料'
OUT = Q4 / '结果'

Q3_OUT = ROOT / '问题3' / '月客运强度预测' / '结果'
CROSS_SECTION = Q3_OUT / '关联_截面样本.csv'
RISE_FALL = Q3_OUT / '升降期名单.csv'

FEATURE_COLS = ['rho', 'mileage', 'pop', 'age_years', 'density', 'avg_growth']
CORR_THRESHOLD = 0.85
K_RANGE = range(2, 9)
RANDOM_STATE = 20261128
NOISE_SIGMA = 0.05
N_PERTURB = 20
PREFERRED_K = {3, 4, 5}

# 冗余冲突时优先保留
KEEP_PRIORITY = ['rho', 'mileage', 'pop', 'density', 'age_years', 'avg_growth']
