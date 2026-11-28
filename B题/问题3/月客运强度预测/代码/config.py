"""问题三路径与训练口径开关（预测族对齐问题二）。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # B题
Q3 = Path(__file__).resolve().parents[1]  # 月客运强度预测
CODE = Q3 / '代码'
DATA = Q3 / '资料'
OUT = Q3 / '结果'

ATT2 = ROOT / '附件' / '附件2.xlsx'
ATT3 = ROOT / '附件' / '附件3.xlsx'
ATT4 = ROOT / '附件' / '附件4.xlsx'
RESULT2_TEMPLATE = ROOT / '附件' / '附件5' / 'result2.xlsx'
EVENT_CAL = ROOT / '问题1' / '第1问_数据质量诊断与清洗' / '资料' / '外部事件日历.csv'

EXCLUDE_CITIES = {'珠海'}

TABLE2_CITIES = [
    '北京', '上海', '广州', '杭州', '长沙', '重庆',
    '乌鲁木齐', '大连', '青岛', '芜湖', '淮安', '三亚',
]

FORECAST_MONTHS = [
    '2026-11', '2026-12', '2027-01', '2027-02', '2027-03', '2027-04',
]
BACKTEST_MONTHS = [
    '2026-05', '2026-06', '2026-07', '2026-08', '2026-09', '2026-10',
]
HORIZON = 6
POP_HOLD_YEAR = 2025
RHO_FLOOR = 1e-4
RANDOM_STATE = 20261128
PRIMARY_METRIC = 'nmae'

# 对齐问题二：全局主树 / 局部残差浅树
GLOBAL_PARAMS = {
    'lgbm': dict(
        n_estimators=600, learning_rate=0.05, max_depth=7,
        num_leaves=48, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=-1,
        verbose=-1,
    ),
    'xgb': dict(
        n_estimators=600, learning_rate=0.05, max_depth=7,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        random_state=RANDOM_STATE, n_jobs=-1,
        tree_method='hist', verbosity=0,
    ),
}

LOCAL_PARAMS = {
    'lgbm': dict(
        n_estimators=300, learning_rate=0.04, max_depth=4,
        num_leaves=16, subsample=0.9, colsample_bytree=0.9,
        reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=-1,
        verbose=-1,
    ),
    'xgb': dict(
        n_estimators=300, learning_rate=0.04, max_depth=4,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        random_state=RANDOM_STATE, n_jobs=-1,
        tree_method='hist', verbosity=0,
    ),
}

EARLY_STOPPING_ROUNDS = 40
VALID_MONTHS = 6  # 训练末段 early stopping

# 升降期：主=窗口平均增长率；辅=增长方向持续性
GROWTH_WINDOW = 6          # 近 W 个月环比
GROWTH_RATE_THRESHOLD = 0.01   # |平均增长率| ≥ 1%/月 → 升/降
PERSIST_THRESHOLD = 2 / 3      # 同向环比月占比 ≥ 2/3 时辅判升/降
