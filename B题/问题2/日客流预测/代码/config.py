"""问题二路径与训练口径开关。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # B题
Q2 = Path(__file__).resolve().parents[1]  # 日客流预测
CODE = Q2 / '代码'
DATA = Q2 / '资料'
OUT = Q2 / '结果'

CLEAN_DAILY = (
    ROOT / '问题1' / '第1问_数据质量诊断与清洗' / '结果' / '日度客流及质量标记.csv'
)
RESULT1_TEMPLATE = ROOT / '附件' / '附件5' / 'result1.xlsx'
HOLIDAY_CAL_MODULE = ROOT / 'code'

# 标签：仅实测；补值只填滞后（可改 'observed_only' | 'include_imputed'）
LABEL_POLICY = 'observed_only'
IMPUTED_SOURCES = {'M1模型估计', 'M2模型估计', 'M3模型估计', 'M0线性插值'}
OBSERVED_SOURCE = '附件1原值'

RESULT1_CITIES = [
    '北京', '上海', '广州', '成都', '深圳', '武汉', '南京', '杭州', '重庆', '西安',
    '郑州', '天津', '苏州', '沈阳', '合肥', '长春', '昆明', '南昌', '贵阳', '厦门',
    '哈尔滨', '石家庄', '兰州', '常州',
]

FORECAST_START = '2026-11-01'
FORECAST_END = '2026-11-30'
BACKTEST_START = '2026-10-01'
BACKTEST_END = '2026-10-31'
AUX_BACKTEST_START = '2025-11-01'
AUX_BACKTEST_END = '2025-11-30'

RANDOM_STATE = 20261128
PRIMARY_METRIC = 'nmae'  # 城等权

# 全局 / 单城主树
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

# 局部残差浅树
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
VALID_DAYS = 30  # 训练末段作 early stopping
USE_CLIMATE_WEATHER = True
