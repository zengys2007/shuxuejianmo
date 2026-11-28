"""问题五路径与量化口径（A+B / A / C / D+E）。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]  # B题
Q5 = Path(__file__).resolve().parents[1]
CODE = Q5 / '代码'
DATA = Q5 / '资料'
OUT = Q5 / '结果'

Q1_FACTORS = ROOT / '问题1' / '第3问_影响因素量化' / '结果'
Q1_DAILY = ROOT / '问题1' / '第1问_数据质量诊断与清洗' / '结果' / '日度客流及质量标记.csv'
Q1_EVENT_BREAKDOWN = Q1_FACTORS / '赛事分项条件关联.csv'
Q1_EFFECTS = Q1_FACTORS / '日度条件关联.csv'

Q2_OUT = ROOT / '问题2' / '日客流预测' / '结果'
Q2_PRED = Q2_OUT / '预测_2026-11.csv'
Q2_SELECT = Q2_OUT / '选模记录.json'
Q2_CITY_ERR = Q2_OUT / '回测分城误差.csv'

Q3_OUT = ROOT / '问题3' / '月客运强度预测' / '结果'
Q3_SELECT = Q3_OUT / '选模记录.json'
Q3_RISE_FALL = Q3_OUT / '升降期名单.csv'

Q4_OUT = ROOT / '问题4' / '城市运营分型' / '结果'
Q4_ROSTER = Q4_OUT / '分型名单.csv'
Q4_CENTERS = Q4_OUT / '聚类中心.csv'

# B：近窗同星期均值
BASELINE_WEEKS = 8
FORECAST_START = '2026-11-01'
BAND2 = 0.15  # 二档阈值（相对 |r-1|）

# 效应表变量 → 场景标签
WEEKDAY_MAP = {
    'weekday_4': ('周五', 4),
    'weekday_5': ('周六', 5),
    'weekday_6': ('周日', 6),
}
HOLIDAY_KEYS = [
    'phase_春节节前',
    'phase_春节节中',
    'phase_春节节后',
    'phase_五一节前',
    'phase_五一节中',
    'phase_五一节后',
    'phase_国庆节前',
    'phase_国庆节中',
    'phase_国庆节后',
]
WEATHER_KEYS = ['雪', '降水每10毫米', '最高温至少35度']
EVENT_KEYS = [
    '体育赛事阶段_体育赛事赛前',
    '体育赛事阶段_体育赛事赛中',
    '体育赛事阶段_体育赛事赛后',
]
