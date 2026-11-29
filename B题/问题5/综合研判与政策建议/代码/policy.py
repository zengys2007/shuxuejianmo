"""方案 D+E：分型协调与预测使用边界。"""

from __future__ import annotations

import pandas as pd

from load_upstream import load_select_metrics, load_typing


TYPE_POLICY = {
    '成熟高效型': {
        '协调规则': '运力向换乘枢纽与高峰走廊集中；跨线支援优先保正点，不均摊到低负荷外围',
        '政策要点': '考核正点率与高峰满载；新线重走廊补强；高峰增能与节假日预案优先',
    },
    '快速成长型': {
        '协调规则': '新线与既有线交接处加密接驳；延伸线爬坡期与骨干线错峰抽调',
        '政策要点': '立项/延线节奏挂钩近窗客运强度；巩固接驳与沿线开发，约束纯里程扩张',
    },
    '高人口密度型': {
        '协调规则': '优先核查高负荷换乘站与平行走廊的分时客流，再协调跨线运力',
        '政策要点': '以高峰满载率、换乘拥挤度核验扩容需求；单城类别单独跟踪',
    },
    '较大线网型': {
        '协调规则': '走廊级排班；全网统一时刻表弹性小于成熟高效型',
        '政策要点': '做精既有线服务与接驳；新线审慎、优先补走廊；培育通勤粘性',
    },
    '低强度运营型': {
        '协调规则': '以单线服务可靠性与公交接驳为主；避免按大网强度标准抽调支援',
        '政策要点': '考核服务频次与公交衔接，不强制对标高 ρ；新线审慎',
    },
}


def build_type_policy() -> pd.DataFrame:
    roster, centers = load_typing()
    counts = (
        roster.groupby(['type_name', 'phase'])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=['上升期', '下降期', '平稳'], fill_value=0)
    )
    n_city = roster.groupby('type_name').size()

    rows = []
    for _, c in centers.iterrows():
        name = str(c['type_name'])
        pol = TYPE_POLICY.get(name, {'协调规则': '', '政策要点': ''})
        ph = counts.loc[name] if name in counts.index else pd.Series({'上升期': 0, '下降期': 0, '平稳': 0})
        rows.append(
            {
                '类型': name,
                'cluster': int(c['cluster']),
                '城数': int(n_city.get(name, 0)),
                'rho': round(float(c['rho']), 4),
                'mileage': round(float(c['mileage']), 1),
                'age_years': round(float(c['age_years']), 2),
                'density': round(float(c['density']), 3),
                'avg_growth': round(float(c['avg_growth']), 5),
                '上升期': int(ph.get('上升期', 0)),
                '下降期': int(ph.get('下降期', 0)),
                '平稳': int(ph.get('平稳', 0)),
                '协调规则': pol['协调规则'],
                '政策要点': pol['政策要点'],
                '方案': 'D',
            }
        )
    return pd.DataFrame(rows)


def build_city_roster_enriched() -> pd.DataFrame:
    roster, _ = load_typing()
    pol = build_type_policy()[['类型', '协调规则', '政策要点']].rename(columns={'类型': 'type_name'})
    return roster.merge(pol, on='type_name', how='left')


def build_forecast_band() -> pd.DataFrame:
    m = load_select_metrics()
    return pd.DataFrame(
        [
            {
                '方案': 'E',
                '对象': '日客运量预测',
                '点预测用法': '仅作预案中心',
                '带宽': f"×(1±{m['daily_mape']:.1%})",
                '误差指标': 'MAPE',
                '数值': round(m['daily_mape'], 4),
                '尾部城': m['daily_worst3'],
                '制度建议': '禁止将点预测设为唯一考核 KPI；尾部城再放宽一档',
            },
            {
                '方案': 'E',
                '对象': '月客运强度预测',
                '点预测用法': '仅作预案中心',
                '带宽': f"×(1±{m['monthly_nmae']:.1%})",
                '误差指标': 'NMAE',
                '数值': round(m['monthly_nmae'], 4),
                '尾部城': m['monthly_worst3'],
                '制度建议': '用于半年强度监测区间；新线开通需重跑敏感性',
            },
        ]
    )


def build_policy_bullets() -> list[str]:
    m = load_select_metrics()
    return [
        '分类施策：按分型政策表制定地方实施细则；成熟网络跟踪可靠度与高峰满载，成长网络跟踪强度与接驳，高密度城市优先核查换乘拥挤。',
        '新线与延线挂钩客运强度：快速成长型与低强型立项节奏参考近窗ρ与升降期；成熟高效型新线以走廊补强为主。',
        '重大活动与气象纳入法定预案带宽：春节三阶段倍率、主办城赛中+15%～+30%、雪/雨/高温分级表写入年度运营预案。',
        f"预测制度用法：日预测带宽约±{m['daily_mape']:.1%}，月强度约±{m['monthly_nmae']:.1%}；点预测不作为唯一KPI。",
        '数据与日历治理：节假日调休、赛事主办范围、气象预警与客流台账对齐，保证倍率表可逐年复算。',
    ]
