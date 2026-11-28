"""方案 A/C：效应% → 运力/应急倍率表。"""

from __future__ import annotations

import pandas as pd

import config
from load_upstream import effect_lookup, load_effects, load_event_breakdown


def _row(theme: str, scene: str, info: dict, action: str, trigger: str, target: str) -> dict:
    return {
        '主题': theme,
        '场景': scene,
        '方案': 'A' if theme != '极端天气' else 'C',
        '效应%': round(info['效应%'], 2),
        '倍率m': round(info['倍率'], 4),
        '下限%': round(info['下限%'], 2),
        '上限%': round(info['上限%'], 2),
        'p值': round(info['p值'], 4),
        '可操作措施': action,
        '触发条件': trigger,
        '作用对象': target,
        '变量': info['变量'],
    }


def build_effect_multipliers() -> pd.DataFrame:
    eff = load_effects()
    rows: list[dict] = []

    for key, (label, _) in config.WEEKDAY_MAP.items():
        info = effect_lookup(eff, key)
        rows.append(
            _row(
                '运力配置',
                f'星期·{label}',
                info,
                f'相对周一常态运力按 ×{info["倍率"]:.3f} 设基础档'
                + ('；侧重晚高峰加开' if label == '周五' else '；非高峰可压一档'),
                '常规排班周期（无预警、无重大活动）',
                '24 城日度线网',
            )
        )

    holiday_actions = {
        'phase_春节节前': ('节前压峰、疏解通勤叠加', '春节假日前 7 日窗口', '全网'),
        'phase_春节节中': ('减能至约 0.55 带宽，保留干线与枢纽接驳', '春节法定假日（节中）', '全网'),
        'phase_春节节后': ('按爬坡恢复，避免一次性回到工作日满表', '春节假日后 7 日窗口', '全网'),
        'phase_五一节前': ('仅列关注档，不写死强增能', '五一节前 7 日（敏感性高）', '通勤网络型城市'),
        'phase_五一节中': ('关注档；全期效应不显著时维持常态并监测', '五一法定假日', '通勤网络型城市'),
        'phase_五一节后': ('关注档；按回程客流微调', '五一节后 7 日', '通勤网络型城市'),
        'phase_国庆节前': ('备峰约 +5% 运力带宽', '国庆节前 7 日', '通勤为主网络型城市'),
        'phase_国庆节中': ('按城监测；全期效应不显著则维持常态', '国庆法定假日', '全网'),
        'phase_国庆节后': ('回程高峰监测，必要时小幅加开', '国庆节后 7 日', '全网'),
    }
    for key in config.HOLIDAY_KEYS:
        info = effect_lookup(eff, key)
        action, trigger, target = holiday_actions[key]
        rows.append(_row('节假日预案', key.replace('phase_', ''), info, action, trigger, target))

    event_actions = {
        '体育赛事阶段_体育赛事赛前': ('主办城赛前监测，必要时枢纽限流就绪', '公开赛期前 7 日', '主办城'),
        '体育赛事阶段_体育赛事赛中': ('运力带宽 +15%～+30%；临时候车限流与加开', '公开赛期（赛中）', '主办城；非主办城不套用'),
        '体育赛事阶段_体育赛事赛后': ('赛后疏散加开，视客流回落收档', '公开赛期后 7 日', '主办城'),
    }
    for key in config.EVENT_KEYS:
        info = effect_lookup(eff, key)
        action, trigger, target = event_actions[key]
        rows.append(
            _row('赛事预案', key.replace('体育赛事阶段_', ''), info, action, trigger, target)
        )

    weather_actions = {
        '雪': (
            '备班、道岔与站区防滑、信息加密；备班优先于按需求等比例减列',
            '有雪 / 暴雪预警或当日降雪',
            '北方及高原城优先',
        ),
        '降水每10毫米': (
            '按雨强升档加密巡检与排水；大客流站限流话术就绪',
            '暴雨预警或累计降水每跨 10 mm 升一档',
            '全城走廊与低洼站',
        ),
        '最高温至少35度': (
            '站台通风/供水与客流引导；高峰通勤线保底运力',
            '高温橙色及以上或实测最高温 ≥35℃',
            '夏季高负荷城',
        ),
    }
    for key in config.WEATHER_KEYS:
        info = effect_lookup(eff, key)
        action, trigger, target = weather_actions[key]
        rows.append(_row('极端天气', key, info, action, trigger, target))

    return pd.DataFrame(rows)


def build_event_breakdown_table() -> pd.DataFrame:
    """赛中分项（若变量名可识别）。"""
    br = load_event_breakdown()
    # 分项表与主表结构相同；筛含赛事名的行
    sub = br.loc[br['变量'].astype(str).str.startswith('体育赛事分项_')].copy()
    if sub.empty:
        return pd.DataFrame(columns=['变量', '效应%', '倍率m', '下限%', '上限%', 'p值'])
    out = sub[['变量', '效应%', '下限%', '上限%', 'p值']].copy()
    out['倍率m'] = 1.0 + out['效应%'] / 100.0
    for c in ['效应%', '下限%', '上限%', '倍率m', 'p值']:
        out[c] = out[c].astype(float).round(4)
    return out.reset_index(drop=True)
