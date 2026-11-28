# -*- coding: utf-8 -*-
"""
B题 问题1(1)  城市轨道交通客流数据 —— 质量诊断与清洗
=====================================================
六步流程（与《Q1数据清洗方案.md》一一对应）：
  Step 0  加载与结构规范化（类型统一、全日历骨架、城市/始运营时间合并）
  Step 1  缺失值识别（整行缺失 / 字段缺失 / 隐性缺失；未运营期排除）
  Step 2  异常值识别（星期效应剥离 + MAD残差 + 水平位移检测 + 里程跳变 + 月度一致性）
  Step 3  异常归因（新线开通 / 疫情管控 / 极端天气 / 春节与节假日 / 数据错误）
  Step 4  缺失值填补与错误修正（短缺口插值 / 附件2月度校准 / 兜底插值，全量留痕）
  Step 5  交付产物（clean_daily.csv + quality_report.md + 事件/填补日志 + 缺失热力图）

核心原则：异常 ≠ 错误。
  错误数据（隐性缺失、无事件可解释的极端离群）→ 修复并留痕；
  真实异常（疫情、新线、极端天气、春节）→ 保留原值，只打事件标签。

运行（在仓库根目录或任意位置均可）：
  python -I "B题/code/q1_data_cleaning.py"            # 完整流程
  python -I "B题/code/q1_data_cleaning.py" --diag     # 仅诊断（不填补、不修正）
可选依赖：statsmodels（有则用STL分解，无则自动用同星期基线残差，结果略有差异）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 可选依赖
try:
    from statsmodels.tsa.seasonal import STL
    HAS_STL = True
except Exception:
    HAS_STL = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    HAS_PLOT = True
except Exception:
    HAS_PLOT = False

# ---------------------------------------------------------------- 路径
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent
DATA_DIR = BASE_DIR / "附件"
OUT_DIR = BASE_DIR / "output_q1"
F_DAILY = DATA_DIR / "附件1.xlsx"
F_MONTHLY = DATA_DIR / "附件2.xlsx"
F_START = DATA_DIR / "附件3.xlsx"

DATE_START = "2019-01-01"
DATE_END = "2026-10-31"

# ---------------------------------------------------------------- 参数（论文需说明）
P = dict(
    mad_k=3.5,             # 残差MAD离群阈值：z=0.6745*|r-med|/MAD > 3.5 判离群
    mad_k_correct=6.0,     # “未解释”离群达到该值才判“数据错误”并修正
    shift_rel=0.15,        # 水平位移：前后窗口均值相对变化阈值
    shift_win=30,          # 水平位移：前后窗口长度（天）
    short_gap_max=3,       # 连续缺口≤3天用插值；>3天用附件2月度校准/兜底插值
    monthly_bias_tol=0.05, # 题目注1：日度月合计与附件2月度值偏差容差±5%
    km_jump_abs=1.0,       # 里程单日跳增≥1公里 视为基础设施变化
    st_jump_abs=3,         # 站点数单日跳增≥3 视为基础设施变化
    heavy_rain_mm=25.0,    # 暴雨阈值（日降水量mm）
    hot_temp=35.0,         # 高温阈值（最高温，℃）
    cold_temp=-10.0,       # 严寒阈值（最低温，℃）
)

# ---------------------------------------------------------------- 事件库（论文需注明来源）
# 法定节假日 / 调休：与第1问 `外部事件日历.csv` 同源（国务院办公厅历年通知）。
from holiday_calendar import spring_festival_windows, named_holiday_windows

SPRING_FESTIVAL = spring_festival_windows()
HOLIDAYS_OTHER = {
    "国庆": named_holiday_windows('国庆'),
    "五一": named_holiday_windows('劳动节'),
}
# 主要疫情管控阶段（归因打标用；来源：各地防控通告，论文需注明）
PANDEMIC_PHASES = [
    ("2020-01-23", "2020-04-08", "疫情第一波（武汉封城至解封）"),
    ("2020-04-09", "2021-12-31", "疫情常态化防控期"),
    ("2022-03-28", "2022-06-01", "上海等地静态管理期"),
    ("2022-06-02", "2022-11-30", "疫情多点散发期"),
    ("2022-12-01", "2023-02-28", "防控转段与感染高峰"),
]
PANDEMIC_ERA = ("2020-01-23", "2023-02-28")

# ---------------------------------------------------------------- 天气解析
W_KEYS = [("雪", "snow"), ("雨", "rain"), ("雷", "thunder"),
          ("雾", "fog"), ("霾", "haze"), ("沙", "dust"), ("尘", "dust"), ("雹", "hail")]


def parse_weather(txt):
    """'雨[0.1]' -> (核心文本, 方括号数值, {类型标志})"""
    txt = "" if pd.isna(txt) else str(txt)
    m = re.search(r"\[([0-9.]+)\]", txt)
    bracket = float(m.group(1)) if m else np.nan
    core = re.sub(r"\[[^\]]*\]", "", txt).strip()
    flags = {k: int(kw in core) for kw, k in W_KEYS}
    return core, bracket, flags


def parse_temp(txt):
    """'24~33°' -> (最低温, 最高温)；单值时两者相同"""
    txt = "" if pd.isna(txt) else str(txt).replace("°", "").replace("℃", "")
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*~\s*(-?\d+(?:\.\d+)?)", txt)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        return (lo, hi) if lo <= hi else (hi, lo)
    m = re.search(r"(-?\d+(?:\.\d+)?)", txt)
    if m:
        v = float(m.group(1))
        return (v, v)
    return (np.nan, np.nan)


def pick(df, *keys):
    """按关键字模糊匹配列名（兼容全角/半角括号差异）"""
    for k in keys:
        for c in df.columns:
            if k in str(c):
                return c
    raise KeyError(f"未找到包含 {keys} 的列；现有列：{list(df.columns)}")


# ---------------------------------------------------------------- 小工具
def md_table(rows, headers):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def contiguous_runs(dates, gap_tol_days=0):
    """把日期列表合并为连续段；gap_tol_days=0 表示严格逐日连续"""
    if not dates:
        return []
    dates = sorted(dates)
    runs, cur = [], [dates[0]]
    for d in dates[1:]:
        if (d - cur[-1]).days <= gap_tol_days + 1:
            cur.append(d)
        else:
            runs.append(cur)
            cur = [d]
    runs.append(cur)
    return runs


def split_by_month(dates):
    """一段日期按自然月切分（保持顺序）"""
    out = {}
    for d in dates:
        out.setdefault(d.strftime("%Y-%m"), []).append(d)
    return list(out.values())


def fallback_resid(s: pd.Series) -> pd.Series:
    """无statsmodels时的周基线残差：减去前1~4个同星期值均值"""
    base = pd.concat([s.shift(7 * k) for k in (1, 2, 3, 4)], axis=1).mean(axis=1)
    return (s - base).fillna(0.0)


# ================================================================ Step 0
def step0_load(diag: bool):
    print("== Step 0 加载与结构规范化 ==")
    raw = pd.read_excel(F_DAILY)
    raw = raw.rename(columns={
        pick(raw, "ID", "id"): "id",
        pick(raw, "日期"): "date",
        pick(raw, "城市key"): "city_key",
        pick(raw, "城市名称"): "city",
        pick(raw, "客运量"): "pax",
        pick(raw, "里程"): "km",
        pick(raw, "站点数"): "stations",
        pick(raw, "天气"): "weather",
        pick(raw, "气温"): "temp",
        pick(raw, "降水量"): "precip",
    })
    n_raw = len(raw)
    raw["city"] = raw["city"].astype(str).str.strip()
    raw["city_key"] = raw["city_key"].astype(str).str.strip().str.lower()
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    for c in ["pax", "km", "stations", "precip"]:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    bad_date = raw["date"].isna().sum()
    dup = raw.duplicated(subset=["city", "date"]).sum()
    raw = raw.dropna(subset=["city", "date"]).drop_duplicates(subset=["city", "date"], keep="first")
    raw["src_row"] = True
    print(f"  附件1：{n_raw} 行；日期非法 {bad_date}；(城市,日期)重复 {dup} → 已去重")

    # 全日历骨架
    cities = sorted(raw["city"].unique())
    all_dates = pd.date_range(DATE_START, DATE_END, freq="D")
    full = pd.MultiIndex.from_product([cities, all_dates], names=["city", "date"])
    df = raw.set_index(["city", "date"]).reindex(full).reset_index()
    df["src_row"] = df["src_row"].eq(True)
    df["dow"] = df["date"].dt.dayofweek
    df["ym_str"] = df["date"].dt.strftime("%Y-%m")
    print(f"  骨架：{len(cities)} 城 × {len(all_dates)} 天 = {len(df)} 行")

    # 附件2（月度）
    mraw = pd.read_excel(F_MONTHLY)
    mraw = mraw.rename(columns={
        pick(mraw, "年月"): "ym_raw",
        pick(mraw, "城市名称") if any("城市名称" in str(c) for c in mraw.columns) else pick(mraw, "城市"): "city",
        pick(mraw, "运营线路条数"): "lines_m",
        pick(mraw, "运营里程"): "km_m",
        pick(mraw, "客运强度"): "inten_m",
        pick(mraw, "客运量"): "pax_m",
        pick(mraw, "进站量"): "entry_m",
    })
    ext = mraw["ym_raw"].astype(str).str.extract(r"(\d{4})\D+(\d{1,2})")
    mraw["year"], mraw["month"] = pd.to_numeric(ext[0], errors="coerce"), pd.to_numeric(ext[1], errors="coerce")
    mraw = mraw.dropna(subset=["year", "month"])
    mraw["year"], mraw["month"] = mraw["year"].astype(int), mraw["month"].astype(int)
    mraw["city"] = mraw["city"].astype(str).str.strip()
    mraw = mraw.drop_duplicates(subset=["city", "year", "month"], keep="first")
    for c in ["lines_m", "km_m", "pax_m", "entry_m", "inten_m"]:
        mraw[c] = pd.to_numeric(mraw[c], errors="coerce")
    n_theory = mraw["city"].nunique() * 70
    print(f"  附件2：{len(mraw)} 行 / {mraw['city'].nunique()} 城（理论 {n_theory} 行，月度缺口 {n_theory - len(mraw)}）")

    # 附件3（始运营时间）
    sraw = pd.read_excel(F_START)
    sraw = sraw.rename(columns={pick(sraw, "城市名称"): "city", pick(sraw, "始运营"): "start_raw"})
    sraw["city"] = sraw["city"].astype(str).str.strip()

    def parse_start(s):
        s = str(s)
        m = re.search(r"(\d{4})\D+(\d{1,2})", s) or re.search(r"(\d{4})\s*年?\s*(\d{1,2})?", s)
        if not m:
            return pd.NaT
        y = int(m.group(1))
        mo = int(m.group(2)) if m.group(2) else 1
        return pd.Timestamp(y, mo, 1)

    sraw["service_start"] = sraw["start_raw"].map(parse_start)
    start_map = dict(zip(sraw["city"], sraw["service_start"]))
    print(f"  附件3：{len(sraw)} 城；始运营时间解析失败 {sraw['service_start'].isna().sum()} 个")

    # 合并始运营时间（缺附件3的城以数据中首条记录日兜底）
    first_obs = df[df["src_row"]].groupby("city")["date"].min()
    df["service_start"] = df["city"].map(start_map)
    df["service_start"] = df["service_start"].fillna(df["city"].map(first_obs))
    df["not_in_service"] = df["date"] < df["service_start"]

    # 事件窗口标记
    d = df["date"]
    sf = pd.Series(False, index=df.index)
    for a, b in SPRING_FESTIVAL.values():
        sf |= (d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))
    sf_infl = pd.Series(False, index=df.index)
    for a, b in SPRING_FESTIVAL.values():
        sf_infl |= (d >= pd.Timestamp(a) - pd.Timedelta(days=7)) & (d <= pd.Timestamp(b) + pd.Timedelta(days=7))
    hol, hol_name = pd.Series(False, index=df.index), pd.Series("", index=df.index)
    for name, lst in HOLIDAYS_OTHER.items():
        for a, b in lst:
            m = (d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))
            hol |= m
            hol_name = hol_name.where(~m, name)
    pand, pand_lab = pd.Series(False, index=df.index), pd.Series("", index=df.index)
    for a, b, lab in PANDEMIC_PHASES:
        m = (d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))
        pand |= m
        pand_lab = pand_lab.mask(m & (pand_lab == ""), lab)
    era = (d >= pd.Timestamp(PANDEMIC_ERA[0])) & (d <= pd.Timestamp(PANDEMIC_ERA[1]))
    df["sf_core"], df["sf_infl"] = sf, sf_infl
    df["holiday"], df["holiday_name"] = hol, hol_name
    df["pandemic_era"], df["pandemic_phase"] = era, pand_lab.where(pand, "")

    # 天气解析
    parsed = df["weather"].map(parse_weather)
    df["weather_core"] = parsed.map(lambda t: t[0])
    df["w_bracket_mm"] = parsed.map(lambda t: t[1])
    for _, k in W_KEYS:
        df[f"w_{k}"] = parsed.map(lambda t: t[2][k])
    tp = df["temp"].map(parse_temp)
    df["temp_min"] = tp.map(lambda t: t[0]).astype(float)
    df["temp_max"] = tp.map(lambda t: t[1]).astype(float)
    df["precip_raw"] = df["precip"]
    df["precip"] = df["precip"].fillna(df["w_bracket_mm"])
    df["precip_filled"] = df["precip_raw"].isna() & df["precip"].notna()
    df["precip"] = df["precip"].fillna(0.0)
    df["precip_filled"] = df["precip_filled"] | df["precip_raw"].isna()
    df["w_heavy_rain"] = (df["precip"] >= P["heavy_rain_mm"]).astype(int)
    df["w_extreme_hot"] = (df["temp_max"] >= P["hot_temp"]).astype(int)
    df["w_extreme_cold"] = (df["temp_min"] <= P["cold_temp"]).astype(int)
    df["wx_extreme"] = ((df["w_snow"] == 1) | (df["w_heavy_rain"] == 1) |
                        (df["w_extreme_hot"] == 1) | (df["w_extreme_cold"] == 1))
    print(f"  天气解析完成：雨 {df['w_rain'].sum()} 天，雪 {df['w_snow'].sum()} 天，"
          f"暴雨 {df['w_heavy_rain'].sum()} 天；气温缺失 "
          f"{df['temp_min'].isna().sum()} 行")
    return df, mraw


# ================================================================ Step 1
def step1_missing(df: pd.DataFrame):
    print("== Step 1 缺失值识别 ==")
    df["pax_raw"] = df["pax"].copy()
    df["miss_row"] = (~df["src_row"]) & (~df["not_in_service"])
    df["implicit_zero"] = (df["pax_raw"] == 0) & (df["km_raw"].fillna(0) > 0) if "km_raw" in df else (df["pax_raw"] == 0) & (df["km"].fillna(0) > 0)
    df["neg_pax"] = df["pax_raw"] < 0
    n_impl, n_neg = int(df["implicit_zero"].sum()), int(df["neg_pax"].sum())
    df.loc[df["implicit_zero"] | df["neg_pax"], "pax"] = np.nan  # 隐性缺失→显式NaN
    post = ~df["not_in_service"]
    print(f"  整行缺失（非未运营）：{int(df['miss_row'].sum())} 行 "
          f"({df['miss_row'].mean() * 100:.2f}%)；未运营期行数 {int(df['not_in_service'].sum())}")
    print(f"  字段缺失（未运营期外）：客运量 {int((df['pax'].isna() & post).sum())} / "
          f"里程 {int((df['km'].isna() & post).sum())} / 站点 {int((df['stations'].isna() & post).sum())}")
    print(f"  隐性缺失（0值但里程>0）：{n_impl}；负值：{n_neg} → 已转 NaN 待填补")
    return df


# ================================================================ Step 2
def step2_detect(df: pd.DataFrame):
    print("== Step 2 异常值识别 ==")
    # --- 基础设施量前向填充（阶梯变量）---
    for col in ["km", "stations"]:
        df["km_raw" if col == "km" else "st_raw"] = df[col].copy()
        df[col] = df.groupby("city")[col].transform(lambda s: s.ffill().bfill())
        df.loc[df["not_in_service"], col] = np.nan

    # --- 里程/站点跳变（候选新线开通）---
    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    df["km_diff"] = df.groupby("city")["km"].diff()
    df["st_diff"] = df.groupby("city")["stations"].diff()
    jump = df[(df["km_diff"] >= P["km_jump_abs"]) | (df["st_diff"] >= P["st_jump_abs"])]
    infra_dates = {}
    for c, g in jump.groupby("city"):
        infra_dates[c] = contiguous_runs(list(g["date"]), gap_tol_days=3)
    df["near_infra"] = False
    for c, runs in infra_dates.items():
        idx = df.index[df["city"] == c]
        near = pd.Series(False, index=idx)
        dd = df.loc[idx, "date"]
        for run in runs:
            for jd in run:
                near |= (dd >= jd - pd.Timedelta(days=7)) & (dd <= jd + pd.Timedelta(days=7))
        df.loc[idx, "near_infra"] = near.values
    print(f"  里程/站点跳变段：{sum(len(r) for r in infra_dates.values())} 个（候选新线开通）")

    # --- 星期因子（正常期观测值）---
    observed = df["pax"].notna()
    normal = observed & (~df["not_in_service"]) & (~df["pandemic_era"]) & (~df["sf_core"]) & (df["pax"] > 0)
    fw = df[normal].groupby(["city", "dow"])["pax"].mean().rename("fw").reset_index()
    df = df.merge(fw, on=["city", "dow"], how="left")
    df["fw"] = df["fw"].fillna(1.0)
    df.loc[df["fw"] <= 0, "fw"] = 1.0
    df["pax_adj"] = df["pax"] / df["fw"]

    # --- 预填补（仅为得到可分解的完整序列，不作最终填补）---
    qmed = df[normal].groupby(["city", "dow"])["pax"].median().rename("pax_med_dow").reset_index()
    df = df.merge(qmed, on=["city", "dow"], how="left")
    cmed = df.groupby("city")["pax"].transform("median")
    df["pax_med_dow"] = df["pax_med_dow"].fillna(cmed)
    df["pax_q"] = df["pax"].fillna(df["pax_med_dow"])
    df.loc[df["not_in_service"], "pax_q"] = np.nan

    # --- 残差与MAD离群 ---
    df["resid"] = np.nan
    for c, g in df[~df["not_in_service"]].groupby("city"):
        g = g.sort_values("date")
        s = pd.Series(g["pax_q"].values, index=g["date"]).astype(float)
        if s.isna().all():
            continue
        s = s.interpolate(limit_direction="both")
        r = STL(s, period=7, robust=True).fit().resid if HAS_STL else fallback_resid(s)
        df.loc[g.index, "resid"] = r.values
    med = df.groupby("city")["resid"].transform("median")
    mad = (df["resid"] - med).abs().groupby(df["city"]).transform("median")
    df["z"] = 0.6745 * (df["resid"] - med) / mad.replace(0, np.nan)
    df["outlier"] = (df["z"].abs() > P["mad_k"]) & observed & (~df["not_in_service"])
    df["outlier_dir"] = np.where(df["z"] < 0, "dip", "spike")
    n_out = int(df["outlier"].sum())
    print(f"  周基线残差（STL={HAS_STL}）MAD离群点：{n_out} "
          f"(dip {int((df['outlier'] & (df['outlier_dir'] == 'dip')).sum())} / "
          f"spike {int((df['outlier'] & (df['outlier_dir'] == 'spike')).sum())})")

    # --- 水平位移检测 ---
    shift_rows = []
    for c, g in df.groupby("city"):
        g = g.sort_values("date")
        s = pd.Series(g["pax_adj"].values, index=g["date"]).astype(float)
        if s.notna().sum() < P["shift_win"] * 3:
            continue
        s = s.interpolate(limit_direction="both")
        w = P["shift_win"]
        prev = s.shift(1).rolling(w, min_periods=w - 5).mean()
        nxt = s.shift(-w).rolling(w, min_periods=w - 5).mean()
        rel = ((nxt - prev) / prev.replace(0, np.nan)).abs()
        cand = list(rel[rel > P["shift_rel"]].index)
        for run in contiguous_runs(cand, gap_tol_days=3):
            t = run[0]
            r_ = rel.get(t, np.nan)
            direction = "up" if (nxt.get(t, 0) - prev.get(t, 0)) > 0 else "down"
            shift_rows.append(dict(city=c, date=t, rel=float(r_), direction=direction))
    print(f"  水平位移候选点（前后{P['shift_win']}日均值变化>{P['shift_rel']:.0%}）：{len(shift_rows)} 个")

    # --- 月度一致性（基于观测值）---
    return df, infra_dates, shift_rows


def monthly_check(df: pd.DataFrame, mraw: pd.DataFrame, col: str):
    """日度月合计 vs 附件2月度值；col 为日度对比列"""
    m = mraw[["city", "year", "month", "pax_m"]].copy()
    m["ym_str"] = m["year"].astype(str) + "-" + m["month"].astype(str).str.zfill(2)
    daily = df[~df["not_in_service"]].groupby(["city", "ym_str"])[col].sum().rename("daily_sum").reset_index()
    chk = daily.merge(m[["city", "ym_str", "pax_m"]], on=["city", "ym_str"], how="inner")
    chk = chk[chk["pax_m"] > 0].copy()
    chk["bias"] = (chk["daily_sum"] - chk["pax_m"]) / chk["pax_m"]
    chk["over_tol"] = chk["bias"].abs() > P["monthly_bias_tol"]
    return chk


# ================================================================ Step 3
def step3_attribute(df: pd.DataFrame, infra_dates: dict, shift_rows: list):
    print("== Step 3 异常归因 ==")
    df["event_type"] = ""
    df["run_id"] = np.nan

    out_days = df[df["outlier"]].sort_values(["city", "date"])
    run_id, events = 0, []
    for c, g in out_days.groupby("city"):
        for run in contiguous_runs(list(g["date"]), gap_tol_days=2):
            run_id += 1
            t0 = run[0]
            sub = df.index[(df["city"] == c) & df["date"].isin(run)]
            z0 = float(df.loc[sub[0], "z"])
            direction = df.loc[sub, "outlier_dir"].mode().iloc[0]
            wx = bool(df.loc[sub, "wx_extreme"].any())
            sf = bool(df.loc[sub, "sf_core"].any())
            hn_list = [x for x in df.loc[sub, "holiday_name"] if x]
            near_infra = bool(df.loc[sub, "near_infra"].any())
            pand = str(df.loc[sub, "pandemic_phase"].iloc[df.loc[sub, "pandemic_phase"].ne("").argmax()] if df.loc[sub, "pandemic_phase"].ne("").any() else "")
            if direction == "dip" and sf:
                etype = "春节效应"
            elif direction == "dip" and hn_list:
                etype = f"法定节假日({hn_list[0]})"
            elif direction == "dip" and pand:
                etype = f"疫情管控({pand})"
            elif direction == "dip" and wx:
                etype = "极端天气"
            elif direction == "spike" and near_infra:
                etype = "新线开通相关"
            else:
                etype = "未解释"
            df.loc[sub, "event_type"] = etype
            df.loc[sub, "run_id"] = run_id
            events.append(dict(run_id=run_id, type=etype, city=c,
                               date_start=t0.strftime("%Y-%m-%d"),
                               date_end=run[-1].strftime("%Y-%m-%d"),
                               days=len(run), z_max=float(df.loc[sub, "z"].abs().max()),
                               direction=direction))
    cnt = Counter(e["type"] for e in events)
    for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
        print(f"    {k}: {v} 段")

    # 修正规则：未解释且超 mad_k_correct → 数据错误，转 NaN 待填补
    to_fix = df["outlier"] & (df["event_type"] == "未解释") & (df["z"].abs() >= P["mad_k_correct"])
    df["pax_corrected"] = False
    df.loc[to_fix, "pax_corrected"] = True
    df.loc[to_fix, "pax"] = np.nan
    print(f"  判定“数据错误”并修正：{int(to_fix.sum())} 天（{df.loc[to_fix, 'city'].nunique()} 城）")

    # 水平位移归因
    sf_infl_set = set(map(tuple, df.loc[df["sf_infl"], ["city", "date"]].values.tolist()))
    for e in shift_rows:
        t, c = e["date"], e["city"]
        jds = [d for run in infra_dates.get(c, []) for d in run]
        if any(abs((t - jd).days) <= 7 for jd in jds):
            e["attr"] = "新线开通/延伸"
        elif (c, t) in sf_infl_set:
            e["attr"] = "春节前后效应"
        elif pd.Timestamp(PANDEMIC_ERA[0]) <= t <= pd.Timestamp(PANDEMIC_ERA[1]):
            e["attr"] = "疫情期水平变化"
        else:
            e["attr"] = "未归因位移"
    return df, events


# ================================================================ Step 4
def step4_impute(df: pd.DataFrame, mraw: pd.DataFrame, diag: bool):
    print("== Step 4 缺失值填补与错误修正 ==")
    df["pax_clean"] = df["pax"]
    df["pax_imputed"] = False
    df["pax_method"] = ""
    if diag:
        print("  [诊断模式] 跳过填补")
        return df, []

    monthly_map = {}
    for _, r in mraw.iterrows():
        if np.isfinite(r["pax_m"]):
            monthly_map[(r["city"], f"{int(r['year'])}-{str(int(r['month'])).zfill(2)}")] = float(r["pax_m"])

    logs = []
    for c, g in df.groupby("city"):
        gi = g.index
        last_obs = df.loc[gi, "date"][df.loc[gi, "src_row"]].max()
        # 尾部缺口：若该月附件2有月度参考值，允许越过后一条观测继续填补（如厦门2026-10）
        gg_dates = df.loc[gi, "date"]
        has_ref = df.loc[gi, "ym_str"].map(lambda y: (c, y) in monthly_map)
        fill = df.loc[gi, "pax"].isna() & df.loc[gi, "not_in_service"].eq(False) & \
               ((gg_dates <= last_obs) | has_ref)
        if not fill.any():
            continue
        # 插值参考序列（星期调整后插值再还原，保星期结构）
        gg = df.loc[gi].sort_values("date")
        s_adj = pd.Series(gg["pax_adj"].values, index=gg["date"]).astype(float).interpolate(limit_direction="both")
        fw_s = pd.Series(gg["fw"].values, index=gg["date"])
        est = (s_adj * fw_s).clip(lower=0)

        mdates = list(df.loc[gi[fill.values], "date"])
        runs = contiguous_runs(mdates, gap_tol_days=0)
        run_len = {}
        for run in runs:
            for d in run:
                run_len[d] = len(run)
        # 按月处理：同月内先短缺口插值，再长缺口月度校准（assigned: date -> (value, method)）
        by_month = {}
        for d in mdates:
            by_month.setdefault(d.strftime("%Y-%m"), []).append(d)
        assigned = {}
        for ym, days in sorted(by_month.items()):
            for d in [x for x in days if run_len[x] <= P["short_gap_max"]]:
                v = float(est.get(d, np.nan))
                if np.isfinite(v):
                    assigned[d] = (v, "interp_short")
            long_days = [x for x in days if run_len[x] > P["short_gap_max"]]
            for piece in split_by_month(long_days):
                if not piece:
                    continue
                ym_p = piece[0].strftime("%Y-%m")
                ref = monthly_map.get((c, ym_p))
                obs_sum = float(df.loc[gi][(df.loc[gi, "ym_str"] == ym_p) & df.loc[gi, "pax"].notna()]["pax"].sum())
                short_sum = sum(v for dd, (v, _) in assigned.items() if dd.strftime("%Y-%m") == ym_p)
                if ref is not None and np.isfinite(ref):
                    rem = max(0.0, ref - obs_sum - short_sum)
                    w = fw_s.loc[piece].values.astype(float)
                    denom = w.sum()
                    if denom > 0:
                        vals, method = rem * w / denom, "monthly_calib"
                    else:
                        vals, method = np.array([est.get(x, np.nan) for x in piece]), "interp_long_fallback"
                else:
                    vals, method = np.array([est.get(x, np.nan) for x in piece]), "interp_long_fallback"
                for d, v in zip(piece, np.asarray(vals, dtype=float)):
                    if np.isfinite(v):
                        assigned[d] = (float(v), method)
        # 写回
        for d, (v, meth) in assigned.items():
            idx = gi[df.loc[gi, "date"] == d]
            if len(idx) == 0:
                continue
            row = idx[0]
            corrected = bool(df.at[row, "pax_corrected"])
            df.at[row, "pax_clean"] = round(float(v), 3)
            df.at[row, "pax_imputed"] = True
            df.at[row, "pax_method"] = "error_corrected" if corrected else meth
            logs.append(dict(city=c, date=d.strftime("%Y-%m-%d"),
                             value=float(v), method=df.at[row, "pax_method"],
                             corrected=corrected))
    cnt = Counter(l["method"] for l in logs)
    for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
        print(f"    {k}: {v} 天")
    return df, logs


# ================================================================ Step 5
def step5_output(df, events, shift_rows, infra_dates, logs, chk, diag):
    print("== Step 5 交付产物 ==")
    OUT_DIR.mkdir(exist_ok=True)

    keep = ["city", "city_key", "date", "pax_raw", "pax_clean", "pax_imputed", "pax_corrected",
            "pax_method", "km", "stations", "precip", "temp_min", "temp_max", "weather_core",
            "w_rain", "w_snow", "w_thunder", "w_fog", "w_haze", "w_heavy_rain",
            "w_extreme_hot", "w_extreme_cold", "wx_extreme", "precip_filled",
            "not_in_service", "miss_row", "service_start", "pandemic_era", "pandemic_phase",
            "sf_core", "sf_infl", "holiday_name", "outlier", "z", "outlier_dir",
            "event_type", "near_infra", "src_row"]
    out = df[keep].copy()
    out["z"] = out["z"].round(2)
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["service_start"] = pd.to_datetime(out["service_start"]).dt.strftime("%Y-%m-%d")
    out.to_csv(OUT_DIR / "clean_daily.csv", index=False, encoding="utf-8-sig")

    if logs:
        pd.DataFrame(logs).to_csv(OUT_DIR / "imputation_log.csv", index=False, encoding="utf-8-sig")
    ev = pd.DataFrame(events)
    if len(ev):
        ev.to_csv(OUT_DIR / "outlier_events.csv", index=False, encoding="utf-8-sig")
    if shift_rows:
        pd.DataFrame([{**s, "date": s["date"].strftime("%Y-%m-%d")} for s in shift_rows]) \
            .to_csv(OUT_DIR / "level_shifts.csv", index=False, encoding="utf-8-sig")
    if infra_dates:
        rows = [dict(city=c, date=jd.strftime("%Y-%m-%d")) for c, runs in infra_dates.items() for run in runs for jd in run]
        pd.DataFrame(rows).to_csv(OUT_DIR / "infra_jumps.csv", index=False, encoding="utf-8-sig")
    chk.to_csv(OUT_DIR / "monthly_check.csv", index=False, encoding="utf-8-sig")

    # 分城市质量摘要
    post = ~df["not_in_service"]
    stat = df[post].groupby("city").agg(
        整行缺失=("miss_row", "sum"),
        客运量缺失=("pax", lambda s: int(s.isna().sum())),
        隐性0值=("implicit_zero", "sum"),
        负值=("neg_pax", "sum"),
        离群点=("outlier", "sum"),
        已修正=("pax_corrected", "sum"),
        已填补=("pax_imputed", "sum"),
    )
    stat["填补方法"] = df[df["pax_imputed"]].groupby("city")["pax_method"] \
        .agg(lambda s: ",".join(f"{k}x{v}" for k, v in Counter(s).most_common()))
    stat.to_csv(OUT_DIR / "missing_summary_city.csv", encoding="utf-8-sig")

    # 缺失热力图
    if HAS_PLOT:
        pv = df[df["miss_row"]].pivot_table(index="city", columns="ym_str",
                                            values="miss_row", aggfunc="count").fillna(0)
        if pv.size:
            fig, ax = plt.subplots(figsize=(14, 7))
            im = ax.imshow(pv.values, aspect="auto", cmap="Reds")
            ax.set_xticks(range(len(pv.columns)))
            ax.set_xticklabels(pv.columns, rotation=90, fontsize=7)
            ax.set_yticks(range(len(pv.index)))
            ax.set_yticklabels(pv.index, fontsize=8)
            plt.colorbar(im, ax=ax, label="整行缺失天数")
            ax.set_title("各城市×月份 整行缺失天数热力图（非未运营期）")
            fig.tight_layout()
            fig.savefig(OUT_DIR / "fig_missing_heatmap.png", dpi=150)
            plt.close(fig)

    # ---------- 质量报告 ----------
    over = chk[chk["over_tol"]]
    rep = []
    rep.append("# 问题1(1) 数据质量诊断与清洗报告\n")
    rep.append(f"- 生成时间：{pd.Timestamp.now():%Y-%m-%d %H:%M}；模式：{'诊断(diag)' if diag else '完整(full)'}")
    rep.append(f"- 残差方法：{'STL(周期=7, robust)' if HAS_STL else '同星期基线残差（statsmodels缺失时的兜底）'}\n")

    rep.append("## 一、总体统计\n")
    rep.append(md_table(
        [("附件1原始行数", int(df["src_row"].sum()), ""), ("重建骨架行数", len(df), ""),
         ("整行缺失(非未运营)", int(df['miss_row'].sum()), f"{df['miss_row'].mean() * 100:.2f}%"),
         ("未运营期行数", int(df['not_in_service'].sum()), "不参与诊断与填补"),
         ("隐性缺失(0值但里程>0)", int(df['implicit_zero'].sum()), "已转NaN"),
         ("负值客运量", int(df['neg_pax'].sum()), "已转NaN"),
         ("离群点(>3.5MAD)", int(df['outlier'].sum()), f"dip {int((df['outlier'] & (df['outlier_dir']=='dip')).sum())} / spike {int((df['outlier'] & (df['outlier_dir']=='spike')).sum())}"),
         ("判定数据错误并修正", int(df['pax_corrected'].sum()), ""),
         ("填补总数", int(df['pax_imputed'].sum()), str(dict(Counter(l['method'] for l in logs)) if logs else ""))],
        ["项目", "数值", "备注"]))
    rep.append("")

    rep.append("## 二、异常归因（段）\n")
    rep.append(md_table(sorted(Counter(e['type'] for e in events).items(), key=lambda kv: -kv[1]),
                        ["类型", "段数"]))
    rep.append("")
    rep.append("## 三、水平位移事件\n")
    if shift_rows:
        rep.append(md_table([(s['city'], s['date'].strftime('%Y-%m-%d'), f"{s['rel']:.0%}", s['direction'], s['attr'])
                             for s in sorted(shift_rows, key=lambda x: -x['rel'])[:20]],
                            ["城市", "日期", "相对变化", "方向", "归因"]))
    else:
        rep.append("（无）")
    rep.append("")
    rep.append("## 四、月度一致性（日合计 vs 附件2）\n")
    rep.append(f"- 参与对比月-城数：{len(chk)}；偏差超±5%：{len(over)} 个（{len(over) / max(len(chk), 1) * 100:.1f}%）")
    rep.append(f"- 苏州为已知例外（日度含昆山段、月度不含，见题目注1）\n")
    if len(over):
        top = over.reindex(over["bias"].abs().sort_values(ascending=False).index).head(15)
        rep.append(md_table([(r['city'], r['ym_str'], f"{r['daily_sum']:.0f}", f"{r['pax_m']:.0f}", f"{r['bias']:+.1%}")
                             for _, r in top.iterrows()],
                            ["城市", "月份", "日度月合计", "附件2月度值", "偏差"]))
    rep.append("")
    rep.append("## 五、分城市质量摘要\n")
    st = stat.reset_index()
    rep.append(md_table([tuple(r) for r in st.itertuples(index=False)],
                        list(st.columns)))
    rep.append("""
## 六、主要处理规则摘要（论文"识别方法与主要处理规则"可直接引用）

1. **缺失识别**：重建24城×2861天全日历骨架后，缺失分三类——整行缺失、字段缺失、隐性缺失
   （客运量=0但里程>0，或负值）；对照附件3始运营时间，运营前日期标记"未运营"，不计缺失、不填补。
2. **缺失填补**：连续缺口≤3天→星期调整后线性插值（保星期结构）；>3天→以附件2当月月度值为
   总量约束，按该城市正常期星期因子分配（保证月合计与月度表一致）；无月度参考时兜底插值；
   里程/站点数为阶梯变量，前向填充；降水量缺失按0处理并留痕。
3. **异常识别**：先剥离星期效应（正常期星期因子），对残差做MAD检验（|z|>3.5判离群）；
   并用前后30日均值相对变化>15%检测水平位移；里程跳增≥1公里视为基础设施变化。
4. **异常归因**：下跌+春节假期→春节效应；下跌+节假日→节假日效应；下跌+疫情阶段→疫情管控；
   下跌+当日暴雨/暴雪/高温/严寒→极端天气；上涨+临近里程跳变→新线开通；均保留原值只打标签。
   仅"未解释"且|z|≥6的离群判为数据错误，按缺失值规则修正并留痕。
5. **一致性校验**：日度月合计与附件2月度值偏差>±5%的月份列入重点排查（题目注1先验）。
""")
    (OUT_DIR / "quality_report.md").write_text("\n".join(rep), encoding="utf-8")

    cfg = dict(params=P, has_stl=HAS_STL, diag=diag,
               date_range=[DATE_START, DATE_END], n_cities=int(df["city"].nunique()))
    (OUT_DIR / "config_used.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  输出目录：{OUT_DIR}")
    for f in sorted(OUT_DIR.glob("*")):
        print(f"    - {f.name}")


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", action="store_true", help="仅诊断，不填补不修正")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df, mraw = step0_load(args.diag)
    df = step1_missing(df)
    df, infra_dates, shift_rows = step2_detect(df)
    df, events = step3_attribute(df, infra_dates, shift_rows)
    df, logs = step4_impute(df, mraw, args.diag)
    chk = monthly_check(df, mraw, "pax_clean")
    step5_output(df, events, shift_rows, infra_dates, logs, chk, args.diag)
    print("完成。")


if __name__ == "__main__":
    main()
