"""Attachment-only ridership audit and boundary-aware gap filling."""

import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

ITEM = Path(__file__).resolve().parents[1]
ROOT = ITEM.parents[1]
OUT = ITEM / '结果'
sys.path.insert(0, str(ROOT / 'code'))
import q1_imputation_benchmark as base
from holiday_calendar import day_type_for_problem, classify_day_types

DATES = base.DATES
MODELS = list(base.MODEL_NAMES)
WEEK_OFFSETS = np.r_[np.arange(-56, 0, 7), np.arange(7, 57, 7)]
EVES = pd.to_datetime(['2019-02-04','2020-01-24','2021-02-11','2022-01-31',
                       '2023-01-21','2024-02-09','2025-01-28','2026-02-16'])
CENTERS = DATES.get_indexer(EVES)
PHASE = np.full(len(DATES), 99)
for center in CENTERS:
    PHASE[center-14:center+22] = np.arange(-14,22)
EVENT_FILE = ITEM / '资料' / '外部事件日历.csv'
PENDING = {'统计异常待核', '客流水平位移待核'}
# Earlier categories win when several sourced events cover the same day.
EVENT_LABELS = {'疫情防控': '客流变化伴疫情防控事件', '极端天气': '客流变化伴极端天气事件',
                '调休上班': '客流变化伴调休上班', '法定节假日': '客流变化伴法定节假日', '春运': '客流变化伴春运'}


def spring_factor(info, left, right, side):
    """Other-year ratios against nearby ordinary days of the same weekday."""
    phase = PHASE[left:right]
    factor = np.ones(right-left)
    if (phase == 99).all():
        return factor
    valid = info['valid'].copy()
    valid[left:right] = False
    if side == '首端':
        valid[:left] = False
    if side == '尾端':
        valid[right:] = False
    profiles = []
    for center in CENTERS:
        days = center + np.arange(-14,22)
        if days[0] < right and days[-1] >= left:
            continue
        if not valid[days].any():
            continue
        near = days[:,None] + WEEK_OFFSETS
        safe = near.clip(0,len(valid)-1)
        use = (safe == near) & valid[safe] & (PHASE[safe] == 99)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            usual = np.nanmedian(np.where(use,info['y'][safe],np.nan),axis=1)
        use_day = valid[days] & (use.sum(axis=1)>=3) & (usual>0)
        profiles.append(np.where(use_day,info['y'][days]/np.maximum(usual,.001),np.nan))
    if len(profiles)>=2:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            ratio = np.nanmedian(profiles,axis=0)
        ratio[np.isfinite(profiles).sum(axis=0)<2] = 1
        sel = phase!=99
        # Adjacent observed anchors already carry the holiday level. Taper the
        # extra correction nearby to avoid applying the same drop twice.
        weight = np.ones(len(phase))
        if left and side!='首端' and PHASE[left-1]!=99:
            weight = np.minimum(weight,(np.arange(len(phase))+1)/7)
        if right<len(valid) and side!='尾端' and PHASE[right]!=99:
            weight = np.minimum(weight,(len(phase)-np.arange(len(phase)))/7)
        factor[sel] += weight[sel]*(ratio[phase[sel]+14]-1)
    return factor


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def fit_variants(info, left, right, side, additional=None):
    """Fit the same calendar models twice in prediction space, once with anchors."""
    low = left if side == '首端' else max(0, left-base.TRAIN_RADIUS)
    high = right if side == '尾端' else min(len(DATES), right+base.TRAIN_RADIUS)
    indices = np.arange(low, high)
    hidden = (indices >= left) & (indices < right)
    train = info['valid'][indices] & ~hidden
    raw = info['y'][indices]
    if train.sum() < 90:
        return None
    anchors = np.where(train, raw, np.nan)
    if additional is not None:
        reference = additional[indices]
        anchors = np.where(~hidden & np.isfinite(reference), reference, anchors)
    before = np.flatnonzero(np.isfinite(anchors) & (indices < left))
    after = np.flatnonzero(np.isfinite(anchors) & (indices >= right))
    edge = np.r_[before[-1:], after[:1]]
    y = raw[train]
    scale = max(float(np.median(y)), 1e-6)
    linear = np.interp(indices[hidden], indices[edge], anchors[edge])
    estimates = {'M0': (linear, linear)}
    for model in MODELS[1:]:
        matrix, penalty = base.design(model, indices, train)
        weights = base.huber_fit(matrix[train], y, penalty)
        level = np.maximum(0, matrix @ weights)
        # Bridge prediction residuals between the closest observed boundaries.
        delta = np.log1p(anchors[edge]) - np.log1p(level[edge])
        offset = np.interp(indices[hidden], indices[edge], delta)
        adjusted = np.maximum(0, np.expm1(np.log1p(level[hidden]) + offset))
        estimates[model] = (level[hidden], adjusted)
    return estimates, scale


def score_models(panel, raw_gaps):
    rows = []
    samples = []
    for city, left, right, side in base.masking_cases(panel, raw_gaps):
        info = panel[city]
        fit = fit_variants(info, left, right, side)
        if fit is None:
            continue
        estimates, scale = fit
        truth = info['y'][left:right]
        edge = [-1] if side == '首端' else [0] if side == '尾端' else [0, -1]
        group = base.band_name(right-left) if side == '内部' else side
        samples.append(dict(city=city, start=int(left), days=int(right-left), side=side,
                            group=group, scale=scale, spring=spring_factor(info,left,right,side).tolist(), predictions={
                                model: [values.tolist() for values in (pair[:1] if model == 'M0' else pair)]
                                for model, pair in estimates.items()}))
        for model, pair in estimates.items():
            versions = ('统一基准',) if model == 'M0' else ('原始回归', '边界校准')
            for variant, prediction in zip(versions, pair):
                error = np.abs(prediction-truth)/scale
                rows.append((city, DATES[left], right-left, group, model, variant, error.mean(), error[edge].mean()))
    records = pd.DataFrame(rows, columns=['city','start','days','group','model','variant','nmae','edge_nmae'])
    score = records.groupby(['group','model','variant'], as_index=False).agg(
        blocks=('nmae','size'), nmae=('nmae','mean'), edge_nmae=('edge_nmae','mean'))
    score['score'] = .75*score.nmae+.25*score.edge_nmae
    feasible = score[~score.variant.eq('原始回归')]
    preferred = feasible.loc[feasible.groupby('group').score.idxmin()].set_index('group').model.to_dict()
    paired = records[records.model.ne('M0')].pivot(index=['city','start','days','group','model'],
                                                     columns='variant', values=['nmae','edge_nmae'])
    change = paired[('edge_nmae','边界校准')] - paired[('edge_nmae','原始回归')]
    improvement = change.groupby(level='city').mean().lt(0).sum()
    return score, preferred, int(improvement), samples


def read_sources():
    folder = ROOT / '附件'
    raw = pd.read_excel(folder/'附件1.xlsx').rename(columns={
        '城市名称':'city', '日期':'date', '客运量(万人次)':'pax_raw', '里程(公里)':'km_raw',
        '站点数':'stations_raw', '天气':'weather_raw', '气温':'temp_raw', '降水量（mm）':'precip_raw'})
    raw['date'] = pd.to_datetime(raw['date'], errors='raise')
    raw = raw.set_index(['city','date'], verify_integrity=True).drop(columns=['ID','城市key'])
    raw['source_row'] = True
    monthly = pd.read_excel(folder/'附件2.xlsx').rename(columns={'城市':'city','年月':'month','客运量（万人次）':'monthly'})
    monthly['month'] = pd.to_datetime(monthly['month'], format='%Y年%m月').dt.to_period('M')
    monthly['monthly'] = pd.to_numeric(monthly.monthly, errors='coerce')
    monthly = monthly.set_index(['city','month'], verify_integrity=True).monthly
    return raw, monthly


def diagnostics(frame, info):
    original = info['y']
    present = frame.source_row
    use = info['valid']
    log = np.full(len(frame), np.nan)
    log[use] = np.log1p(original[use])
    padded = np.pad(log, 56, constant_values=np.nan)
    samples = padded[np.arange(len(frame))[:,None]+56+WEEK_OFFSETS]
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered')
        center = np.nanmedian(samples, axis=1)
    center[np.isfinite(samples).sum(axis=1)<6] = np.nan
    residual = pd.Series(log-center, index=DATES)
    location = residual.rolling(91, center=True, min_periods=25).median()
    local_scale = (residual-location).abs().rolling(91, center=True, min_periods=25).median()*1.4826
    frame['baseline'] = np.expm1(center)
    frame['score_z'] = (residual-location)/local_scale.clip(lower=.035)
    frame['outlier'] = (frame.score_z.abs()>=3.5) & (residual.abs()>=np.log1p(.15))
    # Compare the residual level just before and after a day, avoiding sparse windows.
    prior = residual.shift(1).rolling(28, min_periods=16).median()
    following = residual.rolling(28, min_periods=16).median().shift(-27)
    shift = following-prior
    frame['shift_change'] = np.expm1(shift)
    shift_candidate = np.zeros(len(frame), dtype=bool)
    for left, right in runs((shift.abs()>=np.log1p(.18)).to_numpy()):
        top = left + shift.iloc[left:right].abs().to_numpy().argmax()
        shift_candidate[top] = bool(present.iloc[top])
    frame['shift_candidate'] = shift_candidate

    km_delta = frame.km_raw.diff()
    stations_delta = frame.stations_raw.diff()
    km_after = frame.km_raw.rolling(7, min_periods=5).median().shift(-6)
    stations_after = frame.stations_raw.rolling(7, min_periods=5).median().shift(-6)
    frame['network_jump'] = ((km_delta>=1) & ((km_after-frame.km_raw).abs()<=.2)) | (
        (stations_delta>=3) & ((stations_after-frame.stations_raw).abs()<=1))
    frame['km_delta'] = km_delta
    frame['stations_delta'] = stations_delta
    near_network = frame.network_jump.rolling(15, center=True, min_periods=1).max().eq(1)

    temperature = frame.temp_raw.fillna('').astype(str).str.findall(r'-?\d+(?:\.\d+)?')
    frame['temp_min'] = temperature.map(lambda xs: min(map(float,xs)) if xs else np.nan)
    frame['temp_max'] = temperature.map(lambda xs: max(map(float,xs)) if xs else np.nan)
    bracket = pd.to_numeric(frame.weather_raw.astype(str).str.extract(r'\[(\d+(?:\.\d+)?)\]', expand=False), errors='coerce')
    frame['precip'] = frame.precip_raw.fillna(bracket)
    wx = (frame.precip>=50) | frame.weather_raw.fillna('').str.contains('暴雨|暴雪') | (
        frame.temp_max.ge(max(35., frame.temp_max.quantile(.95)))) | (
        frame.temp_min.le(min(-10., frame.temp_min.quantile(.05))))
    rising = frame.score_z.gt(0) | (frame.shift_candidate & shift.gt(0))
    falling = frame.score_z.lt(0) | (frame.shift_candidate & shift.lt(0))
    frame['signal'] = np.select([
        frame.pax_raw.lt(0), info['questionable'], (frame.outlier|frame.shift_candidate) & rising & near_network,
        frame.network_jump, (frame.outlier|frame.shift_candidate) & falling & wx, frame.shift_candidate, frame.outlier],
        ['负值错误','有里程的零值待核','客流上升伴线网指标增加','持续里程或站点增加','客流下降伴极端天气线索',
         '客流水平位移待核','统计异常待核'], default='')


def load_events():
    events = pd.read_csv(EVENT_FILE, dtype=str, keep_default_na=False)
    events['起'], events['止'] = pd.to_datetime(events['起']), pd.to_datetime(events['止'])
    assert events['类别'].isin(EVENT_LABELS).all() and events['事件ID'].is_unique
    assert events['链接'].str.startswith('http').all() and (events['止'] >= events['起']).all()
    holiday = events['类别'].eq('法定节假日')
    # The eve and the first workday after a holiday carry its travel peaks.
    day = np.timedelta64(1, 'D')
    events['起'] = events['起'].where(~holiday, events['起'] - day)
    events['止'] = events['止'].where(~holiday, events['止'] + day)
    order = {name: rank for rank, name in enumerate(EVENT_LABELS)}
    events['rank'] = events['类别'].map(order) * 2 + events['范围'].eq('全国')
    return events.sort_values(['rank', '起']).reset_index(drop=True)


def attribute_events(city, frame, events):
    """Attach the highest-priority sourced event; relabel only pending statistical clues."""
    frame['event_id'], frame['event_name'], frame['event_source'] = '', '', ''
    taken = np.zeros(len(frame), dtype=bool)
    category = np.full(len(frame), '', dtype=object)
    for row in events[events['范围'].isin([city, '全国'])].itertuples():
        hit = ~taken & (frame.index >= row.起) & (frame.index <= row.止)
        if not hit.any():
            continue
        frame.loc[hit, 'event_id'] = row.事件ID
        frame.loc[hit, 'event_name'] = row.事件
        frame.loc[hit, 'event_source'] = f'{row.来源} {row.链接}'
        category[hit] = row.类别
        taken |= hit
    pending = frame.signal.isin(PENDING).to_numpy() & taken
    frame.loc[pending, 'signal'] = [EVENT_LABELS[c] for c in category[pending]]


def fill_city(city, frame, info, monthly, preferred):
    frame['pax_final'] = frame.pax_raw.where(frame.pax_raw.ge(0))
    frame['source'] = np.where(frame.pax_final.notna(), '附件1原值', '')
    frame['quality_note'] = ''
    available = info['active'] & (frame.pax_raw.isna() | frame.pax_raw.lt(0)).to_numpy()
    first = int(np.flatnonzero(info['active'])[0])
    first_record = int(np.flatnonzero(frame.source_row)[0])
    opening_month = (first>0) & (DATES.to_period('M') == DATES[first].to_period('M')) & (np.arange(len(DATES))<first_record)
    uncertain_start = available & opening_month
    frame.loc[uncertain_start,'source'] = '开通月内状态待核'
    frame.loc[uncertain_start,'quality_note'] = '附件3只有开通月份，月内首条观测之前的日期不补'
    available &= ~uncertain_start
    none = ~info['active']
    frame.loc[none & frame.pax_raw.isna(),'source'] = '未运营期'
    months = DATES.to_period('M')
    structural = np.full(len(frame), np.nan)
    city_monthly = monthly.loc[city]
    for month in city_monthly[city_monthly.eq(0)].index:
        calendar = np.asarray(months == month)
        if not calendar.any() or not available[calendar].all():
            continue
        if any(city_monthly.get(adjacent, 0)>0 for adjacent in (month-1, month+1)):
            structural[calendar] = 0
            frame.loc[calendar,'pax_final'] = 0
            frame.loc[calendar,'source'] = '月度为零推导'
            frame.loc[calendar,'quality_note'] = '附件2当月客流为0且附件1整月空白，按月表为实值推导，不据此判定停运原因'
    available &= ~np.isfinite(structural)

    support = info['valid'] | np.isfinite(structural)
    gaps = []
    for left, right in runs(available):
        before, after = support[:left].any(), support[right:].any()
        side = '内部' if before and after else '首端' if after else '尾端'
        length = right-left
        group = side if side != '内部' else base.band_name(length)
        fit = fit_variants(info, left, right, side, structural)
        gsl = frame.index[left:right]
        choices = {}
        if fit is not None:
            factor = spring_factor(info,left,right,side)
            choices = {model: (values[1] * (1 if model=='M0' else factor)).tolist()
                       for model, values in fit[0].items()}
            model = preferred.get(group, 'M0')
            frame.loc[gsl,'pax_final'] = choices[model]
            frame.loc[gsl,'source'] = f'{model}模型估计'
            low_samples = frame.baseline.iloc[max(0,left-56):min(len(frame),right+56)].dropna().empty
            if length>30 or side!='内部' or low_samples or (np.isfinite(structural[max(0,left-1)]) or (
                    right<len(frame) and np.isfinite(structural[right]))):
                frame.loc[gsl,'quality_note'] = '边界或运营状态不确定，模型值仅供低置信度参考'
        else:
            frame.loc[gsl,'source'] = '缺少可用拟合样本'
        gaps.append(dict(start=int(left), stop=int(right), side=side, estimates=choices))
    for left, right in runs(np.isfinite(structural)):
        gaps.append(dict(start=int(left), stop=int(right), side='月度为零推导', estimates={}))
    for left, right in runs(uncertain_start):
        gaps.append(dict(start=int(left), stop=int(right), side='开通月待核', estimates={}))
    # Recover infrastructure only where matching observations bracket the gap.
    for field in ('km','stations'):
        raw = frame[f'{field}_raw']
        previous, following = raw.ffill(), raw.bfill()
        frame[field] = raw.fillna(previous.where(previous.eq(following) & ~uncertain_start & info['active']))
    return gaps


def event_segments(daily):
    rows = []
    for city, frame in daily.groupby('city', sort=False):
        for signal, part in frame[frame.signal.ne('')].groupby('signal'):
            part = part.sort_values('date')
            groups = part.date.diff().dt.days.ne(1).cumsum()
            for _, segment in part.groupby(groups):
                ids = segment.event_id[segment.event_id.ne('')]
                rows.append(dict(city=city, signal=signal, start=segment.date.min(), end=segment.date.max(),
                                 days=len(segment), min_raw=segment.pax_raw.min(), max_raw=segment.pax_raw.max(),
                                 peak_abs_z=segment.score_z.abs().max(), precipitation_max=segment.precip.max(),
                                 km_rise=segment.km_delta.max(), station_rise=segment.stations_delta.max(),
                                 event_id='；'.join(ids.unique()),
                                 event_name='；'.join(segment.event_name[segment.event_id.ne('')].unique()),
                                 event_source='；'.join(segment.event_source[segment.event_id.ne('')].unique())))
    return pd.DataFrame(rows)


def monthly_check(daily, monthly):
    active = daily[~daily.source.isin(['未运营期','开通月内状态待核'])].copy()
    active['month'] = active.date.dt.to_period('M')
    sums = active.groupby(['city','month'])[['pax_raw','pax_final']].sum(min_count=1)
    check = sums.join(monthly, how='inner')
    check['reference'] = np.where(check.index.get_level_values('city')=='苏州', '题面注明口径差异', '月度对照')
    nonzero = check.monthly.where(check.monthly.gt(0))
    for column in ('pax_raw','pax_final'):
        check[f'{column}_bias'] = (check[column]-check.monthly)/nonzero
    return check.reset_index()


def as_numbers(series):
    return [float(v) if np.isfinite(v) else None for v in series]


def write_dashboard(entries, samples, preferred):
    payload = dict(dates=DATES.strftime('%Y-%m-%d').tolist(), models=base.MODEL_NAMES, cities={}, audit=True)
    for city, (frame, gaps, info) in entries.items():
        notes = [('；'.join(filter(None, [note, f'外部事件：{name}（{source}）' if name and signal else ''])))
                 for note, name, source, signal in zip(frame.quality_note, frame.event_name, frame.event_source, frame.signal)]
        flags = {str(i): [signal, source, note]
                 for i, (signal, source, note) in enumerate(zip(frame.signal,frame.source,notes))
                 if signal or note or source not in {'附件1原值','未运营期'}}
        filled = frame.pax_final.where(frame.source.ne('附件1原值'))
        payload['cities'][city] = dict(raw=as_numbers(frame.pax_raw), gaps=sorted(gaps,key=lambda g: g['stop']-g['start'],reverse=True),
                                     first=int(np.flatnonzero(info['active'])[0]), flags=flags,
                                     final=as_numbers(filled), questionable=np.flatnonzero(info['questionable']).tolist(),
                                     km=as_numbers(frame.km_raw), stations=as_numbers(frame.stations_raw))
    payload.update(samples=samples, preferred=preferred, eves=EVES.strftime('%Y-%m-%d').tolist())
    render_dashboard(payload)


def render_dashboard(payload):
    template = (ROOT/'code'/'q1_imputation_chart.html').read_text(encoding='utf-8')
    payload['maskCalendar'] = dict(fourier=base.FOURIER.tolist(), annualSpline=base.ANNUAL_SPLINE.tolist(),
                                   weekday=base.WEEKDAY.tolist(), phase=PHASE.tolist(),
                                   centers=CENTERS.tolist(), radius=base.TRAIN_RADIUS)
    sources = [Path(__file__).with_name(name).read_text(encoding='utf-8') for name in ('mask_math.js','mask_worker.js')]
    worker = '<script id="maskWorkerSource" type="text/plain">'+'\n'.join(sources)+'</script>'
    markers = Path(__file__).with_name('mask_anomalies.html').read_text(encoding='utf-8')
    view = Path(__file__).with_name('mask_view.html').read_text(encoding='utf-8')
    template = template.replace('</body>', worker + markers + view + '</body>')
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',',':')).replace('<','\\u003c')
    (OUT/'异常诊断与插补对照.html').write_text(template.replace('<!--Q1_DATA-->',data), encoding='utf-8')


def write_report(daily, score, preferred, events, checked, improved, masks):
    counted = daily.source.value_counts()
    signals = daily[daily.signal.ne('')].signal.value_counts()
    calendar = load_events()
    attributed = daily[daily.signal.isin(EVENT_LABELS.values())]
    pandemic = (attributed[attributed.signal.eq(EVENT_LABELS['疫情防控'])]
                .groupby('event_id').agg(城市=('city', lambda c: '、'.join(sorted(c.unique()))), 日数=('date', 'size')))
    pandemic = pandemic.join(calendar.set_index('事件ID')[['事件', '来源']]).sort_values('日数', ascending=False)
    with_obs = daily.pax_raw.ge(0)
    assert daily.loc[with_obs,'pax_final'].eq(daily.loc[with_obs,'pax_raw']).all()
    assert daily.loc[daily.source.eq('未运营期'),'pax_final'].isna().all()
    eligible = checked[checked.reference.eq('月度对照') & checked.monthly.gt(0)]
    over = int(eligible.pax_final_bias.abs().gt(.05).sum())
    scenario_order = ['1–3 天','4–14 天','15–30 天','31–60 天','61–90 天','首端','尾端']
    paired = score[score.model.ne('M0')].groupby(['model','variant'])[['nmae','edge_nmae']].mean()
    table = base.chart_table
    lines = ['# 问题 1（1）数据质量诊断与边界校准', '',
             '客流、线网和天气数据仅使用附件 1、2、3。统计异常只生成复核线索，再与 `资料/外部事件日历.csv` 中有公开来源的事件比对归因；归因只改变线索标签，不改动客流值、插补训练或模型选择。原始非负客运量逐条保留，负客运量才按数值错误处理。', '',
             '## 缺口与清洗结果', '',
             table(['状态','天数'],[(k,int(v)) for k,v in counted.items()]), '',
             f'日、月合计对照以附件 2 的有效正值为基准，并单列题面说明口径有差异的苏州。其余 {len(eligible)} 个可比城月中，{over} 个绝对偏差超过 5%。月度对照不覆盖原始日值，也不作强制正值配平。', '',
             '附件 3 的开通月份不能辨认月内首条观测以前是否载客运营。这类日期留空。天气缺失保持未知，里程、站点数只在前后观测一致时补齐。', '',
             '## 异常检测与证据', '',
             '按城市用前后各 8 周同星期日期的 log(1+客流) 中位数作为基线，缺口日与待核零值不进入基线。按 91 天窗口的稳健中心与 MAD 计算残差分数，要求 |z|≥3.5 且对数偏离至少 log(1.15)。用前后 28 日残差中位数变化 ≥log(1.18) 提取水平位移候选。', '',
             '里程单日增加至少 1 公里或站点增加至少 3 个，且随后一周中位数保持在新水平，记为线网变化线索。客流上升且在该日期前后 7 日内，列为开通或口径变化候选。降雨量 ≥50 mm、天气栏暴雨／暴雪，或超过高低温绝对与当地分位数阈值时，对同期下降标记天气线索。', '',
             '## 外部事件归因', '',
             f'对“统计异常待核”和“客流水平位移待核”两类线索，按日期与城市比对 {len(calendar)} 条外部事件：疫情防控（{calendar["类别"].eq("疫情防控").sum()} 条，来自地方防控指挥部通告、政府网站与官方媒体）、极端天气（{calendar["类别"].eq("极端天气").sum()} 条）、法定节假日与调休上班（国务院办公厅历年放假通知）、春运（按交通运输部春运方案“春节前 15 天、后 25 天”口径）。同日多事件按疫情防控、极端天气、调休上班、法定节假日、春运的顺序取一，城市事件优先于全国事件；法定节假日前后各扩 1 天以覆盖出行高峰。无官方结束日的疫情事件按首报后 14 天截止并在日历备注中写明。', '',
             '外部事件与线索同期出现只说明客流变化有可核验的同期背景，不能据此量化各事件的独立影响。未匹配事件的线索继续保留“待核”。', '',
             table(['线索类别','标记日数'],[(k,int(v)) for k,v in signals.items()]), '',
             '疫情防控事件归因日数（按事件）：', '',
             table(['事件ID','城市','事件','归因日数','来源'],
                   [(i, r['城市'], r['事件'], int(r['日数']), r['来源']) for i, r in pandemic.iterrows()]), '',
             f'逐段证据见 `异常线索清单.csv`，共 {len(events)} 段，含事件编号、名称与来源链接。零值可能由实际停运、采集或统计造成，保留并标待核。月表显示零且日表整月空白时，将该月日客流条件性推导为零，并明确记录来源。', '',
             '## 边界复测与选型', '',
             f'复用原回测的 {masks} 个遮蔽区间。M0 仍作线性对照，M1–M3 保留周期形状，用相邻观测与模型在锚点上的 log(1+客流) 残差校准。双侧锚点残差在区间内线性过渡，单侧沿用有观测一端的残差。每段左右边界缺失日的误差与整段误差分开统计。', '',
             table(['模型','版本','整体误差（按场景等权）','边界误差（按场景等权）'],
                   [(m,v,f'{r.nmae:.2%}',f'{r.edge_nmae:.2%}') for (m,v),r in paired.iterrows()]), '',
             f'按同一批样本汇总 M1–M3 的边界误差，校准后有 {improved} / 24 城改善。选型仅在 M0 与校准版 M1–M3 中比较，评分为 75% 整段归一化 MAE 加 25% 边界归一化 MAE。', '',
             table(['缺口场景','选用模型'],[(g,preferred.get(g,'—')) for g in scenario_order]), '',
             '分组模型选择与本次对比使用同一批遮蔽样本，未另设留出测试集。模型曲线是缺失日实际客流的估计。长缺口、单侧缺口以及跨月度零值边界的估计标低置信度。断面接近不能验证缺口内部的真值，反事实正常客流另设分析。', '']
    (OUT/'质量诊断与边界复测.md').write_text('\n'.join(lines), encoding='utf-8')


def spring_review(panel,samples):
    rows = []
    def record(city,left,truth,predictions,factor,experiment):
        phase = PHASE[left:left+len(truth)]
        for k, pred in predictions.items():
            new = pred if k=='M0' else pred*factor
            for name, subset in [('全段',np.ones(len(truth),bool)),('春节',phase!=99),('普通日',phase==99)]:
                mask = subset & np.isfinite(truth)
                if not mask.any():
                    continue
                valley = np.flatnonzero(mask)[np.argmin(truth[mask])]
                rows.append([experiment,city,DATES[left],k,name,mask.sum(),
                             np.abs((pred-truth)[mask]).mean(),np.abs((new-truth)[mask]).mean(),
                             pred[valley]-truth[valley],new[valley]-truth[valley]])
    for s in samples:
        left = s['start']
        record(s['city'],left,panel[s['city']]['y'][left:left+s['days']],
               {k:np.array(v[-1]) for k,v in s['predictions'].items()},np.array(s['spring']),'原遮蔽')
    for city,info in panel.items():
        for center in CENTERS:
            left,right=center-14,center+22
            truth=np.where(info['valid'][left:right],info['y'][left:right],np.nan)
            if not np.isfinite(truth).all():
                continue
            fit=fit_variants(info,left,right,'内部')
            if fit is not None:
                record(city,left,truth,{k:v[1] for k,v in fit[0].items()},
                       spring_factor(info,left,right,'内部'),'整窗留出')
    pd.DataFrame(rows,columns=['实验','城市','开始','模型','范围','天数','原MAE','春节MAE',
                              '原谷底偏差','春节谷底偏差']).to_csv(OUT/'春节修正复测.csv',index=False,encoding='utf-8-sig')


def main():
    OUT.mkdir(exist_ok=True)
    panel, raw_gaps = base.load_panel()
    score, preferred, improved, samples = score_models(panel, raw_gaps)
    masks = len(samples)
    raw, monthly = read_sources()
    events_calendar = load_events()
    entries = {}
    for city, info in panel.items():
        frame = raw.loc[city].reindex(DATES).copy()
        frame['source_row'] = frame.source_row.eq(True)
        diagnostics(frame, info)
        attribute_events(city, frame, events_calendar)
        gaps = fill_city(city, frame, info, monthly, preferred)
        entries[city] = frame, gaps, info
    daily = pd.concat([frame.assign(city=city,date=frame.index) for city,(frame,_,_) in entries.items()],ignore_index=True)
    # Same State Council calendar as Q2; exact days (no ±1). Attribution still uses ±1 in load_events.
    daily['day_type_detail'] = classify_day_types(daily['date'])
    daily['day_type'] = day_type_for_problem(daily['date'])
    events = event_segments(daily)
    checked = monthly_check(daily, monthly)
    for name, result in [('日度客流及质量标记',daily),('异常线索清单',events),('月度一致性校验',checked),('边界复测评分',score)]:
        result.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    write_report(daily, score, preferred, events, checked, improved, masks)
    spring_review(panel,samples)
    write_dashboard(entries, samples, preferred)
    print(f'{len(daily):,} city-days; {len(events):,} review segments; {masks:,} paired masks')


if __name__ == '__main__':
    main()
