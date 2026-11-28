"""Paired evaluation of retrospective imputation and fold-isolated model selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[1] / '结果'
FIXED = ['M0', 'M1', 'M2', 'M3']


def examples():
    html = (OUT / '异常诊断与插补对照.html').read_text(encoding='utf8')
    data = json.loads(html.split('type="application/json">', 1)[1].split('</script>', 1)[0])
    dates = pd.DatetimeIndex(data['dates'])
    rows, seen = [], {}
    for i, sample in enumerate(data['samples']):
        city, n, left = sample['city'], sample['days'], sample['start']
        side, group = sample['side'], sample['group']
        right = left + n
        y = np.array(data['cities'][city]['raw'][left:right], dtype=float)
        assert np.isfinite(y).all() and sample['scale'] > 0
        count = seen.setdefault(city, np.zeros(len(dates), dtype=int))
        count[left:right] += 1
        positions = np.arange(n)
        near = n - positions if side == '首端' else positions + 1
        if side == '内部':
            near = np.minimum(near, n - positions)
        # First/last fitted point keeps full boundary adjustment, tapering
        # to the unanchored regression over the following 14 calendar days.
        weight = np.clip(1 - (near - 1) / 14, 0, 1)
        edges = [-1] if side == '首端' else [0] if side == '尾端' else [0, -1]
        candidates = {}
        for model, series in sample['predictions'].items():
            if model == 'M0':
                candidates[model] = np.array(series[0])
                continue
            raw, adjusted = np.array(series)
            candidates[model] = adjusted * sample['spring']
            tapered = np.expm1((1-weight)*np.log1p(raw) + weight*np.log1p(adjusted))
            candidates[model+'局部'] = tapered * sample['spring']
        for model, prediction in candidates.items():
            err = np.abs(prediction-y) * 100 / sample['scale']
            rows.append((i, city, dates[left], dates[right-1], group, model, err.mean(), err[edges].mean()))
    columns = ['编号','城市','开始','结束','缺口组','模型','NMAE','边缘NMAE']
    result = pd.DataFrame(rows, columns=columns)
    result['择模评分'] = .75 * result.NMAE + .25 * result['边缘NMAE']
    unique = result[result['模型']=='M0']
    assert not unique.duplicated(['城市','开始','结束','缺口组']).any()
    counts = np.concatenate(list(seen.values()))
    return result, data['preferred'], (counts.sum(), (counts>0).sum(), (counts>1).sum())


def evaluate(frame, current):
    result = []
    for scheme in ['留一城市','留一整年']:
        base = frame if scheme=='留一城市' else frame[frame['开始'].dt.year==frame['结束'].dt.year]
        folds = base['城市'] if scheme=='留一城市' else base['开始'].dt.year
        for target in folds.unique():
            train, test = base[folds!=target], base[folds==target].copy()
            for model, fixed in test.groupby('模型'):
                result.append(fixed.assign(验证=scheme,折=target,方案='固定'+model))
            existing = test[test['模型']==test['缺口组'].map(current)]
            result.append(existing.assign(验证=scheme,折=target,方案='现用分组（同样本参考）'))
            for label, models in [('分组四选一', FIXED), ('分组含局部校准', train['模型'].unique())]:
                avg = train[train['模型'].isin(models)].groupby(['缺口组','模型'],as_index=False)['择模评分'].mean()
                picks = avg.loc[avg.groupby('缺口组')['择模评分'].idxmin()].set_index('缺口组')['模型']
                chosen = test[test['模型']==test['缺口组'].map(picks)]
                result.append(chosen.assign(验证=scheme,折=target,方案=label))
    return pd.concat(result, ignore_index=True)


def summary(frame, keys):
    return frame.groupby(keys,as_index=False).agg(
        样本数=('编号','size'), 平均NMAE=('NMAE','mean'), 中位NMAE=('NMAE','median'),
        P90=('NMAE',lambda s:s.quantile(.9)), 超20比例=('NMAE',lambda s:100*(s>=20).mean()),
        平均边缘NMAE=('边缘NMAE','mean'))


def main():
    cases, current, counts = examples()
    detail = evaluate(cases,current)
    assert detail.groupby(['验证','方案','编号']).size().eq(1).all()
    results = summary(detail,['验证','方案'])
    results.to_csv(OUT/'选模复核_汇总.csv',index=False,encoding='utf-8-sig')
    summary(detail,['验证','缺口组','方案']).to_csv(OUT/'选模复核_分层.csv',index=False,encoding='utf-8-sig')
    detail[detail['方案'].str.startswith('分组')].to_csv(OUT/'选模复核_折外决策.csv',index=False,encoding='utf-8-sig')
    units = cases.groupby(['城市','模型']).NMAE.mean().unstack()
    rng = np.random.default_rng(20261127)
    draws = rng.integers(len(units),size=(10000,len(units)))
    intervals = []
    for model in ['M0','M1','M3','M2局部','M3局部']:
        delta = (units[model]-units['M2']).to_numpy()
        lo,hi = np.percentile(delta[draws].mean(axis=1),[2.5,97.5])
        intervals.append((model,delta.mean(),lo,hi,np.sum(delta<0)))
    intervals = pd.DataFrame(intervals,columns=['模型','相对整段M2的NMAE差值百分点','城市自助下界','城市自助上界','均值改善城市数'])
    intervals.to_csv(OUT/'选模复核_城市配对差值.csv',index=False,encoding='utf-8-sig')
    print(intervals.round(2))
    print('日次、不同城市日、重复覆盖城市日',counts)
    print(results.round(2).to_string(index=False))
    part=detail[(detail['验证']=='留一城市') & (detail['方案']=='分组含局部校准')]
    print(pd.crosstab(part['缺口组'],part['模型']).to_string())
    selected=part[(part['城市']=='南昌') & (part['开始']==pd.Timestamp('2019-11-08'))]
    print(selected[['城市','缺口组','模型','NMAE']])


if __name__=='__main__':
    main()
