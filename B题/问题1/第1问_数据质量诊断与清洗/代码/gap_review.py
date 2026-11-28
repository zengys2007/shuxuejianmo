"""Compare existing masks with the actual gap mix, and stress-test boundary calibration."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / '结果'


def group_name(side, n):
    if side != '内部':
        return side
    return next(f'{lo}–{hi} 天' for lo,hi in [(1,3),(4,14),(15,30),(31,60),(61,90)] if lo<=n<=hi)


def evaluate(payload):
    dates = payload['dates']
    gaps, masks = [], []
    for city, item in payload['cities'].items():
        for gap in item['gaps']:
            if not gap['estimates']:
                continue
            left, stop = gap['start'], gap['stop']
            days = stop-left
            group = group_name(gap['side'],days)
            gaps.append([city,dates[left],dates[stop-1],days,group,payload['preferred'][group],
                         item['flags'][str(left)][2]])
    for s in payload['samples']:
        left,n = s['start'],s['days']
        model = payload['preferred'][s['group']]
        truth = np.array(payload['cities'][s['city']]['raw'][left:left+n])
        pred = s['predictions'][model]
        raw, calibrated = np.array(pred[0]), np.array(pred[-1])
        # Internal masks have valid immediate neighbors by construction.
        # Evaluate only a pre-specified alternative for long internal masks.
        revised = calibrated.copy()
        if n>30 and s['side']=='内部' and model!='M0':
            dist = np.minimum(np.arange(n),np.arange(n)[::-1])
            weight = np.exp2(-dist / 14)
            revised = np.expm1(np.log1p(raw) + weight * (np.log1p(calibrated)-np.log1p(raw)))
        spring = np.array(s['spring']) if model!='M0' else 1
        versions = [np.array(s['predictions']['M0'][0]),calibrated*spring,revised*spring]
        errors = [100*np.abs(v-truth).mean()/s['scale'] for v in versions]
        masks.append([s['city'],dates[left],n,s['group'],*errors])
    return (pd.DataFrame(gaps,columns=['城市','开始','结束','天数','组别','采用模型','原质量说明']),
            pd.DataFrame(masks,columns=['城市','开始','天数','组别','M0','现行分组','局部校准']))


def main():
    text=(OUT/'异常诊断与插补对照.html').read_text('utf8')
    payload=json.loads(text.split('type="application/json">',1)[1].split('</script>',1)[0])
    gaps,masks=evaluate(payload)
    bands=gaps.groupby('组别').agg(真实缺口段数=('天数','size'),真实模型补值天数=('天数','sum'))
    bands=bands.join(masks.groupby('组别').agg(遮蔽段数=('天数','size'),线性平均误差=('M0','mean'),
                    推荐平均误差=('现行分组','mean'),推荐P90=('现行分组',lambda e:e.quantile(.9)),
                    大误差比例百分数=('现行分组',lambda e:100*(e>=20).mean()),
                    局部校准平均误差=('局部校准','mean')))
    gaps.merge(bands[['遮蔽段数','推荐P90','大误差比例百分数']],on='组别').sort_values(
        ['天数','城市'],ascending=[False,True]).to_csv(OUT/'实际缺口与遮蔽覆盖.csv',index=False,encoding='utf-8-sig')
    bands.to_csv(OUT/'实际缺口分层复核.csv',encoding='utf-8-sig')
    masks.to_csv(OUT/'局部边界校准压力测试.csv',index=False,encoding='utf-8-sig')
    assert len(gaps)==50 and gaps.天数.sum()==635 and len(masks)==1968
    print(bands.round(2).to_string())
    for weights in ['真实缺口段数','真实模型补值天数']:
        print(weights, np.average(bands[['线性平均误差','推荐平均误差']],axis=0,weights=bands[weights]))
    long=masks[masks['组别'].isin(['31–60 天','61–90 天'])]
    print(long[['现行分组','局部校准']].describe(percentiles=[.5,.9,.95]).round(2))
    print(long[(long.城市=='南昌') & (long.开始=='2019-11-08')])


if __name__=='__main__':
    main()
