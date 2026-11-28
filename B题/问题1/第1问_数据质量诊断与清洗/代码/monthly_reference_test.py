"""Retrospective sensitivity of daily estimates to an independent monthly reference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1]/'结果'


def bounded_month(prediction, known, monthly, tolerance):
    # Preserve the model's daily profile. Only adjust a total outside the band.
    total=prediction.sum()
    lower=max(0,monthly*(1-tolerance)-known)
    upper=monthly*(1+tolerance)-known
    if upper<0 or total<=0:
        return prediction.copy()
    target=np.clip(total,lower,upper)
    return prediction*(target/total)


def main():
    page=(OUT/'异常诊断与插补对照.html').read_text('utf8')
    data=json.loads(page.split('type="application/json">',1)[1].split('</script>',1)[0])
    months=np.array([s[:7] for s in data['dates']])
    by_month={m:np.flatnonzero(months==m) for m in np.unique(months)}
    check=pd.read_csv(OUT/'月度一致性校验.csv')
    ref=check[check.monthly.gt(0)&check.city.ne('苏州')].set_index(['city','month']).monthly.to_dict()
    histories={}
    for city,info in data['cities'].items():
        raw=np.array(info['raw'],dtype=float)
        diffs={}
        for m,days in by_month.items():
            month_total=ref.get((city,m))
            if month_total and np.isfinite(raw[days]).all():
                diffs[m]=abs(raw[days].sum()/month_total-1)
        histories[city]=diffs

    def threshold(city,held):
        history=[v for m,v in histories[city].items() if m not in held]
        return max(.05,np.quantile(history,.9)) if len(history)>=12 else None

    rows=[]
    for s in data['samples']:
        if s['side']!='内部':
            continue
        city=s['city']; left=s['start'];length=s['days']
        days=np.arange(left,left+length)
        model=data['preferred'][s['group']]
        pred=np.array(s['predictions'][model][-1])*(1 if model=='M0' else np.array(s['spring']))
        raw=np.array(data['cities'][city]['raw'],dtype=float)
        held=np.unique(months[days])
        tolerance=threshold(city,held)
        if tolerance is None:
            continue
        eligible=np.zeros(length,bool)
        candidate=pred.copy()
        for m in held:
            total=ref.get((city,m))
            other=np.setdiff1d(by_month[m],days)
            if not total or not np.isfinite(raw[other]).all():
                continue
            use=months[days]==m
            eligible|=use
            candidate[use]=bounded_month(pred[use],raw[other].sum(),total,tolerance)
        if eligible.any():
            actual=raw[days][eligible]
            loss=lambda a:100*np.abs(a[eligible]-actual).mean()/s['scale']
            rows.append([city,data['dates'][left],length,eligible.sum(),np.sum(abs(candidate-pred)>1e-8),
                         loss(pred),loss(candidate)])
    scores=pd.DataFrame(rows,columns=['城市','开始','遮蔽天数','月表可检天数','调整天数','原nMAE百分数','参考月表nMAE百分数'])
    scores.to_csv(OUT/'月表约束遮蔽试验.csv',index=False,encoding='utf-8-sig')
    day=pd.read_csv(OUT/'日度客流及质量标记.csv',low_memory=False)
    day['month']=day.date.str[:7]
    sensitivity=[]
    for (city,m),frame in day.groupby(['city','month']):
        use=frame.source.str.contains('模型估计')
        if not use.any() or not frame.pax_final.notna().all() or (city,m) not in ref:
            continue
        tol=threshold(city,{m})
        if tol is None:
            continue
        est=frame.loc[use,'pax_final'].to_numpy()
        known=frame.loc[~use,'pax_final'].sum()
        total=ref[city,m]
        alt=bounded_month(est,known,total,tol)
        sensitivity.append([city,m,len(est),known,total,100*tol,est.sum(),alt.sum(),
                            known>total*(1+tol)])
    audit=pd.DataFrame(sensitivity,columns=['城市','月份','模型补值天数','其他日期合计','月表','容差百分数','原模型合计','容差带投影合计','已有观测已超上界'])
    audit.to_csv(OUT/'真实缺口月度敏感性.csv',index=False,encoding='utf-8-sig')
    for label,tab in [('可检',scores),('实际调整',scores[scores.调整天数.gt(0)])]:
        print(label,len(tab),tab.iloc[:,-2:].mean().round(3).to_dict(),
              '改善',sum(tab.iloc[:,-1]<tab.iloc[:,-2]-1e-8),'变差',sum(tab.iloc[:,-1]>tab.iloc[:,-2]+1e-8))
    print('实际月',len(audit),len(audit[abs(audit['原模型合计']-audit['容差带投影合计'])>1e-8]))


if __name__=='__main__':
    main()
