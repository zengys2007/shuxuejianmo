"""Estimate the same daily model under period exclusions and zero sensitivity."""
import numpy as np
import pandas as pd

from factors import ITEM, estimate_daily, load
from q1_data_cleaning import PANDEMIC_ERA


def main():
    d=load().dropna(subset=['pax_raw','precip','temp_max','temp_min','weather_raw','km_raw'])
    outside=~d.date.between(*PANDEMIC_ERA)
    results={}
    for name,frame in [('全期实测',d),('窗外实测',d[outside]),('全期实测暂扣零值',d[d.pax_raw.ne(0)])]:
        fit,_=estimate_daily(frame)
        fit['城市日']=len(frame)
        fit['城市数']=frame.city.nunique()
        results[name]=fit
    out=ITEM/'结果'
    reference=pd.read_csv(out/'日度条件关联.csv',index_col=0)
    np.testing.assert_allclose(results['全期实测'].loc[reference.index,'效应%'],reference['效应%'],atol=1e-6)
    both=pd.concat(results,names=['口径','变量'])
    both.to_csv(out/'清洗敏感性_日度关联.csv',encoding='utf-8-sig')
    keys=['雨','雪','降水每10毫米','最高温至少35度','weekday_4','weekday_6','phase_春节节中','phase_国庆节前',
          '体育赛事阶段_体育赛事赛前','体育赛事阶段_体育赛事赛中','体育赛事阶段_体育赛事赛后']
    print(both.loc[(slice(None),keys),['效应%','下限%','上限%','p值','城市日']].round(3))


if __name__=='__main__':
    main()
