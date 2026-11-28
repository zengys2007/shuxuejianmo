"""Recompute city types and seasonality under explicit outcome and period choices."""
import numpy as np
import pandas as pd

from distributions import OUT, load
from q1_data_cleaning import PANDEMIC_ERA


def summarize(frame, value):
    daily = frame.dropna(subset=value).copy()
    cities = daily.groupby('city')[value].agg(['count','mean','std'])
    cities['CV'] = cities['std'] / cities['mean']
    daily['period'] = daily.date.dt.to_period('M')
    m = daily.groupby(['city','period'])[value].agg(['count','mean']).reset_index()
    m = m[m['count'] / m.period.dt.days_in_month >= .8].copy()
    m['year'] = m.period.dt.year
    m['month'] = m.period.dt.month
    m = m[m.groupby(['city','year'])['month'].transform('size') == 12].copy()
    m['月指数'] = 100*m['mean'] / m.groupby(['city','year'])['mean'].transform('mean')
    season = m.groupby(['city','month'])['月指数'].mean().unstack().median()
    return cities,season, len(m)//12


def classify(cities,thresholds):
    high = cities['mean'] >= thresholds['mean']
    stable = cities.CV <= thresholds.CV
    return np.select([high & stable,~high & ~stable,high],['高客流低波动','低客流高波动','高客流高波动'],'低客流低波动')


def main():
    frame = load()
    outside = ~frame.date.between(*PANDEMIC_ERA)
    masks = {'全期实测':(frame,'pax_raw'), '窗外实测':(frame[outside],'pax_raw'),
             '全期含推导及插补':(frame,'pax_final'), '全期实测暂扣零值':(frame[frame.pax_raw.ne(0)],'pax_raw')}
    cities, months, overview = {}, {}, []
    ref = None
    for name,(slice_,value) in masks.items():
        city, season, n_years = summarize(slice_,value)
        thresholds = city[['mean','CV']].median()
        if ref is None:
            ref = thresholds.copy()
        city['类型_各口径阈值'] = classify(city,thresholds)
        city['类型_全期实测阈值'] = classify(city,ref)
        cities[name], months[name] = city,season
        overview.append([name,city['count'].sum(),len(city),n_years,thresholds['mean'],thresholds.CV])
    pd.concat(cities,names=['口径','城市']).to_csv(OUT/'清洗敏感性_城市分类.csv',encoding='utf-8-sig')
    pd.DataFrame(months).rename_axis('月').to_csv(OUT/'清洗敏感性_季节指数.csv',encoding='utf-8-sig')
    print(pd.DataFrame(overview,columns=['口径','城市日','城市','完整城市年','均值门槛','CV门槛']).round(4))
    print(pd.DataFrame(months).loc[[2,7]].round(2))
    for key,city in list(cities.items())[1:]:
        for col in ['类型_各口径阈值','类型_全期实测阈值']:
            change=city[col].ne(cities['全期实测'][col])
            print(key,col,', '.join(city.index[change]))
    published=pd.read_csv(OUT/'城市分布与波动.csv').set_index('city')
    assert cities['全期实测']['类型_各口径阈值'].equals(published['类型'].reindex(cities['全期实测'].index))
    np.testing.assert_allclose(months['全期实测'],pd.read_csv(OUT/'月度季节指数.csv').drop(columns='city').median())


if __name__=='__main__':
    main()
