"""Read-only verification of the released daily panel, masking boundaries and month totals."""
import numpy as np
import pandas as pd

from q1_audit import OUT, ROOT, DATES, PHASE, base, fit_variants, spring_factor, read_sources


def check_blinding(panel, gaps):
    checked = set()
    for city, left, right, side in base.masking_cases(panel, gaps):
        in_spring = bool((PHASE[left:right] != 99).any())
        key = (side, in_spring)
        if key in checked:
            continue
        info = panel[city]
        forbidden = np.zeros(len(DATES), dtype=bool)
        forbidden[left:right] = True
        if side == '首端':
            forbidden[:left] = True
        if side == '尾端':
            forbidden[right:] = True
        altered = dict(info, y=info['y'].copy())
        altered['y'][forbidden] = 123456.7
        old, scale = fit_variants(info, left, right, side)
        new, changed_scale = fit_variants(altered, left, right, side)
        assert scale == changed_scale
        for model in old:
            np.testing.assert_array_equal(old[model], new[model])
        np.testing.assert_array_equal(spring_factor(info, left, right, side),
                                      spring_factor(altered, left, right, side))
        checked.add(key)
        if len(checked) == 6:
            break
    assert len(checked) == 6


def main():
    panel, gaps = base.load_panel()
    raw, monthly = read_sources()
    daily = pd.read_csv(OUT/'日度客流及质量标记.csv', parse_dates=['date'], low_memory=False)
    keyed = daily.set_index(['city','date'], verify_integrity=True)
    assert len(keyed) == len(DATES)*len(panel)
    original = keyed.loc[raw.index]
    for column in ['pax_raw','km_raw','stations_raw','precip_raw']:
        np.testing.assert_array_equal(original[column],raw[column])
    np.testing.assert_array_equal(original.pax_final, raw.pax_raw)
    np.testing.assert_array_equal(original.weather_raw,raw.weather_raw)
    np.testing.assert_array_equal(original.temp_raw,raw.temp_raw)
    assert keyed.source_row.sum() == len(raw)
    assert keyed.loc[~keyed.source_row,['weather_raw','precip','temp_min','temp_max']].isna().all().all()
    starts = pd.read_excel(ROOT/'附件/附件3.xlsx').set_index('城市名称')['轨道交通始运营时间']
    for city, group in daily.groupby('city'):
        group = group.sort_values('date').set_index('date')
        assert group.index.equals(DATES)
        info = panel[city]
        suspect = group.signal.eq('有里程的零值待核')
        assert (group.pax_raw[suspect].eq(0) & group.km_raw[suspect].gt(0)).all()
        np.testing.assert_array_equal(info['valid'], group.pax_raw.notna() & ~suspect)
        pre = group.index < pd.Timestamp(starts[city])
        np.testing.assert_array_equal(group.source.eq('未运营期'),pre)
        unknown = group[group.source.eq('开通月内状态待核')]
        first = group.index[group.source_row][0]
        assert ((unknown.index < first) & (unknown.index.to_period('M') == pd.Period(starts[city],'M'))).all()
        structural = group[group.source.eq('月度为零推导')]
        for month, block in structural.groupby(structural.index.to_period('M')):
            assert len(block)==month.days_in_month and monthly[city,month]==0 and block.pax_final.eq(0).all()
            assert any(monthly.get((city,month+k),0)>0 for k in (-1,1))
        for k in ('km','stations'):
            observed=group[k+'_raw']
            filled=observed.isna() & group[k].notna()
            assert (group.loc[filled,k]==observed.ffill()[filled]).all()
            assert (group.loc[filled,k]==observed.bfill()[filled]).all()
    check_blinding(panel,gaps)
    daily['month']=daily.date.dt.to_period('M')
    daily['模型补值天数']=daily.source.str.endswith('模型估计')
    comp=daily.groupby(['city','month']).agg(实测日和=('pax_raw',lambda x:x.sum(min_count=1)),
           清洗后日和=('pax_final',lambda x:x.sum(min_count=1)),模型补值天数=('模型补值天数','sum')).join(monthly.rename('月表合计'))
    comp=comp[comp['月表合计'].gt(0) & comp.index.get_level_values('city').to_series(index=comp.index).ne('苏州') & comp['清洗后日和'].notna()]
    for stage,total in [('补前','实测日和'),('补后','清洗后日和')]:
        comp[stage+'相对偏差']=comp[total]/comp['月表合计']-1
    selected=comp[comp['模型补值天数']>0].copy()
    selected['补值合计']=selected['清洗后日和']-selected['实测日和']
    selected['月表减实测日和']=selected['月表合计']-selected['实测日和']
    selected.sort_values('补后相对偏差',key=abs,ascending=False).to_csv(OUT/'含模型补值月份复核.csv',encoding='utf-8-sig')
    print('original, active valid, comparable months:',len(raw),sum(a['valid'].sum() for a in panel.values()),len(comp))
    print('affected months/days:',len(selected),selected['模型补值天数'].sum())
    print(selected[['补前相对偏差','补后相对偏差']].abs().agg(['mean','median']))
    print('over 5%',selected[['补前相对偏差','补后相对偏差']].abs().gt(.05).sum().to_dict())
    print('all six mask/side and holiday perturbations invariant')


if __name__ == '__main__':
    main()
