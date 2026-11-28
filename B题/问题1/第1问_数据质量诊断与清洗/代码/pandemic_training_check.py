"""Paired retrospective masks: keep or exclude observations inside the local broad pandemic window."""
import json

import numpy as np
import pandas as pd

from q1_audit import OUT, DATES, base, fit_variants, spring_factor
from q1_data_cleaning import PANDEMIC_ERA


def main():
    panel,_=base.load_panel()
    start,end=map(pd.Timestamp,PANDEMIC_ERA)
    pandemic=(DATES>=start)&(DATES<=end)
    reduced={city:{**info,'valid':info['valid']&~pandemic} for city,info in panel.items()}
    page=(OUT/'异常诊断与插补对照.html').read_text('utf8')
    payload=json.loads(page.split('type="application/json">',1)[1].split('</script>',1)[0])
    rows=[]
    for s in payload['samples']:
        city,left,side=s['city'],s['start'],s['side']
        right=left+s['days']
        truth=panel[city]['y'][left:right]
        inside=pandemic[left:right]
        period='窗口内' if inside.all() else '窗口外' if not inside.any() else '跨界'
        original=np.array(s['predictions']['M2'][-1])*np.array(s['spring'])
        loss=lambda v:100*np.mean(np.abs(v-truth))/s['scale']
        result=fit_variants(reduced[city],left,right,side)
        new_error=np.nan
        if result is not None:
            prediction=result[0]['M2'][1]*spring_factor(reduced[city],left,right,side)
            new_error=loss(prediction)
        rows.append([city,DATES[left],s['days'],side,period,loss(original),new_error])
    df=pd.DataFrame(rows,columns=['城市','起点','天数','位置','遮蔽位置','保留窗口','剔除窗口'])
    df.to_csv(OUT/'疫情期训练剔除配对复测.csv',index=False,encoding='utf-8-sig')
    assert len(df)==1968
    print(df.groupby('遮蔽位置')['剔除窗口'].agg(['count','size']))
    print(df.dropna().groupby('遮蔽位置')[['保留窗口','剔除窗口']].mean())


if __name__=='__main__':
    main()
