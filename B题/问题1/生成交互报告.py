from pathlib import Path
import csv, json, html, io, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datetime import date

Q=Path(__file__).resolve().parent
sys.path.insert(0, str(Q.parent / 'code'))
from event_sensitivity import comparison_html
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei"],"axes.unicode_minus":False,"svg.fonttype":"none","font.size":10})

def read(folder,name):
    with (folder/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def table(headers,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def figure(ax,title):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.18)
    buf=io.StringIO()
    ax.figure.savefig(buf,format="svg",bbox_inches="tight")
    plt.close(ax.figure)
    svg=buf.getvalue().split('<svg',1)[1]
    # Each section has its own SVG and clip paths.
    ids=re.findall(r' id="([^"]+)"',svg)
    prefix=str(figure.serial)+'_'
    figure.serial+=1
    for i in ids:
        svg=svg.replace('id="'+i+'"','id="'+prefix+i+'"').replace('#'+i+'"','#'+prefix+i+'"').replace('#'+i+')','#'+prefix+i+')')
    return '<svg role="img" aria-label="'+title+'"'+svg
figure.serial=0

def page(folder,title,label,sections,intro):
    opts=''.join(f'<option value="{i}">{html.escape(k)}</option>' for i,k in enumerate(sections))
    body=''.join(f'<section id="p{i}"'+(' hidden' if i else '')+'>'+v+'</section>' for i,v in enumerate(sections.values()))
    content='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{margin:0;background:#f5f7f4;color:#20352f;font:16px/1.6 "Microsoft YaHei",sans-serif}main{max-width:980px;margin:auto;padding:clamp(14px,4vw,44px)}h1{font-size:clamp(25px,5vw,38px);line-height:1.2}h2{margin:24px 0 8px;font-size:21px}p{margin:8px 0 16px}select{font:inherit;padding:7px 14px;border:1px solid #79998e;border-radius:5px;background:white}svg{display:block;width:100%;height:auto;background:white}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}td,th{padding:7px 10px;border-bottom:1px solid #dde5df;white-space:nowrap;text-align:right}th:first-child,td:first-child{text-align:left}th{color:#31584b;background:#e8f0eb}details{margin:18px 0}summary{cursor:pointer;color:#215c49}
</style>'''+f'<title>{title}</title><main><h1>{title}</h1><p>{intro}</p><label>{label} <select id="pick">{opts}</select></label>{body}</main>'+'''<script>const pick=document.querySelector('select');pick.onchange=()=>document.querySelectorAll('section').forEach((s,i)=>s.hidden=i!==pick.selectedIndex);pick.onchange()</script></html>'''
    (folder/(title+".html")).write_text(content,encoding="utf8")

def city_page():
    out=next(Q.glob('第2问*/结果'))
    summary=read(out,'城市分布与波动')
    month=read(out,'月度轨迹'); season=read(out,'月度季节指数')
    days=read(out,'日期类型分布'); breaks=read(out,'结构变化候选')
    f=lambda x:f'{float(x):,.2f}'
    comparison=table(['城市','日均','变异系数','类型'],[[r['city'],f(r['mean']),f(r['CV']),r['类型']] for r in sorted(summary,key=lambda r:-float(r['mean']))])
    sections={}
    for r in summary:
        c=r['city']
        sub=[a for a in month if a['city']==c]
        ax=plt.subplots(figsize=(8.3,2.8))[1]
        yy={a['年月']:float(a['mean']) for a in sub if float(a['覆盖率'])>=.8}
        dates=[date(y,m,1) for y in range(2019,2027) for m in range(1,13) if (y,m)<=(2026,10)]
        ax.plot(dates,[yy.get(d.strftime('%Y-%m'),np.nan) for d in dates],color='#126758')
        ax.set_ylabel('万人次 / 日')
        v='<h2>'+c+' · 月均日客流</h2><p>仅绘制实测覆盖率达到 80% 的月份，2026 年截至 10 月。</p>'+figure(ax,c+'月均日客流')
        v+='<h2>全期日客流分布</h2><p>'+r['类型']+'，共 '+r['count']+' 个实测日。规模和相对波动按 24 城日均值与变异系数的中位数划分。</p>'
        v+=table(['均值','P05','P25','中位数','P75','P95','偏度','超额峰度','变异系数'],[[f(r[k]) for k in ['mean','0.05','0.25','0.5','0.75','0.95','skew','kurt','CV']]])
        ss=next(a for a in season if a['city']==c)
        ax=plt.subplots(figsize=(8.3,2.3))[1];ax.bar(range(1,13),[float(ss[str(i)]) for i in range(1,13)],color='#478579');ax.axhline(100,color='#a25737',ls='--');ax.set_xticks(range(1,13));ax.set_xlabel('月份');ax.set_ylabel('季节指数')
        v+='<h2>月度季节性</h2><p>完整城市年的月平均水平为 100。</p>'+figure(ax,c+'季节指数')
        v+='<h2>日期类型</h2>'+table(['日期类型','样本天数','P25','中位数','P75'],[[a['daytype'],a['count'],f(a['P25']),f(a['median']),f(a['P75'])] for a in days if a['city']==c])
        v+='<p>日期类型按国务院办公厅历年放假安排划分：法定节假日、周末、工作日；调休上班日并入工作日。来源与第1问外部事件日历相同。</p>'
        v+='<details><summary>查看本市结构变化候选</summary><p>变化幅度来自断点前后 28 日同星期基线残差中位数的对比；成因仍需独立证据。</p>'+table(['日期','水平变化','线索'],[[a['date'],f(100*float(a['shift_change']))+'%',a['signal']] for a in breaks if a['city']==c])+'</details><details><summary>比较全部 24 城</summary>'+comparison+'</details>'
        sections[c]=v
    page(out,'客流分布与趋势','选择城市',sections,'问题一（2） · 2019 年 1 月至 2026 年 10 月。图表使用附件中的实测客流，单位为万人次。')

def factor_page():
    out=next(Q.glob('第3问*/结果'))
    daily=read(out,'日度条件关联');cross=read(out,'城市规模与年限关联')
    groups=[('星期','weekday_',daily,'以周一为参照。'),('重要节假日','phase_',daily,'以节前、节中、节后窗口以外的日期为参照，节前与节后各取七天。'),('重大体育赛事','体育赛事阶段_',daily,'主办城 × 公开赛期；赛前/后各 7 日。来源见资料/重大体育赛事日历.md。'),('天气',None,daily[1:7],'雨雪、降水量和温度同时进入模型。日均温以最高、最低温的中点近似。'),('疫情阶段','疫情阶段_',daily,'以所列阶段以外的日期为参照。阶段系数同时含感染、出行调整和政策等影响。'),('运营年限','运营年限',cross,'2025 年 24 城截面，控制人口，比较运营年限相差五年的城市。'),('人口规模','人口增加',cross,'2025 年 24 城截面，控制运营年限，比较人口相差 10% 的城市。')]
    sections={}
    for name,prefix,rows,note in groups:
        rows=[r for r in rows if not prefix or r[''].startswith(prefix)]
        v='<h2>'+name+'</h2><p>'+note+'</p>'
        if rows:
            names=[r[''].removeprefix(prefix) if prefix and prefix.endswith('_') else r[''] for r in rows]
            if name=='星期': names=['星期'+'一二三四五六日'[int(x)] for x in names]
            eff,lo,hi=([float(r[k]) for r in rows] for k in ('效应%','下限%','上限%'))
            ax=plt.subplots(figsize=(8.2,max(1.7,len(rows)*.38+1)))[1]
            ax.hlines(np.arange(len(rows)),lo,hi,color='#508777',lw=2);ax.scatter(eff,np.arange(len(rows)),color='#134e42',zorder=3);ax.axvline(0,color='#854c31',ls='--');ax.set_yticks(range(len(rows)),names);ax.invert_yaxis();ax.set_xlabel('条件差异（%），横线为 95% 置信区间')
            v+=figure(ax,name+'效应和区间')
            v+=table(['因素','估计差异','95% 区间','p 值'],[[n,f'{a:+.2f}%',f'{b:.2f}% 至 {c:.2f}%','<0.001' if float(r['p值'])<.001 else f"{float(r['p值']):.3f}"] for n,a,b,c,r in zip(names,eff,lo,hi,rows)])
            v+='<p>'+('截面响应为日均客流对数，区间使用 HC3 稳健标准误。' if rows[0] in cross else '日模型响应为 log(1+客流)，百分比对应 1+客流的条件差异。控制城市、年份、月份等变量，按城市聚类估计区间。')+' p 值未作多重检验校正。</p>'
        if name == '重大体育赛事':
            v += comparison_html(out)
        sections[name]=v
    page(out,'客流影响因素','选择因素',sections,'问题一（3） · 查看七类因素的效应方向、量级及估计精度。所列结果为条件关联。')

if __name__=='__main__':
    city_page()
    factor_page()
