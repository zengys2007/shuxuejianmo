"""Offline city trend and city-size comparison for the Q1 overview."""
import json
from pathlib import Path
import pandas as pd


def render(q:Path)->str:
    root=next(q.glob('第2问*/结果'))
    month=pd.read_csv(root/'月度轨迹.csv')
    summary=pd.read_csv(root/'城市分布与波动.csv').set_index('city')
    months=sorted(month['年月'].unique())
    cities={}
    for city,row in summary.iterrows():
        group=month[month.city.eq(city)&month['覆盖率'].ge(.8)].set_index('年月')['mean']
        cities[city]={'avg':row['mean'],'cv':row['CV'],'group':row['类型'],
                      'series':[round(group[m],2) if m in group else None for m in months]}
    data=json.dumps({'cities':cities,'months':months},ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    return '''<div id="city-stats"><h3>城市客流走势</h3>
<label>城市 <select aria-label="客流趋势城市"></select></label>
<p class="cs-note"></p>
<svg class="cs-trend" aria-label="所选城市各月实测日客流均值" role="img" viewBox="0 0 570 200" style="width:100%;height:auto"></svg>
<p>月覆盖率达到 80% 才绘制趋势。切换城市后纵轴随该城市调整。</p>
<h3>双城月度趋势</h3><label>对比城市 <select class="cs-peer" aria-label="对比城市"></select></label>
<label>纵轴 <select class="cs-units" aria-label="比较尺度"><option>万人次</option><option>本市全期实测日均值 = 100</option></select></label>
<p class="cs-key"></p>
<svg class="cs-compare" aria-label="两个城市使用共同时间轴与纵轴的月度趋势" role="img" viewBox="0 0 570 200" style="width:100%;height:auto"></svg>
</div><script>(()=>{const {cities,months}=DATA,root=document.getElementById('city-stats'),sel=root.querySelector('select'),peer=root.querySelector('.cs-peer'),units=root.querySelector('.cs-units');
Object.keys(cities).forEach(k=>{sel.add(new Option(k,k));peer.add(new Option(k,k))});peer.value='北京';
const el=(tag,a,t)=>{const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(a))e.setAttribute(k,v);if(t!==undefined)e.textContent=t;return e};
function draw(){const name=sel.value,c=cities[name],v=c.series;
root.querySelector('.cs-note').textContent=name+' · 日均 '+c.avg.toFixed(2)+' 万人次 · 变异系数 '+c.cv.toFixed(3)+' · '+c.group;
const trend=root.querySelector('.cs-trend'),compare=root.querySelector('.cs-compare');trend.replaceChildren();compare.replaceChildren();
const xmax=540,x0=54,y0=160,yt=26;
const text=(svg,x,y,t,anchor='middle')=>svg.append(el('text',{x,y,'font-size':12,fill:'currentColor','text-anchor':anchor},t));
const line=(svg,x1,y1,x2,y2,dash='')=>svg.append(el('line',{x1,y1,x2,y2,stroke:'#adbbb6','stroke-dasharray':dash}));
const x=i=>x0+(xmax-x0)*i/(months.length-1);
const max=Math.max(...v.filter(Number.isFinite)),y=n=>y0-(y0-yt)*n/max;
text(trend,x0,15,'月均日客流（万人次）','start');
for(let j=0;j<5;j++){const val=max*j/4;line(trend,x0,y(val),xmax,y(val));text(trend,x0-7,y(val)+4,val.toFixed(0),'end')}
for(const i of [0,24,48,72,months.length-1])text(trend,x(i),183,months[i]);
let path='',move=true;v.forEach((val,i)=>{if(val===null){move=true;return}path+=(move?'M':'L')+x(i)+' '+y(val)+' ';move=false});
trend.append(el('path',{d:path,stroke:'#197361',fill:'none','stroke-width':2.4}));
if(name===peer.value)peer.value=Object.keys(cities).find(k=>k!==name);
for(const option of peer.options)option.disabled=option.value===name;
const names=[name,peer.value],indexed=units.selectedIndex===1;
const lines=names.map(k=>cities[k].series.map(val=>val===null?null:indexed?100*val/cities[k].avg:val));
const top=Math.max(...lines.flat().filter(Number.isFinite)),yy=n=>y0-(y0-yt)*n/top;
text(compare,x0,15,indexed?'月均客流指数':'月均日客流（万人次）','start');
for(let j=0;j<=4;j++){const val=top*j/4;line(compare,x0,yy(val),xmax,yy(val));text(compare,x0-7,yy(val)+4,val.toFixed(0),'end')}
for(const i of [0,24,48,72,months.length-1])text(compare,x(i),183,months[i]);
lines.forEach((values,j)=>{let path='',move=true;values.forEach((val,i)=>{if(val===null){move=true;return}path+=(move?'M':'L')+x(i)+' '+yy(val)+' ';move=false});
compare.append(el('path',{d:path,stroke:j?'#aa5234':'#197361',fill:'none','stroke-width':2.2,'stroke-dasharray':j?'6 3':''}))});
root.querySelector('.cs-key').textContent=name+'（绿实线）　'+peer.value+'（棕虚线）';
}
sel.onchange=peer.onchange=units.onchange=draw;draw()})()</script>'''.replace('=DATA','= '+data)
