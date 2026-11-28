import csv
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'code'))
from event_sensitivity import comparison_html


def records(folder, name):
    with (folder / name).open('r', encoding='utf-8-sig') as src:
        return {r['']: r for r in csv.DictReader(src)}


def forest(items):
    # One common percent axis per factor, with zero always in the interior.
    low = min(-1, *(float(r['下限%']) for _, r in items))
    high = max(1, *(float(r['上限%']) for _, r in items))
    span = high - low
    def pos(value):
        return 4 + 92 * (float(value)-low)/span
    lines=[]
    for label, r in items:
        lo, est, hi = (float(r[k]) for k in ('下限%', '效应%', '上限%'))
        p = float(r['p值'])
        ptext = 'p &lt; 0.001' if p < .001 else f'p = {p:.3f}'
        lines.append(f'''<div class="q1f-row"><span>{html.escape(label)}</span>
          <span class="q1f-axis" aria-hidden="true"><i style="left:{pos(0):.3f}%"></i>
          <b style="left:{pos(lo):.3f}%;width:{pos(hi)-pos(lo):.3f}%"></b>
          <em style="left:{pos(est):.3f}%"></em></span>
          <span class="q1f-value"><strong>{est:+.1f}%</strong> [{lo:+.1f}%, {hi:+.1f}%] · {ptext}</span></div>''')
    return ''.join(lines)


def line_chart(title, categories, curves):
    """Connect ordered period coefficients, with a separate interval per point."""
    colors = ['#155b4d', '#9b4b1f', '#425aa2']
    values = [r for _,curve in curves for r in curve if r is not None]
    low = min(-1, *(float(r['下限%']) for r in values))
    high = max(1, *(float(r['上限%']) for r in values))
    span = high-low
    low,high = low-.07*span, high+.07*span
    x = lambda i: 63 + 534*i/(len(categories)-1)
    y = lambda v: 188-162*(float(v)-low)/(high-low)
    svg = [f'<div class="q1f-chart"><svg viewBox="0 0 660 226" role="img" aria-label="{title}的估计值和95%区间">']
    for tick in [low, (low+high)/2, high]:
        svg.append(f'<path d="M53 {y(tick):.2f}H622" stroke="#dde5df"/><text x="47" y="{y(tick)+4:.2f}" text-anchor="end">{tick:.0f}%</text>')
    svg.append(f'<path d="M53 {y(0):.2f}H622" stroke="#888" stroke-dasharray="4 4"/>')
    for i, label in enumerate(categories):
        svg.append(f'<text x="{x(i):.2f}" y="213" text-anchor="middle">{label}</text>')
    for n,(name,curve) in enumerate(curves):
        color=colors[n]
        coords=[]
        for i,r in enumerate(curve):
            value = float(r['效应%']) if r else 0
            px,py=x(i),y(value)
            coords.append(f'{px:.2f},{py:.2f}')
            if r:
                a,b=y(r['上限%']),y(r['下限%'])
                svg.append(f'<path d="M{px:.2f} {a:.2f}V{b:.2f}m-3 0h6 M{px-3:.2f} {a:.2f}h6" stroke="{color}" opacity=".65"/>')
            svg.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="4" fill="{color}"><title>{name} · {categories[i]} · {value:+.1f}%</title></circle>')
        svg.append(f'<polyline points="{" ".join(coords)}" stroke="{color}" fill="none" stroke-width="2.2"/>')
    svg.append('</svg></div>')
    if len(curves)>1:
        svg.append('<p>'+ '　'.join(f'<strong style="color:{colors[n]}">━ {name}</strong>' for n,(name,_) in enumerate(curves))+'</p>')
    return ''.join(svg)


def render(q: Path) -> str:
    folder = next(q.glob('第3问*/结果'))
    daily = records(folder, '日度条件关联.csv')
    cross = records(folder, '城市规模与年限关联.csv')
    weekdays = [('星期'+'一二三四五六日'[i], daily[f'weekday_{i}']) for i in range(1,7)]
    holidays = [(name+phase,daily['phase_'+name+phase]) for name in ['春节','五一','国庆'] for phase in ['节前','节中','节后']]
    sports = [(lab, daily['体育赛事阶段_'+lab]) for lab in ['体育赛事赛前', '体育赛事赛中', '体育赛事赛后']]
    weather = [(k,daily[k]) for k in ['雨','雪','降水每10毫米','日均温代理每10度','最高温至少35度','最低温至多负10度']]
    phases=['疫情第一波（武汉封城至解封）','疫情常态化防控期','上海等地静态管理期','疫情多点散发期','防控转段与感染高峰']
    periods = [(k,daily['疫情阶段_'+k]) for k in phases]
    holiday_rows = dict(holidays)
    sport_rows = dict(sports)
    curves = {
        '星期':line_chart('星期', ['周'+day for day in '一二三四五六日'], [('星期', [None]+[r for _,r in weekdays])]),
        '重要节假日':line_chart('节前至节后', ['节前','节中','节后'], [(s,[holiday_rows[s+phase] for phase in ['节前','节中','节后']]) for s in ['春节','五一','国庆']]),
        '重大体育赛事':line_chart('赛前至赛后', ['赛前','赛中','赛后'], [('主办城赛事', [sport_rows['体育赛事赛前'], sport_rows['体育赛事赛中'], sport_rows['体育赛事赛后']])]),
        '疫情阶段':line_chart('疫情阶段', ['第一波','常态化','静态管理期','多点散发','防控转段'], [('疫情阶段',[r for _,r in periods])])
    }
    sections = [
        ('星期', '与同等条件下的星期一比较。周一的零点是模型参照。', weekdays),
        ('重要节假日', '相对三个重要节日的节前、节中和节后窗口以外的日期。节前与节后各取七天，节中使用项目已有近似窗口。', holidays),
        ('重大体育赛事', '主办城 × 公开赛期（及赛前/后各 7 日）。赛期来自国家体育总局、中国政府网、国际奥委会与杭州亚运会官网等，详见第 3 问资料目录。冬奥仅标记北京，十四运会仅标记西安。', [('赛前', sport_rows['体育赛事赛前']), ('赛中', sport_rows['体育赛事赛中']), ('赛后', sport_rows['体育赛事赛后'])]),
        ('天气', '雨雪标记、降水量和温度共同进入回归。日均温代理取日最高、最低温的中点。', weather),
        ('疫情阶段', '参照未落入所列阶段的日期。横轴按阶段先后等距排列，间隔不代表时长。统一时间窗口综合反映感染、交通供给和出行调整等变化，逐城政策效应尚无法识别。', periods),
        ('运营年限', '2025 年 24 城横截面，控制全市常住人口。', [('运营年限增加 5 年',cross['运营年限增加5年'])]),
        ('人口规模', '同一横截面，控制运营年限。附件 4 的全市常住人口含县及代管县级市。', [('人口多 10%',cross['人口增加10%'])]),
    ]
    extras = {'重大体育赛事': comparison_html(folder)}
    content=''.join(f'<details{(" open" if i==0 else "")}><summary>{name}</summary><p>{note}</p>{curves.get(name,"")}{forest(items) if items else ""}{extras.get(name,"")}</details>' for i,(name,note,items) in enumerate(sections))
    return '''<style>
.q1f{color:inherit}.q1f details{margin:.6rem 0;border:1px solid #cddad4;border-radius:7px;padding:.6rem .85rem;background:#fff;color:#20352f}
.q1f summary{font-weight:650;cursor:pointer}.q1f p{line-height:1.6}
.q1f .scroll{overflow-x:auto}.q1f table{border-collapse:collapse}.q1f th,.q1f td{padding:.35rem .75rem;text-align:left;border-bottom:1px solid #e4ebe7}
.q1f-chart{overflow-x:auto}.q1f-chart svg{width:100%;min-width:465px;height:auto;display:block}.q1f-chart text{fill:#27433b;font:14px "Microsoft YaHei",sans-serif}
.q1f-row{display:grid;grid-template-columns:minmax(7.5rem,1fr) minmax(8rem,1.4fr) minmax(13rem,1.7fr);gap:.65rem;align-items:center;padding:.36rem 0;border-top:1px solid #e4ebe7;font-size:.9rem}
.q1f-axis{height:17px;position:relative;background:linear-gradient(transparent 48%,#dce6df 48%,#dce6df 56%,transparent 56%)}
.q1f-axis i,.q1f-axis b,.q1f-axis em{position:absolute}.q1f-axis i{height:100%;border-left:1px dashed #9a6537}.q1f-axis b{top:7px;height:3px;background:#3b7162}.q1f-axis em{top:4px;height:9px;width:9px;transform:translateX(-50%);background:#234d40;border-radius:50%}
.q1f-value{font-variant-numeric:tabular-nums}.q1f-value strong{color:#155641}
@media(max-width:680px){.q1f-row{grid-template-columns:minmax(6.5rem,1fr) minmax(6rem,1.1fr);gap:.18rem .6rem}.q1f-value{grid-column:1/-1}}
</style><section class="q1f" aria-label="七类客流因素的条件关联"><h2>哪些因素与日客流变化有关？</h2>
<p>折线连接有序日期或阶段的估计值，竖向误差线给出 95% 置信区间，横虚线标出零。明细逐项列出估计值、区间和 p 值。</p>'''+content+'''<p>日模型使用 67,532 条实测城市日，控制城市、年份、月份、线网里程等因素，按城市聚类。百分比对应 1+日客流的条件变化，p 值未作多重检验校正。人口与年限模型使用城市日均客流的对数和 HC3 稳健区间。两种模型均为观察性分析。</p></section>'''
