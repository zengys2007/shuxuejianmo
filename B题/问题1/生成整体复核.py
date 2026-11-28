"""Build the offline overview after running the three review experiments."""
from html import escape
from pathlib import Path

import pandas as pd
from markdown_it import MarkdownIt

ROOT=Path(__file__).resolve().parent
RESULT=next(ROOT.glob('第1问*/结果'))


def main():
    md=MarkdownIt().enable('table')
    source=(ROOT/'问题一整体复核.md').read_text('utf8')
    intro,*chapters=source.split('\n## ')
    sections=[('结论',md.render(intro.split('\n',1)[1]))]
    for chapter in chapters:
        name,body=chapter.split('\n',1)
        sections.append((name,md.render(body)))
    gaps=pd.read_csv(RESULT/'实际缺口与遮蔽覆盖.csv',keep_default_na=False)
    options=''.join(f'<option>{escape(city)}</option>' for city in sorted(gaps.城市.unique()))
    rows=[]
    for _,g in gaps.iterrows():
        cells=[g.城市,g.开始,g.结束,g.天数,g.组别,g.采用模型,f'{g.推荐P90:.1f}%',g.原质量说明 or '常规估计']
        rows.append(f'<tr data-city="{escape(g.城市)}">'+''.join(f'<td>{escape(str(v))}</td>' for v in cells)+'</tr>')
    lookup='<p>包括全部 50 段模型估计。P90 为同组人工遮蔽的归一化误差第 90 百分位，是复核参照，不能解释为这段真实缺口的误差上限。</p>'
    lookup+=f'<label>城市 <select id="city"><option>全部城市</option>{options}</select></label><span id="count"></span><div class="wide"><table><thead><tr>'
    lookup+=''.join(f'<th>{h}</th>' for h in ['城市','起点','终点','天数','缺口组','现用模型','同组 P90','置信说明'])
    lookup+='</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
    sections.insert(-1,('实际缺口查询',lookup))
    nav=''.join(f'<a href="#section{i}">{escape(title)}</a>' for i,(title,_) in enumerate(sections) if i)
    contents=''.join(f'<section id="section{i}">'+(f'<h2>{escape(title)}</h2>' if i else '')+
                     (body if title=='实际缺口查询' else body.replace('<table>','<div class="wide"><table>').replace('</table>','</table></div>'))+'</section>'
                     for i,(title,body) in enumerate(sections))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>问题一 · 清洗与模型复核</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f3;color:#21322e;font:16px/1.72 "Microsoft YaHei",sans-serif}
main{max-width:1020px;margin:auto;background:#fff;padding:clamp(18px,4vw,54px)}h1{font-size:clamp(28px,5vw,44px);line-height:1.2;margin:.4em 0}h2{font-size:24px;margin:0 0 10px}section{padding:22px 0;border-bottom:1px solid #dae1dc}p{margin:8px 0 12px}
nav{display:flex;gap:6px 14px;flex-wrap:wrap;padding:12px 0}a{color:#006758;text-underline-offset:3px}
.wide{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:8px;border-bottom:1px solid #dce4df}th{background:#eaf2ed;white-space:nowrap}td{font-variant-numeric:tabular-nums}select{font:inherit;padding:4px 8px;margin:0 15px 10px 4px}#count{color:#4a6359}tr[data-city] td{white-space:nowrap}
</style><main><h1>问题一 · 清洗与模型复核</h1><nav>'''+nav+'</nav>'+contents+'''</main><script>
const selector=document.getElementById('city'),rows=[...document.querySelectorAll('tr[data-city]')];
function filter(){let n=0;for(const row of rows){row.hidden=!!selector.selectedIndex&&row.dataset.city!==selector.value;if(!row.hidden)n++}
document.getElementById('count').textContent=n+' 段缺口'}selector.onchange=filter;filter();
</script></html>'''
    (ROOT/'问题一整体复核.html').write_text(page,encoding='utf8')


if __name__=='__main__':
    main()
