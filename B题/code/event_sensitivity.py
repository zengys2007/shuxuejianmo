"""Present the current event-level estimates in the project reports."""

import csv
from html import escape


HEADERS = ['赛事', '赛中客流条件关联']
NOTE = '模型采用城市×年×月固定效应，以主办城市当月的其他日期为主要参照。结果为条件关联的点估计。'


def sensitivity_rows(folder):
    with (folder / '赛事分项基准复核.csv').open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def event_rows(folder):
    return [
        [row['赛事'], f"{float(row['城市年月固定效应%']):+.1f}%".replace('-', '−')]
        for row in sensitivity_rows(folder)
    ]


def event_html(folder):
    header = ''.join(f'<th scope="col">{escape(cell)}</th>' for cell in HEADERS)
    body = ''.join(
        f'<tr><th scope="row">{escape(name)}</th><td>{estimate}</td></tr>'
        for name, estimate in event_rows(folder)
    )
    return (f'<h3>赛事分项</h3><div class="scroll"><table><thead><tr>{header}</tr></thead>'
            f'<tbody>{body}</tbody></table></div><p>{escape(NOTE)}</p>')
