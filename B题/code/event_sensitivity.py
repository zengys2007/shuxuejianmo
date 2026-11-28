"""Read and present the published and sensitivity estimates for the four events."""

import csv
from html import escape


HEADERS = ['赛事', '原报告', '城市×年×月固定效应复核']


def sensitivity_rows(folder):
    with (folder / '赛事分项基准复核.csv').open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def comparison_note(folder):
    rows = sensitivity_rows(folder)
    row = next(row for row in rows if row['赛事'] == '杭州亚运会')
    reference = f"{float(row['重建节假日基准%']):+.1f}%".replace('-', '−')
    no_holiday = f"{float(row['移除国庆控制%']):+.1f}%".replace('-', '−')
    comparisons = comparison_rows(folder)
    original_lowest = min(comparisons, key=lambda item: float(item[1][:-1].replace('−', '-')))
    sensitivity_highest = max(rows, key=lambda item: float(item['城市年月固定效应%']))
    ranking = ''
    if original_lowest[0] == sensitivity_highest['赛事'] == row['赛事']:
        ranking = '杭州亚运会由原报告的最低点估计变为复核中的最高点估计。'
    return (
        f'城市×年×月固定效应以主办城市当月的其他日期为主要参照。{ranking}'
        '杭州赛期与中秋国庆假期重叠 8 天。用项目节假日日历重建分期后，'
        f'重估的基准模型中杭州约为 {reference}，移除国庆节前、中、后控制项后约为 {no_holiday}。'
        '原表 p 值检验各系数是否为零。表中仅比较点估计，'
        '赛事间差异是否显著需另行检验。'
    )


def comparison_rows(folder):
    with (folder / '赛事分项条件关联.csv').open(encoding='utf-8-sig', newline='') as source:
        published = {
            row[''].removeprefix('体育赛事分项_'): float(row['效应%'])
            for row in csv.DictReader(source) if row[''].startswith('体育赛事分项_')
        }
    return [
        [row['赛事'], f"{published[row['赛事']]:+.1f}%".replace('-', '−'), f"{float(row['城市年月固定效应%']):+.1f}%"]
        for row in sensitivity_rows(folder)
    ]


def comparison_html(folder):
    header = ''.join(f'<th scope="col">{escape(cell)}</th>' for cell in HEADERS)
    body = ''.join(
        f'<tr><th scope="row">{escape(name)}</th><td>{published}</td><td>{sensitivity}</td></tr>'
        for name, published, sensitivity in comparison_rows(folder)
    )
    return (f'<h3>赛中分项的基准复核</h3><div class="scroll"><table><thead><tr>{header}</tr></thead>'
            f'<tbody>{body}</tbody></table></div><p>{escape(comparison_note(folder))}</p>')
