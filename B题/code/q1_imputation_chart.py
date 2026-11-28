"""Generate a self-contained overlay of raw and estimated Q1 ridership."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from q1_imputation_benchmark import DATES, MODEL_NAMES, OUT, load_panel, predict_block


def build_payload():
    panel, gaps = load_panel()
    cities = {}
    for city, info in panel.items():
        raw = info['y']
        spans = []
        for gap in gaps.loc[gaps.city.eq(city)].sort_values('days', ascending=False).itertuples():
            start = int(DATES.searchsorted(pd.Timestamp(gap.start)))
            stop = start + gap.days
            if not (info['active'][start:stop].all() and np.isnan(raw[start:stop]).all()):
                raise ValueError(f'插补范围包含原始观测或未运营日期：{city} {gap.start}')
            result = predict_block(info, start, stop, gap.side)
            estimates = {} if result is None else {key: values.tolist() for key, values in result[0].items()}
            for values in estimates.values():
                if len(values) != gap.days or not np.isfinite(values).all():
                    raise ValueError(f'插补值异常：{city} {gap.start}')
            spans.append(dict(start=start, stop=stop, side=gap.side, estimates=estimates))
        cities[city] = dict(raw=[float(x) if np.isfinite(x) else None for x in raw], gaps=spans,
                            first=int(np.flatnonzero(info['active'])[0]),
                            questionable=np.flatnonzero(info['questionable']).tolist())
    return dict(dates=DATES.strftime('%Y-%m-%d').tolist(), models=MODEL_NAMES, cities=cities)


def main():
    payload = build_payload()
    template = Path(__file__).with_name('q1_imputation_chart.html').read_text(encoding='utf-8')
    marker = '<!--Q1_DATA-->'
    if template.count(marker) != 1:
        raise ValueError('HTML 数据占位符不存在或重复')
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
    OUT.mkdir(exist_ok=True)
    target = OUT / 'q1_raw_and_imputed.html'
    target.write_text(template.replace(marker, data), encoding='utf-8')
    print(f'{len(payload["cities"])} cities; '
          f'{sum(len(c["gaps"]) for c in payload["cities"].values())} gap overlays; {target.name}')


if __name__ == '__main__':
    main()
