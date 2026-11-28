"""Retrospective block-masking benchmark for Q1(1), using the raw attachments."""

from datetime import timedelta
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.linalg import solve


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output_q1'
DATES = pd.date_range('2019-01-01', '2026-10-31', freq='D')
DAY = np.arange(len(DATES), dtype=float)
WEEKDAY = DATES.dayofweek.to_numpy()
YEAR_PHASE = (DATES.dayofyear.to_numpy() - 1) / (365 + DATES.is_leap_year)
BANDS = [(1, 3), (4, 14), (15, 30), (31, 60), (61, 90)]
MODEL_NAMES = {
    'M0': '传统线性插值', 'M1': 'Huber + 傅里叶回归',
    'M2': 'Huber + B 样条回归', 'M3': 'Huber + GAM',
}
TRAIN_RADIUS = 730
SEED = 20261127


def load_panel():
    folder = ROOT / '附件'
    raw = pd.read_excel(folder / '附件1.xlsx')
    starts = pd.read_excel(folder / '附件3.xlsx').set_index('城市名称')['轨道交通始运营时间']
    raw['日期'] = pd.to_datetime(raw['日期'], errors='raise')
    raw = raw.set_index(['城市名称', '日期'], verify_integrity=True)
    panel, gaps = {}, []
    for city, group in raw.groupby(level='城市名称'):
        source = group.droplevel('城市名称')
        group = source.reindex(DATES)
        matched = re.search(r'(\d{4})\D+(\d{1,2})', str(starts.at[city]))
        if matched is None:
            raise ValueError(f'无法解析 {city} 的始运营时间')
        service = pd.Timestamp(int(matched[1]), int(matched[2]), 1)
        active = np.asarray(DATES >= service)
        y = pd.to_numeric(group['客运量(万人次)'], errors='coerce').to_numpy(dtype=float)
        source_row = np.asarray(DATES.isin(source.index))
        km = pd.to_numeric(group['里程(公里)'], errors='coerce').to_numpy(dtype=float)
        questionable = active & ((y < 0) | ((y == 0) & (km > 0)))
        valid = active & np.isfinite(y) & ~questionable
        actual_missing = active & ~np.isfinite(y)
        panel[city] = dict(y=y, active=active, valid=valid, questionable=questionable)
        limits = np.flatnonzero(np.diff(np.r_[False, actual_missing, False]))
        first = int(np.flatnonzero(active)[0])
        for left, right in limits.reshape(-1, 2):
            side = '首端' if left == first else '尾端' if right == len(DATES) else '内部'
            gaps.append(dict(city=city, start=DATES[left].date(), end=DATES[right - 1].date(),
                             days=right - left, side=side,
                             missing_rows=int((~source_row[left:right]).sum())))
    return panel, pd.DataFrame(gaps)


def fourier(phase, harmonics):
    angles = 2 * np.pi * phase[:, None] * np.arange(1, harmonics + 1)
    return np.column_stack((np.sin(angles), np.cos(angles)))


def trend_basis(x, train):
    low, high = x[train].min(), x[train].max()
    intervals = max(2, int(np.ceil((high - low) / 90)))
    edges = np.linspace(low, high, intervals + 1)
    knots = np.r_[[low] * 3, edges, [high] * 3]
    return BSpline.design_matrix(np.clip(x, low, high), knots, 3).toarray()


def cyclic_basis(phase, count=12):
    knots = np.arange(-3, count + 4) / count
    basis = BSpline.design_matrix(phase, knots, 3).toarray()
    result = basis[:, :count].copy()
    result[:, :3] += basis[:, count:]
    return result


WEEK_FACTORS = np.eye(7)[WEEKDAY, 1:]
FOURIER = np.column_stack((fourier(WEEKDAY / 7, 3), fourier(YEAR_PHASE, 3)))
ANNUAL_SPLINE = cyclic_basis(YEAR_PHASE)


def smoothness(size, strength, circular=False):
    identity = np.eye(size)
    diffs = (np.roll(identity, 1, axis=1) - 2 * identity + np.roll(identity, -1, axis=1)
             if circular else np.diff(identity, n=2, axis=0))
    return strength * (diffs.T @ diffs)


def design(model, indices, train):
    t = DAY[indices]
    ones = np.ones(len(t))
    if model == 'M1':
        matrix = np.column_stack((ones, (t - t[train].mean()) / 365.25, FOURIER[indices]))
        return matrix, np.eye(matrix.shape[1]) * 1e-5

    trend = trend_basis(t, train)
    matrix = np.column_stack((ones, WEEK_FACTORS[indices], trend))
    if model == 'M3':
        matrix = np.column_stack((matrix, ANNUAL_SPLINE[indices]))
    penalty = np.eye(matrix.shape[1]) * 1e-5  # Identifies overlapping intercept and spline bases.
    end = 7 + trend.shape[1]
    penalty[7:end, 7:end] += smoothness(trend.shape[1], 8)
    if model == 'M3':
        penalty[end:, end:] += smoothness(ANNUAL_SPLINE.shape[1], 18, circular=True)
    return matrix, penalty


def huber_fit(matrix, y, penalty):
    # Ridge-regularized IRLS with one fixed, training-only robust residual scale.
    level = max(float(np.median(np.abs(y))), 1e-6)
    scaled = y / level
    coefficients = solve(matrix.T @ matrix + penalty, matrix.T @ scaled, assume_a='pos')
    residual = scaled - matrix @ coefficients
    mad = np.median(np.abs(residual - np.median(residual)))
    cutoff = 1.345 * max(1.4826 * mad, 0.01)
    for _ in range(30):
        residual = scaled - matrix @ coefficients
        weights = cutoff / np.maximum(cutoff, np.abs(residual))
        weighted = matrix.T * weights
        proposal = solve(weighted @ matrix + penalty, weighted @ scaled, assume_a='pos')
        if np.max(np.abs(proposal - coefficients)) < 1e-6:
            return proposal * level
        coefficients = proposal
    return coefficients * level


def predict_block(info, left, right, side):
    low = left if side == '首端' else max(0, left - TRAIN_RADIUS)
    high = right if side == '尾端' else min(len(DATES), right + TRAIN_RADIUS)
    indices = np.arange(low, high)
    hidden = (indices >= left) & (indices < right)
    train = info['valid'][indices] & ~hidden
    if train.sum() < 90:
        return None
    y = info['y'][indices[train]]
    baseline = max(float(np.median(y)), 1e-6)
    predictions = {'M0': np.interp(indices[hidden], indices[train], y)}
    for model in ('M1', 'M2', 'M3'):
        matrix, penalty = design(model, indices, train)
        coefficients = huber_fit(matrix[train], y, penalty)
        predictions[model] = np.maximum(0, matrix[hidden] @ coefficients)
    return predictions, baseline


def band_name(days):
    for lo, hi in BANDS:
        if lo <= days <= hi:
            return f'{lo}–{hi} 天'
    raise ValueError(f'未覆盖的缺口长度：{days}')


def masking_cases(panel, gaps):
    rng = np.random.default_rng(SEED)
    for city, info in panel.items():
        valid = info['valid']
        cases = set()
        for lo, hi in BANDS:
            lengths = gaps.loc[gaps.days.between(lo, hi), 'days'].to_numpy()
            if len(lengths) == 0:
                continue
            representative = np.unique(np.r_[lo, np.quantile(lengths, [0, .5, 1]).round().astype(int)])
            for days in representative:
                complete = np.flatnonzero(np.convolve(valid.astype(int), np.ones(days + 2, dtype=int), 'valid') == days + 2) + 1
                # Cover multiple years and avoid taking adjacent starts from the same episode.
                for period in ((2019, 2022), (2023, 2026)):
                    starts = complete[(DATES.year[complete] >= period[0]) & (DATES.year[complete] <= period[1])]
                    for left in rng.permutation(starts):
                        if all(abs(left - existing) >= days + 14 for existing, length, side in cases
                               if side == '内部' and length == days):
                            cases.add((int(left), int(days), '内部'))
                        if sum(length == days and side == '内部' and period[0] <= DATES[existing].year <= period[1]
                               for existing, length, side in cases) >= 2:
                            break
        for side in ('首端', '尾端'):
            actual = gaps.loc[gaps.side.eq(side), 'days'].unique()
            for days in actual:
                for left in rng.permutation(np.flatnonzero(np.convolve(valid.astype(int), np.ones(days, dtype=int), 'valid') == days)):
                    usable = (valid[left + days:min(len(DATES), left + days + TRAIN_RADIUS)] if side == '首端'
                              else valid[max(0, left - TRAIN_RADIUS):left])
                    if usable.sum() >= 180 and all(abs(left - existing) >= days + 30 for existing, length, kind in cases
                                                    if kind == side and length == days):
                        cases.add((int(left), int(days), side))
                    if sum(length == days and kind == side for _, length, kind in cases) >= 2:
                        break
        for left, days, side in sorted(cases):
            yield city, left, left + days, side


def benchmark(panel, gaps):
    records = []
    for city, left, right, side in masking_cases(panel, gaps):
        info = panel[city]
        result = predict_block(info, left, right, side)
        if result is None:
            continue
        predictions, baseline = result
        truth = info['y'][left:right]
        assert bool(info['valid'][left:right].all())
        for name, predicted in predictions.items():
            assert len(predicted) == len(truth) and np.isfinite(predicted).all()
            errors = predicted - truth
            records.append(dict(city=city, start=DATES[left].date(), end=DATES[right - 1].date(),
                                days=right - left, side=side, band=band_name(right - left), model=name,
                                mae=np.abs(errors).mean(), nmae=np.abs(errors).mean() / baseline,
                                sae=np.abs(errors).sum(), sse=errors @ errors, truth_sum=np.abs(truth).sum(),
                                total_bias=errors.sum()))
    scores = pd.DataFrame(records)
    assert scores.groupby(['city', 'start', 'days', 'side']).model.nunique().eq(len(MODEL_NAMES)).all()
    return scores


def chart_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def summarize(gap_sizes, group):
    rows = []
    for label, subset in group:
        if subset.empty:
            continue
        means = subset.groupby('model').nmae.mean().reindex(MODEL_NAMES)
        rows.append([label, gap_sizes.get(label, '—'), len(subset) // len(MODEL_NAMES),
                     *[f'{value:.2%}' for value in means], means.idxmin()])
    return rows


def plot_raw_gaps(panel, gaps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    if font_path.is_file():
        font_manager.fontManager.addfont(font_path)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    fig = plt.figure(figsize=(12, 8.3), dpi=125, layout='constrained', facecolor='white')
    grids = fig.add_gridspec(3, 2, height_ratios=(4.8, .45, 2.9))
    gap_days = gaps.groupby('city').days.sum()
    cities = sorted(panel, key=lambda city: (-gap_days.get(city, 0), city))
    states = np.vstack([np.where(~panel[city]['active'], 2,
                                 np.where(np.isnan(panel[city]['y']), 1, 0)) for city in cities])
    colors = ['#e9f2ef', '#d98231', '#c6ccd5']
    ax = fig.add_subplot(grids[0, :])
    extent = (mdates.date2num(DATES[0]) - .5, mdates.date2num(DATES[-1]) + .5, len(cities) - .5, -.5)
    ax.imshow(states, aspect='auto', interpolation='nearest', extent=extent, cmap=ListedColormap(colors), vmin=0, vmax=2)
    ax.set_yticks(range(len(cities)), cities, fontsize=8)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.set_title('24 城原始客流记录覆盖情况', loc='left', pad=8, fontsize=13, fontweight='bold')
    ax = fig.add_subplot(grids[1, :])
    ax.set_axis_off()
    ax.legend(handles=[Patch(facecolor=color, label=label) for color, label in
                       zip(colors, ('有原始客流记录', '运营期缺失', '附件 3 所示未运营期'))],
              loc='center left', ncols=3, frameon=False, fontsize=10, borderaxespad=0)
    for n, city in enumerate(('长春', '武汉')):
        ax = fig.add_subplot(grids[2, n])
        gap = gaps[gaps.city.eq(city)].nlargest(1, 'days').iloc[0]
        start = pd.Timestamp(gap.start)
        end = pd.Timestamp(gap.end)
        left, right = start - timedelta(days=32), end + timedelta(days=32)
        region = (DATES >= left) & (DATES <= right)
        ax.axvspan(start - timedelta(hours=12), end + timedelta(hours=12), color=colors[1], alpha=.21, lw=0)
        ax.plot(DATES[region], panel[city]['y'][region], color='#176957', lw=1.6, marker='.', ms=3)
        ax.set_xlim(left, right)
        ax.set_ylim(bottom=0)
        ax.set_ylabel('万人次')
        ax.set_title(f'{city}最长缺口 · {gap.days} 天', loc='left', fontsize=12, fontweight='bold')
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.tick_params(axis='x', labelsize=8)
        ax.grid(axis='y', alpha=.22)
    for ax in fig.axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(OUT / 'q1_raw_gap_overview.png')
    plt.close(fig)


def write_report(panel, gaps, scores):
    internal = scores[scores.side.eq('内部')]
    g = gaps.assign(band=gaps.days.map(band_name))
    bands = [f'{lo}–{hi} 天' for lo, hi in BANDS]
    counts = g[g.side.eq('内部')].band.value_counts().to_dict()
    rows = summarize(counts, [(band, internal[internal.band.eq(band)]) for band in bands])
    rows += summarize(g.side.value_counts().to_dict(), [(side, scores[scores.side.eq(side)]) for side in ('首端', '尾端')])
    summary = internal.groupby('model').agg({'nmae':'mean', 'sae':'sum', 'sse':'sum', 'truth_sum':'sum', 'days':'sum'})
    totals = [[model, f'{values.nmae:.2%}', f'{values.sae / values.days:.2f}',
               f'{np.sqrt(values.sse / values.days):.2f}', f'{values.sae / values.truth_sum:.2%}']
              for model, values in summary.iterrows()]
    main = summary.nmae.idxmin()
    best_daily_mae = (summary.sae / summary.days).idxmin()
    actual_cities = gaps.groupby('city').agg(segments=('days','size'), days=('days','sum'), longest=('days','max'))
    city_rows = [[city, int(r.segments), int(r.days), int(r.longest)]
                 for city, r in actual_cities.sort_values('days', ascending=False).iterrows()]
    top_gaps = [[r.city, r.start, r.end, r.days, r.side] for r in gaps.nlargest(10, 'days').itertuples()]
    difficult = internal[internal.city.isin(['武汉', '长春']) & internal.days.ge(31)]
    city_scores = summarize({}, [(city, difficult[difficult.city.eq(city)]) for city in ('长春', '武汉')])
    years = DATES.year.to_numpy()
    periods = [('2019–2022', internal[pd.to_datetime(internal.start).dt.year.le(2022)]),
               ('2023–2026', internal[pd.to_datetime(internal.start).dt.year.ge(2023)])]
    periods_table = summarize({}, periods)
    day_shapes = []
    for info in panel.values():
        good = info['valid'] & (years >= 2023)
        weekday = info['y'][good & (WEEKDAY < 5)].mean()
        weekend = info['y'][good & (WEEKDAY >= 5)].mean()
        day_shapes.append(weekend / weekday)
    first, last = DATES[0].date(), DATES[-1].date()
    doubtful = sum(int(info['questionable'].sum()) for info in panel.values())
    lines = [
        '# 问题 1（1）四种客流插补模型对照', '',
        f'内部缺口回测中，按分段归一化 MAE 的总体均值，{main} 最低（{summary.at[main, "nmae"]:.2%}）。',
        f'与 M0 相差 {(summary.at["M0", "nmae"] - summary.at[main, "nmae"]) * 100:.2f} 个百分点。'
        f'按日汇总的 MAE 以 {best_daily_mae} 最低。下文按长度和缺口位置给出候选。', '',
        '## 原始缺口与星期结构', '',
        f'直接读取附件 1 与附件 3。{len(panel)} 城共覆盖 {first} 至 {last}。始运营月份按当月 1 日划界。'
        f'运营期客流空值共 {int(gaps.days.sum())} 日、{len(gaps)} 段，其中整行缺失 {int(gaps.missing_rows.sum())} 日。'
        f'另有 {doubtful} 条待核的零值或负值，保留原始记录并从训练与遮蔽真值排除。', '',
        f'2023 年起，各城周末日均客流与周一至周五日均客流之比的跨城中位数为 {np.median(day_shapes):.1%}，'
        f'城市范围为 {min(day_shapes):.1%}–{max(day_shapes):.1%}。该统计按自然星期划分。', '',
        '![24 城记录覆盖与长春、武汉最长缺口](q1_raw_gap_overview.png)', '',
        chart_table(['城市', '缺口段数', '缺失天数', '最长连续缺失（天）'], city_rows), '',
        chart_table(['城市', '起始', '结束', '天数', '位置'], top_gaps), '',
        '## 模型与遮蔽实验', '',
        '- M0 用缺口两侧最近可用观测作普通线性插值。首尾只有一侧，表中用最近值持平作为参照。',
        '- M1 用 Huber 损失拟合线性趋势、7 日和年内周期的傅里叶项，各取三阶。',
        '- M2 用 Huber 损失拟合三次 B 样条时间趋势和星期固定效应。趋势节点间距约 90 天，系数二阶差分惩罚为 8。',
        '- M3 用 Huber 损失拟合时间趋势平滑项、周期年内平滑项和星期固定效应。趋势沿用 M2，年内项采用 12 个周期三次 B 样条基及二阶差分惩罚 18。',
        '- 三个回归模型均使用缺口两侧至多各 730 天内的同城有效观测。首尾实验只保留对应一侧。M2 和 M3 在训练时间范围外固定趋势项边界值，星期和年内项继续变化。',
        '- 每次遮蔽连续真实观测，拟合时移除整段。内部每个长度组从实际缺口分布取代表长度，并纳入组下限。'
        '各城市按 2019–2022 和 2023–2026 分期抽取，各长度每期至多两段。首尾长度取实际缺口，再模拟只保留单侧历史。',
        '- 模型共同使用日历信息，未引入附件 2 月总量和缺口日可能不可得的天气、里程及站点数。参数在评估前固定。',
        '- 分段归一化 MAE 等于该段日均绝对误差除以同一训练窗口的客流中位数，再对各段等权平均，越小越好。普通 MAE、RMSE 单位为万人次。', '',
        '## 遮蔽结果', '',
        chart_table(['内部缺口模型', '分段归一化 MAE', 'MAE', 'RMSE', 'WAPE'], totals), '',
        chart_table(['场景', '实际缺口段数', '遮蔽段数', *MODEL_NAMES, '最低误差'], rows), '',
        '内部缺口的分期检验使用同一批结果按遮蔽起始年分组。', '',
        chart_table(['遮蔽起始年', '实际段数', '遮蔽段数', *MODEL_NAMES, '最低误差'], periods_table), '',
        '长春和武汉的内部长缺口压力测试只统计人工遮蔽 31 天及以上样本。', '',
        chart_table(['城市', '实际段数', '遮蔽段数', *MODEL_NAMES, '最低误差'], city_scores), '',
        '## 选型建议', '',
        '- 内部 1–3 天选 M0。内部 4–60 天以 M3 为候选。4–14 天组收益小，需结合该城市两侧波动和事件信息判断。',
        '- 61–90 天或单边缺口以 M2 和 M3 并列复核。M2 在各组略低，61–90 天两者差距不足 0.1 个百分点。',
        '- 2019–2022 年子样本总体以 M0 误差最低，2023–2026 年以 M3 最低。对跨客流水平跳变、停运或封控的实际缺口，先核实运营状态，再决定是否使用任何一组估计。', '',
        '## 解释边界', '',
        '遮蔽实验的目标是尽量恢复原本发生的客流。评分适用于有原始记录、可构造同类遮蔽区间的条件。'
        '真实缺口可能集中在停运、封控或采集中断期，误差不能直接外推到这些时段。', '',
        '异常事件下正常客流是反事实。需要事件日期、受影响范围及合理对照，估计假设事件未发生时的客流水平。'
        '本次四模型只比较实际观测重建，未估计反事实，也未将真实异常观测替换为正常水平。', '',
        '方法来源：[Huber（1964）](https://doi.org/10.1214/aoms/1177703732) · '
        '[SciPy B 样条](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.design_matrix.html) · '
        '[Wood 等的平滑模型](https://arxiv.org/abs/1511.03864)。', '',
    ]
    (OUT / 'q1_four_model_report.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    panel, gaps = load_panel()
    scores = benchmark(panel, gaps)
    OUT.mkdir(exist_ok=True)
    scores.to_csv(OUT / 'q1_four_model_mask_scores.csv', index=False, encoding='utf-8-sig')
    plot_raw_gaps(panel, gaps)
    write_report(panel, gaps, scores)
    print(f'{len(panel)} cities; {len(gaps)} actual gaps; {len(scores) // len(MODEL_NAMES)} masked blocks')


if __name__ == '__main__':
    main()
