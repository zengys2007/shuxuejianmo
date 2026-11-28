// Browser implementation of q1_imputation_benchmark.design and huber_fit.
function maskRegression(model, indices, trainDays, y, calendar) {
  const low = Math.min(...trainDays), high = Math.max(...trainDays);
  const mean = trainDays.reduce((sum, day) => sum + day, 0) / trainDays.length;
  const spans = Math.max(2, Math.ceil((high - low) / 90));
  const trendSize = spans + 3, trendEnd = 7 + trendSize;
  const size = model === 'M1' ? 14 : trendEnd + (model === 'M3' ? 12 : 0);
  const knots = [low, low, low];
  for (let i = 0; i <= spans; i++) knots.push(low + (high - low) * i / spans);
  knots.push(high, high, high);

  function design(day) {
    if (model === 'M1') return [1, (day - mean) / 365.25, ...calendar.fourier[day]];
    const row = new Float64Array(size);
    row[0] = 1;
    const weekday = calendar.weekday[day];
    if (weekday !== 0) row[weekday] = 1;
    const x = Math.max(low, Math.min(day, high));
    if (x === high) {
      row[trendEnd - 1] = 1;
    } else {
      // Cox–de Boor recursion on the clamped cubic knot vector.
      const basis = new Float64Array(knots.length - 1);
      for (let i = 0; i < basis.length; i++) {
        if (x >= knots[i] && x < knots[i + 1]) basis[i] = 1;
      }
      for (let degree = 1; degree <= 3; degree++) {
        for (let i = 0; i < basis.length - degree; i++) {
          const left = knots[i + degree] - knots[i];
          const right = knots[i + degree + 1] - knots[i + 1];
          basis[i] = (left ? (x - knots[i]) * basis[i] / left : 0) +
            (right ? (knots[i + degree + 1] - x) * basis[i + 1] / right : 0);
        }
      }
      row.set(basis.subarray(0, trendSize), 7);
    }
    if (model === 'M3') row.set(calendar.annualSpline[day], trendEnd);
    return row;
  }

  function median(values) {
    const sorted = Float64Array.from(values).sort();
    const mid = sorted.length >> 1;
    return (sorted[mid] + sorted[(sorted.length - 1) >> 1]) / 2;
  }
  const level = Math.max(median(Array.from(y, Math.abs)), 1e-6);
  const scaled = Float64Array.from(y, value => value / level);
  const penalty = new Float64Array(size * size);
  for (let i = 0; i < size; i++) penalty[i * size + i] = 1e-5;
  function secondDifference(offset, count, strength, circular) {
    for (let i = 0; i < (circular ? count : count - 2); i++) {
      const ix = [offset + i, offset + (i + 1) % count, offset + (i + 2) % count];
      const diff = [1, -2, 1];
      for (let j = 0; j < 3; j++) {
        for (let k = 0; k < 3; k++) penalty[ix[j] * size + ix[k]] += strength * diff[j] * diff[k];
      }
    }
  }
  if (model !== 'M1') secondDifference(7, trendSize, 8, false);
  if (model === 'M3') secondDifference(trendEnd, 12, 18, true);

  const rows = Array.from(trainDays, day => {
    const values = design(day), nz = [];
    for (let j = 0; j < size; j++) if (values[j] !== 0) nz.push(j);
    return { values, nz };
  });
  function solve(weights) {
    const a = penalty.slice(), b = new Float64Array(size);
    for (let t = 0; t < rows.length; t++) {
      const {values, nz} = rows[t];
      for (let j = 0; j < nz.length; j++) {
        const col = nz[j], factor = values[col] * weights[t];
        b[col] += factor * scaled[t];
        for (let k = 0; k <= j; k++) a[col * size + nz[k]] += factor * values[nz[k]];
      }
    }
    // Cholesky decomposition of the positive-definite penalized normal matrix.
    for (let i = 0; i < size; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = a[i * size + j];
        for (let k = 0; k < j; k++) sum -= a[i * size + k] * a[j * size + k];
        a[i * size + j] = i === j ? Math.sqrt(sum) : sum / a[j * size + j];
      }
      for (let j = 0; j < i; j++) b[i] -= a[i * size + j] * b[j];
      b[i] /= a[i * size + i];
    }
    for (let i = size - 1; i >= 0; i--) {
      for (let j = i + 1; j < size; j++) b[i] -= a[j * size + i] * b[j];
      b[i] /= a[i * size + i];
    }
    return b;
  }
  function residuals(coef) {
    return Float64Array.from(rows, ({values, nz}, i) => {
      let error = scaled[i];
      for (const j of nz) error -= values[j] * coef[j];
      return error;
    });
  }
  const weights = new Float64Array(rows.length).fill(1);
  let coef = solve(weights);
  const initial = residuals(coef), center = median(initial);
  const cutoff = 1.345 * Math.max(1.4826 * median(initial.map(e => Math.abs(e - center))), .01);
  for (let iter = 0; iter < 30; iter++) {
    const errors = residuals(coef);
    for (let t = 0; t < rows.length; t++) weights[t] = cutoff / Math.max(cutoff, Math.abs(errors[t]));
    const next = solve(weights);
    const delta = Math.max(...next.map((v,i) => Math.abs(v - coef[i])));
    coef = next;
    if (delta < 1e-6) break;
  }
  return Float64Array.from(indices, day => {
    const row = design(day);
    let pred = 0;
    for (let j = 0; j < size; j++) pred += row[j] * coef[j];
    return Math.max(0, pred * level);
  });
}
