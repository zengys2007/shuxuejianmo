let calendar;

function medianOf(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function holidayFactors(raw, allowed, left, right, side) {
  const size = right-left;
  const factors = Array(size).fill(1);
  if (!calendar.phase.slice(left,right).some(v => v !== 99)) return factors;
  const profiles = Array.from({length:36}, () => []);
  for (const center of calendar.centers) {
    if (center-14 < right && center+21 >= left) continue;
    for (let offset=-14; offset<=21; offset++) {
      const day = center+offset;
      if (!allowed(day)) continue;
      const controls = [];
      for (let weeks=-8; weeks<=8; weeks++) {
        const near=day+7*weeks;
        if (weeks && allowed(near) && calendar.phase[near]===99) controls.push(raw[near]);
      }
      if (controls.length<3) continue;
      const usual=medianOf(controls);
      if (usual>0) profiles[offset+14].push(raw[day]/usual);
    }
  }
  for (let j=0;j<size;j++) {
    const phase=calendar.phase[left+j];
    if (phase===99 || profiles[phase+14].length<2) continue;
    let weight=1;
    if (left>0 && side!=='首端' && calendar.phase[left-1]!==99) weight=Math.min(weight,(j+1)/7);
    if (right<raw.length && side!=='尾端' && calendar.phase[right]!==99) weight=Math.min(weight,(size-j)/7);
    factors[j]+=weight*(medianOf(profiles[phase+14])-1);
  }
  return factors;
}

function refit({city, start, days, side, raw, questionable, first}) {
  const right=start+days;
  if (!Number.isInteger(start) || !Number.isInteger(days) || days<1 || days>90 ||
      start<0 || right>raw.length) throw Error('请选择数据范围内连续的 1 至 90 天。');
  const exclude=new Set(questionable);
  const valid=i=>i>=first && i<raw.length && Number.isFinite(raw[i]) && !exclude.has(i);
  for(let i=start;i<right;i++) {
    if(!valid(i)) throw Error(calendar.dates[i]+' 缺少可评分的有效客流，请缩短区间或更换起点。');
  }
  const allowed=i=>valid(i) && (i<start ? side!=='首端' : i>=right && side!=='尾端');
  const low=side==='首端'?start:Math.max(0,start-calendar.radius);
  const high=side==='尾端'?right:Math.min(raw.length,right+calendar.radius);
  const indices=Array.from({length:high-low},(_,j)=>low+j);
  const trainDays=indices.filter(allowed);
  const before=trainDays.filter(i=>i<start).at(-1);
  const after=trainDays.find(i=>i>=right);
  if ((side!=='首端' && before===undefined) || (side!=='尾端' && after===undefined)) {
    throw Error('所选位置缺少可用的边界观测。请更换起点，或选择只有一侧观测的实验。');
  }
  if (trainDays.length<90) throw Error('可用训练观测不足 90 天，请更换区间或位置。');
  const a=before??after, b=after??before;
  const blend=(i,x,y)=>a===b?x:x+(i-a)/(b-a)*(y-x);
  const missing=indices.slice(start-low,right-low);
  const predictions={M0:[missing.map(i=>blend(i,raw[a],raw[b]))]};
  const y=trainDays.map(i=>raw[i]);
  for(const model of ['M1','M2','M3']) {
    const level=maskRegression(model,indices,trainDays,y,calendar).map(v=>Math.max(0,v));
    const original=Array.from(level.slice(start-low,right-low));
    const da=Math.log1p(raw[a])-Math.log1p(level[a-low]);
    const db=Math.log1p(raw[b])-Math.log1p(level[b-low]);
    const calibrated=original.map((v,j)=>Math.max(0,Math.expm1(Math.log1p(v)+blend(start+j,da,db))));
    if (!calibrated.every(Number.isFinite)) throw Error('数值拟合失败，请调整实验区间。');
    predictions[model]=[original,calibrated];
  }
  const band=[[1,3],[4,14],[15,30],[31,60],[61,90]].find(([,hi])=>days<=hi);
  return {city,start,days,side,group:side==='内部'?band.join('–')+' 天':side,
    scale:Math.max(medianOf(y),1e-6),spring:holidayFactors(raw,allowed,start,right,side),predictions};
}

self.onmessage=({data})=>{
  if (data.calendar) {calendar=data.calendar;return}
  try {self.postMessage({id:data.id,sample:refit(data.request)})}
  catch (error) {self.postMessage({id:data.id,error:error.message})}
};
