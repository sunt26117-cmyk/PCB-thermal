// References follow the signal-port labels. A return current flows from ref_end to ref_start.
export function references(row, fallback) {
  const start = row.reference || fallback;
  return { start, end: row.end_reference || start };
}

// Restrict suggestions to verified copper. Preserve the inspector's ranking
// and exact net IDs, including distinct returns such as GND and PGND.
export function referenceOptions(board, setup) {
  const paths = [...setup.sources, ...setup.receivers];
  const signals = new Set(paths.flatMap(row => [row.name, row.series?.other_net]));
  const names = new Set([...(board?.suggestions?.reference ?? []).map(item => item.net),
    setup.reference, ...paths.flatMap(row => [row.reference, row.end_reference])]);
  const nets = new Map(board?.nets.map(n => [n.name, n]));
  return [...names].filter(name => name && !signals.has(name) && nets.has(name)).map(name => nets.get(name));
}

// A hint only. Never substitute the second-nearest pad to close a loop.
export function referenceHint(signal, reference) {
  if (!signal) return null;
  const part = pin => pin.id.slice(0, Math.max(0, pin.id.lastIndexOf('_')));
  const ref = part(signal);
  let best = null;
  for (const pin of reference?.pins ?? []) {
    const samePart = !!ref && part(pin) === ref;
    const distance = Math.hypot(pin.x - signal.x, pin.y - signal.y);
    if (!Number.isFinite(distance)) continue;
    if (!best || (samePart && !best.samePart) || (samePart === best.samePart && distance < best.distance))
      best = { pin, samePart, distance };
  }
  return best;
}

const record = value => value && typeof value === 'object' && !Array.isArray(value);
const string = value => typeof value === 'string' && value.length <= 1024;
const editable = value => string(value) || Number.isFinite(value);
export function checkRouteDraft(row) {
  if ([row.reference, row.end_reference].some(v => v !== undefined && !string(v)))
    throw Error('端口参考网名称无效');
  const h = row.harness;
  if (h === undefined) return;
  if (!record(h) || Object.entries(h).some(([side, points]) => !['start', 'end'].includes(side) ||
      !Array.isArray(points) || points.length > 16 || points.some(p => !Array.isArray(p) || p.length !== 2 || !p.every(editable))))
    throw Error('线束的每端最多 16 个 X、Y 坐标点');
}

export function readRoute(row) {
  const route = {};
  for (const k of ['reference', 'end_reference']) if (row[k]) route[k] = row[k];
  for (const [side, points] of Object.entries(row.harness ?? {})) {
    if (!points.length) continue;
    route.harness ??= {};
    route.harness[side] = points.map(pair => pair.map(raw => {
      const value = Number(raw);
      if (!String(raw).trim() || !Number.isFinite(value) || Math.abs(value) > 1000)
        throw Error(row.name + ' · 线束坐标须为 −1000 至 1000 mm 的数值');
      return value;
    }));
  }
  return route;
}

export function checkLinkDraft(link) {
  if (link === undefined) return;
  if (!record(link) || !['net', 'other_net', 'pad', 'other_pad'].every(k => string(link[k])) ||
      !editable(link.resistance_mOhm)) throw Error('参考网跨接的网络、焊盘或电阻记录不完整');
}

export function readReferenceLink(s, refs) {
  const spans = refs.filter(r => r.start !== r.end);
  const link = s.reference_link;
  if (!spans.length && !link) return;
  if (!spans.length) throw Error('没有回路跨越两个参考网，请移除未使用的参考网跨接');
  if (!link) throw Error('跨参考网回路需要指定实际的单点跨接焊盘和电阻');
  if (!link.net || !link.other_net || link.net === link.other_net || !link.pad || !link.other_pad)
    throw Error('请为单点跨接选择两个独立参考网及各自的焊盘');
  const joined = new Set([link.net, link.other_net]);
  if (spans.some(r => !joined.has(r.start) || !joined.has(r.end)))
    throw Error('每条跨参考网回路的两端须匹配同一处实际单点跨接');
  const resistance = Number(link.resistance_mOhm);
  if (!String(link.resistance_mOhm).trim() || !Number.isFinite(resistance) || resistance < 0 || resistance > 1e6)
    throw Error('跨接电阻须为 0 至 1000000 mΩ 的数值');
  return { ...link, resistance_mOhm: resistance };
}
