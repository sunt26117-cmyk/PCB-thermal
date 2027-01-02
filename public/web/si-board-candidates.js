// Geometry and pin evidence only. No port direction inferred from net names.
import { node, button } from './signal-integrity-screen.js';
import { references, referenceOptions } from './si-board-routing.js';

export function shortlist(board, setup, source) {
  const paths = [...setup.sources, ...setup.receivers];
  const excluded = new Set([source, ...paths.flatMap(r => [r.name, r.series?.other_net]),
    ...referenceOptions(board, setup).map(n => n.name)]);
  const names = new Set();
  const nets = new Map(board.nets.map(n => [n.name, n]));
  for (const name of [...(board.suggestions?.victims ?? []).map(v => v.net), ...nets.keys()]) {
    if (names.size === 24) break;
    if (!excluded.has(name) && nets.get(name)?.pins.length >= 2) names.add(name);
  }
  return [...names];
}

function closest(signal, ref, fixed) {
  const part = id => id.includes('_') ? id.slice(0, id.lastIndexOf('_')) : '';
  const options = ref.pins.filter(p => p.layer === signal.layer && (!fixed || p.id === fixed))
    .map(pin => ({ pin, same: !!part(signal.id) && part(signal.id) === part(pin.id),
      mm: Math.hypot(pin.x-signal.x, pin.y-signal.y) }))
    .filter(r => Number.isFinite(r.mm) && r.mm > 0)
    .sort((a, b) => Number(b.same)-Number(a.same) || a.mm-b.mm);
  const [best, next] = options;
  if (!best || (next && best.same === next.same && next.mm-best.mm < .01)) return;
  return best;
}

export function portPairs(row, signal, ref, layers) {
  if (!signal || !ref || row.series || row.harness || signal.pins.length > 24 ||
      ref.pins.length > 1024 || Object.values(row.port).every(Boolean)) return [];
  const pins = signal.pins.filter(p => p.layer === 0 || p.layer === layers-1);
  const links = [];
  for (const side of ['start', 'end']) {
    const choices = [];
    for (const pin of pins) {
      if (row.port[side] && row.port[side] !== pin.id) continue;
      const match = closest(pin, ref, row.port['ref_' + side]);
      if (match) choices.push({ pin, match });
    }
    links.push(choices);
  }
  const pairs = [];
  for (const a of links[0]) for (const b of links[1]) {
    if (a.pin.id === b.pin.id || a.match.pin.id === b.match.pin.id) continue;
    const port = { start: a.pin.id, end: b.pin.id, ref_start: a.match.pin.id, ref_end: b.match.pin.id };
    pairs.push({ port, a, b, length: Math.hypot(a.pin.x-b.pin.x, a.pin.y-b.pin.y) });
  }
  // Keep both directions adjacent; neither is preselected.
  return pairs.sort((u, v) => v.length-u.length).slice(0, 48);
}

export function portAdvice(board, row, fallback, apply) {
  const box = node('details', null, 'si-chain si-port-advice');
  const refs = references(row, fallback);
  const signal = board?.nets.find(n => n.name === row.name);
  const ref = board?.nets.find(n => n.name === refs.start);
  const pairs = ref && refs.start === refs.end ? portPairs(row, signal, ref, board.layers.length) : [];
  box.append(node('summary', '端口配对候选 · ' + pairs.length));
  if (!pairs.length) {
    box.append(node('p', !ref ? '先明确选择参考网。' :
      '端口已填、端点不明确、参考脚冲突或路径复杂，请保留手选。', 'si-help'));
    return box;
  }
  const select = node('select');
  select.style.maxWidth = '100%';
  select.setAttribute('aria-label', row.name + ' 端口配对方向');
  select.append(new Option('请明确选择入口 → 出口', ''));
  for (const [i, { port }] of pairs.entries()) {
    select.append(new Option(port.start + ' → ' + port.end + ' · 参考 ' + port.ref_start + ' / ' + port.ref_end, i));
  }
  const reason = node('p', '按信号脚间距展示最多 48 组。仅补空位，不推断驱动方向。', 'si-help');
  const describe = ({ pin, match }) => pin.id + ' ↔ ' + match.pin.id + ' · L' + (pin.layer+1) +
    (match.same ? ' 同位号' : ' 同层') + ' ' + match.mm.toFixed(2) + ' mm';
  const use = button('确认方向并补齐空位', () => {
    if (select.value !== '') apply(pairs[Number(select.value)].port);
  });
  use.disabled = true;
  select.onchange = () => {
    use.disabled = select.value === '';
    const choice = pairs[select.value];
    reason.textContent = choice ? ref.name + ' · ' + describe(choice.a) + ' / ' + describe(choice.b) +
      '。请核对真实接触与回流。' : '请选择方向。';
  };
  box.append(select, reason, use);
  return box;
}

export function candidateList(report, target, choose) {
  const box = node('div', null, 'si-candidate-list');
  box.append(node('p', report.aggressor + ' · 仅几何候选，未计算干扰。优先检查筛查候选，再按板图顺序补至 24 网，按铜距、相邻投影排序。' +
    (report.stack_known ? '' : '层间距未知，跨层只列投影。'), 'si-help'));
  if (!report.rows.length) box.append(node('p', '没有足够几何证据，请手选。', 'si-help'));
  for (const row of report.rows) {
    const { side, face, nearest } = row;
    const reasons = [];
    if (side) reasons.push('L' + (side.layer+1) + ' 同层 ' + side.gap_mm.toFixed(3) + ' mm');
    if (face) reasons.push('L' + (face.a_layer+1) + '/L' + (face.b_layer+1) + ' 投影 ' + face.overlap_mm2.toFixed(3) + ' mm²');
    if (nearest && nearest.a_layer !== nearest.b_layer) reasons.push('跨层最近 ' + nearest.gap_mm.toFixed(3) + ' mm');
    const use = button('选用 ' + row.net, () => choose(row.net));
    use.dataset.victim = row.net;
    use.disabled = !!target.name || !!target.series || !!target.component || !!target.ladder?.length ||
      Object.values(target.port).some(Boolean);
    const line = node('div', null, 'si-control-group');
    line.append(use, node('small', reasons.join(' · '), 'si-help'));
    box.append(line);
  }
  if (target.name) box.append(node('p', '当前受扰网已有设置，请先新增空白受扰回路。', 'si-help'));
  if (report.missing.length) box.append(node('p', report.missing.join('；'), 'si-help'));
  return box;
}
