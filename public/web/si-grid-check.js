import { button, node } from './signal-integrity-screen.js';
import { frequencyLabels, reading as n } from './si-display.js';
import { geometryNotes, table } from './si-peec-results.js';

function values(raw) {
  const parts = raw.split(/[,，]/).map(p => p.trim());
  if (parts.length > 3 || parts.some(p => !/^(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(p) ||
    !Number.isFinite(+p) || (!+p && /[1-9]/.test(p.split(/e/i)[0]))))
    throw Error('请输入最多 3 个非负数，以逗号分隔，不可留空。');
  return parts.map(Number);
}

export function gridRequest(config, pitches, mhz, sub) {
  const { sources, receivers, reference, peec } = config;
  if (!config.confirmed || !['preview', 'distributed'].includes(peec?.mode) ||
      sources.length !== 1 || receivers.length !== 1 || config.reference_link || peec.branches.length ||
      [...sources, ...receivers].some(r => r.harness || r.series || r.component || r.extra_component ||
        r.ladder?.length || (r.reference || reference) !== reference || (r.end_reference || reference) !== reference))
    throw Error('需确认一对共用同一参考网的裸路径，不能含跨接、线束或外接器件。');
  const pitches_mm = values(pitches);
  if (pitches_mm.length < 2 || pitches_mm.some((p, i) => pitches_mm.slice(0, i).some(q => Math.abs(p-q) <= 1e-9)) ||
      pitches_mm.some(p => p < .05 || p > 1.5) || ![5, 7].includes(sub))
    throw Error('请给出 2 至 3 个不同的网格间距（0.05 至 1.5 mm），子采样选 5 或 7。');
  const hz = values(mhz).map(f => f * 1e6);
  if (hz.some((f, i) => (f > 0 && f < 1000) || f > 5e8 || (i && f <= hz[i-1])) ||
      (peec.mode === 'distributed' && !hz.some(f => f > 0)))
    throw Error('请给出 1 至 3 个递增频点，允许 0 和 0.001 至 500 MHz，分布电容至少含一个交流频点。');
  return { ...config, action: 'peec_convergence', convergence: { pitches_mm, hz, sub } };
}

function report(data, request) {
  const { samples, comparisons, thresholds: t, status } = data;
  const title = { agreement: '所取样本一致', disagreement: '样本差异超标', incomplete: '验证不完整' }[status];
  if (!title || data.mode !== request.peec.mode || data.action !== 'peec_convergence' || samples.length !== request.convergence.pitches_mm.length)
    throw Error('网格验证未返回完整诊断。');
  const root = node('details', null, 'si-chain');
  root.open = true;
  const summary = node('summary', title + ' · ' + new Date().toLocaleTimeString());
  if (status === 'disagreement') summary.classList.add('si-grid-exceeded');
  const route = r => r.name + ' ' + r.port.start + ' → ' + r.port.end + '（回程 ' + r.port.ref_end + ' → ' + r.port.ref_start + '）';
  const hz = request.convergence.hz;
  const labels = frequencyLabels(hz);
  const freq = f => labels[hz.indexOf(f)] ?? f + ' Hz';
  root.title = hz.join(' / ') + ' Hz';
  root.append(summary, node('p', (data.mode === 'distributed' ? '含相邻层分布电容' : '未计分布电容') +
    ' · 参考 ' + data.reference + ' · ' + labels.join(' / ') + ' · 子采样 ' + request.convergence.sub +
    ' · ' + route(request.sources[0]) + ' → ' + route(request.receivers[0]), 'si-help'));
  const goals = node('p', '工程目标 · 复 Z 差 ' + n(t.z_pct) + '%，近零绝对差 ' + n(t.z_abs_mOhm) +
    ' mΩ，各层复截面差 ≤ ' + n(t.cut_pp) + ' pp（以 1 A 归一）。相对差按两档中较大的 |Z| 归一。', 'si-help');
  root.append(goals, node('p', '截面取施扰回路参考脚连线在主轴的投影中点，遇节点则各档统一微移。按真实跨界支路计有向电流。', 'si-help'));
  for (const text of data.warnings) root.append(node('p', text, 'si-notice'));
  if (comparisons.length) {
    const body = table(root, ['档位', '频率', '|ΔZ|\nmΩ', 'ΔZ\n%', 'Δφ\n°', '截面差\npp', '结果'], comparisons.map(c => [
      (c.a+1) + '↔' + (c.b+1), freq(c.frequency_Hz), n(c.z_abs_mOhm), n(c.z_relative_pct), n(c.phase_delta_deg),
      c.cut_comparable ? n(c.max_cut_pp) : c.observed_cut_pp == null ? '不可比' : n(c.observed_cut_pp) + '*',
      [!c.z_ok && 'Z 超标', c.cut_ok === false && '截面超标',
        !c.cut_comparable && (c.observed_cut_pp > t.cut_pp ? '截面观测超限*' : '截面不可比')].filter(Boolean).join(' · ') || '一致']));
    if (comparisons.some(c => !c.cut_comparable && c.observed_cut_pp != null))
      root.append(node('p', '* 同截面观测值。原点、子采样或拓扑不一致，未用于一致性判定。', 'si-help'));
    const detail = node('details', null, 'si-chain');
    detail.append(node('summary', '逐层截面差 · 后档减前档（pp）'));
    const rows = [];
    const reasons = new Map();
    comparisons.forEach((c, i) => {
      const cells = body.rows[i].cells;
      cells[1].title = c.frequency_Hz + ' Hz';
      if (!c.z_ok) {
        for (const k of [1, 2, 6]) cells[k].classList.add('si-grid-exceeded');
        if (c.z_relative_pct != null) cells[3].classList.add('si-grid-exceeded');
      }
      if (c.cut_ok === false || (!c.cut_comparable && c.observed_cut_pp > t.cut_pp))
        for (const k of [1, 5, 6]) cells[k].classList.add('si-grid-exceeded');
      const pair = (c.a+1) + '↔' + (c.b+1);
      if (c.reason) {
        if (!reasons.has(c.reason)) reasons.set(c.reason, new Set());
        reasons.get(c.reason).add(pair);
      }
      for (const layer of c.layer_deltas)
        rows.push([pair, freq(c.frequency_Hz), 'L' + (layer.index+1), n(layer.re_pp), n(layer.im_pp),
          c.cut_comparable ? '可比' : '仅观察']);
    });
    for (const [reason, pairs] of reasons)
      root.append(node('p', [...pairs].join('、') + ' · ' + reason, 'si-help'));
    if (rows.length) {
      table(detail, ['档位', '频率', '层', 'ΔRe\npp', 'ΔIm\npp', '用途'], rows);
      root.append(detail);
    }
  }
  for (const [i, s] of samples.entries()) {
    const box = node('details', null, 'si-chain');
    const result = { ok: '已计算', failed: '失败', duplicate: '重复网格' }[s.status] ?? '未知';
    box.open = s.status !== 'ok';
    box.append(node('summary', '档 ' + (i+1) + ' · ' + result + ' · 请求 ' + s.requested_mesh_mm +
      ' / 实际 ' + (s.mesh_mm ?? '—') + ' mm · 子采样 ' + (s.geometry_subsamples ?? '—') +
      ' · 节点 ' + (s.nodes ?? '—') + (s.elapsed_s == null ? '' : ' · ' + n(s.elapsed_s) + ' s')),
      node('p', '原点 mm (' + (s.origin_mm?.join(', ') ?? '—') + ') · ' + (s.nx ?? '—') + ' × ' + (s.ny ?? '—') +
        ' · 浮置碎片 ' + (s.fragments ?? '—'), 'si-help'));
    if (Number.isFinite(s.port_shift_mm))
      box.append(node('p', '接点中心最大偏移 ' + n(s.port_shift_mm) + ' mm', 'si-help'));
    if (s.topology_note) box.append(node('p', s.topology_note, 'si-help'));
    for (const text of geometryNotes({ ...s, mode: data.mode })) box.append(node('p', text, 'si-help'));
    if (s.reason) box.append(node('p', s.reason, 'si-notice'));
    table(box, ['频率', 'Re Z\nmΩ', 'Im Z\nmΩ', '|Z|\nmΩ', '相位\n°', 'KCL 差\nA'], s.frames.map(f =>
      [freq(f.frequency_Hz), n(f.re_mOhm, 6), n(f.im_mOhm, 6), n(f.magnitude_mOhm, 6), n(f.phase_deg), n(f.kcl_error_A)]));
    for (const f of s.frames) {
      const c = f.cut;
      if (!c) {
        box.append(node('p', freq(f.frequency_Hz) + ' · 截面不可比 · ' + (f.cut_reason || '无有效截面'), 'si-help'));
        continue;
      }
      const line = node('p', freq(f.frequency_Hz) + ' · ' + c.axis + ' = ' + n(c.at_mm, 8) + ' mm · 方向 ' + c.direction +
        ' · 截面守恒差 ' + n(c.error_A) + ' A', 'si-help');
      line.title = f.frequency_Hz + ' Hz · ' + c.at_mm + ' mm';
      box.append(line);
      const rows = f.layers.map(l => ['L' + (l.index+1) + ' ' + l.name, n(l.cut_real_A, 6), n(l.cut_imag_A, 6)]);
      if (Number.isFinite(c.branch_real_A)) rows.push(['过孔等支路净电流', n(c.branch_real_A, 6), n(c.branch_imag_A, 6)]);
      if (Number.isFinite(c.displacement_real_A)) rows.push(['位移净电流', n(c.displacement_real_A, 6), n(c.displacement_imag_A, 6)]);
      table(box, ['有向截面', 'Re I (A)', 'Im I (A)'], rows);
    }
    root.append(box);
  }
  return root;
}

export function createGridCheck(run, prepare) {
  const host = node('details', null, 'si-chain si-grid-check');
  const heading = node('summary', 'PEEC 网格收敛验证');
  const help = node('p', '仅 1×1 共参考裸路径。独立按 1 A 逐档验证，间距 0.05–1.5 mm，频率递增（0 或 0.001–500 MHz），逗号分隔。沿用已确认的端口和叠层，下方频点及间距仅用于验证，不改变波形。', 'si-help');
  const inputs = node('div', null, 'si-fields');
  const message = node('p', '', 'si-notice');
  message.setAttribute('role', 'status');
  const history = node('div');
  const start = button('验证所选网格', submit);
  start.id = 'si-grid-run';
  const add = (name, label, el = node('input')) => {
    const field = node('label', null, 'si-field');
    field.append(node('span', label), el);
    inputs.append(field);
    el.id = 'si-grid-' + name;
    el.oninput = expire;
    el.onkeydown = event => { if (event.key === 'Enter') event.preventDefault(); };
    return el;
  };
  const pitches = add('pitches', '间距 mm · 2–3 档');
  const mhz = add('mhz', '频率 MHz · 1–3 点');
  pitches.maxLength = mhz.maxLength = 100;
  const sub = add('sub', '各档子采样', node('select'));
  sub.append(new Option('5'), new Option('7'));
  inputs.append(start);
  host.append(heading, help, inputs, message, history);
  let version = 0, last = null;
  function expire() {
    version++;
    message.textContent = '';
    for (const item of history.children) {
      if (item.tagName !== 'DETAILS' || item.dataset.stale) continue;
      item.dataset.stale = 'true';
      item.firstChild.prepend('已过期 · ');
    }
  }
  function reset() {
    expire();
    last = null;
    history.replaceChildren();
    host.open = false;
    pitches.value = '0.45,0.43,0.36';
    mhz.value = '20,140';
    sub.value = '7';
  }
  function failed(text) {
    message.textContent = '网格验证 · ' + text + (history.children.length ? '（下方保留先前记录）' : '');
    message.dataset.tone = 'warn';
  }
  function submit() {
    try {
      const config = prepare();
      if (!config) return;
      const request = gridRequest(config, pitches.value, mhz.value, Number(sub.value));
      const token = version;
      message.textContent = '正在逐档验证…';
      message.dataset.tone = '';
      run(request, data => {
        if (version !== token) return false;
        const item = report(data, request);
        message.textContent = '';
        const partial = data.status === 'incomplete' || data.samples.some(s => s.status !== 'ok') ||
          data.comparisons.some(c => !c.cut_comparable);
        if (partial && last) {
          last.open = false;
          history.replaceChildren(item, node('p', '上次完整验证', 'si-help'), last);
        } else {
          history.replaceChildren(item);
          if (!partial) last = item;
        }
        if (host.open && item.getClientRects().length)
          item.firstChild.scrollIntoView({ block: 'nearest' });
        return false; // Do not replace the transient or its saved summary.
      });
    } catch (error) { failed(error.message); }
  }
  reset();
  return { host, reset, expire, failed, update(mode) {
    help.hidden = inputs.hidden = !['preview', 'distributed'].includes(mode);
    host.hidden = inputs.hidden && !history.children.length;
  } };
}
