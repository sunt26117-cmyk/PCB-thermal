// An independent circuit check for one extracted board receiver. Never copy
// untrusted Gerber names, annotations or user commands into a SPICE program.
function number(value) {
  if (!Number.isFinite(value)) throw Error('板图计算结果缺少有效数值，无法导出网表');
  return value;
}
const sec = ns => number(ns * 1e-9).toExponential(14);
const mod = (x, period) => x % period < 0 ? x % period + period : x % period;

function pulse(amplitude, delay, rise, fall, width, period) {
  // The UI measures duty from start of rise to start of fall. A zero
  // plateau invokes simulator-specific defaults, so never silently emit one.
  if (!(width > rise && width + fall <= period * (1 + 1e-14))) {
    throw Error('ngspice 导出要求 PWM 有正的平顶时间，请检查占空比与边沿');
  }
  return 'PULSE(0 ' + number(amplitude) + ' ' +
    [delay, rise, fall, width - rise, period].map(sec).join(' ') + ')';
}

function measurements(lines, node, start, end, sample) {
  const range = ' FROM=' + sec(start) + ' TO=' + sec(end);
  for (const op of ['max', 'min']) {
    lines.push('.meas tran ' + node + '_' + op + ' ' + op + ' v(' + node + ')' + range);
  }
  lines.push(".meas tran " + node + "_peak_mv PARAM='1000*max(abs(" +
    node + "_max),abs(" + node + "_min))'");
  lines.push('.meas tran ' + node + '_sample_v FIND v(' + node + ') AT=' + sec(start + sample));
}

// All timing arguments are in ns until written, capacitances in pF, Rt in
// milliohms. Use only the saved extraction and waveform, never live form data.
export function boardSpiceDeck(result, receiverIndex) {
  if (result.peec?.applied) throw Error('集中参数网表不支持多频 PEEC 转移阻抗。');
  if (result.known_terms_only || result.omitted?.length) throw Error('缺少耦合项，不能导出完整电路');
  const cfg = result.provenance.conditions;
  const rx = cfg.receivers[receiverIndex];
  const row = result.matrix[receiverIndex];
  const wave = result.waveform;
  const target = wave.receivers[receiverIndex];
  if (!rx || !target || row?.length !== cfg.sources.length || target.name !== rx.name) {
    throw Error('端口与结果不匹配，请重新计算');
  }
  const T = number(wave.period_ns);
  const base = result.baseline?.receivers[receiverIndex];
  const slow = Math.max(number(target.tau_ns), base ? number(base.tau_ns) : 0);
  // Let every delayed source start and then decay for at least 20 time
  // constants. Only measure the last complete joint period.
  const start = (1 + Math.ceil(20 * slow / T)) * T;
  const end = start + T;
  const edge = Math.min(...cfg.sources.flatMap(s =>
    [s.rise_ns, s.fall_ns, s.current_rise_ns, s.current_fall_ns].map(number)));
  const step = Math.min(edge / 20, T / 2000);
  if (!(step > 0 && end / step <= 1500000)) {
    throw Error('网表仿真预计超过 150 万步，请先缩短周期或减小 RC 时间常数');
  }

  const lines = ['PCB Thermal - Gerber SI - receiver ' + (receiverIndex + 1),
    '* ngspice -b file.cir   /   receiver and source numbers follow the exported JSON',
    '* Prescribed PWM, signed shared return and mutual EMF, lumped RC. No field re-extraction.',
    '* out = receiver, raw = shorted series R with external shunt C removed (if present).',
    '* Measure only the last joint period. Peaks in mV, samples in V.',
    '.options method=gear maxord=2 reltol=1e-6 vntol=1e-12 abstol=1e-15 numdgt=10'];
  const rf = rx.series ? number(rx.series.value_ohm) : 0;
  const a = rf ? 'pre' : 'out';
  const cap = (id, from, to, pF) => {
    if (number(pF) > 0) lines.push('C' + id + ' ' + from + ' ' + to + ' ' + (pF * 1e-12).toExponential(14));
  };
  let emf = '0';
  cfg.sources.forEach((s, j) => {
    const n = j + 1;
    const pair = row[j];
    const source = wave.sources[j];
    if (pair.source !== s.name || source.name !== s.name || pair.receiver !== rx.name) {
      throw Error('施扰源与提取矩阵顺序不一致');
    }
    const period = number(source.period_ns);
    const width = period * (number(s.duty_pct) / 100);
    const phase = mod(number(s.phase_deg), 360) * period / 360;
    const delay = mod(phase + number(s.delay_ns), period);
    const v = 'drive' + n;
    lines.push('Vdrive' + n + ' ' + v + ' 0 ' + pulse(s.swing_V, phase, s.rise_ns, s.fall_ns, width, period));
    // Force the prescribed current through a 1 ohm sensor and 1 nH
    // inductor. Their voltages encode I in A and dI/dt in A/ns.
    lines.push('Iedge' + n + ' 0 i' + n + ' ' + pulse(s.current_A, delay, s.current_rise_ns, s.current_fall_ns, width, period));
    lines.push('Rsense' + n + ' i' + n + ' d' + n + ' 1', 'Ledge' + n + ' d' + n + ' 0 1n');
    lines.push('Ert' + n + ' r' + n + ' ' + emf + ' i' + n + ' d' + n + ' ' + number(pair.transfer_mOhm) * 1e-3);
    emf = 'e' + n;
    lines.push('Em' + n + ' ' + emf + ' r' + n + ' d' + n + ' 0 ' + number(pair.mutual_nH));
    const ca = rx.series ? number(pair.cm_source_pF) : number(pair.cm_pF);
    const cb = rx.series ? number(pair.cm_input_pF) : 0;
    cap('a' + n, v, a, ca);
    cap('b' + n, v, 'out', cb);
    if (base) cap('raw' + n, v, 'raw', ca + cb);
  });
  lines.push('Rsource ' + emf + ' ' + a + ' ' + number(rx.receiver_ohm));
  if (rf) lines.push('Rseries pre out ' + rf);
  cap('in', 'out', '0', rx.input_pF);
  if (rx.component) cap('filter', rx.component.side === 'source' ? a : 'out', '0', rx.component.value_pF);
  const extra = rx.extra_component;
  if (extra) {
    if (!rx.series || !rx.component || !['source', 'input'].includes(extra.side)
        || extra.side === rx.component.side)
      throw Error('第二颗滤波电容必须连接在串联电阻的另一侧');
    cap('filter2', extra.side === 'source' ? a : 'out', '0', extra.value_pF);
  }
  if (base) {
    lines.push('Rbase ' + emf + ' raw ' + rx.receiver_ohm);
    cap('base', 'raw', '0', rx.input_pF);
  }
  lines.push('.save v(out)' + (base ? ' v(raw)' : ''));
  lines.push('.tran ' + [step, end, 0, step].map(sec).join(' '));
  measurements(lines, 'out', start, end, number(rx.sample_ns));
  if (base) measurements(lines, 'raw', start, end, rx.sample_ns);
  lines.push('.end', '');
  return lines.join('\r\n');
}
