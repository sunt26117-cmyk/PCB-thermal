// Board-specific finite-window drives. Preserve raw CSV and units in a draft,
// send numeric ns/V/A to the solver, and retain independent channel time axes.
import { parseDelimitedLines } from './profile-import.js';
import { node } from './signal-integrity-screen.js';

const types = new Map(Object.entries({
  pwm: 'PWM · 独立梯形波', dc: '直流', sine: '正弦', triangle: '三角', sawtooth: '锯齿', noise: '均匀随机噪声', pwl: '任意折线 · LTspice TXT / 示波器 CSV',
}));
const channels = { voltage: '电压', current: '电流' };
const units = {
  time: { ns: 1, 'µs': 1e3, ms: 1e6, s: 1e9 },
  voltage: { V: 1, mV: 1e-3, 'µV': 1e-6 },
  current: { A: 1, mA: 1e-3, 'µA': 1e-6 },
};
const numericFields = {
  pwm: ['low', 'high', 'frequency_kHz', 'phase_deg', 'duty_pct', 'rise_ns', 'fall_ns'],
  dc: ['value'], sine: ['amplitude', 'offset', 'frequency_kHz', 'phase_deg'],
  triangle: ['amplitude', 'offset', 'frequency_kHz', 'phase_deg'],
  sawtooth: ['amplitude', 'offset', 'frequency_kHz', 'phase_deg', 'reset_pct'],
  noise: ['amplitude', 'offset', 'interval_ns', 'seed'],
};
const definitions = {
  low: ['低电平', -1e5, 1e5, 0], high: ['高电平', -1e5, 1e5, 1], duty_pct: ['占空比 (%)', .001, 99.999, 50],
  rise_ns: ['上升时间 (ns)', .001, 1e9, 15], fall_ns: ['下降时间 (ns)', .001, 1e9, 20],
  value: ['直流值', -1e5, 1e5, 0], amplitude: ['峰值幅度', 0, 1e5, 1], offset: ['直流偏置', -1e5, 1e5, 0],
  frequency_kHz: ['频率 (kHz)', .001, 1e5, 20], phase_deg: ['相位延后 (°)', -360, 360, 0],
  reset_pct: ['回落段占周期 (%)', .01, 99.99, 5], seed: ['随机种子', 0, 4294967295, 1],
  interval_ns: ['随机样点间隔 (ns)', 1e-6, 1e12, 100], timeColumn: ['时间列（从 1 起）', 1, 256, 1],
  valueColumn: ['幅值列（从 1 起）', 1, 256, 2], skipLines: ['跳过开头行数', 0, 8192, 0],
};
const integerKeys = new Set(['seed', 'skipLines', 'timeColumn', 'valueColumn']);
const MAX_TEXT = 256 * 1024;
const MAX_POINTS = 8192;
const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;
const timeLabel = /^(?:t|time(?:[\s_-]*stamp)?|(?:elapsed|absolute|relative|sample|sampling|record)[\s_-]*time|(?:采样|相对|绝对)?时间(?:戳)?|时刻|横轴|x(?:[\s_-]*axis)?)(?=$|[\s_./:\[(（［-])/i;
const check = (ok, message) => { if (!ok) throw Error(message); };
const editable = v => Number.isFinite(v) || (typeof v === 'string' && v.length <= 48);
const own = (obj, key) => typeof key === 'string' && Object.hasOwn(obj, key);
const baseUnit = key => key === 'voltage' ? 'V' : 'A';
const normalizeMicro = s => s.replace(/[uμ]/g, 'µ');

function number(key, raw) {
  const [label, min, max] = definitions[key];
  const n = Number(raw);
  check(editable(raw) && decimal.test(String(raw).trim()) && Number.isFinite(n) && n >= min && n <= max &&
    (!integerKeys.has(key) || Number.isInteger(n)), '请核对' + label + '，范围为 ' + min + ' 至 ' + max);
  return n;
}

function defaults(kind, key) {
  if (kind === 'pwl') return { kind, text: '', timeUnit: 'ns', valueUnit: baseUnit(key),
    timeColumn: 1, valueColumn: 2, skipLines: 0, relative: false };
  const spec = { kind, ...Object.fromEntries(numericFields[kind].map(name => [name, definitions[name][3]])) };
  if (kind === 'noise' && key === 'current') spec.seed = 2;
  return spec;
}

function checkPoints(points, lineNumbers) {
  check(Array.isArray(points) && points.length <= MAX_POINTS, 'PWL 须有 2 至 8192 个点');
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    const location = lineNumbers ? `记录第 ${lineNumbers[i]} 行` : `PWL 第 ${i + 1} 个点`;
    check(Array.isArray(p) && p.length === 2 && Number.isFinite(p[0]) && Math.abs(p[0]) <= 1e12 &&
      Number.isFinite(p[1]) && Math.abs(p[1]) <= 1e5, location + '的时间或幅值超出范围或无效');
    check(!i || p[0] > points[i - 1][0], location + '的时间须严格大于前一点');
  }
  check(points.length >= 2, 'PWL 须有 2 至 8192 个点');
}

function checkChannel(spec, key) {
  check(spec && types.has(spec.kind), channels[key] + '激励类型无效');
  if (spec.kind !== 'pwl') {
    check(numericFields[spec.kind].every(k => editable(spec[k])), channels[key] + '激励草稿参数不完整');
  } else if (spec.points !== undefined) {
    checkPoints(spec.points);
  } else {
    check(typeof spec.text === 'string' && spec.text.length <= MAX_TEXT && own(units.time, spec.timeUnit) &&
      own(units[key], spec.valueUnit) && ['timeColumn', 'valueColumn', 'skipLines'].every(k => editable(spec[k])) &&
      typeof spec.relative === 'boolean', channels[key] + ' PWL 草稿格式、大小或单位无效');
  }
}

export function validateStimulus(stimulus) {
  for (const key of Object.keys(channels)) checkChannel(stimulus?.[key], key);
}

// CSV headers may include a declared unit. Catch e.g. "Time (s)" accidentally
// imported as nanoseconds, or an oscilloscope voltage channel used as amperes.
function headerUnit(header, selected, lineNumber) {
  const label = normalizeMicro(header.trim());
  const declared = label.match(/[(\[（［]\s*([^()[\]（）［］]+)\s*[)\]）］]\s*$/)?.[1]?.trim() ||
    label.match(/(?:^|[\s/_])(ns|µs|ms|s|mV|µV|V|mA|µA|A)$/)?.[1];
  if (declared) check(declared === selected, `记录第 ${lineNumber} 行列标题标有 ${declared}，请核对所选单位 ${selected}`);
}

function parsedRecord(spec) {
  const ti = number('timeColumn', spec.timeColumn) - 1, yi = number('valueColumn', spec.valueColumn) - 1;
  check(ti !== yi, '时间列与幅值列须不同');
  const skip = number('skipLines', spec.skipLines);
  const lines = spec.text.replace(/^\uFEFF/, '').split(/\r\n?|\n/).slice(skip)
    .map((text, index) => ({ text, number: skip + index + 1 }))
    .filter(({ text }) => {
      const trimmed = text.trim();
      return (trimmed || text.includes('\t')) && !trimmed.startsWith('#') && !trimmed.startsWith('//');
    });
  const rows = parseDelimitedLines(lines.map(line => line.text));
  const first = rows[0];
  // Require a recognized time heading before treating the first row as a header.
  const isTimeLabel = s => typeof s === 'string' && (timeLabel.test(s) || own(units.time, normalizeMicro(s)));
  const isValueLabel = s => typeof s === 'string' && /^\p{L}/u.test(s) &&
    !/^(?:nan|inf(?:inity)?|e[-+.\d]*)$/i.test(s);
  const header = first && isTimeLabel(first[ti]) && isValueLabel(first[yi]);
  if (header) {
    headerUnit(first[ti], spec.timeUnit, lines[0].number);
    // LTspice transient exports name a trace V(node) or I(device).
    // Parentheses here identify a trace, not a declared unit.
    const trace = /^time$/i.test(first[ti].trim()) && /^([VI])\(([^()]+)\)$/.exec(first[yi].trim());
    if (trace && !/^(?:m|µ|u|μ)?[VA]$/.test(trace[2].trim())) {
      check(trace[1] === (spec.valueUnit.endsWith('V') ? 'V' : 'I') &&
        spec.timeUnit === 's' && ['V', 'A'].includes(spec.valueUnit),
        'LTspice TXT 请核对 V/I 列并选择 s 和 V 或 A');
    } else headerUnit(first[yi], spec.valueUnit, lines[0].number);
  }
  const start = header ? 1 : 0;
  check(rows.length - start <= MAX_POINTS, 'PWL 须有 2 至 8192 个点');
  let origin;
  const points = rows.slice(start).map((row, i) => {
    const t = Number(row[ti]), y = Number(row[yi]);
    check(decimal.test(row[ti]) && decimal.test(row[yi]) && Number.isFinite(t) && Number.isFinite(y),
      `记录第 ${lines[start + i].number} 行须有有限的十进制时间和幅值`);
    if (i === 0) origin = spec.relative ? t : 0;
    return [(t - origin) * units.time[spec.timeUnit], y * (units.voltage[spec.valueUnit] ?? units.current[spec.valueUnit])];
  });
  checkPoints(points, lines.slice(start).map(line => line.number));
  return points;
}

export function readStimulus(stimulus) {
  validateStimulus(stimulus);
  const out = {};
  for (const [key, label] of Object.entries(channels)) {
    try {
      const s = stimulus[key];
      if (s.kind === 'pwl') {
        out[key] = { kind: 'pwl', points: s.points ? s.points.map(p => [...p]) : parsedRecord(s) };
      } else {
        const spec = { kind: s.kind };
        for (const name of numericFields[s.kind]) spec[name] = number(name, s[name]);
        if (spec.kind === 'pwm') {
          const period = 1e6 / spec.frequency_kHz;
          const width = period * (spec.duty_pct / 100);
          check(spec.rise_ns <= width && spec.fall_ns <= period - width, 'PWM 边沿超出对应的高、低电平时段');
        }
        if ('amplitude' in spec) check(Math.abs(spec.offset) + spec.amplitude <= 1e5, '峰值幅度与偏置绝对值之和须在 100000 以内');
        out[key] = spec;
      }
    } catch (error) { throw Error(label + '激励：' + error.message); }
  }
  return out;
}

function field(label, el) {
  const item = node('label', null, 'si-field');
  item.append(node('span', label), el);
  return item;
}

function select(entries, value, change) {
  const el = node('select');
  el.append(...entries.map(([key, title]) => new Option(title, key)));
  el.value = value;
  el.onchange = () => change(el.value);
  return el;
}

function numeric(spec, name, unit, changed) {
  const [title, min, max] = definitions[name];
  const el = node('input');
  Object.assign(el, { type: 'number', step: integerKeys.has(name) ? '1' : 'any', required: true, min, max, value: spec[name] });
  el.dataset.stimulusField = name;
  el.oninput = () => { spec[name] = el.value; changed(); };
  return field(title + (unit ? ' (' + unit + ')' : ''), el);
}

function recordEditor(spec, key, save) {
  const section = node('div', null, 'si-record-editor');
  const settings = node('div', null, 'si-fields');
  const status = node('p', null, 'si-help');
  status.setAttribute('role', 'status');
  const area = node('textarea');
  area.rows = 4;
  area.maxLength = MAX_TEXT;
  area.required = true;
  area.style.width = '100%';
  area.value = spec.text;
  area.placeholder = '0,0\n10,1\n25,0';
  let version = 0;
  const file = node('input');
  file.type = 'file';
  file.accept = '.csv,.tsv,.txt,text/plain,text/csv';

  function preview() {
    try {
      const pts = parsedRecord(spec);
      status.textContent = pts.length + ' 点 · ' + pts[0][0] + ' 至 ' + pts.at(-1)[0] + ' ns';
    } catch (error) { status.textContent = spec.text ? error.message : ''; }
  }
  function changed() {
    version++;
    file.setCustomValidity('');
    file.value = '';
    save();
    preview();
  }
  area.oninput = () => { spec.text = area.value; changed(); };
  for (const [name, label, choices] of [['timeUnit', '原始时间单位', units.time], ['valueUnit', '原始幅值单位', units[key]]]) {
    settings.append(field(label, select(Object.keys(choices).map(u => [u, u]), spec[name], v => { spec[name] = v; changed(); })));
  }
  for (const name of ['timeColumn', 'valueColumn', 'skipLines']) settings.append(numeric(spec, name, '', changed));
  const origin = select([['record', '保留触发时间（可含负值）'], ['first', '首个采样点为 0 ns']],
    spec.relative ? 'first' : 'record', v => { spec.relative = v === 'first'; changed(); });
  settings.append(field('时间原点', origin));

  file.onchange = async () => {
    const id = ++version;
    const selected = file.files?.[0];
    file.setCustomValidity('');
    if (!selected) return;
    try {
      check(selected.size <= MAX_TEXT, '文件最多 256 KiB，请先截取所需时间段');
      file.setCustomValidity('正在读取波形文件');
      const text = await selected.text();
      if (id !== version || !file.isConnected || file.matches(':disabled')) return;
      check(text.length <= MAX_TEXT, '文件文本过长');
      spec.text = area.value = text;
      save();
      preview();
    } catch (error) {
      if (id === version && file.isConnected) status.textContent = error.message;
    } finally {
      if (id === version) {
        file.setCustomValidity('');
        file.value = '';
      }
    }
  };
  preview();
  section.append(settings, field('粘贴采样点或编辑 TXT / CSV', area), field('从本机读取 LTspice TXT / 示波器 CSV', file),
    node('p', '逐点线性插值，记录两端以外保持端值。支持逗号、制表符、分号和空格，最多 8192 点。', 'si-help'), status);
  return section;
}

export function stimulusEditor(row, changed, rerender) {
  const editor = node('div');
  const mode = select([['pwm', 'PWM · 梯形开关波'], ['custom', '自定义 · 独立电压与电流']],
    row.stimulus ? 'custom' : 'pwm', v => {
      if (v === 'pwm') delete row.stimulus;
      else row.stimulus = { voltage: defaults('sine', 'voltage'), current: defaults('dc', 'current') };
      changed();
      rerender();
    });
  mode.dataset.stimulusMode = '';
  editor.append(field('激励方式', mode));
  if (!row.stimulus) return editor;
  for (const [key, label] of Object.entries(channels)) {
    const panel = node('div', null, 'si-tr-component');
    const channel = row.stimulus[key];
    const kind = select([...types], channel.kind, v => {
      row.stimulus[key] = defaults(v, key);
      changed();
      rerender();
    });
    kind.dataset.stimulusChannel = key;
    panel.append(field(label + '波形', kind));
    if (channel.kind === 'pwl') {
      const draft = channel.points ? { ...defaults('pwl', key), text: channel.points.map(p => p.join(',')).join('\n') } : channel;
      panel.append(recordEditor(draft, key, () => { row.stimulus[key] = draft; changed(); }));
    } else {
      const fields = node('div', null, 'si-fields');
      for (const name of numericFields[channel.kind]) {
        const unit = ['low', 'high', 'value', 'amplitude', 'offset'].includes(name) ? baseUnit(key) : '';
        fields.append(numeric(channel, name, unit, changed));
      }
      panel.append(fields);
      if (channel.kind === 'noise') panel.append(node('p', '样点均匀分布在偏置 ± 峰值幅度内，相邻样点线性连接。同一种子复现同一记录。', 'si-help'));
    }
    editor.append(panel);
  }
  return editor;
}
