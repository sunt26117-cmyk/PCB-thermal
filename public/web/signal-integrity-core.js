export const WAVE_FIELDS = [
  ['swing_V', '电压摆幅', 'V', 24],
  ['current_A', '电流摆幅', 'A', 5],
  ['rise_ns', '电压上升', 'ns', 50, 0.001],
  ['fall_ns', '电压下降', 'ns', 50, 0.001],
  ['current_rise_ns', '电流上升', 'ns', 50, 0.001],
  ['current_fall_ns', '电流下降', 'ns', 50, 0.001],
  ['delay_ns', '电流边沿延迟', 'ns', 0],
  ['frequency_kHz', 'PWM 频率', 'kHz', 20, 0.001, 100000],
  ['duty_pct', 'PWM 占空比', '%', 50, 0.001, 99.999],
  ['cm_pF', '耦合电容 Cm', 'pF', 0.2, 0],
  ['mutual_nH', '有符号互感 M', 'nH', 0.2],
  ['transfer_mOhm', '有符号共地转移电阻', 'mΩ', 2],
  ['receiver_ohm', '源等效内阻', 'Ω', 1000, 0.0001],
  ['input_pF', '接收端电容 Cin', 'pF', 20, 0.00001],
  ['limit_mV', '绝对值阈值', 'mV', 50, 0.000000001],
  ['sample_ns', '采样时刻', 'ns', 50, 0],
];

export const FILTER_FIELDS = [
  ['filter_ohm', '串联电阻 Rf', 'Ω', 100, 0, 1e7],
  ['filter_pF', '对地电容 Cf', 'pF', 1000, 0, 1e7],
  ['filter_extra_pF', '串阻另一侧对地电容', 'pF', 0, 0, 1e7],
  ['coupling_before_pct', '串阻前互容占比', '%', 100, 0, 100],
];

export const WAVE_SERIES = [
  ['total_mV', '接收端合计', '#4ccab8'],
  ['capacitive_mV', '电容分量', '#efa955'],
  ['inductive_mV', '互感分量', '#8baaff'],
  ['common_mV', '共地分量', '#da86d0'],
];

export const BASELINE_SERIES = ['baseline_mV', '未滤波基线', '#a6aeb9'];
export const CHART_SERIES = [...WAVE_SERIES, BASELINE_SERIES];

export const GROUND_ROLES = [
  ['source', '驱动电流入口'],
  ['sink', '驱动电流出口'],
  ['positive', '源地探针 +'],
  ['negative', '接收地探针 −'],
];

export const finite = Number.isFinite;
export const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

export function formatValue(value, digits = 3) {
  if (!finite(value)) return '—';
  if (value === 0) return '0';
  if (Math.abs(value) < 10 ** -digits) return value.toExponential(2);
  return value.toLocaleString('zh-CN', { maximumFractionDigits: digits });
}

export function waveRange(config, period, mode, tau = 0, showTail = false) {
  if (mode === 'cycle') return [0, period];
  const start = mode === 'fall' ? period * config.duty_pct / 100 : 0;
  const voltageLength = config[mode + '_ns'];
  const currentLength = config['current_' + mode + '_ns'];
  const shifted = config.delay_ns;
  const delay = config.periodic && Math.abs(shifted) > period / 2
    ? shifted - Math.sign(shifted) * period : shifted;
  const currentStart = start + delay;
  const low = Math.min(start, currentStart);
  const high = Math.max(start + voltageLength, currentStart + currentLength);
  const pad = Math.max(voltageLength, currentLength, (high - low) * 0.16, period * 1e-7);
  const tail = showTail ? 5 * tau : Math.min(5 * tau, 6 * Math.max(voltageLength, currentLength));
  const end = Math.min(period, high + Math.max(1.6 * pad, tail));
  return [clamp(low - pad, 0, end - period * 1e-9), end];
}

export function zoomRange(range, factor, anchor, period) {
  const [left, right] = range;
  // A picosecond edge preset can already be narrower than the usual
  // wheel limit on a long joint cycle. Zooming in must never widen it.
  const minWidth = Math.min(right - left, period * 1e-9);
  const width = clamp((right - left) / factor, minWidth, period);
  const fraction = (anchor - left) / (right - left);
  const start = clamp(anchor - width * fraction, 0, period - width);
  return [start, start + width];
}

// Local windows near the end of a long joint cycle need an offset, otherwise
// rounding large absolute times can give several tick marks the same label.
export function timeTicks(start, end, divisions) {
  const span = end - start;
  const offset = start > 4 * span ? start : 0;
  const [unit, scale] = span >= 1.5e9 ? ['s', 1e9] : span >= 1.5e6 ? ['ms', 1e6]
    : span >= 1500 ? ['µs', 1000] : ['ns', 1];
  const interval = span / divisions / scale;
  const digits = clamp(1 - Math.floor(Math.log10(interval)), 3, 9);
  const ticks = Array.from({ length: divisions + 1 },
    (_, i) => formatValue((start - offset) / scale + i * interval, digits));
  return { ticks, caption: offset ? unit + ' · 起点 ' + formatValue(offset, 6) + ' ns' : unit };
}

export function lowerBound(values, target) {
  let left = 0;
  let right = values.length;
  while (left < right) {
    const mid = (left + right) >>> 1;
    if (values[mid] < target) left = mid + 1;
    else right = mid;
  }
  return left;
}

export function nearestSample(values, time) {
  const right = lowerBound(values, time);
  if (right === 0) return 0;
  if (right === values.length) return right - 1;
  return time - values[right - 1] <= values[right] - time ? right - 1 : right;
}

export function pointInRings(x, y, rings) {
  let inside = false;
  for (const ring of rings) {
    let previous = ring[ring.length - 1];
    for (const current of ring) {
      if ((current[1] > y) !== (previous[1] > y)
          && x < (previous[0] - current[0]) * (y - current[1]) / (previous[1] - current[1]) + current[0]) {
        inside = !inside;
      }
      previous = current;
    }
  }
  return inside;
}

export function boardTransform(width, height, boardWidth, boardHeight, camera) {
  const scale = Math.max(0.1, Math.min(
    (width - 44) / boardWidth, (height - 44) / boardHeight,
  )) * camera.zoom;
  return {
    scale,
    screen: (x, y) => [(x - camera.x) * scale + width / 2, (camera.y - y) * scale + height / 2],
    board: (x, y) => [(x - width / 2) / scale + camera.x, (height / 2 - y) / scale + camera.y],
  };
}

export function boardHit(layer, x, y, tolerance, nets, highlights, reference = '') {
  const eligible = reference ? nets.filter(net => net.name === reference) : nets;
  const pads = [];
  for (const net of eligible) {
    for (const pin of net.pins ?? []) {
      if (pin.layer !== layer) continue;
      const distance = Math.hypot(pin.x - x, pin.y - y);
      if (distance <= Math.max(tolerance, (pin.diameter || 0) / 2)) pads.push({ net: net.name, pin, distance });
    }
  }
  pads.sort((a, b) => a.distance - b.distance);
  if (pads.length) return pads[0];
  const copper = highlights.filter(item =>
    item.layer === layer && (!reference || item.net === reference) && pointInRings(x, y, item.rings),
  );
  return copper.length === 1 ? { net: copper[0].net, pin: null, x, y, layer } : null;
}

export function netBounds(layer, net, highlights) {
  if (!net) return null;
  const bounds = [Infinity, Infinity, -Infinity, -Infinity];
  const add = ([x, y], padding = 0) => {
    bounds[0] = Math.min(bounds[0], x - padding);
    bounds[1] = Math.min(bounds[1], y - padding);
    bounds[2] = Math.max(bounds[2], x + padding);
    bounds[3] = Math.max(bounds[3], y + padding);
  };
  for (const item of highlights) {
    if (item.net !== net.name || item.layer !== layer) continue;
    for (const ring of item.rings) for (const point of ring) add(point);
  }
  for (const pin of net.pins ?? []) {
    if (pin.layer === layer) add([pin.x, pin.y], (pin.diameter || 0) / 2);
  }
  return finite(bounds[0]) ? bounds : null;
}

export function portValue(value, copperPoint) {
  return value === '@point' ? copperPoint ?? undefined : value || undefined;
}
