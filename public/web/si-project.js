// SI inputs are edited independently from the thermal project. Keep form values
// as entered (including blank optional fields) and never persist sampled traces.
import { reading } from './si-display.js';
import { GROUND_ROLES, formatValue } from './signal-integrity-core.js';
import { validateSetup } from './si-board-setup.js';
import { multiDraft } from './signal-integrity-multi.js';

export function formValues(form) {
  return Object.fromEntries([...form.querySelectorAll('input[name], select[name]')]
    .map(input => [input.name, input.type === 'checkbox' ? input.checked : input.value]));
}

export function restoreForm(form, values) {
  form.reset();
  for (const input of form.querySelectorAll('input[name], select[name]')) {
    const value = values?.[input.name];
    if (input.type === 'checkbox') input.checked = value ?? input.defaultChecked;
    else if (typeof value === 'string' || Number.isFinite(value)) input.value = value;
  }
}

export function signalSummary(config, result) {
  const mV = value => Number.isFinite(value) ? reading(value) + ' mV' : '待复核';
  const pair = config.aggressor + ' → ' + config.victim;
  switch (config.action) {
    case 'board_transient': {
      const peak = Math.max(...result.waveform.receivers.map(row => row.peak_abs_mV));
      return '板图瞬态 ' + config.sources.length + ' × ' + config.receivers.length +
        (result.peec?.applied ? ' · PEEC 转移阻抗' : result.peec?.status === 'fallback' ? ' · PEEC 已降级' : '') +
        (result.known_terms_only ? ' · 仅已知项' : '') + ' · 峰值 ' + mV(peak);
    }
    case 'waveform': {
      if (!result.multi) return '单路 PWM · 峰值 ' + mV(result.peak_abs_mV);
      const peaks = result.receivers.map(row => row.peak_abs_mV).filter(Number.isFinite);
      return '多路 PWM · ' + result.receivers.length + ' 路接收 · 最大峰值 ' +
        mV(peaks.length ? Math.max(...peaks) : null);
    }
    case 'ground': return '共地 ' + config.net + ' · 电位差 ' + mV(result.offset_mV);
    case 'pair': return '网对 ' + pair + (Number.isFinite(result.closest?.gap_mm)
      ? ' · 间距 ' + formatValue(result.closest.gap_mm, 5) + ' mm' : '');
    case 'returns': return '共地矩阵 ' + config.net + ' · ' + config.drives.length + ' × ' + config.probes.length;
    case 'field': return '局部电场 ' + pair;
    case 'loop': return '闭合回路 · ' + (result.status === 'estimated' && Number.isFinite(result.mutual_nH)
      ? formatValue(result.mutual_nH, 5) + ' nH' : '待复核');
    case 'screen':
    case 'board_caps': return (config.action === 'screen' ? '网对筛查' : '全板互容') +
      ' · ' + config.aggressors.length + ' × ' + config.victims.length;
    default: return '';
  }
}

// The project manager calls this before replacing the currently open board.
// Do not require a solved configuration: partial forms are valid projects.
export function validateSignalDraft(draft) {
  if (draft == null) return;
  const record = obj => obj && typeof obj === 'object' && !Array.isArray(obj);
  if (!record(draft) || draft.version !== 1) throw Error('信号工程参数版本不支持');
  const { segment, wave, ground, board, multi } = draft;
  const validForm = fields => record(fields) && Object.values(fields).every(value =>
    typeof value === 'boolean' || typeof value === 'string' || Number.isFinite(value));
  if (!validForm(wave) || !validForm(ground)) throw Error('信号输入参数不完整');
  if (segment != null && (!Array.isArray(segment.fields) || !segment.fields.length ||
      !segment.fields.every(k => ['cm_pF', 'mutual_nH'].includes(k) && typeof segment.previous?.[k] === 'string') ||
      !Number.isInteger(segment.segment?.layer) || !Number.isInteger(segment.config?.section_index))) {
    throw Error('信号参数的局部平行段依据无效');
  }
  if (board != null) {
    validateSetup(board.transient);
    const rows = (arr, min, max) => Array.isArray(arr) && arr.length >= min && arr.length <= max && arr.every(record);
    if (!record(board.selection) || !record(board.ports) || !record(board.copperPoints) ||
        !Array.isArray(board.screen?.sources) || board.screen.sources.length > 6 ||
        !rows(board.screen.contacts, 0, 6) || !rows(board.returns?.drives, 1, 16) ||
        !rows(board.returns?.probes, 1, 64) || !validForm(board.returns?.values)) {
      throw Error('信号工程的板图、筛查或共地端口记录不完整');
    }
  }
  if (!record(multi)) throw Error('多路瞬态配置不完整');
  multiDraft(multi);
}

// Only rebind identifiers that are still present after reading the project
// artwork. Contact coordinates are in board mm, never in screen pixels.
export function resolveBoardInputs(saved, board) {
  const selection = {}, ports = {}, copperPoints = {};
  let unmatched = false;
  const match = (value, valid) => {
    if (!value || valid) return value || '';
    unmatched = true;
    return '';
  };
  for (const role of ['aggressor', 'victim', 'ground']) {
    const value = saved.selection?.[role];
    selection[role] = match(value, board.nets.some(n => n.name === value));
  }
  const reference = match(saved.reference, board.nets.some(n => n.name === saved.reference &&
    n.name !== selection.aggressor && n.name !== selection.victim));
  const net = board.nets.find(n => n.name === selection.ground);
  for (const [role] of GROUND_ROLES) {
    const value = saved.ports?.[role];
    if (!value) continue;
    const p = saved.copperPoints?.[role];
    if (value === '@point' && net && Number.isInteger(p?.layer) && net.layers?.includes(p.layer) &&
        Number.isFinite(p.x) && Number.isFinite(p.y) && p.x >= 0 && p.y >= 0 &&
        p.x <= board.width_mm && p.y <= board.height_mm) {
      copperPoints[role] = { x: p.x, y: p.y, layer: p.layer };
      ports[role] = value;
    } else ports[role] = match(value, net?.pins?.some(pin => pin.id === value));
  }
  return { selection, ports, copperPoints, reference, unmatched };
}
