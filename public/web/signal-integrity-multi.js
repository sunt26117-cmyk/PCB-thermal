// The current board owns the editors. Retain the v1 data adapter, source
// frequency handling and waveform windowing for saved scenarios and tests.
import { FILTER_FIELDS, WAVE_FIELDS } from './signal-integrity-core.js';
import { boardScenario, checkReturns } from './si-board-links.js';

const MAX_COUNT = 6;
const SOURCE_KEYS = ['swing_V', 'current_A', 'duty_pct', 'phase_deg', 'rise_ns', 'fall_ns',
  'current_rise_ns', 'current_fall_ns', 'delay_ns'];
const RECEIVER_KEYS = ['receiver_ohm', 'input_pF', 'limit_mV', 'sample_ns'];
const PAIR_KEYS = ['cm_pF', 'mutual_nH', 'transfer_mOhm'];
const FIELDS = new Map([...WAVE_FIELDS, ...FILTER_FIELDS,
  ['phase_deg', '相位延后', '°', 0, -360, 360],
].map(field => [field[0], field]));

const defaults = keys => Object.fromEntries(keys.map(key => [key, FIELDS.get(key)[3]]));
const makeSource = index => ({ name: '施扰' + index, frequency_kHz: '', ...defaults(SOURCE_KEYS) });
const makeReceiver = (index, couplings) => ({
  name: '受扰' + index, ...defaults(RECEIVER_KEYS), ...defaults(['filter_ohm', 'filter_pF', 'filter_extra_pF']),
  filter_enabled: false, filter_cap_side: 'input', couplings,
});

const makePair = initial => ({
  ...Object.fromEntries(PAIR_KEYS.map(key => [key, initial ? FIELDS.get(key)[3] : 0])),
  coupling_before_pct: 100,
});

// Board-linked couplings need the small selected component chains for the
// resistor/capacitor editors. Exclude field meshes, traces and consent flags.
export function emptyMultiDraft() {
  return { sources: [makeSource(1)], receivers: [makeReceiver(1, [makePair(true)])], frequency: 20, board: null };
}

export function multiDraft(snapshot) {
  const { sources, receivers, frequency, board, mapping, original } = snapshot;
  const valid = list => Array.isArray(list) && list.length > 0 && list.length <= MAX_COUNT &&
    list.every(row => typeof row?.name === 'string');
  if (!valid(sources) || !valid(receivers) ||
      !receivers.every(row => Array.isArray(row.couplings) && row.couplings.length === sources.length &&
        row.couplings.every(pair => pair && typeof pair === 'object' && (!board || pair.origins)))) {
    throw Error('多路信号的施扰源、接收端或耦合参数不完整');
  }
  const draft = { frequency, sources, receivers, board: null };
  if (board) {
    const { reference, aggressors, victims, cells, chains, er, method, warnings } = board;
    draft.board = { reference, aggressors, victims, cells, chains, er, method, warnings };
    boardScenario(draft.board, { sources: [], receivers: [] }, {}, {}, [], []);
    if (!original || original.board || sources.length !== aggressors.length || receivers.length !== victims.length ||
        sources.some((row, i) => row.name !== aggressors[i]) ||
        receivers.some((row, i) => row.name !== victims[i])) throw Error('多路参数与 PCB 网名不匹配');
    draft.original = multiDraft(original);
    if (mapping) {
      checkReturns(draft, mapping.data);
      if (mapping.drives?.length !== sources.length || mapping.probes?.length !== receivers.length)
        throw Error('共地矩阵与端口数不匹配');
      draft.mapping = mapping;
    }
  }
  return structuredClone(draft);
}

function sourceFrequency(source) {
  const value = source.frequency_kHz;
  return value == null || value === '' ? undefined : Number(value);
}

export function multiConfig(frequency, sources, receivers) {
  return {
    action: 'waveform', frequency_kHz: Number(frequency), periodic: true,
    sources: sources.map(source => {
      const override = sourceFrequency(source);
      return {
        name: source.name.trim(),
        ...(override === undefined ? {} : { frequency_kHz: override }),
        ...Object.fromEntries(SOURCE_KEYS.map(key => [key, Number(source[key])])),
      };
    }),
    receivers: receivers.map(receiver => ({
      name: receiver.name.trim(),
      ...Object.fromEntries(RECEIVER_KEYS.map(key => [key, Number(receiver[key])])),
      ...(receiver.filter_enabled ? {
        filter_ohm: Number(receiver.filter_ohm), filter_pF: Number(receiver.filter_pF),
        filter_cap_side: receiver.filter_cap_side,
        ...(Number(receiver.filter_extra_pF) ? { filter_extra_pF: Number(receiver.filter_extra_pF) } : {}),
      } : {}),
      couplings: receiver.couplings.map(pair => ({
        ...Object.fromEntries(PAIR_KEYS.map(key => [key, Number(pair[key])])),
        ...(receiver.filter_enabled ? { coupling_before_pct: Number(pair.coupling_before_pct) } : {}),
      })),
    })),
  };
}

// The returned period is the common repeat interval, which can be much longer
// than an individual PWM cycle. Zoom at an absolute time in that interval.
export function multiWindow(sources, row, mode) {
  if (mode === 'cycle') return [0, row.period_ns];
  const longest = Math.max(...sources.map(source => Math.max(
    source.rise_ns, source.fall_ns, source.current_rise_ns, source.current_fall_ns,
  )));
  const span = Math.min(row.period_ns, longest * 7);
  const center = mode === 'sample' ? row.sample_ns : row.peak_ns;
  const start = Math.max(0, Math.min(row.period_ns - span, center - span * 0.35));
  return [start, start + span];
}
