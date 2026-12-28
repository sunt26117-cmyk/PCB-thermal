import { downloadResult } from './result-export.js';

export function waveformCsv(result) {
  const data = { time_ns: result.time_ns };
  if (result.contributions) {
    // Keep arbitrary net names (and spreadsheet formulas) out of CSV. The
    // numbered columns map to the source order in the accompanying JSON.
    result.contributions.forEach((c, index) => { data['source_' + (index + 1) + '_mV'] = c.signal_mV; });
  } else {
    data.drive_V = result.drive_V;
    data.drive_A = result.drive_A;
  }
  for (const key of ['capacitive_mV', 'inductive_mV', 'common_mV', 'total_mV']) {
    data[key] = result[key];
  }
  if (result.baseline_mV) data.baseline_mV = result.baseline_mV;
  const columns = Object.keys(data);
  const n = result.time_ns?.length;
  if (!n || columns.some(k => data[k]?.length !== n || !data[k].every(Number.isFinite))) {
    throw Error('波形数据不完整，无法导出');
  }
  return [columns.join(','), ...result.time_ns.map((_, j) =>
    columns.map(key => data[key][j]).join(','))].join('\r\n') + '\r\n';
}

export function createSignalDownloads(config, result) {
  const box = document.createElement('div');
  box.className = 'si-action';
  const stem = 'SI-' + result.action;
  // Bind to the exact request, never read live input values during download.
  const snapshot = structuredClone(config);
  function add(text, ext, type, produce) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'si-button';
    button.textContent = text;
    button.addEventListener('click', () => downloadResult(produce(), type, stem + ext));
    box.append(button);
  }
  add('导出分析 JSON', '.json', 'application/json;charset=utf-8', () =>
    JSON.stringify({ schema: 'pcb-thermal-si-1', parameters: snapshot, result }, null, 2));
  if (!result.multi && result.action === 'waveform') {
    add('导出波形 CSV', '.csv', 'text/csv;charset=utf-8', () => waveformCsv(result));
  }
  return box;
}
