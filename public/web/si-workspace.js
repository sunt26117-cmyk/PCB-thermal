import { blankPort, newPath } from './si-board-setup.js';

export function boardTab(tab) {
  // A restored draft has no sampled traces. Old stand-alone inputs are archived.
  return ['conditions', 'results'].includes(tab) ? 'conditions' : 'board';
}

export function selectionForScreen({ sources, contacts, reference }) {
  const selected = { ground: reference };
  sources.forEach((name, i) => { selected['aggressor_' + i] = name; });
  contacts.forEach(({net}, i) => { selected['victim_' + i] = net; });
  return selected;
}

// Carry verified names and directions, never superpose cached local C/M or Rt on
// a new extraction. A loop's return starts at the far end of the signal path.
export function setupFromScreen(current, cfg, screen) {
  const next = structuredClone(current);
  const loop = cfg.action === 'loop';
  const sources = loop ? [cfg.source.net] : cfg.aggressors;
  const receivers = loop ? [cfg.victim.net] : cfg.victims;
  const names = [...sources, ...receivers, cfg.reference];
  if (names.some(n => !n) || new Set(names).size !== names.length)
    throw Error('施扰、受扰和参考网须分别选择。');
  const changed = cfg.reference !== next.reference;
  next.reference = cfg.reference;
  if (changed || loop) delete next.reference_link;
  if (!loop) {
    next.er = cfg.er;
    next.pitch_mm = cfg.pitch_mm;
  } else {
    next.mesh_mm = cfg.mesh_mm;
    next.contact_mm = cfg.contact_mm;
  }
  function input(role, name, terminals) {
    const match = next[role].find(r => r.name === name);
    const row = match || { ...newPath(role === 'sources'), name };
    if (changed || loop) {
      delete row.reference;
      delete row.end_reference;
      delete row.component;
      delete row.extra_component;
      delete row.harness;
      row.port.ref_start = row.port.ref_end = '';
    }
    if (loop) {
      delete row.series;
      row.port = { start: terminals.start, end: terminals.end,
        ref_start: terminals.return_end, ref_end: terminals.return_start };
    } else if (!match && role === 'receivers') {
      const contacts = screen.contacts.filter(c => c.net === name);
      if (contacts.length === 1) {
        row.port = { ...blankPort(), end: contacts[0].pin || '', ref_end: contacts[0].reference_pin || '' };
      }
    }
    return row;
  }
  next.sources = sources.map(name => input('sources', name, cfg.source));
  next.receivers = receivers.map(name => input('receivers', name, cfg.victim));
  return next;
}

// Render requests share one desktop worker with the solver. Keep only the
// latest selection, never paint by the order in which responses arrive.
export function createOutlineQueue({ available, blocked, fetch, accept, warn }) {
  let pending = [], running = null, epoch = 0;
  const omitted = new Set();
  function drain() {
    if (running || blocked()) return;
    const name = pending.find(n => !omitted.has(n) && !available(n));
    if (!name) return;
    const token = epoch;
    running = Promise.resolve().then(() => fetch(name)).then(items => {
      if (epoch !== token || !pending.includes(name)) return;
      if (items.length) accept(name, items, pending);
      else {
        omitted.add(name);
        warn(name + ' 轮廓超出显示预算，仅标示已知焊盘。求解仍用原始铜面。');
      }
    }).catch(error => {
      if (epoch !== token || !pending.includes(name)) return;
      omitted.add(name);
      warn(name + ' 高亮未完成 · ' + error.message);
    }).finally(() => {
      running = null;
      drain();
    });
  }
  return {
    select(names) {
      pending = [...new Set(names.filter(Boolean))];
      for (const name of omitted) if (!pending.includes(name)) omitted.delete(name);
      drain();
    },
    resume: drain,
    current: () => running,
    reset() { epoch++; pending = []; omitted.clear(); },
  };
}
