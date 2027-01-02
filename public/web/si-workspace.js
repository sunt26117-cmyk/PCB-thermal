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

// Only merge a screening selection if every existing route can be retained.
export function mergeScreenSetup(current, cfg, screen) {
  const draft = structuredClone(current);
  if (draft.reference && draft.reference !== cfg.reference)
    throw Error('筛查参考网与现有设置不同，已保留原回路。请手动核对。');
  const incoming = setupFromScreen({ ...draft, sources: [], receivers: [] }, cfg, screen);
  draft.reference = incoming.reference;
  for (const role of ['sources', 'receivers']) {
    const rows = draft[role];
    for (const added of incoming[role]) {
      const row = rows.find(r => r.name === added.name);
      if (!row) {
        const empty = rows.find(r => !r.name && !r.ladder?.length && !r.series && !r.component &&
          !r.harness && !r.stimulus && !Object.values(r.port).some(Boolean));
        if (empty) Object.assign(empty, { name: added.name, port: added.port });
        else rows.push(added);
      } else if (!row.series && !row.harness && !row.reference && !row.end_reference &&
          !Object.entries(row.port).some(([k, value]) => value && added.port[k] && added.port[k] !== value)) {
        for (const key of Object.keys(row.port)) row.port[key] ||= added.port[key];
      }
    }
    if (rows.length > 6) throw Error('合并后超过 6 条回路，请手动选择。');
  }
  const names = [...draft.sources, ...draft.receivers].flatMap(r => [r.name, r.series?.other_net]).filter(Boolean);
  if (new Set(names).size !== names.length || names.includes(draft.reference))
    throw Error('筛查选网与已有路径冲突，保留原设置。');
  if (!current.sources.concat(current.receivers).some(r => r.name)) {
    for (const k of ['er', 'pitch_mm', 'mesh_mm', 'contact_mm']) draft[k] = incoming[k];
  }
  return draft;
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
