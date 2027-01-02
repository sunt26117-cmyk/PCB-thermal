// The catalogue stores editable metadata separately from the portable workbench
// document. Never take a database id or revision from a JSON import.
import { createDefaultProject } from './physics-utils.js';
import { reportableAmpacity } from './electrical-utils.js';
import { validateProjectFile } from './project-tools.js';
import { validateEcu } from './ecu-model.js';
import { validatePcba } from './pcba-fit.js';
import { validateSignalDraft } from './si-project.js';
import { downloadResult } from './result-export.js';
import { unpackClouds } from './project-clouds.js';

const modes = ['thermal', 'coupled', 'dc', 'ampacity', 'signal'];
const key = item => ({ id: item.id, revision: item.revision, libraryToken: item.libraryToken });
const metadata = item => ({
  name: item.name, category: item.category || '', notes: item.notes || '', favorite: Boolean(item.favorite),
});

export function blankProject() {
  return { ...createDefaultProject(), sources: [], probes: [], packages: [], multistage: [
    { t: 0, powers: {} }, { t: 2, powers: {} },
  ] };
}

function mode(project) {
  const el = project.electrical;
  return el?.enabled && ['dc', 'coupled', 'ampacity'].includes(el.action) ? el.action : 'thermal';
}

function tags(project) {
  const previous = project.workspace?.types;
  const types = new Set(Array.isArray(previous) ? previous.filter(t => modes.includes(t)) : []);
  if (project.workspace?.signal) types.add('signal');
  if (project.savedSimulation?.data) types.add(project.savedSimulation.data.electrical ? 'coupled' : 'thermal');
  if (['dc','ampacity'].includes(project.savedElectrical?.action)) types.add(project.savedElectrical.action);
  const active = mode(project);
  if (active !== 'thermal' || !types.size || project.sources?.length) types.add(active);
  return [...types];
}

export function projectSummary(project, board, thumbnail) {
  const heat = project.savedSimulation;
  const electric = project.savedElectrical;
  const solution = electric?.data ?? heat?.data?.electrical;
  const limit = solution?.ampacity;
  const signal = project.workspace?.signal;
  const lastMode = project.workspace?.lastMode ?? mode(project);
  const status = heat?.stale || electric?.stale || signal?.stale ? 'stale'
    : heat?.fieldDataB64 || heat?.temperatureGzip || heat?.mapsGzip || electric?.mapsGzip ||
      heat?.hybridGzip || electric?.hybridGzip
      ? 'field' : heat?.data || solution || signal?.summary ? 'summary' : 'none';
  const info = {
    types: tags(project), status, lastMode, w: project.w, h: project.h, layers: project.layers,
    sources: project.sources?.length, ambient: project.ambient,
    vias: board?.vias?.length ?? (project.drill ? undefined : project.vias?.length),
    peakC: heat?.data?.transient_board_peak_C ?? solution?.board_peak_C ?? heat?.snapshotSummary?.maxBoardC,
    totalW: heat?.snapshotSummary?.totalP,
    currentA: solution?.current_A ?? (project.electrical?.enabled && project.electrical.action !== 'ampacity'
      ? project.electrical.current_A : undefined),
    allowableA: reportableAmpacity(limit) ? limit.allowable_A : undefined,
    dropMv: solution?.max_drop_mV ?? solution?.drop_mV,
    signal: typeof signal?.summary === 'string' ? signal.summary.slice(0, 300) : undefined,
  };
  if (thumbnail && thumbnail.length < 48000) info.thumbnail = thumbnail;
  return info;
}

// A preview is optional. Failure to read a canvas must not block saving.
export function boardThumbnail(canvas) {
  if (!canvas?.width || !canvas.height) return;
  try {
    const small = document.createElement('canvas');
    const ratio = Math.min(320 / canvas.width, 164 / canvas.height);
    small.width = Math.max(1, Math.round(canvas.width * ratio));
    small.height = Math.max(1, Math.round(canvas.height * ratio));
    const ctx = small.getContext('2d');
    ctx.fillStyle = '#152130';
    ctx.fillRect(0, 0, small.width, small.height);
    ctx.drawImage(canvas, 0, 0, small.width, small.height);
    return small.toDataURL('image/jpeg', 0.74);
  } catch { return undefined; }
}

function exportDocument(raw, item) {
  const name = (item?.name || 'PCB工程').replace(/[\\/:*?"<>|]/g, '_');
  const workspace = { ...raw.workspace };
  if (item) workspace.info = metadata(item);
  downloadResult(JSON.stringify({ ...raw, workspace }), 'application/json', name + '.json');
}

function checkDocument(raw) {
  validateProjectFile(raw);
  if (raw.ecu) validateEcu(raw.ecu);
  if (raw.pcba) validatePcba(raw.pcba);
  if (raw.workspace?.version != null && raw.workspace.version !== 1)
    throw Error('此工作区由不兼容的软件版本保存');
  validateSignalDraft(raw.workspace?.signal);
  return raw;
}

export function createProjectLibrary({ store, request: send, createUI, panel, load, notify, onStatus, recover, thumbnail, onIdentityChange = () => {} }) {
  let current = null;
  let suggested = '未命名工程';
  let dirty = false;
  let changes = 0;
  let writing = false;
  let loading = false;
  let types = [];
  const status = () => onStatus(current?.name || suggested, dirty, writing);
  // Bind identity to the catalogue that supplied the row or opened the form.
  // A second window may switch the host to an exact copy of the database.
  let viewToken;
  const activeItem = item => current && item.id === current.id && item.libraryToken === current.libraryToken;
  async function request(op, payload) {
    const result = await send(op, payload);
    if (result.item) result.item.libraryToken = payload.libraryToken;
    return result;
  }
  async function list() {
    const result = await send('list');
    viewToken = result.libraryToken;
    for (const item of result.items) item.libraryToken = viewToken;
    return result;
  }
  const checkIdle = () => {
    if (store.state.busy || loading || writing) throw Error('请等待当前任务完成');
  };
  function changed() {
    if (loading) return;
    dirty = true;
    changes++;
    status();
    recover();
  }

  // Saving a project must never invalidate thermal results. Project dirtiness
  // includes edits to SI, solve mode and new results independent of solver revision.
  let revision = store.state.projectRevision;
  let previousElectrical = store.state.electricalRuntime.data;
  store.subscribe((state, event) => {
    const inputs = state.projectRevision !== revision;
    const newElectrical = state.electricalRuntime.data && state.electricalRuntime.data !== previousElectrical;
    previousElectrical = state.electricalRuntime.data;
    revision = state.projectRevision;
    if (inputs || newElectrical || ['result', 'mode', 'result-cleared', 'pcba'].includes(event)) changed();
  });

  function workspace(raw, signal = panel.getDraft()) {
    raw.workspace = { version: 1, types, lastMode: signal && panel.isOpen() ? 'signal' : mode(raw) };
    if (signal) raw.workspace.signal = signal;
    raw.workspace.types = tags(raw);
    return raw;
  }

  function snapshot(includeSimulation) {
    return workspace(store.projectSnapshot({ includeSimulation }));
  }

  async function archive() {
    const signal = panel.getDraft();
    return workspace(await store.archiveProject(), signal);
  }

  async function edit(defaults, title, submitLabel) {
    const { categories, libraryToken } = await send('list');
    const value = await ui.edit(defaults, { title, categories, submitLabel });
    return value && { ...value, libraryToken };
  }

  async function save(asCopy = false) {
    checkIdle();
    writing = true;
    status();
    try {
      if (current && !asCopy && ui.saveChoice) {
        const { location, libraryToken } = await send('list');
        if (libraryToken !== current.libraryToken)
          throw Error('工程库已切换，请另存为新工程，或从原库重新打开');
        const choice = await ui.saveChoice(current.name, location);
        if (choice !== 'save' && choice !== 'copy') return false;
        asCopy = choice === 'copy';
      }
      const next = current && !asCopy ? current : await edit({
        name: current ? current.name.slice(0, 114) + ' 副本' : suggested,
        category: current?.category || '', notes: current?.notes || '', favorite: false,
      }, asCopy ? '另存为新工程' : '保存到本地工程库', '保存');
      if (!next) return false;
      if (store.state.busy) throw Error('请等当前任务结束后再保存');
      const stamp = changes;
      const project = checkDocument(await archive());
      const summary = projectSummary(project, store.state.board, thumbnail());
      const payload = { ...metadata(next), libraryToken: next.libraryToken, project, summary };
      if (current && !asCopy) Object.assign(payload, key(current));
      const { item } = await request('save', payload);
      if (asCopy) onIdentityChange();
      current = item;
      types = summary.types;
      dirty = stamp !== changes;
      notify(dirty ? '已保存快照，后续改动尚未保存' :
        (summary.status === 'field' ? '工程和云图已无损保存 · ' : '已保存工程 · ') + item.name);
      return item;
    } finally {
      writing = false;
      status();
    }
  }

  async function canLeave() {
    checkIdle();
    if (!dirty) return true;
    const decision = await ui.confirmLeave();
    if (decision === 'discard') return true;
    return decision === 'save' && Boolean(await save()) && !dirty;
  }

  // Only accept a new catalogue identity once the workbench has loaded it.
  async function replace(raw, item, name, label, unsaved = false, fields) {
    checkIdle();
    loading = true;
    try {
      await load(raw, label, fields ?? await unpackClouds(raw));
      current = item;
      suggested = name;
      types = raw?.workspace?.types ?? [];
      dirty = unsaved;
      ui.hide();
      if (raw?.workspace?.lastMode === 'signal' && raw.workspace.signal) panel.open();
      return true;
    } finally {
      loading = false;
      status();
    }
  }

  async function open(item) {
    if (!await canLeave()) return false;
    const response = await request('get', { ...key(item), opened: true });
    if (response.item.deletedAt) throw Error('请先从回收站恢复该工程');
    return replace(checkDocument(response.project), response.item, response.item.name, '已打开 ' + response.item.name);
  }

  async function create(file) {
    const project = file ? checkDocument(JSON.parse(await file.text())) : blankProject();
    if (!await canLeave()) return false;
    const info = project.workspace?.info;
    const name = (info?.name || file?.name?.replace(/\.json$/i, '') || '新建工程').slice(0, 120);
    const values = await edit({ ...metadata({ name }), category: info?.category || '', notes: info?.notes || '' },
      file ? '将工程导入本地库' : '新建空白工程', file ? '导入并打开' : '创建');
    if (!values) return false;
    const fields = await unpackClouds(project);
    const { item } = await request('save', {
      ...metadata(values), libraryToken: values.libraryToken, project, summary: projectSummary(project),
    });
    return replace(project, item, item.name, '已打开 ' + item.name, false, fields);
  }

  async function update(item, updates) {
    const result = await request('update', { ...key(item), ...updates });
    // Don't adopt a newer document from another window merely by changing its name.
    if (activeItem(item) && item.revision === current.revision) {
      current = result.item;
      status();
    }
    return result;
  }

  const ui = createUI({
    list, open, update, currentId: () => current?.id,
    async switchDirectory(useDefault) {
      checkIdle();
      loading = true;
      try {
        const result = await request(useDefault ? 'defaultDirectory' : 'chooseDirectory');
        if (!result.changed) return false;
        onIdentityChange();
        // An id and optimistic revision are valid only in their original catalogue.
        if (current) {
          suggested = current.name;
          current = null;
          dirty = true;
        }
        status();
        return true;
      } finally {
        loading = false;
      }
    },
    create: () => create(), importFile: file => create(file), saveAs: () => save(true),
    async exportFile(item) {
      const result = await request('get', key(item));
      exportDocument(result.project, result.item);
    },
    copy: (item, name) => request('copy', { ...key(item), name }),
    async trash(item) {
      const active = activeItem(item);
      if (active && dirty) throw Error('当前工程有未保存的改动。请先保存或另存为副本。');
      const result = await request('trash', key(item));
      if (active) {
        onIdentityChange();
        current = null;
        suggested = item.name + ' 副本';
        status();
      }
      return result;
    },
    restore: item => request('restore', key(item)),
    purge: item => request('purge', key(item)),
    category: name => request('category', { name, libraryToken: viewToken }),
    async removeCategory(name) {
      const tracking = current?.category === name && current.libraryToken === viewToken ? key(current) : {};
      const { item } = await request('removeCategory', { name, ...tracking, libraryToken: viewToken });
      if (item && activeItem(item) && tracking.revision === current.revision) current = item;
    },
  });
  status();

  return {
    show: ui.show, save, canLeave, changed, snapshot,
    create: () => create(),
    dirty: () => dirty || writing,
    exportFile: async () => exportDocument(await archive(), current),
    // Opening an external file or recovery must never overwrite its source.
    async external(raw, label, name = '未命名工程') {
      if (raw) checkDocument(raw);
      if (!await canLeave()) return false;
      return replace(raw, null, name, label, Boolean(raw));
    },
    newBoard(name) {
      current = null;
      suggested = name.replace(/\.zip$/i, '').slice(0, 120) || '新板卡';
      types = [];
      changed();
    },
  };
}
