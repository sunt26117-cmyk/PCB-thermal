// Decoupled state store: project (physical inputs) | board (preview geometry) | view (UI/3D/2D camera) | result (immutable solver snapshot)
// Guarantee: mutating `view` (switching layers, 2D/3D, colormap, moment) NEVER clears or invalidates `result`.

import {
  createDefaultProject,
  migrateProjectV061,
  encodeFloat32Base64,
  decodeFloat32Base64,
} from './physics-utils.js';
import { useEcuSettings, validateEcu } from './ecu-model.js';
import { validatePcba } from './pcba-fit.js';
import { serializeElectricalConfig } from './electrical-utils.js';
import { packClouds, unpackClouds } from './project-clouds.js';
import { boardMask, thermalPoint } from './thermal-geometry.js';

// Compare the submitted mesh inputs, not the result raster or a revision number.
// Keep unknown settings in the key. Only operating conditions and display preferences
// are excluded. Adaptive meshing may respond to a different load on the next run.
export function meshInputKey(project, legacy = false) {
  try {
    const input = {...project};
    // Cache eligibility is independent of the identity of the rendered mesh.
    // Keep the old default key and migrate disabled-cache archives on load.
    if (!legacy && project.submodel) input.submodel = {...project.submodel, reuse_cache:true};
    for (const key of ['ambient','topH','botH','sideH','heat','cool','steps','runMode','snapshot','periodic','multistage',
      'timelineSyncBound','version']) delete input[key];
    if (project.environment) {
      input.environment = {...project.environment};
      for (const key of ['inside','outH','base']) delete input.environment[key];
    }
    input.sources = project.sources.map(row => row.filter((_,i) => i !== 6));
    input.electrical = serializeElectricalConfig(project.electrical);
    for (const net of [input.electrical,...input.electrical.additional_networks]) {
      delete net.current_A;
      delete net.p3_direction;
      delete net.p3_current;
      delete net.current_profile;
    }
    delete input.electrical.temperature_C;
    const text = JSON.stringify(input, (_,value) => {
      if (typeof value === 'number' && !Number.isFinite(value)) throw Error();
      if (!value || typeof value !== 'object' || Array.isArray(value)) return value;
      return Object.fromEntries(Object.keys(value).sort().map(k => [k,value[k]]));
    });
    // Compact change detector for project round trips, not authentication.
    // Include actual Gerber/drill/STEP contents without duplicating them in saves.
    let a = 2166136261, b = 5381;
    for (let i=0; i<text.length; i++) {
      const c = text.charCodeAt(i);
      a = Math.imul(a ^ c, 16777619);
      b = Math.imul(b, 33) ^ c;
    }
    return `mesh1:${text.length}:${a>>>0}:${b>>>0}`;
  } catch {
    return null;
  }
}

export function createInitialState() {
  return {
    project: createDefaultProject(),
    projectRevision: 0,
    board: null,
    view: {
      viewportTab: '2d', // '2d' | '3d' | 'matrix'
      activeLayer: 0, // 0-indexed copper layer
      momentIdx: 0,
      caseIdx: 0,
      colormap: 'turbo', // 'turbo' | 'inferno' | 'viridis' | 'engineering'
      scaleMode: 'timeline', // 'timeline' | 'unified' | 'layer' | 'locked'
      lockMinC: 25,
      lockMaxC: 125,
      showThermalOverlay: true,
      fieldOverlayMode: 'temperature', // 'temperature' | 'J_A_mm2' | 'drop_mV'
      showSilkscreen: true,
      showMarkerLabels: true,
      snap2d: 0,
      tool2d: 'select', // 'select' | 'source' | 'probe' | 'pad' | 'inspect' | 'el_pick' | 'el_in' | 'el_out' | 'el_rect'
      selectedItem: null, // { kind: 'source'|'probe'|'pad'|'el_port'|'el_rect', index: number }
      selectedComponentRef: null,
      componentSearch: '',
      zoom2d: 1,
      pan2d: [0, 0],
      networkIndex: 0,
      resultTab: 'curves', // 'curves' | 'hotspots' | 'electrical' | 'mix' | 'log' | 'verify'
      lastPick: null,
      pickedCurves: [],
      hideDefaultCurves: false,
      hiddenSeriesKeys: [],
      timelineSyncBound: false,
      chartCursorT: null,
      view3d: {
        displayMode: 'hybrid', // 'solid' | 'thermal' | 'hybrid'
        zScale: 3.0,
        explode: 0.0,
        soloLayer: -1, // -1 = all layers visible
        showDielectric: true,
        showComponents: true,
        showVias: true,
        showBoundaries: true,
        showEnclosure: true,
        thermalOpacity: 0.88,
      },
    },
    result: {
      data: null,
      fieldData: null,
      stale: false,
      solvedAt: null,
      snapshotAmbient: 25,
      snapshotSummary: null,
      previousSummary: null,
    },
    showThermalMesh: false,
    thermalMeshOverlay: null,
    electricalRuntime: {
      action: null, // 'pick' | 'dc' | 'coupled' | 'ampacity'
      data: null,
      decodedMaps: null, // { layers, ny, nx, mask, J_A_mm2, drop_mV, copper_W, ... }
      networkHighlight: null, // decoded mask from pick or dc/coupled
      pickedNetworkIndex: null, // only explicit picks can survive port edits
      stale: false,
      solvedAt: null,
      highlightViaIndex: null,
      highlightDiagnosticId: null,
      diagFilter: 'all',
    },
    history: {
      undo: [],
      redo: [],
    },
    busy: false,
    progressText: '',
    measuredCsv: null,
  };
}

function pickDefaultMomentIndex(data) {
  const nMoments = data?.fields_meta?.moments || 1;
  if (nMoments <= 1) return 0;
  const explicit = Number(data?.default_moment_idx);
  if (Number.isInteger(explicit) && explicit >= 0 && explicit < nMoments) {
    return explicit;
  }
  const labels = data?.moment_labels || [];
  const heatIdx = labels.findIndex((lb) => typeof lb === 'string' && lb.includes('加热结束'));
  if (heatIdx >= 0 && heatIdx < nMoments) return heatIdx;
  const peakIdx = labels.findIndex((lb) => typeof lb === 'string' && lb.includes('峰值'));
  if (peakIdx >= 0 && peakIdx < nMoments) return peakIdx;
  return nMoments - 1;
}

// Keep scalar diagnostics and per-rail results, never binary pixel fields.
function electricalSnapshot(data) {
  const { fields, network, ...summary } = data;
  if (Array.isArray(summary.networks)) summary.networks = summary.networks.map(electricalSnapshot);
  return summary;
}

export class StateStore {
  constructor() {
    this.state = createInitialState();
    this.listeners = new Set();
  }

  subscribe(fn) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  emit(channel = 'all') {
    for (const fn of this.listeners) fn(this.state, channel);
  }

  /**
   * Snapshot geometry arrays before a drag/add/delete edit for Undo/Redo.
   */
  pushUndo(edit = 'geometry') {
    const p = this.state.project;
    const snap = edit === 'region' ? JSON.stringify({ edit, region: p.electrical.region_mm }) : JSON.stringify({
      edit,
      sources: p.sources, sourcePads: p.sourcePads, sourcePadRefs: p.sourcePadRefs, packagePaths: p.packagePaths,
      probes: p.probes,
      pads: p.pads,
      heatsinkBlocks: p.heatsinkBlocks,
      packages: p.packages,
      multistage: p.multistage,
      powerModels: p.nonlinear?.powerModels,
      submodelTarget: p.submodel?.target_source,
      elPorts: p.electrical?.ports, elNetworks: p.electrical?.additional_networks,
      elName: p.electrical?.name, elCurrent: p.electrical?.current_A, elReturn: p.electrical?.return_mode,
      elProfile: p.electrical?.current_profile,
      elP3Current: p.electrical?.p3_current, elDirection: p.electrical?.p3_direction,
      elRects: p.electrical?.rects,
      elViaArrays: p.electrical?.via_arrays,
    });
    this.state.history.undo.push(snap);
    if (this.state.history.undo.length > 30) this.state.history.undo.shift();
    this.state.history.redo = [];
  }

  _restoreRegion(parsed, reverseStack) {
    const el = this.state.project.electrical;
    reverseStack.push(JSON.stringify({ edit: 'region', region: el.region_mm }));
    el.region_mm = parsed.region;
    this.markProjectDirty('region');
    return true;
  }

  undo() {
    const prev = this.state.history.undo.pop();
    if (!prev) return false;
    const parsed = JSON.parse(prev);
    if (parsed.edit === 'region') return this._restoreRegion(parsed, this.state.history.redo);
    const p = this.state.project;
    this.state.history.redo.push(
      JSON.stringify({
        edit: parsed.edit,
        sources: p.sources, sourcePads: p.sourcePads, sourcePadRefs: p.sourcePadRefs, packagePaths: p.packagePaths,
        probes: p.probes,
        pads: p.pads,
        heatsinkBlocks: p.heatsinkBlocks,
        packages: p.packages,
        multistage: p.multistage,
        powerModels: p.nonlinear?.powerModels,
        submodelTarget: p.submodel?.target_source,
        elPorts: p.electrical?.ports, elNetworks: p.electrical?.additional_networks,
        elName: p.electrical?.name, elCurrent: p.electrical?.current_A, elReturn: p.electrical?.return_mode,
        elProfile: p.electrical?.current_profile,
        elP3Current: p.electrical?.p3_current, elDirection: p.electrical?.p3_direction,
        elRects: p.electrical?.rects,
        elViaArrays: p.electrical?.via_arrays,
      })
    );
    p.sources = parsed.sources;
    p.sourcePads = parsed.sourcePads || {};
    p.packagePaths = parsed.packagePaths || {};
    p.sourcePadRefs = parsed.sourcePadRefs || {};
    p.probes = parsed.probes;
    p.pads = parsed.pads;
    p.heatsinkBlocks = parsed.heatsinkBlocks || [];
    if (Array.isArray(parsed.packages)) p.packages = parsed.packages;
    if (Array.isArray(parsed.multistage)) p.multistage = parsed.multistage;
    if (p.nonlinear && parsed.powerModels) p.nonlinear.powerModels = parsed.powerModels;
    if (p.submodel && parsed.submodelTarget != null) p.submodel.target_source = parsed.submodelTarget;
    if (p.electrical) {
      if (Array.isArray(parsed.elNetworks)) p.electrical.additional_networks = parsed.elNetworks;
      if (parsed.elName != null) p.electrical.name = parsed.elName;
      if ('elCurrent' in parsed) p.electrical.current_A = parsed.elCurrent;
      if (parsed.elReturn != null) p.electrical.return_mode = parsed.elReturn;
      p.electrical.current_profile = parsed.elProfile;
      p.electrical.p3_current = parsed.elP3Current;
      p.electrical.p3_direction = parsed.elDirection;
      if (p.electrical.search) delete p.electrical.search.fixed_ratio;
      if (Array.isArray(parsed.elPorts)) p.electrical.ports = parsed.elPorts;
      if (Array.isArray(parsed.elRects)) p.electrical.rects = parsed.elRects;
      if (Array.isArray(parsed.elViaArrays)) p.electrical.via_arrays = parsed.elViaArrays;
    }
    this.state.view.selectedItem = null;
    this.markProjectDirty(parsed.edit);
    return true;
  }

  redo() {
    const next = this.state.history.redo.pop();
    if (!next) return false;
    const parsed = JSON.parse(next);
    if (parsed.edit === 'region') return this._restoreRegion(parsed, this.state.history.undo);
    const p = this.state.project;
    this.state.history.undo.push(
      JSON.stringify({
        edit: parsed.edit,
        sources: p.sources, sourcePads: p.sourcePads, sourcePadRefs: p.sourcePadRefs, packagePaths: p.packagePaths,
        probes: p.probes,
        pads: p.pads,
        heatsinkBlocks: p.heatsinkBlocks,
        packages: p.packages,
        multistage: p.multistage,
        powerModels: p.nonlinear?.powerModels,
        submodelTarget: p.submodel?.target_source,
        elPorts: p.electrical?.ports, elNetworks: p.electrical?.additional_networks,
        elName: p.electrical?.name, elCurrent: p.electrical?.current_A, elReturn: p.electrical?.return_mode,
        elProfile: p.electrical?.current_profile,
        elP3Current: p.electrical?.p3_current, elDirection: p.electrical?.p3_direction,
        elRects: p.electrical?.rects,
        elViaArrays: p.electrical?.via_arrays,
      })
    );
    p.sources = parsed.sources;
    p.sourcePads = parsed.sourcePads || {};
    p.packagePaths = parsed.packagePaths || {};
    p.sourcePadRefs = parsed.sourcePadRefs || {};
    p.probes = parsed.probes;
    p.pads = parsed.pads;
    p.heatsinkBlocks = parsed.heatsinkBlocks || [];
    if (Array.isArray(parsed.packages)) p.packages = parsed.packages;
    if (Array.isArray(parsed.multistage)) p.multistage = parsed.multistage;
    if (p.nonlinear && parsed.powerModels) p.nonlinear.powerModels = parsed.powerModels;
    if (p.submodel && parsed.submodelTarget != null) p.submodel.target_source = parsed.submodelTarget;
    if (p.electrical) {
      if (Array.isArray(parsed.elNetworks)) p.electrical.additional_networks = parsed.elNetworks;
      if (parsed.elName != null) p.electrical.name = parsed.elName;
      if ('elCurrent' in parsed) p.electrical.current_A = parsed.elCurrent;
      if (parsed.elReturn != null) p.electrical.return_mode = parsed.elReturn;
      p.electrical.current_profile = parsed.elProfile;
      p.electrical.p3_current = parsed.elP3Current;
      p.electrical.p3_direction = parsed.elDirection;
      if (p.electrical.search) delete p.electrical.search.fixed_ratio;
      if (Array.isArray(parsed.elPorts)) p.electrical.ports = parsed.elPorts;
      if (Array.isArray(parsed.elRects)) p.electrical.rects = parsed.elRects;
      if (Array.isArray(parsed.elViaArrays)) p.electrical.via_arrays = parsed.elViaArrays;
    }
    this.state.view.selectedItem = null;
    this.markProjectDirty(parsed.edit);
    return true;
  }

  clearNetworkHighlight() {
    const rt = this.state.electricalRuntime;
    rt.networkHighlight = null;
    rt.pickedNetworkIndex = null;
  }

  /**
   * Mark physical parameters modified: marks existing results stale
   * while PRESERVING previous simulation results for inspection & comparison.
   */
  markProjectDirty(reason = 'project') {
    this.state.projectRevision++;
    const rt = this.state.electricalRuntime;
    if (this.state.result.meshInputKey || rt.meshInputKey)
      this.state.meshInputKey = meshInputKey(this.state.project);
    // Preserve only a manual guide when the edited input cannot change the copper topology.
    const keepGuide = reason === 'ports' || reason === 'excitation' || reason === 'region';
    if (!keepGuide || rt.pickedNetworkIndex !== this.state.view.networkIndex) {
      this.clearNetworkHighlight();
    }
    if (this.state.result.data) {
      const r = this.state.result;
      r.powerOnlyEdits = reason === 'source-power' && (!r.stale || r.powerOnlyEdits === true);
      this.state.result.stale = true;
      if (!thermalPoint(this.state, this.state.view.lastPick)) this.state.view.lastPick = null;
    }
    if (rt.data) {
      rt.stale = true;
      rt.decodedMaps = null;
      this.state.view.fieldOverlayMode = 'temperature';
    }
    this.emit(keepGuide ? 'project' : reason === 'source-power' ? 'geometry' : reason);
  }

  /**
   * Update pure view state (layer switch, 2D/3D tab, moment, colormap, Z-scale, explode).
   * NEVER clears or marks simulation results stale.
   */
  updateView(patch) {
    if (patch.networkIndex != null && patch.networkIndex !== this.state.view.networkIndex) {
      this.clearNetworkHighlight();
    }
    Object.assign(this.state.view, patch);
    // Keep an existing solo view on the selected layer, including layer
    // changes made in 2D or by locating a source. Leave the full stack open.
    if (patch.activeLayer != null && this.state.view.view3d.soloLayer >= 0) {
      this.state.view.view3d.soloLayer = patch.activeLayer;
    }
    this.emit('view');
  }

  updateView3D(patch) {
    Object.assign(this.state.view.view3d, patch);
    if (patch.soloLayer >= 0) this.state.view.activeLayer = patch.soloLayer;
    this.emit('view3d');
  }

  addPickedCurve(curve) {
    if (!curve || !curve.id) return false;
    const list = this.state.view.pickedCurves || [];
    if (list.some((c) => c?.id === curve.id)) return true;
    this.state.view.pickedCurves = [...list, curve];
    this.emit('view');
    return true;
  }

  removePickedCurve(id) {
    this.state.view.pickedCurves = (this.state.view.pickedCurves || []).filter((c) => c.id !== id);
    this.emit('view');
  }

  clearPickedCurves() {
    this.state.view.pickedCurves = [];
    this.emit('view');
  }

  setHideDefaultCurves(hidden) {
    this.state.view.hideDefaultCurves = Boolean(hidden);
    this.emit('view');
  }

  toggleSeriesVisibility(key) {
    if (!key) return;
    const set = new Set(this.state.view.hiddenSeriesKeys || []);
    if (set.has(key)) set.delete(key);
    else set.add(key);
    this.state.view.hiddenSeriesKeys = Array.from(set);
    this.emit('view');
  }

  showAllSeries() {
    this.state.view.hideDefaultCurves = false;
    this.state.view.hiddenSeriesKeys = [];
    this.emit('view');
  }

  setBoardPreview(board) {
    this.state.board = board;
    if (!thermalPoint(this.state, this.state.view.lastPick)) this.state.view.lastPick = null;
    if (board && this.state.view.activeLayer >= board.layers) {
      this.state.view.activeLayer = 0;
      this.state.view.view3d.soloLayer = -1;
    }
    this.emit('board');
  }

  setResult(data, fieldData, summary, inputs) {
    const prevSummary = this.state.result.snapshotSummary;
    this.state.meshInputKey = meshInputKey(this.state.project);
    this.state.result = {
      meshInputKey: this.state.meshInputKey,
      data,
      fieldData: fieldData || null,
      stale: false,
      solvedAt: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
      snapshotAmbient: Number(inputs?.ambient ?? this.state.project.ambient ?? 25),
      snapshotTime: new Date().toISOString(),
      snapshotProbes: (inputs?.probes ?? this.state.project.probes).map(row => row[0]),
      snapshotCases: (inputs?.mode ?? this.state.project.mode) === 'unit'
        ? (inputs?.sources ?? this.state.project.sources).map(row => row[0]) : ['同时发热'],
      snapshotInputs: inputs,
      snapshotMask: fieldData ? boardMask(this.state.board) : undefined,
      snapshotSummary: summary,
      previousSummary: prevSummary,
    };
    this.state.view.momentIdx = pickDefaultMomentIndex(data);
    this.state.view.caseIdx = 0;
    this.state.view.lastPick = null;
    this.state.view.pickedCurves = [];
    this.state.view.hideDefaultCurves = false;
    this.state.view.hiddenSeriesKeys = [];
    this.state.view.chartCursorT = null;
    this.emit('result');
  }

  setElectricalRuntime(action, data, decodedMaps = null, autoHybrid = null) {
    const prev = this.state.electricalRuntime;
    const isPick = action === 'pick';
    if (!isPick && action !== 'coupled') this.state.meshInputKey = meshInputKey(this.state.project);
    this.state.electricalRuntime = {
      meshInputKey: isPick ? prev.meshInputKey : this.state.meshInputKey,
      action: isPick && prev.data ? prev.action : action,
      data: isPick ? prev.data : data,
      // Standalone fields belong to this solve only. Keep large mesh arrays
      // out of electrical summaries, exports and the prior thermal result.
      meshView: isPick ? prev.meshView : ['dc', 'ampacity'].includes(action)
        ? { data: { auto_hybrid: autoHybrid, mixed_mesh: data?.mixed_mesh } } : null,
      decodedMaps: isPick ? prev.decodedMaps : decodedMaps,
      networkHighlight: decodedMaps,
      pickedNetworkIndex: isPick && decodedMaps ? this.state.view.networkIndex : null,
      stale: isPick && prev.stale,
      solvedAt: isPick && prev.data ? prev.solvedAt : new Date().toLocaleTimeString('zh-CN', { hour12: false }),
      highlightViaIndex: null,
      highlightDiagnosticId: null,
      diagFilter: 'all',
    };
    this.emit('electrical');
  }

  clearElectricalRuntime({ clearHighlight = true } = {}) {
    this.state.electricalRuntime = {
      action: null,
      data: null,
      decodedMaps: null,
      networkHighlight: clearHighlight ? null : this.state.electricalRuntime.networkHighlight,
      pickedNetworkIndex: clearHighlight ? null : this.state.electricalRuntime.pickedNetworkIndex,
      stale: false,
      solvedAt: null,
      highlightViaIndex: null,
      highlightDiagnosticId: null,
      diagFilter: 'all',
    };
    if (this.state.view.fieldOverlayMode !== 'temperature') {
      this.state.view.fieldOverlayMode = 'temperature';
    }
    this.emit('electrical');
  }

  clearResult({ clearBoard = false } = {}) {
    if (clearBoard) {
      this.state.board = null;
    }
    this.state.result = {
      data: null,
      fieldData: null,
      stale: false,
      solvedAt: null,
      snapshotAmbient: Number(this.state.project.ambient ?? 25),
      snapshotSummary: null,
      previousSummary: null,
    };
    this.state.electricalRuntime = {
      action: null,
      data: null,
      decodedMaps: null,
      networkHighlight: null,
      pickedNetworkIndex: null,
      stale: false,
      solvedAt: null,
      highlightViaIndex: null,
    };
    this.state.view.fieldOverlayMode = 'temperature';
    this.state.view.networkIndex = 0;
    this.state.view.activeLayer = 0;
    this.state.view.momentIdx = 0;
    this.state.view.caseIdx = 0;
    this.state.view.selectedItem = null;
    this.state.view.selectedComponentRef = null;
    this.state.view.lastPick = null;
    this.state.view.pickedCurves = [];
    this.state.view.hideDefaultCurves = false;
    this.state.view.hiddenSeriesKeys = [];
    this.state.view.chartCursorT = null;
    this.state.view.zoom2d = 1;
    this.state.view.pan2d = [0, 0];
    this.state.view.view3d.soloLayer = -1;
    this.state.history = { undo: [], redo: [] };
    this.emit('result-cleared');
  }

  async loadArchive(rawObj) {
    // Verify and expand before replacing any part of the current workspace.
    const fields = await unpackClouds(rawObj);
    this.loadProject(rawObj, fields);
  }

  loadProject(rawObj, fields = {}) {
    const savedSim = rawObj && typeof rawObj === 'object' ? rawObj.savedSimulation : null;
    const migrated = migrateProjectV061(rawObj);
    if (migrated.pcba) validatePcba(migrated.pcba);
    if (migrated.ecu) {
      validateEcu(migrated.ecu);
      useEcuSettings(migrated);
    }
    delete migrated.savedSimulation;
    delete migrated.savedElectrical;
    delete migrated.workspace;
    this.state.projectRevision++;
    this.state.project = migrated;
    this.state.meshInputKey = meshInputKey(migrated);
    const priorKey = migrated.submodel?.reuse_cache === false && meshInputKey(migrated, true);
    const restoredKey = key => priorKey && priorKey === key ? this.state.meshInputKey : key;
    this.state.history = { undo: [], redo: [] };
    this.state.board = null;
    this.state.measuredCsv = null;
    this.state.view.selectedItem = null;
    this.state.view.selectedComponentRef = null;
    this.clearResult({ clearBoard: true });
    this.state.view.timelineSyncBound = Boolean(migrated.timelineSyncBound);
    if (savedSim && typeof savedSim === 'object' && savedSim.data) {
      this.restoreSavedSimulation({...savedSim, meshInputKey: restoredKey(savedSim.meshInputKey)}, fields);
    }
    const saved = rawObj?.savedElectrical;
    if (['dc', 'ampacity'].includes(saved?.action) && saved.data && typeof saved.data === 'object') {
      Object.assign(this.state.electricalRuntime, {
        meshInputKey: restoredKey(saved.meshInputKey),
        action: saved.action, data: { ...electricalSnapshot(saved.data), ...fields.standalone },
        meshView: fields.standaloneHybrid ? { data: {
          auto_hybrid: fields.standaloneHybrid, mixed_mesh: saved.data.mixed_mesh,
        } } : null,
        decodedMaps: saved.stale ? null : fields.standaloneMaps ?? null,
        stale: Boolean(saved.stale), solvedAt: saved.solvedAt || '已加载',
      });
    }
    this.emit('project-loaded');
  }

  restoreSavedSimulation(savedSim, fields = {}) {
    if (!savedSim || !savedSim.data) return false;
    let fieldData = fields.temperature ?? null;
    if (!fieldData && typeof savedSim.fieldDataB64 === 'string' && savedSim.fieldDataB64.length > 0) {
      try {
        fieldData = decodeFloat32Base64(savedSim.fieldDataB64);
      } catch {
        fieldData = null;
      }
    }
    const cleanData = { ...savedSim.data };
    if (fields.hybrid) cleanData.auto_hybrid = fields.hybrid;
    if (fields.coupled) cleanData.electrical = { ...cleanData.electrical, ...fields.coupled };
    delete cleanData.fieldData;
    this.state.result = {
      data: cleanData,
      meshInputKey: savedSim.meshInputKey,
      fieldData,
      stale: Boolean(savedSim.stale),
      solvedAt: savedSim.solvedAt || '已加载',
      snapshotAmbient: Number(savedSim.snapshotAmbient ?? savedSim.snapshotInputs?.ambient ??
        savedSim.snapshotSummary?.ambient ?? this.state.project.ambient ?? 25),
      snapshotTime: savedSim.snapshotTime || new Date().toISOString(),
      snapshotProbes: Array.isArray(savedSim.snapshotProbes)
        ? savedSim.snapshotProbes
        : (savedSim.snapshotInputs?.probes ?? []).map(row => row[0]),
      snapshotCases: Array.isArray(savedSim.snapshotCases) ? savedSim.snapshotCases : ['同时发热'],
      snapshotInputs: savedSim.snapshotInputs || null,
      snapshotMask: savedSim.snapshotMask,
      snapshotSummary: savedSim.snapshotSummary || null,
      previousSummary: null,
    };
    if (cleanData.electrical && typeof cleanData.electrical === 'object') {
      Object.assign(this.state.electricalRuntime, {
        meshInputKey: savedSim.meshInputKey,
        action: 'coupled', data: cleanData.electrical, stale: this.state.result.stale,
        decodedMaps: this.state.result.stale ? null : fields.coupledMaps ?? null,
        solvedAt: this.state.result.solvedAt,
      });
    }
    const nMoments = cleanData?.fields_meta?.moments || 1;
    const savedMoment = Number(savedSim.momentIdx);
    this.state.view.momentIdx =
      Number.isInteger(savedMoment) && savedMoment >= 0 && savedMoment < nMoments
        ? savedMoment
        : pickDefaultMomentIndex(cleanData);
    this.state.view.caseIdx = 0;
    if (['unified', 'layer', 'timeline', 'locked'].includes(savedSim.scaleMode)) {
      this.state.view.scaleMode = savedSim.scaleMode;
    }
    if (Number.isFinite(savedSim.lockMinC) && Number.isFinite(savedSim.lockMaxC) && savedSim.lockMinC < savedSim.lockMaxC) {
      this.state.view.lockMinC = savedSim.lockMinC;
      this.state.view.lockMaxC = savedSim.lockMaxC;
    } else if (savedSim.scaleMode === 'locked') {
      this.state.view.lockMinC = 25;
      this.state.view.lockMaxC = 125;
    }
    this.state.view.pickedCurves = Array.isArray(savedSim.pickedCurves) ? savedSim.pickedCurves.slice() : [];
    this.state.view.hideDefaultCurves = Boolean(savedSim.hideDefaultCurves);
    this.state.view.hiddenSeriesKeys = Array.isArray(savedSim.hiddenSeriesKeys)
      ? savedSim.hiddenSeriesKeys.slice()
      : [];
    this.state.view.chartCursorT = null;
    return true;
  }

  archiveProject() {
    const raw = this.projectSnapshot({ includeSimulation: true, deferClouds: true });
    return packClouds(raw, this.state.result, this.state.electricalRuntime);
  }

  projectSnapshot({ includeSimulation = false, maxFieldBytes = Infinity, deferClouds = false } = {}) {
    const out = {
      ...this.state.project,
      electrical: serializeElectricalConfig(this.state.project.electrical),
      timelineSyncBound: Boolean(this.state.view.timelineSyncBound),
    };
    const runtime = this.state.electricalRuntime;
    if (includeSimulation && runtime.data && ['dc', 'ampacity'].includes(runtime.action)) {
      out.savedElectrical = {
        action: runtime.action, data: electricalSnapshot(runtime.data),
        meshInputKey: runtime.meshInputKey,
        stale: runtime.stale, solvedAt: runtime.solvedAt,
      };
    }
    if (includeSimulation && this.state.result.data) {
      const res = this.state.result;
      const cleanData = { ...res.data };
      delete cleanData.fieldData;
      // Never persist derived electrical pixel masks or dense Float32 maps in project JSON
      if (cleanData.electrical && typeof cleanData.electrical === 'object') {
        cleanData.electrical = electricalSnapshot(cleanData.electrical);
      }
      const f32 = res.fieldData;
      const includeField = f32 instanceof Float32Array && f32.byteLength > 0 && f32.byteLength <= maxFieldBytes;
      out.savedSimulation = {
        savedAt: new Date().toISOString(),
        solvedAt: res.solvedAt,
        meshInputKey: res.meshInputKey,
        stale: Boolean(res.stale),
        snapshotAmbient: res.snapshotAmbient,
        snapshotTime: res.snapshotTime,
        snapshotProbes: res.snapshotProbes,
        snapshotCases: res.snapshotCases,
        snapshotInputs: res.snapshotInputs,
        snapshotMask: res.snapshotMask,
        snapshotSummary: res.snapshotSummary,
        momentIdx: this.state.view.momentIdx,
        scaleMode: this.state.view.scaleMode,
        lockMinC: this.state.view.lockMinC,
        lockMaxC: this.state.view.lockMaxC,
        pickedCurves: this.state.view.pickedCurves || [],
        hideDefaultCurves: Boolean(this.state.view.hideDefaultCurves),
        hiddenSeriesKeys: Array.isArray(this.state.view.hiddenSeriesKeys) ? this.state.view.hiddenSeriesKeys : [],
        fieldOmittedReason: !includeField && f32 ? 'exceeded_size_cap' : null,
        data: cleanData,
        fieldDataB64: includeField && !deferClouds ? encodeFloat32Base64(f32) : '',
      };
    }
    return out;
  }

  serializeProject(options) {
    const out = this.projectSnapshot(options);
    return JSON.stringify(out, null, out.ecu || out.pcba ? 0 : 2);
  }
}
