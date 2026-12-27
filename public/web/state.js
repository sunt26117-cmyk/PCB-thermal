// Decoupled state store: project (physical inputs) | board (preview geometry) | view (UI/3D/2D camera) | result (immutable solver snapshot)
// Guarantee: mutating `view` (switching layers, 2D/3D, colormap, moment) NEVER clears or invalidates `result`.

import {
  createDefaultProject,
  migrateProjectV061,
  encodeFloat32Base64,
  decodeFloat32Base64,
} from './physics-utils.js';
import { serializeElectricalConfig } from './electrical-utils.js';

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
      tool2d: 'select', // 'select' | 'source' | 'probe' | 'pad' | 'inspect' | 'el_pick' | 'el_in' | 'el_out' | 'el_rect'
      selectedItem: null, // { kind: 'source'|'probe'|'pad'|'el_port'|'el_rect', index: number }
      selectedComponentRef: null,
      componentSearch: '',
      zoom2d: 1,
      pan2d: [0, 0],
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
    electricalRuntime: {
      action: null, // 'pick' | 'dc' | 'coupled' | 'ampacity'
      data: null,
      decodedMaps: null, // { layers, ny, nx, mask, J_A_mm2, drop_mV, copper_W, ... }
      networkHighlight: null, // decoded mask from pick or dc/coupled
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
  pushUndo() {
    const p = this.state.project;
    const snap = JSON.stringify({
      sources: p.sources,
      probes: p.probes,
      pads: p.pads,
      heatsinkBlocks: p.heatsinkBlocks,
      packages: p.packages,
      multistage: p.multistage,
      powerModels: p.nonlinear?.powerModels,
      submodelTarget: p.submodel?.target_source,
      elPorts: p.electrical?.ports,
      elRects: p.electrical?.rects,
      elViaArrays: p.electrical?.via_arrays,
    });
    this.state.history.undo.push(snap);
    if (this.state.history.undo.length > 30) this.state.history.undo.shift();
    this.state.history.redo = [];
  }

  undo() {
    const prev = this.state.history.undo.pop();
    if (!prev) return false;
    const p = this.state.project;
    this.state.history.redo.push(
      JSON.stringify({
        sources: p.sources,
        probes: p.probes,
        pads: p.pads,
        heatsinkBlocks: p.heatsinkBlocks,
        packages: p.packages,
        multistage: p.multistage,
        powerModels: p.nonlinear?.powerModels,
        submodelTarget: p.submodel?.target_source,
        elPorts: p.electrical?.ports,
        elRects: p.electrical?.rects,
        elViaArrays: p.electrical?.via_arrays,
      })
    );
    const parsed = JSON.parse(prev);
    p.sources = parsed.sources;
    p.probes = parsed.probes;
    p.pads = parsed.pads;
    p.heatsinkBlocks = parsed.heatsinkBlocks || [];
    if (Array.isArray(parsed.packages)) p.packages = parsed.packages;
    if (Array.isArray(parsed.multistage)) p.multistage = parsed.multistage;
    if (p.nonlinear && parsed.powerModels) p.nonlinear.powerModels = parsed.powerModels;
    if (p.submodel && parsed.submodelTarget != null) p.submodel.target_source = parsed.submodelTarget;
    if (p.electrical) {
      if (Array.isArray(parsed.elPorts)) p.electrical.ports = parsed.elPorts;
      if (Array.isArray(parsed.elRects)) p.electrical.rects = parsed.elRects;
      if (Array.isArray(parsed.elViaArrays)) p.electrical.via_arrays = parsed.elViaArrays;
    }
    this.state.view.selectedItem = null;
    this.markProjectDirty('geometry');
    return true;
  }

  redo() {
    const next = this.state.history.redo.pop();
    if (!next) return false;
    const p = this.state.project;
    this.state.history.undo.push(
      JSON.stringify({
        sources: p.sources,
        probes: p.probes,
        pads: p.pads,
        heatsinkBlocks: p.heatsinkBlocks,
        packages: p.packages,
        multistage: p.multistage,
        powerModels: p.nonlinear?.powerModels,
        submodelTarget: p.submodel?.target_source,
        elPorts: p.electrical?.ports,
        elRects: p.electrical?.rects,
        elViaArrays: p.electrical?.via_arrays,
      })
    );
    const parsed = JSON.parse(next);
    p.sources = parsed.sources;
    p.probes = parsed.probes;
    p.pads = parsed.pads;
    p.heatsinkBlocks = parsed.heatsinkBlocks || [];
    if (Array.isArray(parsed.packages)) p.packages = parsed.packages;
    if (Array.isArray(parsed.multistage)) p.multistage = parsed.multistage;
    if (p.nonlinear && parsed.powerModels) p.nonlinear.powerModels = parsed.powerModels;
    if (p.submodel && parsed.submodelTarget != null) p.submodel.target_source = parsed.submodelTarget;
    if (p.electrical) {
      if (Array.isArray(parsed.elPorts)) p.electrical.ports = parsed.elPorts;
      if (Array.isArray(parsed.elRects)) p.electrical.rects = parsed.elRects;
      if (Array.isArray(parsed.elViaArrays)) p.electrical.via_arrays = parsed.elViaArrays;
    }
    this.state.view.selectedItem = null;
    this.markProjectDirty('geometry');
    return true;
  }

  /**
   * Mark physical parameters modified: marks existing results stale
   * while PRESERVING previous simulation results for inspection & comparison.
   */
  markProjectDirty(reason = 'project') {
    this.state.projectRevision++;
    if (this.state.result.data) {
      this.state.result.stale = true;
    }
    if (this.state.electricalRuntime.data) {
      this.state.electricalRuntime.stale = true;
    }
    this.emit(reason);
  }

  /**
   * Update pure view state (layer switch, 2D/3D tab, moment, colormap, Z-scale, explode).
   * NEVER clears or marks simulation results stale.
   */
  updateView(patch) {
    Object.assign(this.state.view, patch);
    this.emit('view');
  }

  updateView3D(patch) {
    Object.assign(this.state.view.view3d, patch);
    this.emit('view3d');
  }

  addPickedCurve(curve) {
    if (!curve || !curve.id) return false;
    const list = this.state.view.pickedCurves || [];
    const idx = list.findIndex((c) => c.id === curve.id);
    if (idx >= 0) {
      list[idx] = curve;
    } else {
      list.push(curve);
    }
    this.state.view.pickedCurves = list;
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
    if (board && this.state.view.activeLayer >= board.layers) {
      this.state.view.activeLayer = 0;
    }
    this.emit('board');
  }

  setResult(data, fieldData, summary, inputs) {
    const prevSummary = this.state.result.snapshotSummary;
    this.state.result = {
      data,
      fieldData: fieldData || null,
      stale: false,
      solvedAt: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
      snapshotAmbient: Number(this.state.project.ambient ?? 25),
      snapshotTime: new Date().toISOString(),
      snapshotProbes: this.state.project.probes.map((row) => row[0]),
      snapshotCases: this.state.project.mode === 'unit' ? this.state.project.sources.map((row) => row[0]) : ['同时发热'],
      snapshotInputs: inputs,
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

  setElectricalRuntime(action, data, decodedMaps = null) {
    const prev = this.state.electricalRuntime;
    const isPick = action === 'pick';
    this.state.electricalRuntime = {
      action,
      data: isPick ? prev.data : data,
      decodedMaps: isPick ? prev.decodedMaps : decodedMaps,
      networkHighlight: decodedMaps || prev.networkHighlight,
      stale: false,
      solvedAt: new Date().toLocaleTimeString('zh-CN', { hour12: false }),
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
      stale: false,
      solvedAt: null,
      highlightViaIndex: null,
    };
    this.state.view.fieldOverlayMode = 'temperature';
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

  loadProject(rawObj) {
    const savedSim = rawObj && typeof rawObj === 'object' ? rawObj.savedSimulation : null;
    const migrated = migrateProjectV061(rawObj);
    this.state.projectRevision++;
    this.state.project = migrated;
    this.state.board = null;
    this.state.measuredCsv = null;
    this.state.view.selectedItem = null;
    this.state.view.selectedComponentRef = null;
    this.clearResult({ clearBoard: true });
    this.state.view.timelineSyncBound = Boolean(migrated.timelineSyncBound);
    if (savedSim && typeof savedSim === 'object' && savedSim.data) {
      this.restoreSavedSimulation(savedSim);
    }
    this.emit('project-loaded');
  }

  restoreSavedSimulation(savedSim) {
    if (!savedSim || !savedSim.data) return false;
    let fieldData = null;
    if (typeof savedSim.fieldDataB64 === 'string' && savedSim.fieldDataB64.length > 0) {
      try {
        fieldData = decodeFloat32Base64(savedSim.fieldDataB64);
      } catch {
        fieldData = null;
      }
    }
    const cleanData = { ...savedSim.data };
    delete cleanData.fieldData;
    this.state.result = {
      data: cleanData,
      fieldData,
      stale: Boolean(savedSim.stale),
      solvedAt: savedSim.solvedAt || '已加载',
      snapshotAmbient: Number(savedSim.snapshotAmbient ?? this.state.project.ambient ?? 25),
      snapshotTime: savedSim.snapshotTime || new Date().toISOString(),
      snapshotProbes: Array.isArray(savedSim.snapshotProbes)
        ? savedSim.snapshotProbes
        : this.state.project.probes.map((row) => row[0]),
      snapshotCases: Array.isArray(savedSim.snapshotCases) ? savedSim.snapshotCases : ['同时发热'],
      snapshotInputs: savedSim.snapshotInputs || null,
      snapshotSummary: savedSim.snapshotSummary || null,
      previousSummary: null,
    };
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
    this.state.view.pickedCurves = Array.isArray(savedSim.pickedCurves) ? savedSim.pickedCurves.slice() : [];
    this.state.view.hideDefaultCurves = Boolean(savedSim.hideDefaultCurves);
    this.state.view.hiddenSeriesKeys = Array.isArray(savedSim.hiddenSeriesKeys)
      ? savedSim.hiddenSeriesKeys.slice()
      : [];
    this.state.view.chartCursorT = null;
    return true;
  }

  serializeProject({ includeSimulation = false, maxFieldBytes = 24 * 1024 * 1024 } = {}) {
    const out = {
      ...this.state.project,
      electrical: serializeElectricalConfig(this.state.project.electrical),
      timelineSyncBound: Boolean(this.state.view.timelineSyncBound),
    };
    if (includeSimulation && this.state.result.data) {
      const res = this.state.result;
      const cleanData = { ...res.data };
      delete cleanData.fieldData;
      // Never persist derived electrical pixel masks or dense Float32 maps in project JSON
      if (cleanData.electrical && typeof cleanData.electrical === 'object') {
        const { fields: _f, network: _n, ...elMeta } = cleanData.electrical;
        cleanData.electrical = elMeta;
      }
      const f32 = res.fieldData;
      const includeField = f32 instanceof Float32Array && f32.byteLength > 0 && f32.byteLength <= maxFieldBytes;
      out.savedSimulation = {
        savedAt: new Date().toISOString(),
        solvedAt: res.solvedAt,
        stale: Boolean(res.stale),
        snapshotAmbient: res.snapshotAmbient,
        snapshotTime: res.snapshotTime,
        snapshotProbes: res.snapshotProbes,
        snapshotCases: res.snapshotCases,
        snapshotInputs: res.snapshotInputs,
        snapshotSummary: res.snapshotSummary,
        momentIdx: this.state.view.momentIdx,
        scaleMode: this.state.view.scaleMode,
        pickedCurves: this.state.view.pickedCurves || [],
        hideDefaultCurves: Boolean(this.state.view.hideDefaultCurves),
        hiddenSeriesKeys: Array.isArray(this.state.view.hiddenSeriesKeys) ? this.state.view.hiddenSeriesKeys : [],
        fieldOmittedReason: !includeField && f32 ? 'exceeded_size_cap' : null,
        data: cleanData,
        fieldDataB64: includeField ? encodeFloat32Base64(f32) : '',
      };
    }
    return JSON.stringify(out, null, 2);
  }
}
