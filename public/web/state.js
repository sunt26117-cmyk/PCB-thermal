// Decoupled state store: project (physical inputs) | board (preview geometry) | view (UI/3D/2D camera) | result (immutable solver snapshot)
// Guarantee: mutating `view` (switching layers, 2D/3D, colormap, moment) NEVER clears or invalidates `result`.

import { createDefaultProject, migrateProjectV061 } from './physics-utils.js';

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
      scaleMode: 'unified', // 'unified' | 'layer' | 'locked'
      lockMinC: 25,
      lockMaxC: 125,
      showThermalOverlay: true,
      showSilkscreen: true,
      tool2d: 'select', // 'select' | 'source' | 'probe' | 'pad' | 'inspect'
      selectedItem: null, // { kind: 'source'|'probe'|'pad', index: number }
      selectedComponentRef: null,
      componentSearch: '',
      zoom2d: 1,
      pan2d: [0, 0],
      resultTab: 'curves', // 'curves' | 'hotspots' | 'mix' | 'log' | 'verify'
      lastPick: null,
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
    history: {
      undo: [],
      redo: [],
    },
    busy: false,
    progressText: '',
    measuredCsv: null,
  };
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
    // Default moment: heating end (index 1) if available, otherwise steady (index 0)
    const nMoments = data?.fields_meta?.moments || 1;
    this.state.view.momentIdx = nMoments > 1 ? 1 : 0;
    this.state.view.caseIdx = 0;
    this.state.view.lastPick = null;
    this.emit('result');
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
    this.state.view.activeLayer = 0;
    this.state.view.momentIdx = 0;
    this.state.view.caseIdx = 0;
    this.state.view.selectedItem = null;
    this.state.view.selectedComponentRef = null;
    this.state.view.lastPick = null;
    this.state.view.zoom2d = 1;
    this.state.view.pan2d = [0, 0];
    this.state.view.view3d.soloLayer = -1;
    this.state.history = { undo: [], redo: [] };
    this.emit('result-cleared');
  }

  loadProject(rawObj) {
    const migrated = migrateProjectV061(rawObj);
    this.state.projectRevision++;
    this.state.project = migrated;
    this.state.board = null;
    this.state.measuredCsv = null;
    this.state.view.selectedItem = null;
    this.state.view.selectedComponentRef = null;
    this.clearResult({ clearBoard: true });
    this.emit('project-loaded');
  }

  serializeProject() {
    return JSON.stringify(this.state.project, null, 2);
  }
}
