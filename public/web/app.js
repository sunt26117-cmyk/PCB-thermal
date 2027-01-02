// BLDC PCB Thermal CAE v1.0.0 — Main Workbench Controller
// Connects StateStore, Pyodide FVM Worker (/bridge.js), 2D Editor, Three.js 3D Viewer, and Charts.

import { drawViaHistory, filterVias, importedViaSummary, parseViaHistoryIndices, pickViaChartStep, platedSlotTable, sectionHTML,
  viaHistory, viaHistoryMoment, viaPeaks } from './via-inspector.js';
import { editPadGroup, validatePackagePaths } from './source-pads.js';
import { meshInputKey, StateStore } from './state.js';
import { bindDeviceGeometryEditor, powerModelLabel } from './device-geometry.js';
import { boardThumbnail, createProjectLibrary } from './project-library.js';
import { createProjectLibraryUI } from './project-library-ui.js';
import { confirmAction, setupDialogs, selectPowerTab, renderCauerDiagram } from './modal.js';
import { cancelledMixedReview, matchesCancelledReview, createMeshReview, decodeThermalMesh, mixedOverlayTooLarge, preparedMeshOverlay, selectThermalMesh } from './thermal-mesh.js';
import './electrical-panel.js';
import { adaptiveFallbackLabel, adaptiveResultSolver, adaptiveSolverLabel, autoTimeStepLabel,
  completedSolverReport, directBudgetLabel, mixedRoute, picardStepLabel, progressCgLabel,
  actualTransientBackend, amgxHint, desktopHardwareLabel, effectiveSolverProject, gpuEnclosureHint, largeCpuHint,
  supportsSolverPolicy, solverRouteLabel,
  formatSolverProbe, isSolverProbe, progressGpuSolverLabel, recommendSolver, selectTransientBackend,
  enclosureUpgradeHint, largeSchurBorder, solverProbeAvailability, solverSettingsSnapshot, updateSolverSettings, variableEnclosureBorder } from './solver-choice.js';
import { validateProjectFile, saveRecovery, readRecovery, componentCategory, largeThermalPad, nextRegionName, fitRegion } from './project-tools.js';
import { resultCsv, calculationReport, downloadResult, solvedMesh } from './result-export.js';
import { PCBEditor2D } from './canvas2d.js';
import { markerRect } from './canvas-geometry.js';
import { PCBViewer3D } from './viewer3d.js';
import { renderColorbar, renderCouplingMatrix, renderTransientChart } from './charts.js';
import { isUnitResponse, mixProbeTemperatures, solvedVerdict, steadyOnly } from './thermal-response.js';
import { initUiShell, unlockAudio, playSolveSound, refreshRunButtonLabel } from './ui-shell.js';
import { parseProfileFile, buildMultistageFromTable, powerProfileStats } from './profile-import.js';
import { inspectP3Table, mergeP3Tables, p3PowerFrame, timeUnits, validateP3Schedule, wattUnits } from './p3-power.js';
import { parseMeasuredCsv } from './measured-csv.js';
import { parsePackageLibrary } from './package-library.js';
import { setupPackageLibrary } from './package-library-ui.js';
import { initEcu, ecuResults } from './ecu-ui.js';
import { initPcba } from './pcba-ui.js';
import { ecuBoundary, ecuSummary, useEcuSettings, checkTim } from './ecu-model.js';
import { independentThermalRequest } from './physics-utils.js';
import { p3DcRequest, p3FeedbackFrame, p3FeedbackLines, p3HasPowerLaw } from './p3-feedback.js';
import { currentControls, editP3Current } from './p3-current-ui.js';
import { thermalRomDiagnostics, thermalRomEligible, thermalRomRequest } from './thermal-rom.js';
import { resetThermalScope, thermalJobRequest, thermalReuseReport } from './thermal-reuse.js';
import { automaticHybridRequest, automaticHybridSummary, initAutomaticHybrid, initHybridPatch, pureRegularGpuRequest } from './hybrid-patch.js';
import { estimateHybridSizes, HYBRID_QUALITY_LABELS, hybridPeakCurrent, hybridSizeText,
  normalizeHybridQuality, validHybridSizes } from './hybrid-quality.js';
import { initSignalIntegrity } from './signal-integrity.js';
import {
  CONVECTION_PRESETS,
  ENCLOSURE_MATERIAL_PRESETS,
  HEATSINK_MATERIALS,
  MATERIAL_PRESETS,
  STOP_REASON_LABELS,
  CAUER_MAX_STAGES,
  BUK7Q6R0_CAUER,
  CAUER_PRESETS,
  buildCauerSolverDict,
  buildSourceAuditRows,
  buildStarterBoardItems,
  checkThicknessClosure,
  computeFieldBounds,
  computeFieldColorRange,
  localFieldMetadata,
  computeHeatsinkEquivalent,
  computeMeshPresetsAndStats,
  createCauerPackage,
  createDefaultProject,
  evaluateThermalVerdict,
  formatPeakMemory,
  formatSubmodelFlux,
  formatSubmodelMesh,
  formatSubmodelSolver,
  submodelDesktopOptions,
  getPackageName,
  normalizeCauerPackage,
  parsePowerCsv,
  parsePowerTable,
  lookupPower,
  totalHeatPower,
  snapshotHeatPower,
  formatHeatPower,
  shuntPowerInput,
  parseRdsOnTable,
  rdsTableText,
  thermalInputs,
  pruneOrphanedSourceBindings,
  rebalanceGaps,
  recommendMeshForBoard,
  recommendSnapshotStep,
  computeProjectTotalDuration,
  estimateSnapshotFrames,
  formatTimeLabel,
  findClosestTransientMoment,
  summarizeCauerStages,
  validateEnclosureClearance,
  validateEnvironmentCombo,
  verificationRequest,
  recommendStackup,
} from './physics-utils.js';
import { boardHotspots, boardPointCurve, thermalFill, thermalGeometry, thermalPoint } from './thermal-geometry.js';
import {
  createDefaultElectrical,
  fixedTreeCoefficients,
  schurBorderForProject,
  variableCopperCandidate,
  pulseReuseCandidate,
  activeNetwork,
  revalidateElectricalPorts,
  buildElectricalPayload,
  readElectricalLimit,
  sourceEdgeResultLabel,
  sourcePatchCandidate,
  sourcePatchResultLabel,
  netCoarsenCandidate,
  netCoarsenResultLabel,
  highLossCandidate,
  highLossResultLabel,
  configureElectricalRun, electricalRomEligible, reportableAmpacity, standaloneElectricalView,
  bindStageArchiveOption,
  renderStageArchive,
  decodeElectricalMaps,
  buildElectricalCsv, setCpuOption, networkCurrent, validateProfiles, setReturnMode,
} from './electrical-utils.js';

import { parseCurrentTable, currentTableText, readCurrentTableFile } from './current-table.js';

function ensureElectrical() {
  const p = store.state.project;
  if (!p.electrical || typeof p.electrical !== 'object') {
    p.electrical = createDefaultElectrical();
  }
  return p.electrical;
}

function currentNetwork() {
  return activeNetwork(ensureElectrical(), store.state.view.networkIndex);
}

function selectNetwork(index) {
  const rt = store.state.electricalRuntime;
  if (index !== store.state.view.networkIndex) {
    resetPickStatus();
    if (store.state.view.selectedItem?.kind === 'el_port') store.updateView({selectedItem:null});
  }
  rt.highlightDiagnosticId = null;
  rt.highlightViaIndex = null;
  rt.diagFilter = 'all';
  store.updateView({ networkIndex: index });
  syncElectricalForm();
  renderAllViews();
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

const $ = (id) => document.getElementById(id);
const store = new StateStore();

let editor2d = null;
let viewer3d = null;
let pcbaPanel = null;
let toastTimer = 0;
let previewSeq = 0;
const hybridPreviewInputs = new WeakMap();
let networkPickSeq = 0;
let workProgress = null;
let hybridPatchApi = null;
let hybridWinDraft = null;
let lastSolve = null;
let lastRunDiagnostics = null;
let desktopPollTimer = 0;
let desktopPollInFlight = false;
let desktopPollBound = false;
let recoveryTimer = 0;
let projectLibrary = null;
let signalPanel = null;
let syncAutomaticHybrid;
let playTimer = 0;
let solverRecommendation = null;
let meshPreview = null;
let stoppedMesh = null; // Local to this view. Never serialize or use as a solve input.
// Explicit one-run consent for writing local input and board data.
let stageArchiveOption;
let solverProbePending = false;
let solverProbeError = null;

function newJobId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `job_${Date.now()}_${Math.random().toString(16).slice(2, 10)}`;
}

const BACKEND_REQ_LABELS = {
  auto: '自动选择 GPU',
  cpu: '仅 CPU',
  gpu: '优先 NVIDIA GPU',
};

function requestedBackendLabel(prog) {
  const key = prog?.requested_backend;
  if (!key) return '';
  if (['mixed','independent'].includes(prog.thermal_mesh)) return ({
    auto: 'CPU 自动', direct: '直接法', cg: '迭代法', amgcl: 'AMGCL',
    mkl: 'MKL PARDISO', amgx: 'NVIDIA AMGX', cudss: 'cuDSS',
  })[key] || key;
  return BACKEND_REQ_LABELS[key] || key;
}

const MESH_SHORT_LABELS = {
  independent: 'P3 独立分层 · ',
  mixed: '整板混合网格 · ',
  quadtree: '四叉树 · ',
  regular: '',
  board: '',
  full_fine: '整板细网格 · ',
};

function formatEtaClock(sec) {
  const s = Math.max(0, Math.round(Number(sec) || 0));
  if (s < 60) return `${s} 秒`;
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

function fmtMiB(bytes) {
  return Number.isFinite(bytes) ? `${(bytes / 1048576).toFixed(0)} MiB` : '—';
}

function fmtGiBFromMiB(mib) {
  return Number.isFinite(mib) ? `${(mib / 1024).toFixed(1)}` : '—';
}

function setTextIfChanged(el, text) {
  if (!el) return;
  const next = String(text ?? '');
  if (el.textContent !== next) el.textContent = next;
}

function formatElapsedMMSS(sec) {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

let _lastEngineChipMs = 0;

function syncEngineChip(info = null, { force = false } = {}) {
  const dot = $('engineChipDot');
  const label = $('engineChipSummary');
  const off = $('offline');
  if (!dot && !label) return;
  const state = off?.dataset?.state || 'loading';
  if (dot && dot.dataset.state !== state) dot.dataset.state = state;
  if (!label) return;
  const now = performance.now();
  if (!force && store.state.busy && now - _lastEngineChipMs < 1500) return;
  _lastEngineChipMs = now;
  const isNative = Boolean(window.__NATIVE_DESKTOP__);
  if (state === 'ready') {
    if (isNative) {
      const mem = info?.solver?.current;
      const memTxt = Number.isFinite(mem) ? ` · ${fmtMiB(mem)}` : '';
      setTextIfChanged(label, `64-bit${memTxt}`);
    } else {
      setTextIfChanged(label, 'Pyodide 就绪');
    }
  } else if (state === 'error') {
    setTextIfChanged(label, '引擎异常');
  } else {
    setTextIfChanged(label, isNative ? '连接中…' : '加载中…');
  }
}

function updateMemoryChip(info) {
  const panel = $('nativeMemory');
  if (!panel || !window.__NATIVE_DESKTOP__ || !info) return;
  panel.hidden = false;
  setTextIfChanged(panel, `主进程 ${fmtMiB(info.launcher?.current)} · 求解进程 ${fmtMiB(info.solver?.current)} · 求解峰值 ${fmtMiB(info.solver?.peak)}`);
  syncEngineChip(info);
}

function computeTransientEta(wp, prog) {
  if (!wp || !prog) return null;
  const staleS = Number(prog.stale_s ?? 0);
  if (staleS > 6) return '正在估算';
  const cur = Number(prog.sim_time_s);
  const total = Number(prog.sim_time_total_s);
  if (!Number.isFinite(cur) || !Number.isFinite(total) || total <= 0 || cur >= total) {
    return null;
  }
  const samples = wp.etaSamples;
  if (!Array.isArray(samples) || samples.length < 2) return '正在估算';
  const first = samples[0];
  const last = samples[samples.length - 1];
  const dw = last.wall - first.wall;
  const ds = last.sim - first.sim;
  if (dw < 1.0 || ds <= 0) return '正在估算';
  const rate = ds / dw;
  if (!Number.isFinite(rate) || rate <= 0) return '正在估算';
  const eta = (total - cur) / rate;
  if (!Number.isFinite(eta) || eta < 0 || eta > 86400) return '正在估算';
  return `约 ${formatEtaClock(eta)}`;
}

function buildHardwareText(prog, info, meshPhase) {
  const tel = info?.telemetry;
  const cpu = tel?.cpu || {};
  const gpu = tel?.gpu || {};
  const threads = cpu.configured_threads ?? '—';
  const coresText = cpu.cores_used == null ? '采样中' : `${Number(cpu.cores_used).toFixed(1)} 核`;
  const memCur = fmtMiB(info?.solver?.current);
  const memPeak = fmtMiB(info?.solver?.peak);
  const memPart = `内存 ${memCur}/${memPeak}`;
  if (meshPhase === 'paused') return `热网格已就绪 · 等待确认 · ${memPart}`;
  if (meshPhase === 'preparing') return `建网准备 · 实测 ${coresText} · ${memPart}`;

  const actual = prog?.actual_backend || null;
  const gpuSolver = progressGpuSolverLabel(prog);
  const requested = prog?.requested_backend || null;
  const fallbackLabel = prog?.fallback_label || null;
  const cpuFallback = fallbackLabel && requested && requested !== 'cpu' ? ` · 回退：${fallbackLabel}` : '';
  const cpuName = prog?.cpu_backend_label || info?.backend || 'CPU';
  const meshPrefix = MESH_SHORT_LABELS[prog?.thermal_mesh] || '';

  if (gpuSolver && gpu.available) {
    const gpuMem = `${fmtGiBFromMiB(gpu.mem_used_mb)}/${fmtGiBFromMiB(gpu.mem_total_mb)} GB`;
    const utilTxt = gpu.util_pct != null ? `${gpu.util_pct}%` : '—';
    const tempTxt = gpu.temp_c != null ? ` · ${gpu.temp_c}°C` : '';
    const mixTxt = actual === 'mixed' ? '（混合 CPU）' : '';
    return `GPU · ${gpu.name || 'NVIDIA'} · ${gpuSolver}${mixTxt} · ${utilTxt} · ${gpuMem}${tempTxt} · ${memPart}`;
  }
  if (gpuSolver) {
    const mixTxt = actual === 'mixed' ? '（混合 CPU）' : '';
    return `GPU · ${prog?.gpu_device_name || 'NVIDIA'} · ${gpuSolver}${mixTxt} · 遥测不可用 · ${memPart}`;
  }

  const solverTxt = adaptiveSolverLabel(prog);
  if (solverTxt) {
    const fb = prog.adaptive_fallback ? ` · ${adaptiveFallbackLabel(prog)}` : '';
    if (prog.adaptive_solver === 'direct' && prog.thermal_mesh === 'quadtree') {
      return `CPU · 四叉树直接法 · ${cpuName}${cpuFallback} · ${memPart}${fb}`;
    }
    return [`CPU · ${meshPrefix}${solverTxt}${cpuFallback}${fb}`,
      progressCgLabel(prog), `实测 ${coresText}`, memPart].filter(Boolean).join(' · ');
  }

  if (['mixed','independent'].includes(prog?.thermal_mesh) && !actual) return `${meshPrefix}后端待确认 · ${memPart}`;
  return `CPU · ${meshPrefix}${cpuName}${cpuFallback} · ${threads} 线程 · ${coresText} · ${memPart}`;
}

function buildCompactHwSlot(prog, info, meshPhase) {
  if (meshPhase === 'paused') return '待确认网格';
  if (meshPhase === 'preparing') return '建网准备';
  const gpuSolver = progressGpuSolverLabel(prog);
  const memCur = Number.isFinite(info?.solver?.current) ? fmtMiB(info.solver.current) : '';
  const cores = info?.telemetry?.cpu?.cores_used;
  const tag = gpuSolver ? 'GPU' : (cores != null ? `${Number(cores).toFixed(1)} 核` : 'CPU');
  return memCur ? `${tag} · ${memCur}` : tag;
}

function detailedBackendLabel(prog, cpuName) {
  const gpu = progressGpuSolverLabel(prog);
  const mesh = MESH_SHORT_LABELS[prog?.thermal_mesh] || '';
  if (gpu) return mesh + (prog.actual_backend === 'mixed' ? `GPU（${gpu}）+ CPU` : `GPU · ${gpu}`);
  const adaptive = adaptiveSolverLabel(prog);
  if (adaptive) return `CPU · ${mesh}${adaptive}`;
  if (['mixed','independent'].includes(prog?.thermal_mesh)) return mesh + (prog.status ? '未记录后端' : '后端待确认');
  return prog?.actual_backend === 'cpu' ? `CPU · ${cpuName || '常规 CPU'}` : cpuName || '—';
}

function renderTimelineItems(ul, phases) {
  if (!ul) return;
  const list = Array.isArray(phases) ? phases : [];
  if (!list.length) {
    if (ul.children.length) ul.replaceChildren();
    return;
  }
  const existing = new Map();
  for (const li of [...ul.children]) {
    if (li.dataset.phaseKey) existing.set(li.dataset.phaseKey, li);
  }
  const nextNodes = list.map((ph, idx) => {
    const key = String(ph.id || ph.label || idx);
    const st = ph.status || 'pending';
    const icon = st === 'done' ? '✓' : st === 'active' ? '●' : st === 'stopped' ? '■' : '○';
    const cls = `sp-timeline-item ${st === 'done' ? 'is-done' : st === 'active' ? 'is-active' : st === 'stopped' ? 'is-stopped' : 'is-pending'}`;
    const labelTxt = `${icon} ${ph.label || ph.id || ''}`;
    const durTxt = Number.isFinite(ph.elapsed_s) ? `~${Number(ph.elapsed_s).toFixed(1)}s` : '';
    let li = existing.get(key);
    if (!li) {
      li = document.createElement('li');
      li.dataset.phaseKey = key;
      const sLabel = document.createElement('span');
      const sDur = document.createElement('span');
      sDur.className = 'mono';
      li.append(sLabel, sDur);
    }
    if (li.className !== cls) li.className = cls;
    setTextIfChanged(li.firstElementChild, labelTxt);
    setTextIfChanged(li.lastElementChild, durTxt);
    return li;
  });
  // Only mutate child order if keys or length changed
  const sameOrder = ul.children.length === nextNodes.length &&
    nextNodes.every((n, i) => ul.children[i] === n);
  if (!sameOrder) ul.replaceChildren(...nextNodes);
}

function reconcileMetaLines(container, lines) {
  if (!container) return;
  const targetLen = lines.length;
  while (container.children.length < targetLen) {
    const div = document.createElement('div');
    div.className = 'sp-meta-line';
    container.append(div);
  }
  while (container.children.length > targetLen) {
    container.lastElementChild.remove();
  }
  for (let i = 0; i < targetLen; i++) {
    setTextIfChanged(container.children[i], lines[i]);
  }
}

function renderSolveProgressPanel({ clockOnly = false } = {}) {
  const panel = $('solveProgressPanel');
  const wp = workProgress;
  if (!wp) {
    if (panel) panel.hidden = true;
    return;
  }
  const nowMs = performance.now();
  const seconds = (nowMs - wp.start) / 1000;
  const wholeSec = Math.floor(seconds);
  const isNative = Boolean(window.__NATIVE_DESKTOP__);
  const prog = isNative ? wp.latestProgress : null;
  const info = isNative ? wp.latestInfo : null;
  const paused = wp.meshVersion?.paused && !wp.cancelled;
  const meshPhase = paused ? 'paused' : prog?.phase_id === 'thermal_mesh' || (wp.meshReview && !prog)
    ? 'preparing' : '';

  // Deterministic bar fraction ONLY when an exact denominator exists.
  let fraction = null;
  if (prog && Number.isFinite(Number(prog.sim_time_total_s)) && Number(prog.sim_time_total_s) > 0 && prog.sim_time_s != null) {
    fraction = Math.max(0, Math.min(1, Number(prog.sim_time_s) / Number(prog.sim_time_total_s)));
  } else if (prog && Number.isFinite(Number(prog.frames_total)) && Number(prog.frames_total) > 0 && prog.frames_done != null) {
    fraction = Math.max(0, Math.min(1, Number(prog.frames_done) / Number(prog.frames_total)));
  }

  // Always update integer-second clock text cleanly (1 Hz)
  if ($('workProgressText') && (wholeSec !== wp.lastWholeSec || !clockOnly)) {
    const hdrLabel = paused ? '已暂停 · 请检查热网格' : prog?.phase_label || wp.stage;
    const fallbackEst = wp.previousMs == null
      ? ''
      : wp.previousMs / 1000 - seconds > 0
        ? ` · 剩约 ${Math.ceil(wp.previousMs / 1000 - seconds)} s`
        : ' · 超上次用时';
    setTextIfChanged($('workProgressText'), `${hdrLabel} · ${formatElapsedMMSS(seconds)}${isNative ? '' : fallbackEst}`);
  }
  wp.lastWholeSec = wholeSec;

  if (!panel) return;
  if (!isNative) {
    panel.hidden = true;
    return;
  }

  panel.hidden = false;
  const phaseTitle = $('spPhaseTitle');
  const subPill = $('spSubState');
  const elapsedEl = $('spElapsed');
  const barFill = $('spBarFill');
  const metricsEl = $('spMetrics');
  const mSim = $('spMetricSim');
  const mStep = $('spMetricStep');
  const mEta = $('spMetricEta');
  const mHw = $('spMetricHw');
  const hwRow = $('spHardwareRow');
  const backendText = $('spBackendText');
  const drawer = $('spDetailDrawer');
  const toggleBtn = $('btnSpToggle');

  const elapsedStr = fraction !== null
    ? `${formatElapsedMMSS(seconds)} · ${Math.round(fraction * 100)}%`
    : formatElapsedMMSS(seconds);
  setTextIfChanged(elapsedEl, elapsedStr);
  if (clockOnly) return;

  if (phaseTitle) {
    let titleTxt;
    if (prog && prog.phase_index && prog.phase_total && prog.phase_label) {
      titleTxt = prog.phase_total > 1
        ? `阶段 ${prog.phase_index}/${prog.phase_total} · ${prog.phase_label}`
        : prog.phase_label;
    } else if (prog && prog.phase_label) {
      titleTxt = prog.phase_label;
    } else {
      titleTxt = wp.stage || '正在准备求解…';
    }
    setTextIfChanged(phaseTitle, titleTxt);
  }

  const staleS = Number(prog?.stale_s ?? 0);
  const isStale = Boolean(prog && staleS > 6 && !paused);
  const subState = prog?.sub_state || prog?.message || '';
  if (subPill) {
    if (paused) {
      subPill.hidden = false;
      subPill.classList.add('is-probe');
      setTextIfChanged(subPill, '已暂停 · 等待确认网格');
    } else if (subState && isStale) {
      subPill.hidden = false;
      subPill.classList.remove('is-probe');
      setTextIfChanged(subPill, `${subState} · 底层稀疏求解计算中…`);
    } else if (isStale) {
      subPill.hidden = false;
      subPill.classList.remove('is-probe');
      setTextIfChanged(subPill, '底层稀疏求解计算中…');
    } else if (subState) {
      subPill.hidden = false;
      subPill.classList.add('is-probe');
      setTextIfChanged(subPill, subState);
    } else {
      subPill.hidden = true;
      setTextIfChanged(subPill, '');
    }
  }

  if (barFill) {
    barFill.classList.remove('is-stale');
    if (fraction !== null) {
      barFill.classList.remove('indeterminate');
      const nextW = `${(fraction * 100).toFixed(1)}%`;
      if (barFill.style.width !== nextW) barFill.style.width = nextW;
    } else {
      if (barFill.style.width) barFill.style.width = '';
      barFill.classList.add('indeterminate');
    }
  }

  // Fixed 4-slot metrics grid — empty slots stay '—' so nothing jumps horizontally or vertically
  let simTxt = '—';
  if (prog && Number(prog.sim_time_total_s) > 0 && prog.sim_time_s != null) {
    simTxt = `${Number(prog.sim_time_s).toFixed(2)} / ${Number(prog.sim_time_total_s).toFixed(2)} s`;
  } else if (prog && Number(prog.frames_total) > 0 && prog.frames_done != null && prog.phase_id === 'pack') {
    simTxt = `${prog.frames_done} / ${prog.frames_total} 帧`;
  }
  const stepParts = [];
  if (prog && prog.accepted_steps != null) stepParts.push(`${prog.accepted_steps} 步`);
  if (prog && prog.picard_iteration != null && prog.picard_iteration > 0) stepParts.push(`P${prog.picard_iteration}`);
  const stepTxt = stepParts.length ? stepParts.join(' · ') : '—';
  const etaTxt = computeTransientEta(wp, prog) || '—';

  setTextIfChanged(mSim, simTxt);
  setTextIfChanged(mStep, stepTxt);
  setTextIfChanged(mEta, etaTxt);
  if (metricsEl) {
    setTextIfChanged(metricsEl, `已用 ${formatElapsedMMSS(seconds)} · ${simTxt !== '—' ? simTxt : wp.stage || ''}`);
  }

  const phaseKey = `${prog?.phase_id || ''}|${prog?.actual_backend || ''}|${meshPhase}`;
  const allowTel = !wp.lastTelemetryPaintMs || phaseKey !== wp.lastTelPhaseKey || (nowMs - wp.lastTelemetryPaintMs >= 1500);
  if (allowTel) {
    wp.lastTelemetryPaintMs = nowMs;
    wp.lastTelPhaseKey = phaseKey;
    setTextIfChanged(mHw, buildCompactHwSlot(prog, info, meshPhase));
    if (hwRow && backendText) {
      hwRow.hidden = !wp.expanded;
      if (wp.expanded) {
        setTextIfChanged(backendText, [buildHardwareText(prog, info, meshPhase), !meshPhase && prog?.amgcl_reason].filter(Boolean).join(' · '));
      }
    }
  } else if (hwRow) {
    hwRow.hidden = !wp.expanded;
  }

  if (toggleBtn) {
    const expStr = String(Boolean(wp.expanded));
    if (toggleBtn.getAttribute('aria-expanded') !== expStr) {
      toggleBtn.setAttribute('aria-expanded', expStr);
    }
    setTextIfChanged(toggleBtn, wp.expanded ? '收起阶段 ▴' : '展开阶段 ▾');
  }
  if (drawer) {
    drawer.hidden = !wp.expanded;
    if (wp.expanded) {
      renderTimelineItems($('spTimelineList'), prog?.phases || []);
      const metaEl = $('spDetailMeta');
      if (metaEl && allowTel) {
        const tel = info?.telemetry;
        const cpu = tel?.cpu || {};
        const gpu = tel?.gpu || {};
        const reqLabel = requestedBackendLabel(prog) || '—';
        const actLabel = meshPhase ? '尚未开始热求解' : detailedBackendLabel(prog, prog?.cpu_backend_label || info?.backend);
        const gpuDetail = gpu.available
          ? `${gpu.name}（整卡 ${gpu.util_pct ?? '—'}% · 显存 ${fmtGiBFromMiB(gpu.mem_used_mb)}/${fmtGiBFromMiB(gpu.mem_total_mb)} GB${gpu.temp_c != null ? ` · ${gpu.temp_c}°C` : ''}）`
          : `不可用（${gpu.reason || '无可用 NVIDIA NVML'}）`;
        const coarsen = netCoarsenResultLabel(prog?.net_coarsen ?? wp.meshVersion?.payload?.net_coarsen);
        const lines = [
          `请求后端：${reqLabel} · 实际后端：${actLabel}`,
          prog?.message,
          coarsen ? `远处铜边网格：${coarsen}` : null,
          prog?.fallback_label ? `回退原因：${prog.fallback_label}` : null,
          prog?.amgcl_reason,
          adaptiveFallbackLabel(prog),
          progressCgLabel(prog),
          directBudgetLabel(prog),
          `CPU：配置 ${cpu.configured_threads ?? '—'} 线程 · 实测占用 ${cpu.cores_used == null ? '采样中' : `${Number(cpu.cores_used).toFixed(2)} 核`}`,
          `GPU 整卡遥测：${gpuDetail}`,
          `内存：求解进程 ${fmtMiB(info?.solver?.current)}（峰值 ${fmtMiB(info?.solver?.peak)}） · 主进程 ${fmtMiB(info?.launcher?.current)}`,
          prog ? `最后进度更新：${Number(prog.stale_s ?? 0).toFixed(1)} 秒前 · 阶段耗时为近似值` : null,
        ].filter(Boolean);
        reconcileMetaLines(metaEl, lines);
      }
    }
  }
}

function tickElapsedProgress() {
  renderSolveProgressPanel({ clockOnly: true });
}

function renderWorkProgress() {
  renderSolveProgressPanel();
}

function setWorkStage(stage, previousMs = null) {
  if (!workProgress) return;
  workProgress.stage = stage;
  workProgress.previousMs = previousMs;
  renderWorkProgress();
}

function applyDesktopStatus(info) {
  if (!info) return;
  updateMemoryChip(info);
  const wp = workProgress;
  if (!wp) return;
  // Strictly ignore progress belonging to any other job or superseded project revision.
  if (wp.revision !== store.state.projectRevision) return;
  if (info.progress && info.progress.job_id && info.progress.job_id !== wp.jobId) return;
  if (info.active_job_id && info.active_job_id !== wp.jobId) return;

  wp.latestInfo = info;
  if (info.progress && info.progress.job_id === wp.jobId) {
    const p = info.progress;
    const backendKey = `${p.actual_backend || ''}|${p.fallback_reason || ''}`;
    if (p.phase_id !== wp.etaLastPhase || backendKey !== wp.etaLastBackend) {
      wp.etaSamples = [];
      wp.etaLastPhase = p.phase_id;
      wp.etaLastBackend = backendKey;
    }
    const staleS = Number(p.stale_s ?? 0);
    if (staleS <= 6 && Number(p.sim_time_total_s) > 0 && p.sim_time_s != null) {
      const wallS = performance.now() / 1000;
      const simS = Number(p.sim_time_s);
      const last = wp.etaSamples[wp.etaSamples.length - 1];
      if (!last || simS > last.sim) {
        wp.etaSamples.push({ wall: wallS, sim: simS });
        const cutoff = wallS - 20.0;
        while (wp.etaSamples.length > 2 && (wp.etaSamples[0].wall < cutoff || wp.etaSamples.length > 40)) {
          wp.etaSamples.shift();
        }
      }
    }
    wp.latestProgress = wp.variableCopper && p.adaptive_solver === 'cg+amgcl'
      ? { ...p, variable_copper: true } : p;
    if (wp.meshReview && !wp.cancelled) void wp.meshReview.update(p);
  }
  renderSolveProgressPanel();
}

async function pollDesktopStatusOnce() {
  if (desktopPollInFlight || document.hidden || !window.__NATIVE_DESKTOP__ || !window.readDesktopStatus) return;
  const wp = workProgress;
  if (!wp) {
    stopDesktopStatusPolling();
    return;
  }
  desktopPollInFlight = true;
  try {
    const info = await window.readDesktopStatus(AbortSignal.timeout(3000), wp.jobId);
    if (info && workProgress === wp) {
      applyDesktopStatus(info);
    }
  } catch {
    // Polling error must never interrupt solving
  } finally {
    desktopPollInFlight = false;
  }
}

function handleDesktopVisibility() {
  if (!document.hidden && workProgress && window.__NATIVE_DESKTOP__) {
    pollDesktopStatusOnce();
  }
}

function startDesktopStatusPolling() {
  if (!window.__NATIVE_DESKTOP__ || !window.readDesktopStatus) return;
  if (!desktopPollBound) {
    document.addEventListener('visibilitychange', handleDesktopVisibility);
    desktopPollBound = true;
  }
  stopDesktopStatusPolling();
  desktopPollTimer = setInterval(pollDesktopStatusOnce, 500);
  pollDesktopStatusOnce();
}

function stopDesktopStatusPolling() {
  if (desktopPollTimer) {
    clearInterval(desktopPollTimer);
    desktopPollTimer = 0;
  }
}

function primeDesktopMemoryOnce() {
  if (!window.__NATIVE_DESKTOP__ || !window.readDesktopStatus) return;
  window.readDesktopStatus(AbortSignal.timeout(3000))
    .then((info) => updateMemoryChip(info))
    .catch(() => {});
}

async function finalizeAndArchiveProgress(jobId, status, errorMsg = '') {
  const wp = workProgress;
  let archived = null;
  if (window.__NATIVE_DESKTOP__ && window.readDesktopStatus && jobId) {
    try {
      const info = await window.readDesktopStatus(AbortSignal.timeout(1500), jobId);
      if (info) {
        updateMemoryChip(info);
        if (info.last_run && info.last_run.job_id === jobId) {
          archived = {
            ...info.last_run,
            telemetry: info.telemetry || null,
          };
        }
      }
    } catch {
      // Never let archive fetch disrupt solve result handling
    }
  }
  if (!archived && wp && wp.jobId === jobId) {
    const p = wp.latestProgress;
    const finalStatus = wp.cancelled ? 'cancelled' : status;
    archived = {
      ...p,
      job_id: jobId,
      status: finalStatus,
      error: errorMsg || (finalStatus === 'cancelled' ? '用户已取消' : null),
      elapsed_s: Number(((performance.now() - wp.start) / 1000).toFixed(2)),
      task_label: p?.task_label || wp.stage,
      last_phase_label: p?.phase_label || wp.stage,
      phases: p?.phases || [],
      requested_backend: p?.requested_backend || null,
      actual_backend: p?.actual_backend || null,
      gpu_solver: p?.gpu_solver || null,
      fallback_label: p?.fallback_label || null,
      cpu_backend_label: p?.cpu_backend_label || null,
      peak_solver_bytes: wp.latestInfo?.solver?.peak ?? null,
      telemetry: wp.latestInfo?.telemetry || null,
    };
  }
  if (archived && wp === workProgress && wp?.jobId === jobId) {
    if (status === 'done' && archived.status === 'done' && !wp.cancelled
        && wp.revision === store.state.projectRevision) {
      archived.solverReport = wp.solverReport;
      // A whole-board mixed solve may have entered via the local-window endpoint.
      if (wp.acceptedThermalRoute) archived.task_label = wp.acceptedThermalRoute;
    }
    lastRunDiagnostics = archived;
    renderResultTabs();
  }
}

function renderRunArchiveCard() {
  const arc = lastRunDiagnostics;
  if (!arc) return '';
  const statusMap = { done: '已完成', error: '失败', cancelled: '已取消' };
  const stKey = arc.status || 'done';
  const stLabel = statusMap[stKey] || stKey;
  const phaseItems = Array.isArray(arc.phases) && arc.phases.length
    ? `<ul class="sp-timeline-list" style="margin-top:6px;">${arc.phases.map((ph) => {
        const st = ph.status || 'pending';
        const icon = st === 'done' ? '✓' : st === 'stopped' ? '■' : st === 'active' ? '●' : '○';
        const cls = st === 'done' ? 'is-done' : st === 'stopped' ? 'is-stopped' : st === 'active' ? 'is-active' : 'is-pending';
        const dur = Number.isFinite(ph.elapsed_s) ? `~${Number(ph.elapsed_s).toFixed(1)}s` : '';
        return `<li class="sp-timeline-item ${cls}"><span>${icon} ${escapeHtml(ph.label || ph.id || '')}</span><span>${escapeHtml(dur)}</span></li>`;
      }).join('')}</ul>`
    : '';
  const actTxt = arc.solverReport?.backend || (arc.actual_backend
    ? detailedBackendLabel(arc, arc.cpu_backend_label) : '未记录');
  const reqTxt = requestedBackendLabel(arc);
  const memTxt = window.__NATIVE_DESKTOP__ ? ` · 求解峰值 ${fmtMiB(arc.peak_solver_bytes)}` : '';
  const errTxt = arc.error ? `<div class="note-hint" style="color:var(--danger-text);margin-top:4px;">原因：${escapeHtml(arc.error)}</div>` : '';
  const fbTxt = (arc.fallback_label ? ` · 回退：${escapeHtml(arc.fallback_label)}` : '')
    + (arc.amgcl_reason ? ` · ${escapeHtml(arc.amgcl_reason)}` : '');
  const detail = arc.solverReport?.detail ?? [adaptiveFallbackLabel(arc), progressCgLabel(arc)];
  const adaptiveTxt = [...detail, directBudgetLabel(arc)].filter(Boolean)
    .map(line => `<br>${escapeHtml(line)}`).join('');
  return `
    <div class="sub-box sp-archive-box">
      <div class="sub-box-title">
        <span>最近运行时间线与诊断${arc.task_label ? ` · ${escapeHtml(arc.task_label)}` : ''}</span>
        <span class="sp-archive-status ${escapeHtml(stKey)}">${escapeHtml(stLabel)}</span>
      </div>
      <div class="mono" style="font-size:11px;line-height:1.6;">
        总耗时 ${Number(arc.elapsed_s ?? 0).toFixed(2)} s · 最后阶段：${escapeHtml(arc.last_phase_label || '—')}${memTxt}<br>
        ${reqTxt ? `请求后端：${escapeHtml(reqTxt)} · ` : ''}${stKey === 'done' ? '实际后端' : '最后报告的后端'}：${escapeHtml(actTxt)}${fbTxt}
        ${adaptiveTxt}
      </div>
      ${errTxt}
      ${phaseItems}
    </div>
  `;
}

function stopTimelinePlayback() {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = 0;
  }
  const btn = $('btnFramePlay');
  if (btn) btn.textContent = '播放';
}

function getTransientMomentIndices(resData) {
  const n = Number(resData?.fields_meta?.moments || 0);
  if (n <= 1) return [];
  const mt = Array.isArray(resData.moment_times_s) ? resData.moment_times_s : null;
  const out = [];
  for (let i = 0; i < n; i++) {
    if (mt) {
      if (mt[i] !== null && mt[i] !== undefined && Number.isFinite(Number(mt[i]))) out.push(i);
    } else if (i > 0) {
      out.push(i);
    }
  }
  return out;
}

function setActiveMoment(nextIdx) {
  const res = store.state.result.data;
  const n = Number(res?.fields_meta?.moments || 1);
  const clamped = Math.max(0, Math.min(n - 1, Math.round(Number(nextIdx) || 0)));
  if (store.state.view.momentIdx === clamped) return;
  store.updateView({ momentIdx: clamped });
  if ($('selMoment')) $('selMoment').value = String(clamped);
  renderAllViews();
}

function stepTimeline(delta) {
  stopTimelinePlayback();
  const res = store.state.result.data;
  const tr = getTransientMomentIndices(res);
  if (!tr.length) return;
  const cur = store.state.view.momentIdx;
  const pos = tr.indexOf(cur);
  let nextPos;
  if (pos < 0) {
    nextPos = delta > 0 ? 0 : tr.length - 1;
  } else {
    nextPos = Math.max(0, Math.min(tr.length - 1, pos + delta));
  }
  setActiveMoment(tr[nextPos]);
}

function toggleTimelinePlayback() {
  if (playTimer) {
    stopTimelinePlayback();
    return;
  }
  const res = store.state.result.data;
  const tr = getTransientMomentIndices(res);
  if (tr.length < 2) return;
  const btn = $('btnFramePlay');
  if (btn) btn.textContent = '暂停';
  // If currently on steady state or last frame, start from first transient frame
  if (!tr.includes(store.state.view.momentIdx) || store.state.view.momentIdx === tr[tr.length - 1]) {
    setActiveMoment(tr[0]);
  }
  playTimer = setInterval(() => {
    const curRes = store.state.result.data;
    const curTr = getTransientMomentIndices(curRes);
    if (curTr.length < 2) {
      stopTimelinePlayback();
      return;
    }
    const pos = curTr.indexOf(store.state.view.momentIdx);
    const nextPos = pos < 0 || pos >= curTr.length - 1 ? 0 : pos + 1;
    setActiveMoment(curTr[nextPos]);
  }, 450);
}

function syncTimelineBar() {
  const bar = $('timelineBar');
  if (!bar) return;
  const res = store.state.result.data;
  const tr = getTransientMomentIndices(res);
  const hasTimeline = Boolean(store.state.result.fieldData && tr.length >= 2);
  bar.style.display = hasTimeline ? 'flex' : 'none';
  if (!hasTimeline) {
    stopTimelinePlayback();
    return;
  }
  const rng = $('rngTimeline');
  const lbl = $('lblTimelineTime');
  const prevBtn = $('btnFramePrev');
  const nextBtn = $('btnFrameNext');
  const bindBtn = $('btnBindSync');
  const curIdx = store.state.view.momentIdx;
  const pos = tr.indexOf(curIdx);
  rng.min = '0';
  rng.max = String(tr.length - 1);
  rng.value = String(pos >= 0 ? pos : 0);

  const mt = Array.isArray(res.moment_times_s) ? res.moment_times_s : null;
  if (pos >= 0) {
    const tSec = mt ? mt[curIdx] : null;
    const tTxt = tSec != null ? formatTimeLabel(tSec) : (res.moment_labels?.[curIdx] || `帧 ${pos + 1}`);
    lbl.textContent = `${tTxt} (${pos + 1}/${tr.length})`;
  } else {
    lbl.textContent = `${res.moment_labels?.[curIdx] || '稳态'} (稳态)`;
  }
  if (prevBtn) prevBtn.disabled = pos === 0;
  if (nextBtn) nextBtn.disabled = pos === tr.length - 1;
  if (bindBtn) {
    const bound = Boolean(store.state.view.timelineSyncBound);
    bindBtn.classList.toggle('bound', bound);
    bindBtn.setAttribute('aria-pressed', String(bound));
    bindBtn.textContent = bound ? '已绑定联动' : '绑定联动：关';
  }
}

function updatePickCurveButtons() {
  const st = store.state;
  const hasField = Boolean(thermalGeometry(st));
  const tr = getTransientMomentIndices(st.result.data);
  const canGen = Boolean(hasField && tr.length >= 2 && thermalPoint(st, st.view.lastPick));
  for (const id of ['btnPickCurve2D', 'btnPickCurve3D']) {
    const btn = $(id);
    if (!btn) continue;
    btn.disabled = !canGen;
    if (canGen) {
      const lp = st.view.lastPick;
      btn.title = `生成点 L${lp.layer} (${Number(lp.xMm).toFixed(3)}, ${Number(lp.yMm).toFixed(3)}) mm 的完整瞬态温升曲线`;
    } else if (!hasField) {
      btn.title = '请先完成瞬态仿真，并在热图上点击需要查看的发热点';
    } else if (tr.length < 2) {
      btn.title = '当前为纯稳态结果，请使用瞬态工况仿真后生成温升曲线';
    } else {
      btn.title = '请先在 2D/3D 热图上点击一个发热点，再点击此按钮生成温升曲线';
    }
  }
}

function switchResultTab(rtab) {
  document.querySelectorAll('.tab-btn').forEach((b) => b.classList.toggle('active', b.dataset.rtab === rtab));
  document.querySelectorAll('.res-panel').forEach((p) => p.classList.toggle('active', p.id === `rpanel-${rtab}`));
  store.updateView({ resultTab: rtab });
  renderResultTabs();
}

function generatePickedPointCurve(pointOverride = null, customLabel = '') {
  const st = store.state;
  const res = st.result;
  if (!thermalGeometry(st)) {
    showToast('请先完成仿真再生成选点温升曲线');
    return;
  }
  const tr = getTransientMomentIndices(res.data);
  if (tr.length < 2) {
    showToast('当前为稳态结果，无瞬态时间序列；请切换脉冲/多段/周期工况后仿真');
    return;
  }
  const pt = pointOverride || st.view.lastPick;
  if (!pt || !Number.isFinite(Number(pt.xMm)) || !Number.isFinite(Number(pt.yMm))) {
    showToast('请先在 2D 或 3D 热图上点击一个发热点');
    return;
  }
  const curve = boardPointCurve(st, pt, {
    caseLabel: isUnitResponse(res) ? res.snapshotCases?.[st.view.caseIdx] : '',
    label: customLabel,
  });
  if (!curve || curve.times.length < 2) {
    showToast('无法从当前云图提取该点的瞬态温升曲线');
    return;
  }
  store.addPickedCurve(curve);
  switchResultTab('curves');
  showToast(`已生成 ${curve.label} 温升曲线（峰 ${curve.peakC.toFixed(1)} °C @ ${formatTimeLabel(curve.peakT)}）`);
}

async function updateRecoveryStatus() {
  try {
    const saved = await readRecovery();
    $('btnRecoverProject').disabled = !saved;
    $('btnRecoverProject').title = saved ? `恢复 ${new Date(saved.savedAt).toLocaleString('zh-CN')} 的本地副本` : '暂无本地恢复副本';
  } catch {
    $('btnRecoverProject').title = '此环境无法读取本地恢复副本';
  }
}

function scheduleRecovery() {
  clearTimeout(recoveryTimer);
  const owner = store.state.project;
  recoveryTimer = setTimeout(async () => {
    if (owner !== store.state.project) return;
    try {
      const json = projectLibrary ? JSON.stringify(projectLibrary.snapshot(false)) : store.serializeProject();
      await saveRecovery(json);
      await updateRecoveryStatus();
    } catch {
      $('btnRecoverProject').title = '本地自动保存失败，请手动保存或导出工程 JSON';
    }
  }, 450);
}

function showToast(msg, ms = 3200) {
  const el = $('statusToast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('visible'), ms);
}

function setBusy(busy, label = '', jobId = '', revision = null) {
  store.state.busy = busy;
  if (busy && stoppedMesh) {
    stoppedMesh = null;
    syncThermalMesh(store.state);
    renderAllViews();
  }
  syncAutomaticHybrid?.();
  $('workProgress').hidden = !busy;
  if (busy) {
    const activeRev = revision ?? store.state.projectRevision;
    if (!workProgress || (jobId && workProgress.jobId !== jobId)) {
      if (workProgress?.timer) clearInterval(workProgress.timer);
      workProgress = {
        jobId: jobId || newJobId(),
        revision: activeRev,
        start: performance.now(),
        stage: label,
        previousMs: null,
        latestProgress: null,
        latestInfo: null,
        etaSamples: [],
        etaLastPhase: null,
        etaLastBackend: null,
        expanded: false,
        cancelled: false,
        lastWholeSec: -1,
        lastTelemetryPaintMs: 0,
        lastTelPhaseKey: '',
        timer: setInterval(tickElapsedProgress, 1000),
      };
      startDesktopStatusPolling();
    }
    setWorkStage(label);
  } else {
    stopDesktopStatusPolling();
    if (workProgress) {
      if (workProgress.meshReview) endMeshReview(workProgress);
      clearInterval(workProgress.timer);
      workProgress = null;
    }
    renderSolveProgressPanel();
  }
  const runBtn = $('btnRunSolve');
  const cancelBtn = $('cancelWork');
  $('btnSignalIntegrity').disabled = $('btnHybridPatch').disabled = busy;
  if ($('btnEcu')) $('btnEcu').disabled = busy;
  pcbaPanel?.sync();
  if (runBtn) {
    runBtn.disabled = busy;
    if (busy) {
      setTextIfChanged($('runSolveLabel'), window.__NATIVE_DESKTOP__ ? '计算中…' : (label || '计算中…'));
    } else {
      refreshRunButtonLabel();
    }
  }
  if (cancelBtn) {
    cancelBtn.style.display = busy ? 'inline-flex' : 'none';
  }
  syncSolverRecommendation();
}

async function apiJson(path, payload, opts = {}) {
  if (payload.ecu?.enabled) {
    if (payload.layers < 2) throw Error('ECU 外壳至少需要两层铜');
    if (payload.mode !== 'load' || !['steady', 'pulse'].includes(payload.runMode)) {
      throw Error('ECU 外壳仅支持稳态或脉冲同时发热工况');
    }
    checkTim({ w: payload.width, h: payload.height, layers: payload.layers, heatsinkBlocks: payload.heatsinkBlocks }, payload.pads);
  }
  const res = await window.localRequest(path, {
    body: JSON.stringify(payload),
    ...(opts.jobId ? { jobId: opts.jobId } : {}),
  });
  return res.json();
}

// Send only artwork and stack data. Unrelated thermal inputs (including
// unfinished device models) must not determine whether a board can be inspected.
function artworkPayload(project) {
  if (!project.files?.length) throw Error('请先导入含铜层的 Gerber 工程');
  return {
    width: project.w, height: project.h,
    thick: project.thick, layers: project.layers, cu: project.cu, gaps: project.gaps,
    plate: project.viaWall, ambient: project.ambient, files: project.files, vias: project.vias || [],
    edge: project.edge || null, drill: project.drill || null, pth: project.pth !== false,
    parts: project.parts || {},
  };
}

function loadRankingLabel(zone) {
  if (zone.loss_warning) return zone.loss_warning;
  if (zone.loss_ranking !== 'board_p90') return '';
  const amps = zone.peak_currents_A.map(a => Number(a.toPrecision(4))).join(' / ');
  return `按各路峰值 ${amps} A 合计冷态铜耗，前 10% 区域加强保护（阈值 ${Number(zone.loss_p90_W_mm2.toPrecision(4))} W/mm²）`;
}

function setupHybridPatch() {
  const qualityControls = [
    { panel: $('subHybridQuality'), select: $('selSubHybridQuality'), hint: $('subHybridQualityHint') },
    { panel: $('elHybridQuality'), select: $('selElHybridQuality'), hint: $('elHybridQualityHint') },
  ];
  function syncQuality({ project, projectRevision, board }) {
    const el = project.electrical;
    const native = !!window.__NATIVE_DESKTOP__;
    const pure = native && !el?.enabled;
    const step = !!project.ecu?.enabled;
    const p3 = project.independent_pitch_mm != null;
    const selected = p3 ? 'p3' : step ? (project.submodel?.ecu_smart_board === true ? 'smart' : 'board')
      : project.submodel?.enabled ? (project.submodel.smart_mesh === true ? 'smart' : 'local') : 'board';
    const primary = project.hybrid_primary !== false;
    $('pureMeshChoice').hidden = !pure && !p3;
    $('selPureThermalMesh').querySelector('[value="p3"]').disabled = !pure || step;
    $('p3Pitch').hidden = !p3;
    const feedback = p3 && project.nonlinear?.enabled;
    $('p3FeedbackControls').hidden = !p3 || !pure;
    $('chkP3Dc').checked = project.independent_dc === true;
    $('chkP3Dc').disabled = !feedback && !$('chkP3Dc').checked;
    if (p3) {
      const hint = $('p3DcHint');
      hint.textContent = '在「冷态直流」设网络、端口与电流，回到「热分析」启用非线性后勾选。';
      const el = project.electrical;
      const nets = project.independent_dc && el ? [el,...(el.additional_networks ?? [])] : [];
      const rails = $('p3DcRails');
      const signature = JSON.stringify(nets.map(n => {
        const wave = n.p3_current?.waveform;
        return [n.name,n.p3_direction,networkCurrent(n),n.ports.length,n.return_mode,
          wave?.mode,wave?.interpolation,wave?.points.length,wave?.points.at(-1)[0]];
      }));
      if (rails.dataset.signature !== signature) {
        rails.dataset.signature = signature;
        rails.replaceChildren(...nets.map((n,i) => {
          const row = document.createElement('div');
          row.className = 'field';
          const label = document.createElement('label');
          label.style.overflowWrap = 'anywhere';
          const select = document.createElement('select');
          select.id = label.htmlFor = 'p3Direction' + i;
          select.dataset.railIndex = String(i);
          select.add(new Option('正向 IN → OUT','forward'));
          select.add(new Option('反向 OUT → IN','reverse'));
          select.add(new Option('关断 0 A','off'));
          select.value = n.p3_direction ?? 'forward';
          const current = networkCurrent(n);
          const amps = n.p3_direction === 'off' ? 0 : current == null ? '待填' : n.p3_direction === 'reverse' ? -current : current;
          label.textContent = `${n.name} · 恒流 ${amps} A · ${n.ports.length} 端口 · ${n.return_mode === 'shared' ? '等电位回流' : '固定分流'}`;
          row.append(label, currentControls(n,i,label,select));
          return row;
        }));
      }
      if (project.independent_dc) {
        try {
          const dc = p3DcRequest(project);
          hint.textContent = `${nets.length} 路 · α ${dc.alpha_per_K} /K @ ${dc.reference_C} °C。各网铜须独立，共用铜请设为同一路多出口。器件功耗须扣除板铜损。仅支持完整圆孔接触，不支持通电镀槽。`;
        } catch (err) { hint.textContent = err.message; }
        hint.textContent += ' 反向、关断和 I(t) 仅在 P3 有效。单脉冲冷却设 0 或使用多段功耗，I(t) 与功率和热步合并后最多 600 步。';
      }
      $('p3FeedbackHint').textContent = feedback
        ? '非线性 · 每次从环境温度开始，不跨次复用。铜箔导热率与电阻率独立，孔壁及介质导热率固定。辐射需使用纯对流系数。多段功率若叠加器件温漂，表值须为参考温度下的功耗。'
        : '固定参数 · 在「边界」的「材料属性与非线性耦合」中启用非线性可计算器件温漂、铜箔导热变化及辐射。';
    }
    $('selP3Pitch').value = String(project.independent_pitch_mm ?? .6);
    $('legacySubmodelToggle').style.display = pure ? 'none' : '';
    $('p3Pitch').style.display = p3 ? '' : 'none';
    $('selPureThermalMesh').value = selected;
    const local = $('selPureThermalMesh').querySelector('[value="local"]');
    local.disabled = local.hidden = step;
    $('stepPcbPitch').hidden = !pure || !step || selected !== 'smart';
    $('stepPcbFineMm').value = String(project.submodel?.fine_cell_mm ?? .5);
    $('stepPcbFineLabel').textContent = primary ? 'PCB 回退细格' : 'PCB 目标细格';
    $('pureMeshReview').hidden = !pure || selected !== 'smart';
    $('thermalReuseControl').hidden = !native || feedback || (pure ? selected === 'board'
      : !(el.thermal_mode === 'smart' ||
        (project.submodel?.enabled && el.thermal_mode === 'legacy' && !step)));
    $('thermalReuseHint').textContent = p3 || (selected === 'smart' && primary)
      ? '重新仿真时分项校验网格、矩阵与分解。实际复用情况见「求解诊断」。'
      : '重新仿真时检查可用缓存。查看历史网格不触发求解。';
    $('pureRegularGpuControl').hidden = !pure || step || (selected !== 'board' && !(selected === 'smart' && !primary));
    $('pureRegularGpuControl').style.display = $('pureRegularGpuControl').hidden ? 'none' : '';
    $('selPureRegularGpu').value = project.pure_thermal_backend || '';
    $('pureRegularGpuHint').textContent = window.__SOLVER_CAPS__?.cudss === true
      ? '仅显式请求裸板固定系数整板稳态/脉冲；其他情况记录原因后使用 CPU。旧四叉树限已验证矩阵规模。'
      : '当前未检测到 cuDSS 运行库；若请求 GPU，仍保留 CPU 回退及原因。';

    $('subAutoContinueMesh').checked = project.submodel?.pause_after_mesh !== true;
    const smartRoute = `${primary ? '优先尝试整板混合网格，再尝试' : '先尝试'}整板四叉树。四叉树无法建网时尝试整板规则细网格，细网格建网失败时停止。`;
    $('subSmartHint').textContent = p3 ? '实验 · CPU 独立分层。多层 Gerber，支持裸板或集中金属／塑料壳，手动换热、同时发热，聚焦设 0。支持稳态、单次脉冲（冷却设 0）和多段功耗，暂不支持周期模式。每段均分后插入 I(t) 断点，云图逐层插值，测点按 13×13 采样。'
      + '导热垫需完整落在板面，避开孔槽。散热块出口接内壁（裸板接环境），无 STEP 装配。'
      + '固定 Cauer 须从结到焊盘，开启「热源仅注入铜焊盘」。限外层单矩形，框内同层所有铜按面积共同接触，请确认未跨入无关铜区。'
      : selected === 'board' ? '使用整板基础步长。'
      : step ? `PCB ${smartRoute}STEP 外壳使用独立的 ${project.ecu.pitch_mm} mm 分布式网格，接触位置按装配设置。`
      : selected === 'local' ? '粗板提供边界，只在选定的局部窗口使用细网格。'
      : primary
        ? smartRoute
        : '使用自适应热网格，保留局部窗口设置。勾选整板混合网格可优先使用三角形与四边形。';
    if (pure) $('submodelFields').style.display = !p3 && !step && selected !== 'board' && (selected !== 'smart' || project.hybrid_primary === false) ? 'flex' : 'none';
    qualityControls[0].panel.hidden = !pure || selected !== 'smart';
    qualityControls[1].panel.hidden = !native || !(el?.enabled && ['coupled', 'dc', 'ampacity'].includes(el.action) && el.thermal_mode === 'smart');
    const preview = board?.hybrid_sizes ?? board?.info?.hybrid_sizes;
    const submitted = hybridPreviewInputs.get(board);
    const current = submitted?.projectRevision === projectRevision && submitted.peak === hybridPeakCurrent(el);
    const recommended = current && validHybridSizes(preview);
    const sizes = recommended ? preview : estimateHybridSizes(project, board);
    const quality = normalizeHybridQuality(project.hybrid_quality);
    for (const { panel } of qualityControls) {
      panel.querySelector('[data-mixed-backend]').value = project.mixed_backend || '';
      panel.querySelector('[data-primary]').checked = primary;
    }
    for (const { select, hint } of qualityControls) {
      select.value = quality;
      for (const option of select.options) {
        const { pitch_mm, triangle_mm } = sizes.profiles[option.value];
        const name = HYBRID_QUALITY_LABELS[option.value];
        const caption = option.value === sizes.recommended ? `${name}（推荐）` : name;
        option.textContent = `${caption} · ${hybridSizeText(pitch_mm)} / ${hybridSizeText(triangle_mm)} mm`;
      }
      hint.textContent = `${recommended ? '当前工况建议' : '当前工况估算'} · 最小方格步长 / 三角短边目标。窄缝与孔边按板图保留，可采用更细单元。`;
    }
  }
  $('selPureRegularGpu').onchange = event => {
    store.state.project.pure_thermal_backend = event.target.value === 'cudss' ? 'cudss' : '';
    store.markProjectDirty();
  };
  for (const { panel } of qualityControls) {
    panel.querySelector('[data-mixed-backend]').onchange = event => {
      store.state.project.mixed_backend = event.target.value;
      store.markProjectDirty();
    };
    panel.querySelector('[data-primary]').onchange = event => {
      store.state.project.hybrid_primary = event.target.checked;
      store.markProjectDirty();
    };
  }
  for (const { select } of qualityControls) select.onchange = () => {
    store.state.project.hybrid_quality = normalizeHybridQuality(select.value);
    store.markProjectDirty();
  };
  store.subscribe((state, channel) => {
    if (channel !== 'view' && channel !== 'electrical' && channel !== 'result') syncQuality(state);
  });
  window.addEventListener('pcb-desktop-ready', () => syncQuality(store.state), { once: true });
  syncQuality(store.state);
  const banner = $('autoHybridResult'), summary = $('autoHybridSummary'), button = $('btnAutoHybrid');
  const reuseButton = $('thermalReuseSummary');
  reuseButton.onclick = () => {
    document.querySelector('.tab-btn[data-rtab="log"]').click();
    $('thermalReuseLog')?.scrollIntoView({ block: 'nearest' });
  };
  const inspect = $('btnCancelledMesh');
  inspect.onclick = () => {
    if (!matchesCancelledReview(stoppedMesh, store.state)) return;
    if (stoppedMesh.active) store.state.showThermalMesh = stoppedMesh.historyVisible;
    else stoppedMesh.historyVisible = !!store.state.showThermalMesh;
    stoppedMesh.active = !stoppedMesh.active;
    syncThermalMesh(store.state);
    syncAutomaticHybrid();
    renderAllViews();
  };
  const syncHybridViewer = initAutomaticHybrid({ banner, summary, button, state: store.state });
  syncAutomaticHybrid = () => {
    syncHybridViewer();
    const { busy, result, electricalRuntime } = store.state;
    const standalone = electricalRuntime.data && ['dc', 'ampacity'].includes(electricalRuntime.action);
    const canInspect = !busy && store.state.view.viewportTab === '2d' && matchesCancelledReview(stoppedMesh, store.state);
    inspect.hidden = !canInspect;
    if (canInspect) {
      const active = stoppedMesh.active;
      setTextIfChanged(inspect, active ? (result.data ? '查看上次结果' : '退出检查') : '复查已取消网格');
      if (active) {
        banner.hidden = false;
        reuseButton.hidden = button.hidden = true;
        setTextIfChanged($('solvedMeshLabel'), stoppedMesh.label);
        setTextIfChanged(summary, result.data ? '下方读数为上次结果' : '');
        return;
      }
    }
    const reuse = !busy && !standalone && thermalReuseReport(result.data);
    reuseButton.hidden = !reuse;
    if (reuse) {
      setTextIfChanged(reuseButton, `${result.stale ? '已过期 · ' : ''}上次求解 · ${reuse.summary} ›`);
      reuseButton.title = [reuse.times, reuse.detail, reuse.kept, '点击查看求解诊断'].filter(Boolean).join('\n');
    }
    if (!busy && !standalone && result.stale) {
      const previous = selectThermalMesh(store.state,null);
      const retained = previous.historical && previous.raw;
      banner.hidden = !retained && !canInspect;
      button.hidden = true;
      setTextIfChanged(summary, '');
      setTextIfChanged($('solvedMeshLabel'), retained ? previous.label : canInspect ? '上次结果 · 已过期' : '求解网格');
      return;
    }
    const mesh = !busy && !standalone && !result.stale && result.data ? solvedMesh(result.data) : null;
    const layer = mesh?.meshSource === 'independent' ? selectThermalMesh(store.state,null) : null;
    const label = layer ? (layer.raw ? `${layer.label} · CPU ${result.data.independent_thermal.backend.join('/')} · 云图逐层插值` : layer.reason) : mesh?.meshLabel;
    setTextIfChanged($('solvedMeshLabel'), mesh ? `${canInspect ? '上次结果 · ' : ''}实际热网格 · ${label}`
      : standalone && electricalRuntime.action === 'dc' ? '冷态直流 · 实际电网格' : '求解网格');
    setTextIfChanged(button, mesh?.meshFallback ? '查看局部混合网格' : '查看混合网格');
    if (mesh || canInspect) banner.hidden = false;
  };
  store.subscribe(syncAutomaticHybrid);
  syncAutomaticHybrid();
  let job = null;
  hybridPatchApi = initHybridPatch({
    button: $('btnHybridPatch'), state: store.state,
    onPickWindow() {
      hybridWinDraft = { project: store.state.project, picking: true };
      if (store.state.view.viewportTab !== '2d') $('tabView2D')?.click();
      store.updateView({ tool2d: 'hybrid_win' });
      document.querySelectorAll('.tool2d-btn').forEach((b) => b.classList.remove('btn-active'));
      editor2d?.render(store.state);
    },
    async request(config) {
      if (store.state.busy || job) throw Error('请等当前任务结束后再运行');
      const { project, projectRevision } = store.state;
      const payload = artworkPayload(project);
      if (config) {
        if (project.mixed_backend) payload.mixed_backend = project.mixed_backend;
        payload.electrical = { ...project.electrical, enabled: false };
      }
      const key = config ? 'local_hybrid' : 'signal_integrity';
      payload[key] = config || { action: 'inspect', highlight_nets: [] };
      job = newJobId();
      try {
        setBusy(true, config ? '局部混合网格复核' : '识别铜网与引脚', job, projectRevision);
        const result = await apiJson('/run', payload, { jobId: job });
        checkPendingSolve(job, project, projectRevision);
        if (!result?.[key]) throw Error('未获得复核数据，请检查桌面求解器版本');
        return result[key];
      } finally {
        job = null;
        setBusy(false);
      }
    },
    cancel() {
      if (!job || workProgress?.jobId !== job) return;
      workProgress.cancelled = true;
      if (window.getActiveSolverJobId?.() === job) window.restartThermalEngine?.();
    },
  });
}

function setupSignalIntegrity() {
  const button = $('btnSignalIntegrity');
  let job = null;
  const request = async (cfg) => {
    if (store.state.busy || job) throw Error('请等当前任务结束后再运行信号耦合');
    if (!window.__NATIVE_DESKTOP__) throw Error('信号耦合需要 Windows 桌面版');
    const revision = store.state.projectRevision;
    const payload = { ...(cfg.action === 'impedance_fit' ? {} : artworkPayload(store.state.project)), signal_integrity: cfg };
    const labels = { impedance_fit: '拟合接收端阻抗', board_pick: '核对所选网络与焊盘', board_transient: '从板图提取并计算串扰',
      inspect: '识别铜网', pair: '分析铜网间距', ground: '计算共地电压',
      board_caps: '提取全板互容', loop: '估算闭合回路互感',
      screen: '筛查板上干扰路径', returns: '计算多端共地压降', field: '估算局部电场耦合' };
    job = newJobId();
    try {
      setBusy(true, labels[cfg.action] || '信号耦合分析', job, revision);
      const res = await apiJson('/run', payload, { jobId: job });
      if (workProgress?.cancelled) throw Error('信号耦合已取消');
      if (store.state.projectRevision !== revision) throw Error('工程已更改，请重新计算信号耦合');
      if (!res?.signal_integrity) throw Error('当前求解器未返回信号耦合数据，请检查桌面版版本');
      return res.signal_integrity;
    } finally {
      // Keep all thermal maps, traces and the last thermal diagnostics intact.
      job = null;
      setBusy(false);
    }
  };
  const panel = initSignalIntegrity({
    button, request,
    onDraftChange: () => projectLibrary?.changed(),
    onSave: () => projectLibrary.save(),
    hasBoard: () => Boolean(store.state.project.files?.length),
    getBoard: () => store.state.board,
    getProject: () => store.state.project,
    cancel: () => {
      if (!job || workProgress?.jobId !== job) return;
      workProgress.cancelled = true;
      if (window.getActiveSolverJobId?.() === job) window.restartThermalEngine?.();
    },
  });
  // Do not discard a signal analysis for an unrelated heater or probe edit.
  const signature = p => JSON.stringify([p.w, p.h, p.layers, p.thick, p.cu, p.gaps, p.ambient,
    p.viaWall, p.vias, p.pth, p.edge, p.drill, p.parts]);
  let files = store.state.project.files;
  let previous = signature(store.state.project);
  store.subscribe((state, channel) => {
    if (channel === 'project-loaded' || files !== state.project.files) {
      files = state.project.files;
      previous = signature(state.project);
      if (channel !== 'project-loaded') panel.restoreDraft(null);
    } else if (channel === 'geometry' || channel === 'project') {
      const next = signature(state.project);
      if (next !== previous) panel.reset();
      previous = next;
    }
  });
  return panel;
}

function setupPcba() {
  function showModel(id) {
    const view = store.state.view;
    const options = {showComponents:true, soloLayer:-1};
    if (!id) Object.assign(options,{zScale:1,explode:0});
    store.updateView3D(options);
    $('chk3dComp').checked = true;
    if (!id) {
      $('rngZScale').value = '1';
      $('lblZScale').textContent = '1.0×';
      $('rngExplode').value = '0';
      $('lblExplode').textContent = '0mm';
    }
    if (!viewer3d || view.viewportTab !== '3d') $('tabView3D').click();
    else {
      viewer3d.setPcba(store.state.project.pcba);
      viewer3d.applyViewOptions(view);
      renderLayerStrip();
    }
    if (id) {
      if (store.state.project.pcba.matches[id]?.side === 'bottom') viewer3d.setCameraPreset('bottom');
      else viewer3d.setCameraPreset('iso');
      viewer3d.focusPcbaPart(id);
    } else viewer3d.setCameraPreset('iso');
  }
  return initPcba({
    store, viewer:()=>viewer3d, notify:showToast, locate:showModel,
    async request(file) {
      const jobId = newJobId();
      try {
        setBusy(true, '读取 PCBA 装配', jobId);
        return await (await window.localRequest('/pcba-step',{body:file,jobId})).json();
      } finally { setBusy(false); }
    },
    apply(model) {
      const p=store.state.project;
      if (model) p.pcba=model;
      else delete p.pcba;
      // CAD is a display asset. Saving it must leave previous solve results usable.
      store.emit('pcba');
      if (model && !model.detached) showModel();
      else viewer3d?.setPcba(null);
      showToast(!model?'已移除 PCBA 装配':model.detached?'装配已保留，点击「查看装配」独立查看':'PCBA 已叠加 · 元件随板面显示 · 仅作几何参考');
    },
  });
}

function setupEcu() {
  let jobId;
  initEcu({
    store,
    async request(file) {
      jobId = newJobId();
      try {
        setBusy(true, '解析 STEP', jobId);
        return await (await window.localRequest('/ecu-step', { body: file, jobId })).json();
      } finally {
        setBusy(false);
        jobId = null;
      }
    },
    cancel() {
      if (jobId && window.getActiveSolverJobId?.() === jobId) window.restartThermalEngine?.();
    },
    apply(ecu, pads) {
      const p = store.state.project;
      const changedPads = JSON.stringify(p.pads) !== JSON.stringify(pads);
      if (!changedPads && ecu && p.ecu && ecu.parts[0].vertices === p.ecu.parts[0].vertices &&
          JSON.stringify(ecuSummary(ecu)) === JSON.stringify(ecuSummary(p.ecu))) return;
      if (changedPads) {
        store.pushUndo();
        p.pads = pads;
        store.state.view.selectedItem = null;
      }
      if (ecu) p.ecu = ecu;
      else delete p.ecu;
      useEcuSettings(p);
      store.markProjectDirty('geometry');
      syncFormFromState();
      if (ecu?.enabled || ecu?.show_model) {
        store.state.view.view3d.showEnclosure = $('chk3dEnc').checked = true;
        $('tabView3D').click();
        viewer3d?.setCameraPreset('iso');
      } else {
        viewer3d?.setBoard(store.state.board, p, store.state.view);
        renderAllViews();
      }
      showToast(ecu?.enabled ? '已启用 ECU 整板耦合 · 3D 真实比例 · 稳态参考见外壳窗口' :
        ecu ? '已保存外壳，热耦合已禁用' : '已移除外壳，板面导热垫保留');
    },
  });
}

function buildSolverPayload(overrides = {}, preview = false) {
  const explicitMesh = Boolean(overrides.electrical?.thermal_mode);
  const p = store.state.project;
  if (!preview && !window.__NATIVE_DESKTOP__ && p.nonlinear?.enabled &&
      Object.values(p.nonlinear.powerModels || {}).some(m => m?.kind === 'power_table' && m.enabled !== false))
    throw Error('该工程使用逐点功耗表，请在新版桌面求解器中计算');
  // Convert Cauer package array (legacy 2-stage or 1-6 stage { name, stages }) -> { [name]: [[R1, C1], ...] }
  const pkgDict = buildCauerSolverDict(p.sources, p.packages);
  const packagePaths = validatePackagePaths(p);

  const env = p.environment || {};
  const normEnvMode = env.mode === 'sealed' ? 'metal' : (env.mode || 'bare');
  const envPayload =
    normEnvMode === 'metal' || normEnvMode === 'plastic'
      ? {
          mode: normEnvMode,
          length: Number(env.length || p.w + 20),
          width: Number(env.width || p.h + 18),
          height: Number(env.height || 28),
          wall: Number(env.wall || 2.5),
          density: Number(env.wallRho ?? (normEnvMode === 'plastic' ? 1200 : 2700)),
          specific: Number(env.wallCp ?? (normEnvMode === 'plastic' ? 1300 : 900)),
          conductivity: Number(env.wallK ?? (normEnvMode === 'plastic' ? 0.25 : 150)),
          inside: Number(env.inside ?? (normEnvMode === 'plastic' ? 4.5 : 5.0)),
          outside: Number(env.outH ?? (normEnvMode === 'plastic' ? 8 : 10)),
          base: Number(env.base ?? 0),
          grams: Number(env.grams ?? 0),
          topGap: Number(env.topGap ?? 12),
          botGap: Number(env.botGap ?? 6),
        }
      : { mode: 'bare' };

  return {
    width: p.w,
    height: p.h,
    thick: p.thick,
    layers: p.layers,
    cu: p.cu,
    gaps: p.gaps,
    kcu: p.kCu,
    kxy: p.kFr4,
    kz: p.kZ,
    rho: p.rho,
    cp: p.cp,
    vias: p.vias,
    plate: p.viaWall,
    top: p.topH,
    bottom: p.botH,
    side: p.sideH,
    ambient: p.ambient,
    cell: p.cell,
    heat: p.heat,
    cool: p.cool,
    steps: p.steps,
    mode: p.mode,
    runMode: p.runMode,
    focus: p.ecu?.enabled ? 0 : p.focus,
    copperOnly: p.copperOnly,
    files: p.files || [],
    edge: p.edge || null,
    drill: p.drill || null,
    pth: p.pth !== false,
    parts: p.parts || {},
    silkscreen: p.silkscreen || { top: null, bottom: null },
    sources: p.sources,
    ...(Object.keys(p.sourcePads || {}).length ? {sourcePads: p.sourcePads} : {}),
    probes: p.probes,
    pads: p.pads,
    heatsinkBlocks: p.heatsinkBlocks,
    packages: pkgDict,
    ...(Object.keys(packagePaths).length ? {packagePaths} : {}),
    ...(preview && p.ecu?.enabled ? { environment: { mode: 'bare' } } : ecuBoundary(p, envPayload)),
    multistage: p.multistage,
    periodic: p.periodic,
    ...thermalInputs(p),
    submodel: {
      enabled: !p.ecu?.enabled && !explicitMesh && Boolean(p.submodel?.enabled),
      ...(window.__NATIVE_DESKTOP__ ? submodelDesktopOptions(p.submodel) : {}),
      window_strategy: ['adaptive', 'fixed', 'full_board'].includes(p.submodel?.window_strategy)
        ? p.submodel.window_strategy
        : (p.submodel?.adaptive ? 'adaptive' : 'fixed'),
      margin_mm: Number(p.submodel?.margin_mm || 15),
      fine_cell_mm: Number(p.submodel?.fine_cell_mm || 0.5),
      bidirectional_power: p.submodel?.bidirectional_power !== false,
      adaptive: (p.submodel?.window_strategy || (p.submodel?.adaptive ? 'adaptive' : 'fixed')) === 'adaptive',
      multi_window: Boolean(p.submodel?.multi_window),
      flux_tol_pct: Number(p.submodel?.flux_tol_pct ?? 5),
      seam_tol_K: Number(p.submodel?.seam_tol_K ?? 1),
      max_margin_trials: Math.max(1, Math.min(5, Math.round(Number(p.submodel?.max_margin_trials ?? 3)))),
      target_names: p.submodel?.target_source ? [p.submodel.target_source] : [],
    },
    ...(p.runMode !== 'steady'
      ? {
          snapshotStep:
            p.snapshot?.auto !== false
              ? recommendSnapshotStep(computeProjectTotalDuration(p)).stepSec
              : Math.max(1e-4, Number(p.snapshot?.stepSec || recommendSnapshotStep(computeProjectTotalDuration(p)).stepSec)),
          snapshotMaxFrames: !explicitMesh && p.submodel?.enabled ? 60 : 120,
        }
      : {}),
    ...overrides,
  };
}

async function waitForEngineReady(checkPending = null, maxWaitMs = 45000) {
  const start = Date.now();
  while (Date.now() - start < (window.__DESKTOP_HOST__ ? Math.max(maxWaitMs, 125000) : maxWaitMs)) {
    checkPending?.();
    const el = $('offline');
    if (el && el.dataset.state === 'ready') return true;
    if (el && el.dataset.state === 'error') {
      throw new Error(el.textContent || 'FVM 引擎启动失败');
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(window.__DESKTOP_HOST__ ? '等待桌面求解器超时' : '等待 Pyodide FVM 引擎超时');
}

function checkPendingSolve(jobId, project, revision) {
  if (workProgress?.jobId !== jobId || workProgress.cancelled) throw Error('已取消');
  if (project !== store.state.project || revision !== store.state.projectRevision)
    throw Error('等待求解期间工程已更改，已取消过期请求');
}

async function waitForSolveEngine(checkPending) {
  await waitForEngineReady(checkPending);
  checkPending();
  // A cold desktop launch may not have installed its status API at setBusy().
  if (!desktopPollTimer) startDesktopStatusPolling();
}

async function previewSolverBoard() {
  const { project, projectRevision } = store.state;
  const peak = hybridPeakCurrent(project.electrical);
  const payload = buildSolverPayload(window.__NATIVE_DESKTOP__ ? { hybrid_peak_A: peak } : {}, true);
  const board = await apiJson('/preview', thermalJobRequest(project, payload, window.__NATIVE_DESKTOP__));
  hybridPreviewInputs.set(board, { projectRevision, peak });
  return board;
}

async function refreshPreview({ resetCamera = false } = {}) {
  const seq = ++previewSeq;
  try {
    await waitForEngineReady();
    // Native detection may finish after the initial form sync.
    if (window.__NATIVE_DESKTOP__) {
      document.body.classList.add('is-native-desktop');
      $('btnSignalIntegrity').style.display = '';
      $('ecuDock').hidden = false;
      pcbaPanel?.sync();
      if ($('btnEcu')) $('btnEcu').style.display = '';
      syncEngineChip(null, { force: true });
    }
    if (window.__NATIVE_DESKTOP__ && $('elNativeBackend').style.display === 'none') syncElectricalForm();
    else syncSolverRecommendation();
    const data = await previewSolverBoard();
    if (seq !== previewSeq) return; // Discard stale preview superseded by a newer import/edit
    store.setBoardPreview(data);
    renderComponentsPanel();
    if (viewer3d) {
      viewer3d.setBoard(data, store.state.project, store.state.view);
      viewer3d.setThermalField(store.state.result, store.state.view);
      if (resetCamera) viewer3d.setCameraPreset('iso');
    }
    renderAllViews();
  } catch (err) {
    if (seq === previewSeq) {
      showToast('预览更新失败: ' + err.message, 5000);
    }
  }
}

const LOCATE_SVG =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="1.5" fill="currentColor"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/></svg>';

function focusTargetOnCanvas({ kind, index = -1, layer = 1, x = 0, y = 0, w = 4, h = 4, label = '' }) {
  const L = store.state.board?.layers || store.state.project.layers || 2;
  const lIdx = Math.max(0, Math.min(L - 1, Math.round(Number(layer) || 1) - 1));
  const patch = { activeLayer: lIdx };
  if (['source', 'probe', 'pad', 'heatsink', 'el_port', 'el_rect', 'el_region'].includes(kind)) {
    patch.selectedItem = { kind, index };
  }
  store.updateView(patch);
  renderLayerStrip();
  const is3d = store.state.view.viewportTab === '3d';
  if (is3d && viewer3d) {
    viewer3d.applyViewOptions(store.state.view);
    viewer3d.focusPoint(lIdx, x, y);
  } else if (editor2d) {
    if (store.state.view.viewportTab !== '2d') $('tabView2D')?.click();
    editor2d.focusOnPoint(x, y, Math.max(w || 4, 4), Math.max(h || 4, 4), {
      animate: true,
      overlay: kind === 'el_port' ? { layer: lIdx + 1, x, y, w: w || 3, h: h || 3 } : null,
    });
  }
  renderAllViews();
  if ($('hoverBadge2D')) {
    $('hoverBadge2D').textContent = `已定位 ${label || kind} · L${lIdx + 1} (${Number(x).toFixed(1)}, ${Number(y).toFixed(1)}) mm`;
  }
}

let _profileImportState = null;

function heldPowerPoints(schedule, totals, xOf, yOf) {
  // The last row closes the last hold. It does not start another load interval.
  return schedule.slice(0, -1).map((row, i) => {
    const y = yOf(totals[i]).toFixed(1);
    return `${xOf(row.t).toFixed(1)},${y} ${xOf(schedule[i+1].t).toFixed(1)},${y}`;
  }).join(' ');
}

function renderProfileSparklineSvg(svgEl, schedule) {
  if (!svgEl) return;
  const W = 540;
  const H = 112;
  const padL = 38;
  const padR = 10;
  const padT = 10;
  const padB = 22;
  if (!Array.isArray(schedule) || schedule.length < 2) {
    svgEl.innerHTML = `<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="var(--text-muted)" font-size="11">暂无预览数据</text>`;
    return;
  }
  const totals = schedule.map((st) =>
    Object.values(st.powers || {}).reduce((acc, v) => acc + Math.max(0, Number(v || 0)), 0)
  );
  const tMax = schedule[schedule.length - 1].t || 1;
  const pMax = (totals.slice(0, -1).reduce((max, p) => Math.max(max, p), 0) || 1) * 1.1;
  const xOf = (t) => padL + (t / tMax) * (W - padL - padR);
  const yOf = (p) => H - padB - (p / pMax) * (H - padT - padB);

  const pts = heldPowerPoints(schedule, totals, xOf, yOf);
  const areaPts = `${xOf(schedule[0].t).toFixed(1)},${(H - padB).toFixed(1)} ${pts} ${xOf(schedule[schedule.length - 1].t).toFixed(1)},${(H - padB).toFixed(1)}`;
  svgEl.innerHTML = `
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--chart-grid)" stroke-width="1"/>
    <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--chart-grid)" stroke-width="1"/>
    <line x1="${padL}" y1="${padT}" x2="${W - padR}" y2="${padT}" stroke="var(--chart-grid-sub)" stroke-width="1" stroke-dasharray="3 3"/>
    <polygon points="${areaPts}" fill="var(--accent-soft)"/>
    <polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="1.8" stroke-linejoin="round"/>
    <text x="${padL - 4}" y="${padT + 4}" text-anchor="end" fill="var(--chart-axis-text)" font-size="9.5">${Number(pMax.toPrecision(3))}W</text>
    <text x="${padL - 4}" y="${H - padB}" text-anchor="end" fill="var(--chart-axis-text)" font-size="9.5">0</text>
    <text x="${padL}" y="${H - 6}" text-anchor="start" fill="var(--chart-axis-text)" font-size="9.5">0 s</text>
    <text x="${W - padR}" y="${H - 6}" text-anchor="end" fill="var(--chart-axis-text)" font-size="9.5">${formatTimeLabel(tMax)}</text>
  `;
}

function renderP3Columns(tables, sources) {
  const host = $('p3ProfileMapping');
  host.replaceChildren();
  for (const {fileName, columns, data} of tables) {
    const title = document.createElement('strong');
    title.textContent = fileName + ' · ' + data.length + ' 点';
    host.append(title);
    for (const c of columns) {
      const row = document.createElement('label');
      row.textContent = c.header;
      const role = document.createElement('select');
      const unit = document.createElement('select');
      role.setAttribute('aria-label',c.header + ' 用途');
      unit.setAttribute('aria-label',c.header + ' 单位');
      role.add(new Option('请选择列用途',''));
      if (!c.fixedUnit || timeUnits.includes(c.unit)) role.add(new Option('时间','time'));
      if (!c.time && !timeUnits.includes(c.unit))
        sources.forEach(([name],i) => role.add(new Option(name,String(i))));
      role.value = c.role;
      role.disabled = c.time;
      const updateUnits = () => {
        unit.replaceChildren(new Option('单位',''));
        const units = c.role === 'time' ? timeUnits : wattUnits;
        for (const u of units) unit.add(new Option(u,u));
        unit.value = c.unit;
        unit.disabled = c.fixedUnit || !c.role;
      };
      updateUnits();
      role.onchange = () => {
        if ((role.value === 'time') !== (c.role === 'time')) c.unit = '';
        c.role = role.value;
        updateUnits();
        refreshProfileImportPreview();
      };
      unit.onchange = () => { c.unit = unit.value; refreshProfileImportPreview(); };
      row.append(role,unit);
      host.append(row);
    }
  }
}

function refreshProfileImportPreview() {
  if (!_profileImportState) return null;
  const p = store.state.project;
  const timeUnit = $('selProfileTimeUnit')?.value || _profileImportState.detectedUnit || 's';
  const twoColMode = $('selProfileTwoColMode')?.value;
  const decimate = Boolean($('chkProfileDecimate')?.checked);
  const maxPoints = Math.max(10, Math.min(200, Math.round(Number($('inProfileMaxPts')?.value) || 40)));

  let res;
  try {
    if (_profileImportState.tables) {
      if (_profileImportState.project !== p || store.state.projectRevision !== _profileImportState.revision)
        throw Error('工程已修改，请重新导入');
      res = mergeP3Tables(_profileImportState.tables, p.sources, p.steps);
      $('btnConfirmProfileImport').disabled = false;
      $('profileImportWarnings').style.display = 'none';
      $('profilePreviewStats').textContent = `${res.schedule.length} 点 · ${formatTimeLabel(res.schedule.at(-1).t)} · ${p3HasPowerLaw(p) ? '参考温度表值' : '输入'} ${Number(res.energyJ.toPrecision(7))} J · 峰值 ${Number(res.appliedPeakW.toPrecision(5))} W`;
      $('profileStatus').textContent = `每段 ${p.steps} 步，共 ${res.count} 步 · 末行不计能量`;
      renderProfileSparklineSvg($('profilePreviewChart'),res.schedule);
      return res;
    }
    res = buildMultistageFromTable(_profileImportState.rows, p.sources, {
      preview: true,
      columnTargets: _profileImportState.targets,
      timeUnit,
      twoColMode,
      decimate,
      maxPoints,
    });
  } catch (err) {
    $('profilePreviewStats').textContent = '—';
    renderProfileSparklineSvg($('profilePreviewChart'),[]);
    if ($('profileImportWarnings')) {
      $('profileImportWarnings').style.display = 'block';
      $('profileImportWarnings').textContent = err.message;
      $('profileStatus').textContent = '请检查导入数据';
    }
    if ($('btnConfirmProfileImport')) $('btnConfirmProfileImport').disabled = true;
    return null;
  }

  _profileImportState.lastResult = res;
  if ($('btnConfirmProfileImport')) $('btnConfirmProfileImport').disabled = Boolean(res.blocked);
  if ($('wrapProfileTwoColMode')) $('wrapProfileTwoColMode').style.display = res.isTwoCol ? 'flex' : 'none';
  if ($('profileMappingWrap')) $('profileMappingWrap').style.display = !res.isTwoCol ? 'flex' : 'none';
  if (!res.isTwoCol && $('profileMappingList')) {
    const host = $('profileMappingList');
    host.replaceChildren();
    res.columnMapping.forEach((m, i) => {
      const label = document.createElement('label');
      label.className = 'profile-map-chip' + (m.matched ? ' matched' : '');
      label.textContent = m.header + ' → ';
      const select = document.createElement('select');
      select.add(new Option('请选择热源', ''));
      for (const [name] of p.sources) select.add(new Option(name, name));
      select.value = m.target ?? '';
      select.onchange = () => {
        _profileImportState.targets[i] = select.value;
        refreshProfileImportPreview();
      };
      label.append(select);
      host.append(label);
    });
  }
  if ($('profileDecimateRow')) {
    $('profileDecimateRow').style.display = res.rawRowCount > 40 ? 'flex' : 'none';
  }
  if ($('profileFileMeta')) {
    $('profileFileMeta').textContent = `${_profileImportState.fileName} · ${res.isTwoCol ? '2 列' : `${res.dataCols + 1} 列`} · 共 ${res.rawRowCount} 个节点`;
  }
  if (res.blocked) {
    $('profilePreviewStats').textContent = '请先确认每列的热源与单位';
    $('profileStatus').textContent = '尚未导入';
  } else if ($('profilePreviewStats')) {
    const decTxt = res.decimated ? `抽稀后 ${res.schedule.length}/${res.rawRowCount} 点 · ` : `${res.schedule.length} 点 · `;
    const peak = res.appliedPeakW === res.originalPeakW ? '' : `${Number(res.originalPeakW.toPrecision(5))} → `;
    $('profilePreviewStats').textContent = `${decTxt}时长 ${formatTimeLabel(res.totalDurationS)} · 输入 ${Number(res.energyJ.toPrecision(7))} J · 峰值 ${peak}${Number(res.appliedPeakW.toPrecision(5))} W`;
    $('profileStatus').textContent = `${res.schedule.length} 个节点` +
      (res.warnings.length ? ` · ${res.warnings.length} 条提示` : '');
  }
  renderProfileSparklineSvg($('profilePreviewChart'), res.schedule);
  if ($('profileImportWarnings')) {
    if (res.warnings.length) {
      $('profileImportWarnings').style.display = 'block';
      $('profileImportWarnings').textContent = res.warnings.join('；');
    } else {
      $('profileImportWarnings').style.display = 'none';
    }
  }
  return res;
}

async function openProfileImportFile(files) {
  const file = files[0];
  if (!file) return;
  const p = store.state.project;
  if (!p.sources || !p.sources.length) {
    showToast('当前工程没有发热源，请先添加至少 1 个热源后再导入功率曲线', 4500);
    return;
  }
  try {
    const p3 = p.independent_pitch_mm != null;
    const revision = store.state.projectRevision;
    $('p3ProfilePanel').hidden = !p3;
    $('standardProfilePanel').style.display = p3 ? 'none' : '';
    if (p3) {
      if (files.length > p.sources.length || files.some(f => !/\.(txt|csv|tsv)$/i.test(f.name)) ||
          files.reduce((sum,f) => sum + f.size,0) > 2 ** 20)
        throw Error('请为每个热源至多选择一个 TXT/CSV/TSV，合计不超过 1 MiB');
      const tables = [];
      for (const f of files) {
        const parsed = await parseProfileFile(f,f.name,{ textOnly:true });
        tables.push(inspectP3Table(parsed,p.sources));
      }
      if (store.state.project !== p || revision !== store.state.projectRevision) throw Error('工程已修改，请重新导入');
      _profileImportState = {tables, project:p, revision, fileName:`${files.length} 份功率记录`};
      $('profileFileMeta').textContent = `P3 · ${files.length} 个文件 · ${p.sources.length} 个热源 · 从环境温度启动`;
      $('profileMappingWrap').style.display = $('profileDecimateRow').style.display = 'none';
      renderP3Columns(tables,p.sources);
      refreshProfileImportPreview();
      $('dlgProfileImport').showModal();
      return;
    }
    const parsed = await parseProfileFile(file, file.name);
    if (store.state.project !== p || revision !== store.state.projectRevision) throw Error('工程已修改，请重新导入');
    const initial = buildMultistageFromTable(parsed.rows, p.sources, { decimate: false, preview: true });
    _profileImportState = {
      fileName: parsed.fileName,
      format: parsed.format,
      rows: parsed.rows,
      detectedUnit: initial.detectedUnit,
      targets: [],
      lastResult: initial,
    };
    if ($('selProfileTimeUnit')) $('selProfileTimeUnit').value = initial.detectedUnit;
    if ($('selProfileTwoColMode')) {
      $('selProfileTwoColMode').innerHTML =
        '<option value="">请选择功耗分配方式</option>' +
        `<option value="proportional">按额定功率比例分配总功率 (W)</option>` +
        `<option value="scale">作为倍率缩放所有热源 (×P)</option>` +
        p.sources.map((s) => `<option value="target:${escapeHtml(s[0])}">仅作用于 ${escapeHtml(s[0])} (W)</option>`).join('');
      $('selProfileTwoColMode').value = initial.twoColMode;
    }
    if ($('chkProfileDecimate')) $('chkProfileDecimate').checked = false;
    if ($('inProfileMaxPts')) $('inProfileMaxPts').value = '40';
    refreshProfileImportPreview();
    $('dlgProfileImport')?.showModal();
  } catch (err) {
    showToast('功率文档导入失败: ' + err.message, 6000);
  }
}

function resetPickStatus() {
  // Clearing an empty network or switching away does not change the project revision.
  networkPickSeq++;
  $('hoverBadge2D').textContent = `L${store.state.view.activeLayer + 1} · 就绪`;
}

async function runElectricalAction(action, { portsOverride = null } = {}) {
  if (store.state.busy) return;
  const p = store.state.project;
  const el = ensureElectrical();
  if (action === 'coupled') {
    el.enabled = true;
    el.action = 'coupled';
    syncFormFromState();
    return runSimulation();
  }
  if (action !== 'pick') unlockAudio();
  if (action === 'pick' && store.state.electricalRuntime.networkHighlight) {
    // A failed or empty pick must not leave the previous conductor selected.
    resetPickStatus();
    store.clearNetworkHighlight();
    renderElectricalPortsTable();
    editor2d.render(store.state);
  }
  const selectedIndex = store.state.view.networkIndex;
  const pickSeq = networkPickSeq;
  const coldStart = $('offline')?.dataset.state !== 'ready';
  let elPayload;
  try {
    commitElectricalLimitEdits(el, readElectricalLimitEdits(el, action));
    elPayload = buildElectricalPayload(p, action, portsOverride, selectedIndex);
  } catch (err) {
    showToast(err.message, 5000);
    return;
  }

  const labelMap = {
    pick: '选网连通分析中',
    dc: '冷态直流求解中',
    ampacity: '载流能力反推中',
  };
  const jobId = newJobId();
  const revision = store.state.projectRevision;
  let archiveStatus = 'done';
  let archiveErr = '';
  try {
    setBusy(true, labelMap[action] || '电学求解中', jobId, revision);
    const checkPending = () => {
      checkPendingSolve(jobId, p, revision);
      checkPendingElectricalLimits(el, action);
      if (action === 'pick' && (pickSeq !== networkPickSeq || selectedIndex !== store.state.view.networkIndex))
        throw Error('选网已取消');
    };
    await waitForSolveEngine(checkPending);
    if (coldStart) elPayload = buildElectricalPayload(p, action, portsOverride, selectedIndex);
    if (action === 'ampacity') configureElectricalRun(p, elPayload, window.__NATIVE_DESKTOP__);
    const payload = buildSolverPayload({
      electrical: elPayload,
      ...automaticHybridRequest(p, elPayload, window.__NATIVE_DESKTOP__),
    });

    // Ensure board preview exists and matches current geometry
    if (!store.state.board) {
      const prevData = await previewSolverBoard();
      checkPending();
      store.setBoardPreview(prevData);
    }

    if (payload.hybrid_primary && ['dc', 'ampacity'].includes(action)) {
      startMeshReview(workProgress, p, elPayload);
    }
    setWorkStage(labelMap[action] || '电学求解中');
    const request = ['dc','ampacity'].includes(action) ? thermalJobRequest(p, payload, window.__NATIVE_DESKTOP__) : payload;
    const res = await apiJson('/run', request, { jobId });
    if (workProgress?.jobId !== jobId || workProgress.cancelled) throw Error('已取消');
    if (revision !== store.state.projectRevision || p !== store.state.project) {
      resetThermalScope(p);
      archiveStatus = 'cancelled';
      archiveErr = '计算期间工程已修改，已丢弃过期电学结果';
      showToast(archiveErr, 4000);
      return;
    }

    if (action === 'pick' && (pickSeq !== networkPickSeq || selectedIndex !== store.state.view.networkIndex || workProgress?.cancelled)) return;
    const elRes = res.electrical ? { ...res.electrical } : { ...res };
    if (Array.isArray(res.notes) && res.notes.length && !elRes.notes) {
      elRes.notes = res.notes;
    }
    if (action !== 'pick') {
      workProgress.solverReport = completedSolverReport(res, action);
      workProgress.solvedMixed = res.mixed_mesh?.active === true;
      if (res.mixed_mesh) elRes.mixed_mesh = res.mixed_mesh;
    }
    const decoded = decodeElectricalMaps(elRes);
    if (action === 'pick' && !decoded?.pixel_count) throw Error('未选中连通铜皮，请重新点选铜皮或过孔');
    store.setElectricalRuntime(action, elRes, decoded, res.auto_hybrid);
    renderElectricalPortsTable();

    if (action === 'pick') {
      store.updateView({ fieldOverlayMode: 'temperature' });
      const pxCount = decoded.pixel_count;
      const viaCount = decoded.via_indices.length;
      $('hoverBadge2D').textContent = `选网完成 · ${pxCount} 导体像素 · ${viaCount} 连通过孔`;
      renderAllViews();
      showToast(`选网高亮完成：${pxCount} 像素，${viaCount} 个连通过孔`);
    } else if (action === 'dc') {
      if (decoded?.J_A_mm2) {
        store.updateView({ fieldOverlayMode: 'J_A_mm2', showThermalOverlay: true });
      }
      switchResultTab('electrical');
      renderAllViews();
      const rEq = elRes.effective_mOhm;
      const pCu = elRes.copper_W;
      const dropMv = elRes.max_drop_mV ?? elRes.drop_mV;
      const rTxt = rEq != null ? `R_eq=${Number(rEq).toFixed(3)} mΩ` : '';
      const pTxt = pCu != null ? `P_cu=${Number(pCu).toFixed(3)} W` : '';
      const dTxt = dropMv != null ? `ΔV=${Number(dropMv).toFixed(2)} mV` : '';
      $('workOutcome').textContent = `冷态直流完成 · ${[rTxt, pTxt, dTxt].filter(Boolean).join(' · ')}`;
      playSolveSound('success');
      showToast(`冷态直流完成：${[rTxt, pTxt, dTxt].filter(Boolean).join(' · ')}`);
    } else if (action === 'ampacity') {
      if (decoded?.J_A_mm2) {
        store.updateView({ fieldOverlayMode: 'J_A_mm2', showThermalOverlay: true });
      }
      switchResultTab('electrical');
      renderAllViews();
      const amp = elRes.ampacity || {};
      const statusTxt =
        reportableAmpacity(amp)
          ? amp.fixed_ratio
            ? `固定比例 · 首路允许标称电流 ${Number(amp.allowable_A)} A（区间 [${Number(amp.lower_A)}, ${Number(amp.upper_A)}] A）`
            : `允许电流 ≈ ${Number(amp.allowable_A).toFixed(2)} A（区间 [${Number(amp.lower_A).toFixed(2)}, ${Number(amp.upper_A).toFixed(2)}] A）`
          : amp.status === 'bracketed' && amp.thermal_rom && amp.thermal_rom.verified_bounds !== true
          ? '上下界尚未完成全阶复核，暂无允许电流'
          : `状态：${amp.status || 'undetermined'}${amp.reason ? `（${amp.reason}）` : ''}，不报告单一允许电流`;
      const response = amp.response_model;
      const method = response?.fallback_reason === 'ampacity_rom' ? ' · 已使用降阶模型选择试算电流'
        : response?.eligible ? ` · 预测 ${response.proposals.length} 次，已收敛 ${response.verified_trials}/${response.attempted_trials} 次`
        : response ? ' · 已使用原搜索' : '';
      $('workOutcome').textContent = `载流反推完成 · ${statusTxt}${method}`;
      playSolveSound('success');
      showToast(`载流反推完成：${statusTxt}`, 5000);
    }
  } catch (err) {
    const msg = String(err?.message || '');
    const isCancel = /已停止|已取消|cancelled|abort/i.test(msg);
    archiveStatus = isCancel ? 'cancelled' : 'error';
    archiveErr = msg;
    if (action !== 'pick') resetThermalScope(p);
    if (action !== 'pick' && !isCancel) {
      playSolveSound('error');
    }
    if (action !== 'pick' && !isCancel) $('workOutcome').textContent = `本次求解失败 · ${msg}`;
    showToast(isCancel ? '求解已停止。' : `电学求解失败 · ${msg}`, 6000);
  } finally {
    if (action !== 'pick') {
      await finalizeAndArchiveProgress(jobId, archiveStatus, archiveErr);
    }
    if (workProgress?.jobId === jobId) setBusy(false);
  }
}

function coupledElectricalPayload(project) {
  const effective = window.__NATIVE_DESKTOP__ ? effectiveSolverProject(project, window.__SOLVER_CAPS__) : project;
  const payload = buildElectricalPayload(effective, 'coupled');
  if (project.runMode !== 'pulse') return payload;
  const ids = parseViaHistoryIndices($('viaHistoryIds').value);
  if (ids.length) payload.via_history_indices = ids;
  if (['smart', 'region'].includes(payload.thermal_mode) && $('elRefineVias').checked) {
    if (!ids.length) throw Error('请先填写要细化的过孔编号');
    const radius = Number($('elRefineRadius').value);
    if (!(radius > 0 && radius <= 5)) throw Error('细化半径须大于 0 且不超过 5 mm');
    payload.adaptive_mesh.via_refine_indices = [...ids];
    payload.adaptive_mesh.via_refine_radius_mm = radius;
    delete payload.adaptive_mesh.load_focus;
    delete payload.adaptive_mesh.balanced_focus;
    delete payload.adaptive_mesh.net_coarsen;
  }
  return payload;
}

async function runSimulation() {
  if (store.state.busy) return;
  unlockAudio();
  const p = store.state.project;
  const el = ensureElectrical();

  let p3;
  try { p3 = independentThermalRequest(p, window.__NATIVE_DESKTOP__); }
  catch (error) { showToast(error.message, 6500); return; }

  // Route standalone electrical modes directly when electrical is enabled with dc/ampacity action
  if (el.enabled && (el.action === 'dc' || el.action === 'ampacity')) {
    return runElectricalAction(el.action);
  }

  const useElectricalCoupled = Boolean(el.enabled);
  const p3dc = p3?.independent_thermal.dc;
  if (p3dc && p.sources?.length && [p3dc,...(p3dc.additional_networks ?? [])].some(n=>n.waveform) &&
      !window.confirm('I(t) 仅计算板铜和孔壁损耗，不能推算 MOS 开关损耗或频变阻抗。器件功耗（含 P(t) 或温漂模型）将另行叠加。确认这些功耗未包含同一板铜损耗？')) return;
  if (p3 && p.runMode === 'multistage' && p3HasPowerLaw(p) && !window.confirm(
    '多段表将作为各器件参考温度下的绝对功率，替换基准功耗，再按温度模型修正。MOS 按导通损耗占比修正。若表中已含温漂，请取消并先移除相应器件的温漂模型。确认使用此基准？'
  )) return;
  if (!useElectricalCoupled && !p3?.independent_thermal.dc && (!p.sources || p.sources.length === 0)) {
    showToast('当前无发热源，请先添加至少 1 个热源（或启用第 7 节铜皮电流注入）后再开始仿真', 4500);
    return;
  }

  const coldStart = $('offline')?.dataset.state !== 'ready';
  let elPayload = null;
  if (useElectricalCoupled) {
    try {
      commitElectricalLimitEdits(el, readElectricalLimitEdits(el, 'coupled'));
      elPayload = coupledElectricalPayload(p);
    } catch (err) {
      showToast(err.message, 5000);
      return;
    }
  }

  const jobId = newJobId();
  const revision = store.state.projectRevision;
  let archiveStatus = 'done';
  let archiveErr = '';
  try {
    const clearance = validateEnclosureClearance(p.environment, p.thick);
    if (!clearance.ok) {
      showToast('外壳净空不足：' + clearance.message, 5000);
      return;
    }
    setBusy(true, '等待求解器', jobId, revision);
    stopTimelinePlayback();
    store.updateView({ lastPick: null, pickedCurves: [], chartCursorT: null });
    $('hoverBadge2D').textContent = '仿真计算中，已清除旧选点与曲线…';
    if ($('pickBadge3D')) $('pickBadge3D').textContent = '仿真计算中，已清除旧选点与曲线…';
    updatePickCurveButtons();
    const checkPending = () => {
      checkPendingSolve(jobId, p, revision);
      if (useElectricalCoupled) checkPendingElectricalLimits(el, 'coupled');
    };
    await waitForSolveEngine(checkPending);
    // Early validation above sees no desktop capabilities during startup.
    if (coldStart && useElectricalCoupled) elPayload = coupledElectricalPayload(p);
    const reviewMesh = configureElectricalRun(p, elPayload, window.__NATIVE_DESKTOP__, stageArchiveOption.selected());
    const hybridRequest = p3 ? {} : automaticHybridRequest(p, elPayload, window.__NATIVE_DESKTOP__);
    if (((reviewMesh && elPayload.pause_after_mesh) || hybridRequest.pause_after_mesh)
        && (!window.resumeDesktopMesh || !window.readDesktopStatus)) {
      throw Error('当前桌面引擎无法暂停检查网格，请勾选「网格生成后自动继续」。');
    }
    // Enforce strict physics rule: nonlinear / multistage / periodic / submodel / electrical must use simultaneous 'load' mode
    const useSubmodel = !p.ecu?.enabled && Boolean(p.submodel?.enabled) && !elPayload?.thermal_mode;
    if (
      (p.nonlinear.enabled ||
        p.runMode === 'multistage' ||
        p.runMode === 'periodic' ||
        useSubmodel ||
        useElectricalCoupled) &&
      p.mode === 'unit'
    ) {
      p.mode = 'load';
      syncFormFromState();
      showToast('已自动切换至「同时发热」实际功耗直算模式');
    }
    setWorkStage('检查网格与材料');
    const payload = buildSolverPayload(p3 ?? {
      ...(useElectricalCoupled ? { electrical: elPayload } : thermalRomRequest(p, window.__NATIVE_DESKTOP__)),
      ...hybridRequest,
      ...pureRegularGpuRequest(p, useElectricalCoupled ? elPayload : null, window.__NATIVE_DESKTOP__),
    });

    // Ensure board preview matches current board parameters before solving
    const prevData = await previewSolverBoard();
    checkPending();
    store.setBoardPreview(prevData);
    if (reviewMesh || (!elPayload && (payload.auto_hybrid || payload.thermal_smart_board))) startMeshReview(workProgress, p, elPayload);
    workProgress.variableCopper = elPayload?.variable_copper_amg === true;

    setWorkStage(
      useElectricalCoupled
        ? '电热耦合求解中'
        : payload.thermal_smart_board ? 'PCB 智能加密与 STEP 外壳求解中' : useSubmodel
          ? (payload.auto_hybrid ? '热分析智能加密求解中' : '局部子模型求解中')
          : p3 ? 'P3 · 独立分层求解中' : 'FVM 求解中',
      lastSolve?.revision === revision ? lastSolve.duration : null
    );
    const request = thermalJobRequest(p, payload, window.__NATIVE_DESKTOP__);
    const res = await apiJson(useSubmodel ? '/submodel' : '/run', request, { jobId });
    if (workProgress?.cancelled || workProgress?.jobId !== jobId) throw Error('已取消');
    if (revision !== store.state.projectRevision || p !== store.state.project
        || (reviewMesh && !workProgress.matchesRequest())) throw Error('计算期间工程已更改，已丢弃过期结果');
    lastSolve = { revision, duration: performance.now() - workProgress.start };
    setWorkStage('整理结果');
    const fieldData = res.fieldData || null;
    const summary = computeResultSummary(res, fieldData, p);
    $('verifyHost').textContent = '';
    const { files, edge, drill, silkscreen, parts, ecu, ...modelInputs } = payload;
    if (modelInputs.electrical?.save_stage_data) {
      modelInputs.electrical = { ...modelInputs.electrical };
      delete modelInputs.electrical.save_stage_data;
    }
    if (ecu) modelInputs.ecu = ecuSummary(ecu);
    const artifacts = { copper: files.map((file) => file.name), outline: edge?.name, drill: drill?.name };
    workProgress.solverReport = completedSolverReport(res);
    workProgress.solvedMixed = res.mixed_mesh?.active === true;
    if (res.independent_thermal?.active) workProgress.acceptedThermalRoute = 'P3 独立分层';
    else if (workProgress.solvedMixed && !res.electrical) workProgress.acceptedThermalRoute = '整板混合网格';
    store.setResult(res, fieldData, summary, structuredClone({ ...modelInputs, artifacts }));
    if (res.electrical) {
      const elWithNotes = Array.isArray(res.notes) && res.notes.length && !res.electrical.notes
        ? { ...res.electrical, notes: res.notes }
        : res.electrical;
      const decoded = decodeElectricalMaps(elWithNotes);
      store.setElectricalRuntime('coupled', elWithNotes, decoded);
      renderElectricalPortsTable();
    } else {
      store.clearElectricalRuntime({ clearHighlight: false });
    }
    const rounds = res.independent_thermal?.feedback?.frames?.[0]?.iterations ?? res.nonlinear_log?.iterations;
    const cuW = res.electrical?.copper_W;
    const cuTxt = cuW != null ? ` · ${p.runMode === 'pulse' ? '加热末' : ''}铜耗 ${Number(cuW).toFixed(2)} W` : '';
    $('workOutcome').textContent = `上次完成 · ${(lastSolve.duration / 1000).toFixed(1)} 秒${Number.isFinite(rounds) ? ` · 稳态 Picard ${rounds} 轮` : ''}${cuTxt}`;
    $('hoverBadge2D').textContent = '仿真完成 · 点击热图读取温度，再点「+ 追踪曲线」';
    if ($('pickBadge3D')) $('pickBadge3D').textContent = '仿真完成 · 点击 3D 铜层测温，再点「+ 追踪曲线」';

    if (viewer3d) {
      viewer3d.setBoard(prevData, store.state.project, store.state.view);
      viewer3d.setThermalField(store.state.result, store.state.view);
    }
    syncMomentAndCaseSelectors();
    if (res.electrical && (!p.probes || p.probes.length === 0) && (!p.sources || p.sources.length === 0)) {
      switchResultTab('electrical');
    }
    renderAllViews();
    const mesh = solvedMesh(res);
    const fineStep = res.submodel?.mesh?.dx_f_mm;
    const subTag = Number.isFinite(fineStep) ? `（局部 ${fineStep} mm）` : '';
    const trCnt = getTransientMomentIndices(res).length;
    const frameTag = trCnt > 1 ? ` · 已生成 ${trCnt} 帧瞬态云图` : '';
    const feTime = res.electrical?.first_exceeded?.time_s;
    const exceedTag = feTime != null ? ` · 首次越限 @ ${formatTimeLabel(feTime)}` : '';
    playSolveSound('success');
    const hybrid = automaticHybridSummary(store.state.result);
    const localCount = hybrid?.windows.filter(window => window.scope !== 'board').length;
    const hybridTag = localCount ? ` · ${localCount} 个局部混合网格窗口` : '';
    const fallbackTag = mesh.meshFallback ? '（混合网格回退）' : '';
    const boardReading = Number.isFinite(summary.maxBoardC) ? `最高板温 ${summary.maxBoardC.toFixed(1)} °C` : '无有效板温';
    showToast(`仿真完成${frameTag} · ${mesh.meshLabel}${subTag}${fallbackTag} · ${boardReading}${cuTxt}${exceedTag}${hybridTag}`);
  } catch (err) {
    const msg = String(err?.message || '');
    const isCancel = /已停止|已取消|cancelled|abort/i.test(msg);
    archiveStatus = isCancel ? 'cancelled' : 'error';
    archiveErr = msg;
    if (!isCancel) {
      playSolveSound('error');
    }
    if (isCancel && workProgress?.jobId === jobId) workProgress.cancelAccepted = true;
    if (!isCancel) $('workOutcome').textContent = `本次仿真失败 · ${msg}`;
    resetThermalScope(p);
    showToast(isCancel ? '仿真已停止，工程输入已保留。' : `仿真失败 · ${msg}`, 6000);
  } finally {
    await finalizeAndArchiveProgress(jobId, archiveStatus, archiveErr);
    if (workProgress?.jobId === jobId) setBusy(false);
  }
}

function getMaxTjForMoment(res, amb, momentIdx, caseIdx, project) {
  if (!res) return null;
  const auxNames = res.aux_names || [];
  const tjIndices = [];
  auxNames.forEach((name, idx) => {
    if (name.startsWith('Tj_')) tjIndices.push(idx);
  });
  if (!tjIndices.length) return null;

  const labels = res.moment_labels || [];
  const label = labels[momentIdx] || '';
  const cIdx = Math.max(0, caseIdx || 0);
  const pickFromRow = (row) => {
    if (!row || !row.length) return null;
    let mx = null;
    for (const idx of tjIndices) {
      if (!Number.isFinite(row[idx])) continue;
      const val = amb + row[idx];
      if (mx === null || val > mx) mx = val;
    }
    return mx;
  };

  const momentTimes = Array.isArray(res.moment_times_s) ? res.moment_times_s : null;
  const targetMomentT =
    momentTimes && momentTimes[momentIdx] !== null && momentTimes[momentIdx] !== undefined && Number.isFinite(Number(momentTimes[momentIdx]))
      ? Number(momentTimes[momentIdx])
      : null;

  if (targetMomentT === null && (momentIdx === 0 || label.includes('稳态'))) {
    const steadyRow = res.aux_steady?.[cIdx] || res.aux_steady?.[0];
    const v = pickFromRow(steadyRow);
    if (v !== null) return v;
  }

  const auxSeries = res.aux || [];
  if (!auxSeries.length) {
    return pickFromRow(res.aux_steady?.[cIdx] || res.aux_steady?.[0]);
  }

  if (targetMomentT !== null && Array.isArray(res.t) && res.t.length === auxSeries.length) {
    const tArr = res.t;
    let lo = 0;
    let hi = tArr.length - 1;
    if (targetMomentT <= tArr[0]) {
      return pickFromRow(auxSeries[0]?.[cIdx] || auxSeries[0]?.[0]);
    }
    if (targetMomentT >= tArr[hi]) {
      return pickFromRow(auxSeries[hi]?.[cIdx] || auxSeries[hi]?.[0]);
    }
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (tArr[mid] <= targetMomentT) lo = mid;
      else hi = mid;
    }
    const rowLo = auxSeries[lo]?.[cIdx] || auxSeries[lo]?.[0];
    const rowHi = auxSeries[hi]?.[cIdx] || auxSeries[hi]?.[0];
    const dt = tArr[hi] - tArr[lo];
    const f = dt > 0 ? (targetMomentT - tArr[lo]) / dt : 1;
    let mx = null;
    for (const idx of tjIndices) {
      const v0 = rowLo?.[idx];
      const v1 = rowHi?.[idx];
      if (!Number.isFinite(v0) || !Number.isFinite(v1)) continue;
      const val = amb + v0 + f * (v1 - v0);
      if (mx === null || val > mx) mx = val;
    }
    if (mx !== null) return mx;
  }

  if (label.includes('冷却结束') || label.includes('末尾')) {
    const lastRow = auxSeries[auxSeries.length - 1]?.[cIdx] || auxSeries[auxSeries.length - 1]?.[0];
    return pickFromRow(lastRow);
  }

  if (label.includes('加热结束') && Array.isArray(res.t) && res.t.length === auxSeries.length) {
    const targetT = Number(project?.heat || 0);
    if (targetT > 0) {
      let bestTi = 0;
      let bestDiff = Infinity;
      for (let ti = 0; ti < res.t.length; ti++) {
        const diff = Math.abs(res.t[ti] - targetT);
        if (diff <= bestDiff) {
          bestDiff = diff;
          bestTi = ti;
        }
      }
      const row = auxSeries[bestTi]?.[cIdx] || auxSeries[bestTi]?.[0];
      const v = pickFromRow(row);
      if (v !== null) return v;
    }
  }

  if (!label.includes('峰值')) return null;
  // Older peak frames can lack a time coordinate.
  let peak = null;
  for (let ti = 0; ti < auxSeries.length; ti++) {
    const row = auxSeries[ti]?.[cIdx] || auxSeries[ti]?.[0];
    const v = pickFromRow(row);
    if (v !== null && (peak === null || v > peak)) peak = v;
  }
  return peak;
}

function computeResultSummary(res, fieldData, project) {
  const amb = Number(project.ambient ?? 25);
  const meta = res.fields_meta;
  const nMoments = meta?.moments || 1;
  const mIdx =
    Number.isInteger(res.default_moment_idx) && res.default_moment_idx >= 0 && res.default_moment_idx < nMoments
      ? res.default_moment_idx
      : nMoments > 1
        ? nMoments - 1
        : 0;
  let maxBoardC = null;
  if (fieldData && meta) {
    const b = computeFieldBounds(
      fieldData,
      meta,
      mIdx,
      0,
      'all',
      amb,
      thermalFill(store.state.board, meta),
      localFieldMetadata(res)
    );
    maxBoardC = res.independent_thermal?.frame_peak_C?.[mIdx] ?? b.maxC;
  }

  const maxTjC = getMaxTjForMoment(res, amb, mIdx, 0, project);
  const hasCauerTj = maxTjC !== null;
  const tLimitC = Number(res.t_limit_C ?? project.nonlinear?.tLimitC ?? 175);
  if (Number.isFinite(res.transient_board_peak_C)) maxBoardC = res.transient_board_peak_C;
  const peakRefC = maxBoardC == null ? null : maxTjC == null ? maxBoardC : Math.max(maxBoardC, maxTjC);
  const nlStatus = res.nonlinear_log?.status || (res.independent_thermal?.feedback ? 'nonlinear' : 'linear');
  const fused = nlStatus === 'extreme_temp_fuse' || nlStatus === 'thermal_runaway_risk';
  const converged = res.nonlinear_log ? Boolean(res.nonlinear_log.converged) : true;
  const verdict = evaluateThermalVerdict({
    peakC: res.peak_ref_C ?? peakRefC,
    tLimitC,
    converged,
    fuse: fused,
    stopReason: res.stop_reason ?? res.submodel?.stop_reason ?? 'completed',
    hasCauerTj,
  });

  const totalP = totalHeatPower(res, project.sources.length, project.mode);

  return {
    maxBoardC,
    maxTjC,
    hasCauerTj,
    tjConclusion: verdict.tjConclusion,
    totalP,
    ambient: amb,
    tLimitC: verdict.tLimitC,
    peakRefC: verdict.peakC ?? peakRefC,
    designMarginK: res.design_margin_K ?? verdict.marginK,
    verdict: res.verdict ?? verdict.verdict,
    verdictLabel: res.verdict_label ?? verdict.label,
    stopReason: res.stop_reason ?? res.submodel?.stop_reason ?? verdict.stopReason,
    refinementStatus: res.refinement_status ?? res.submodel?.refinement_status ?? 'not_enabled',
    balanceW: Math.max(Math.abs(res.balance ?? 0), Math.abs(res.transient_balance_W ?? 0)),
    nlStatus,
    nlIters: res.independent_thermal?.feedback?.frames?.[0]?.iterations ?? res.nonlinear_log?.iterations ?? 0,
  };
}

// =========================================================================
// Sync Left Parameter Tree UI <-> State
// =========================================================================

function syncSnapshotControls() {
  const box = $('snapshotConfigBox');
  if (!box) return;
  const p = store.state.project;
  const fixedFrames = p.runMode === 'steady' || p.independent_pitch_mm != null;
  box.style.display = fixedFrames ? 'none' : 'flex';
  if (fixedFrames) return;

  if (!p.snapshot || typeof p.snapshot !== 'object') {
    p.snapshot = { auto: true, stepSec: 0.2, unit: 'ms' };
  }
  const totalDur = computeProjectTotalDuration(p);
  const rec = recommendSnapshotStep(totalDur);
  if (p.snapshot.auto !== false) {
    p.snapshot.stepSec = rec.stepSec;
    p.snapshot.unit = rec.unit;
  }
  const unit = p.snapshot.unit === 's' ? 's' : 'ms';
  const stepSec = Math.max(1e-4, Number(p.snapshot.stepSec) || rec.stepSec);
  const displayVal = unit === 'ms' ? Math.round(stepSec * 100000) / 100 : Math.round(stepSec * 1000) / 1000;

  if ($('chkSnapAuto')) $('chkSnapAuto').checked = p.snapshot.auto !== false;
  if ($('inSnapStep')) {
    $('inSnapStep').value = String(displayVal);
    $('inSnapStep').step = unit === 'ms' ? '10' : '0.1';
  }
  if ($('selSnapUnit')) $('selSnapUnit').value = unit;

  const meshMode = p.electrical?.enabled ? p.electrical.thermal_mode ?? 'legacy' : 'legacy';
  let cell = p.cell || 1.5;
  if (meshMode === 'full_fine') cell = Math.min(cell, p.electrical.fine_cell_mm || 0.5);
  const nx = Math.max(2, Math.round((p.w || 100) / Math.max(0.1, cell)));
  const ny = Math.max(2, Math.round((p.h || 72) / Math.max(0.1, cell)));
  const cases = p.mode === 'unit' ? Math.max(1, (p.sources || []).length) : 1;
  const maxFrames = meshMode === 'legacy' && p.submodel?.enabled ? 60 : 120;
  const est = estimateSnapshotFrames(totalDur, stepSec, {
    layers: p.layers || 4,
    nx,
    ny,
    cases,
    maxFrames,
  });
  const bar = $('snapEstimateBar');
  if (bar) {
    bar.classList.toggle('warn', est.capped);
    bar.textContent = est.capped
      ? `总时长 ${formatTimeLabel(totalDur)} · 超出帧数/内存上限，将自动稀疏为 ${est.count} 帧（约 ${formatTimeLabel(est.effectiveStepSec)} · ${est.estMb} MB）`
      : `总时长 ${formatTimeLabel(totalDur)} · 预计 ${est.count} 帧瞬态云图 · 约 ${est.estMb} MB`;
  }
}

function syncViaDiameters({ project, board }) {
  const summary = importedViaSummary(project, board);
  $('manualViaField').style.display = summary ? 'none' : '';
  $('importedViaField').style.display = summary ? '' : 'none';
  $('importedViaCount').textContent = summary?.label ?? '';
  $('viaDiameterNote').textContent = summary?.note ?? '默认孔径仅用于新建的手动过孔阵列。';
}

function syncFormFromState() {
  const p = store.state.project;

  $('inBoardW').value = p.w;
  $('inBoardH').value = p.h;
  $('inBoardThick').value = p.thick;
  $('selLayers').value = String(p.layers);
  $('chkSymmetric').checked = p.stackupSymmetric !== false;
  $('inViaD').value = p.viaD;
  $('inViaWall').value = p.viaWall;

  $('inKCu').value = p.kCu;
  $('inKFr4').value = p.kFr4;
  $('inKZ').value = p.kZ;
  $('inRho').value = p.rho;
  $('inCp').value = p.cp;
  const thermal = thermalInputs(p);
  $('inRhoCu').value = thermal.rhoCu;
  $('inCpCu').value = thermal.cpCu;

  // Nonlinear settings
  const nl = p.nonlinear;
  $('chkNonlinear').checked = Boolean(nl.enabled);
  $('nonlinearFields').style.display = nl.enabled ? 'flex' : 'none';
  $('nonlinearFields').style.opacity = '1';
  $('chkCopperK').checked = Boolean(nl.copperK?.enabled);
  $('inKRef').value = nl.copperK?.kRef ?? 398;
  $('inAK').value = nl.copperK?.aK ?? -0.13;
  $('selKLevel').value = String(nl.copperK?.level ?? 1);
  $('selConvInputMode').value = thermal.nonlinear.convectionInputMode;
  $('selConvInputMode').disabled = Boolean(nl.autoNaturalConv);
  $('naturalOrientation').hidden = !nl.autoNaturalConv;
  $('selNatOrientation').value = nl.orientation || 'horizontal';
  $('inEmissivity').value = nl.radiation?.emissivity ?? 0.9;
  $('chkRadiation').checked = thermal.nonlinear.radiation.enabled;
  $('chkRadiation').disabled = thermal.nonlinear.convectionInputMode === 'combined';
  $('chkAutoNatConv').checked = Boolean(nl.autoNaturalConv);
  $('chkTimOcc').checked = nl.deductTimOcclusion !== false;
  $('inTolT').value = nl.tolT ?? 0.02;
  $('inRelax').value = nl.relax ?? 0.5;
  $('inTLimit').value = nl.tLimitC ?? 175;

  // Boundaries & Enclosure
  $('inAmbient').value = p.ambient;
  $('inTopH').value = p.topH;
  $('inBotH').value = p.botH;
  $('inSideH').value = p.sideH;
  const env = p.environment || {};
  const normMode = env.mode === 'sealed' ? 'metal' : (env.mode || 'bare');
  if (env.mode === 'sealed') env.mode = 'metal';
  const showEnc = normMode === 'metal' || normMode === 'plastic';
  const useEcu = Boolean(p.ecu?.enabled);
  $('ecuMode').hidden = !useEcu;
  $('selEnvMode').value = useEcu ? 'ecu' : normMode;
  $('selEnvMode').disabled = useEcu;
  if ($('btnEcu')) {
    $('btnEcu').textContent = p.ecu ? 'ECU 外壳 · ' + p.ecu.parts.length + ' 个实体 · ' + (useEcu ? '已启用' : '已停用') : 'ECU 外壳 · 导入 STEP';
    $('btnEcu').classList.toggle('btn-active', useEcu);
  }
  $('selSolveMode').disabled = $('inFocusMm').disabled = useEcu;
  for (const id of ['btnImportProfile', 'btnImportProfileQuick']) {
    if ($(id)) $(id).disabled = useEcu;
  }
  for (const opt of $('selRunMode').options) {
    if (['multistage','periodic'].includes(opt.value)) opt.disabled = useEcu;
  }
  const showCad = useEcu || Boolean(p.ecu?.show_model);
  $('rngZScale').disabled = $('rngExplode').disabled = showCad;
  const view3d = store.state.view.view3d;
  $('rngZScale').value = showCad ? 1 : view3d.zScale;
  $('rngExplode').value = showCad ? 0 : view3d.explode;
  $('lblZScale').textContent = Number($('rngZScale').value).toFixed(1) + '×';
  $('lblExplode').textContent = $('rngExplode').value + 'mm';
  $('enclosureFields').style.display = showEnc ? 'flex' : 'none';
  $('inEncL').value = env.length ?? p.w + 20;
  $('inEncW').value = env.width ?? p.h + 18;
  $('inEncH').value = env.height ?? 28;
  $('inEncWall').value = env.wall ?? 2.5;
  $('inEncTopGap').value = env.topGap ?? 12;
  $('inEncBotGap').value = env.botGap ?? 6;
  if ($('inEncInH')) $('inEncInH').value = env.inside ?? 5.0;
  $('inEncOutH').value = env.outH ?? 10;
  $('inEncWallK').value = env.wallK ?? (normMode === 'plastic' ? 0.25 : 150);
  if ($('inEncWallRho')) $('inEncWallRho').value = env.wallRho ?? (normMode === 'plastic' ? 1200 : 2700);
  if ($('inEncWallCp')) $('inEncWallCp').value = env.wallCp ?? (normMode === 'plastic' ? 1300 : 900);
  if ($('inEncBaseG')) $('inEncBaseG').value = env.base ?? 0;
  if ($('inEncGrams')) $('inEncGrams').value = env.grams ?? 0;
  if ($('btnConvSealed')) {
    $('btnConvSealed').title = normMode === 'bare'
      ? '裸板模式禁止直接套用密闭腔体预设，请先切换为塑料壳或金属壳'
      : '套用密闭腔体自然对流参考值';
  }
  if ($('enclosureClearanceHint')) {
    const clr = validateEnclosureClearance(env, p.thick);
    $('enclosureClearanceHint').textContent = showEnc
      ? (clr.ok ? `净高 ${clr.innerHeightMm} mm · 净空有效` : `⚠ ${clr.message}`)
      : '';
    $('enclosureClearanceHint').style.color = clr.ok ? 'var(--text-secondary)' : 'var(--danger-text)';
  }

  // Highlight active convection preset button
  const eqH = (pr) =>
    pr &&
    Math.abs(Number(p.topH) - pr.topH) < 1e-6 &&
    Math.abs(Number(p.botH) - pr.botH) < 1e-6 &&
    Math.abs(Number(p.sideH) - pr.sideH) < 1e-6;
  $('btnConvBare')?.classList.toggle('btn-preset-active', eqH(CONVECTION_PRESETS.bare_natural));
  $('btnConvSealed')?.classList.toggle('btn-preset-active', eqH(CONVECTION_PRESETS.sealed_cavity));
  $('btnConvFan')?.classList.toggle('btn-preset-active', eqH(CONVECTION_PRESETS.mild_airflow));

  // Run Mode & Mesh
  $('selRunMode').value = p.runMode || 'pulse';
  $('selSolveMode').value = p.mode || 'load';
  $('modePulsePanel').style.display = p.runMode === 'pulse' ? 'flex' : 'none';
  $('modeMultistagePanel').style.display = p.runMode === 'multistage' ? 'flex' : 'none';
  const stagedP3 = p.independent_pitch_mm != null;
  $('fileProfile').multiple = stagedP3;
  $('fileProfile').accept = stagedP3 ? '.txt,.csv,.tsv' : '.txt,.csv,.tsv,.xlsx,.xls';
  $('btnImportProfileQuick').textContent = stagedP3 ? '导入 TXT/CSV' : '导入 TXT/Excel';
  $('btnImportProfileQuick').title = stagedP3 ? '可多选，示例 time_ms,Q1(mW),Q2(W)。每列指定实际热源和单位，保留所有断点。' : '导入 TXT / CSV / Excel (.xlsx) 时间-功率文档';
  $('modePeriodicPanel').style.display = p.runMode === 'periodic' ? 'flex' : 'none';
  if ($('periodicPwmHint')) {
    $('periodicPwmHint').style.display = Number(p.periodic?.period_s ?? 1) < 0.005 ? 'block' : 'none';
  }
  $('inHeatS').value = p.heat;
  $('inHeatS').min = stagedP3 ? '1e-9' : '0.01';
  $('inHeatS').step = stagedP3 ? 'any' : '0.5';
  $('inCoolS').value = p.cool;
  $('inPerPeriod').value = p.periodic.period_s;
  $('inPerDuty').value = p.periodic.duty_pct;
  $('inPerPeak').value = p.periodic.peak_scale;
  $('inPerValley').value = p.periodic.valley_scale;
  $('inPerCycles').value = p.periodic.cycles;
  $('inPerDur').value = p.periodic.duration_s;
  $('inCellMm').value = p.cell;
  $('inSteps').value = p.steps;
  if ($('inFocusMm')) $('inFocusMm').value = Number(p.focus || 0);
  if ($('chkShowSilk2D')) $('chkShowSilk2D').checked = store.state.view.showSilkscreen !== false;
  if ($('chkCopperOnly')) $('chkCopperOnly').checked = p.copperOnly !== false;
  if ($('selScaleMode')) $('selScaleMode').value = store.state.view.scaleMode || 'timeline';
  $('selCanvasSnap').value = String(store.state.view.snap2d ?? 0);
  $('chkMarkerLabels').checked = store.state.view.showMarkerLabels !== false;
  syncSnapshotControls();

  // Submodeling settings
  const sub = p.submodel || createDefaultProject().submodel;
  const subStrat = ['adaptive', 'fixed', 'full_board'].includes(sub.window_strategy)
    ? sub.window_strategy
    : (sub.adaptive ? 'adaptive' : 'fixed');
  if ($('chkSubmodel')) {
    $('chkSubmodel').checked = Boolean(sub.enabled);
    $('submodelFields').style.display = sub.enabled ? 'flex' : 'none';
    $('submodelFields').style.opacity = '1';
    if ($('selSubStrategy')) $('selSubStrategy').value = subStrat;
    $('selSubMargin').value = String(sub.margin_mm ?? 15);
    $('selSubFineCell').value = String(sub.fine_cell_mm ?? 0.5);
    if ($('inSubFluxTol')) $('inSubFluxTol').value = String(sub.flux_tol_pct ?? 5);
    if ($('inSubSeamTol')) $('inSubSeamTol').value = String(sub.seam_tol_K ?? 1);
    if ($('inSubMaxTrials')) $('inSubMaxTrials').value = String(sub.max_margin_trials ?? 3);
    $('chkSubBidir').checked = sub.bidirectional_power !== false;
    $('chkSubMulti').checked = Boolean(sub.multi_window);
    $('selSubCpuSolver').value = sub.cpu_solver ?? 'auto';
    $('chkSubReuseCache').checked = sub.reuse_cache !== false;
    for (const input of $('submodelFields').querySelectorAll('input, select')) input.disabled = !sub.enabled;
    if (sub.enabled && subStrat === 'full_board') {
      $('selSubMargin').disabled = true;
    }
    if ($('inSubMaxTrials')) $('inSubMaxTrials').disabled = !sub.enabled || subStrat !== 'adaptive';
    const tgtSel = $('selSubTarget');
    const curTgt = sub.target_source || '';
    tgtSel.innerHTML =
      `<option value="" ${curTgt === '' ? 'selected' : ''}>自动（全部热源）</option>` +
      (p.sources || [])
        .map((s) => `<option value="${escapeHtml(s[0])}" ${s[0] === curTgt ? 'selected' : ''}>仅 ${escapeHtml(s[0])}</option>`)
        .join('');
  }

  // Summary badges in collapsible headers
  const envLabel = useEcu ? 'STEP 外壳' : normMode === 'metal' ? '金属壳' : normMode === 'plastic' ? '塑料壳' : '裸板';
  const stratLabels = { adaptive: '自适应', fixed: '固定窗口', full_board: '整板细网格' };
  $('sumBoardMeta').textContent = `${p.w}×${p.h} mm · ${p.layers}L`;
  $('sumMatMeta').textContent = nl.enabled ? '电热非线性 (Picard)' : '线性 FVM';
  $('sumBndMeta').textContent = `${envLabel} · ${p.ambient}°C`;
  $('sumSrcMeta').textContent = `${p.sources.length} 热源 · ${p.probes.length} 测点`;
  $('sumPkgMeta').textContent = `${p.packages.length + Object.keys(p.packagePaths || {}).length} 器件`;
  const modeLabels = {
    steady: '纯稳态',
    pulse: `脉冲 ${p.heat}s+${p.cool}s`,
    multistage: `多段 (${p.multistage.length}点)`,
    periodic: `周期 ${p.periodic.period_s}s`,
  };
  $('sumRunMeta').textContent = (modeLabels[p.runMode] || '脉冲') + (!p.ecu?.enabled && !p.electrical?.enabled && sub.enabled
    ? (sub.smart_mesh && window.__NATIVE_DESKTOP__ ? ' · 智能加密' : ` · 子模型${stratLabels[subStrat] || ''}${sub.fine_cell_mm}mm`) : '');

  updateMeshCoverageDisplay();
  renderComponentsPanel();
  renderStackupEditor();
  renderHeatsinkList();
  renderSourcesTable();
  renderProbesTable();
  renderPackagesTable();
  renderMultistageEditor();
  renderLayerStrip();
  syncElectricalForm();
}

const meshLabels = { board: '快速整板', smart: '智能加密', region: '智能＋矩形', full_fine: '整板精算', legacy: '旧工程' };
const regionInputs = ['elRegionX', 'elRegionY', 'elRegionW', 'elRegionH'];

let editingCurrentNet = null;
let currentTableRead = 0;
function toggleCurrentTable(net) {
  editingCurrentNet = net;
  ++currentTableRead;
  $('elCurrentTablePanel').hidden = !net;
  $('elCurrentTable').setAttribute('aria-expanded', String(!!net));
  $('elCurrentTableText').value = net ? currentTableText(net) : '';
  $('inElCurrent').readOnly = !!net || currentNetwork().return_mode === 'amps' || !!currentNetwork().current_profile?.length;
  $('elCurrentTableError').textContent = '';
  $('elCurrentTableApply').disabled = false;
}

function currentLabel(net) {
  const amps = networkCurrent(net);
  return amps == null ? '' : `${Number(amps.toPrecision(12))} A`;
}

function syncCurrentProfile(net, extra, project) {
  const el = project.electrical;
  const count = net.current_profile?.length || 0;
  const pulse = project.runMode === 'pulse' && ['coupled', 'ampacity'].includes(el.action);
  const editable = pulse && net.return_mode !== 'amps';
  const configured = [el, ...extra].filter(n => n.current_profile?.length);
  if (editingCurrentNet && (editingCurrentNet !== net || !editable)) toggleCurrentTable(null);
  const offerPulse = project.runMode === 'steady' && el.action !== 'dc' && net.return_mode !== 'amps';
  $('elProfileBox').style.display = pulse || configured.length || offerPulse ? 'block' : 'none';
  $('elCurrentTable').hidden = !editable && !offerPulse;
  $('elCurrentTable').textContent = offerPulse ? '切到单脉冲并填表' : count ? `时间电流表 · ${count} 段` : '时间电流表';
  $('elProfileClear').hidden = !count;
  $('elProfileHint').textContent = !pulse
    ? configured.length ? `${configured.map(n => n.name).join('、')} 已设电流表，请切回单脉冲或清空。` : '稳态使用恒流'
    : !editable ? el.action === 'ampacity' ? '反推按各出口电流比例同步缩放。' : '要按时间变化，请切到指定份额，保留分流比例。'
    : count ? '按表阶跃，结束后关断' : '不填表时使用恒流';
  $('elTableUnits').textContent = `从 0 s 开始，保持到下一行。${project.heat} s 后关断。各路合计最多 16 个切换时刻。`;
  $('elFixedRatioBox').style.display = extra.length ? 'flex' : 'none';
  $('elFixedRatio').checked = el.search?.fixed_ratio === true;
  $('elRatioNames').textContent = [el, ...extra].map(n => `${n.name} ${currentLabel(n) || '待填写'}`).join(' · ');
}

function solverProbeInputKey() {
  const refine = $('elRefineVias')?.checked;
  return JSON.stringify([store.state.projectRevision, refine,
    refine ? $('viaHistoryIds')?.value : '', refine ? $('elRefineRadius')?.value : '']);
}

function cancelChangedMesh(wp) {
  if (wp !== workProgress || wp.cancelled) return;
  wp.cancelled = true;
  wp.liveOverlay = null;
  $('continueThermalSolve').disabled = true;
  $('meshReviewInfo').textContent = '计算输入已更改，正在停止旧任务。';
  if (syncThermalMesh(store.state)) editor2d.render(store.state);
  window.restartThermalEngine?.();
}

function startMeshReview(wp, project, electrical) {
  const st = store.state;
  wp.reviewAction = electrical?.action ?? 'thermal';
  if (wp.reviewAction === 'thermal') {
    wp.reviewProject = project;
    wp.reviewKey = meshInputKey(project);
  }
  wp.reviewSource = ['dc','ampacity'].includes(wp.reviewAction) ? st.electricalRuntime : st.result;
  wp.priorMeshVisible = st.showThermalMesh && !!st.thermalMeshOverlay;
  const request = JSON.stringify(electrical);
  const current = () => wp === workProgress && !!wp.meshReview && !wp.cancelled
    && project === st.project && wp.revision === st.projectRevision;
  // Via history and refinement entries are run-only controls, independent of
  // projectRevision. Rebuild the electrical request before resume and commit.
  wp.matchesRequest = () => {
    if (!current()) return false;
    if (wp.reviewAction !== 'coupled') return true;
    try {
      const rebuilt = coupledElectricalPayload(project);
      configureElectricalRun(project, rebuilt, true, stageArchiveOption.selected());
      return JSON.stringify(rebuilt) === request;
    } catch { return false; }
  };
  wp.meshReview = createMeshReview(wp.jobId, window, current, version => {
    const first = wp.meshVersion !== version;
    wp.meshVersion = version;
    if (first) wp.liveOverlay = null;
    const payload = version.payload;
    if (payload && !wp.liveOverlay) wp.liveOverlay = preparedMeshOverlay(payload);
    syncThermalMesh(st);
    const mesh = st.thermalMeshOverlay;
    const cold = payload?.physics === 'dc';
    if ((version.paused || payload?.mesh === 'mixed') && mesh && !version.shown && !wp.meshToggled) {
      version.shown = true;
      wp.showMesh = st.showThermalMesh = true;
      $('chkThermalMesh').checked = true;
    }
    const label = { mixed: cold ? '整板混合电网格' : '整板混合网格', quadtree: '整板四叉树', full_fine: '整板规则细网格', board: '整板基础网格' }[payload?.mesh];
    const protection = highLossResultLabel(payload?.protect_high_loss);
    const info = $('meshReviewInfo');
    info.hidden = false;
    info.textContent = [
      version.error,
      label && `本次网格 · ${label}`,
      Number.isInteger(payload?.nodes) && `${payload.nodes.toLocaleString()} 个${cold ? '电' : '热'}节点`,
      protection && `高铜耗保护${protection}`,
      version.reading ? '正在读取网格…' : mesh
        ? `${mesh.count.toLocaleString()} 个${cold ? '电单元（各层合计）' : '平面格'} · 滚轮缩放，拖动平移`
        : mixedOverlayTooLarge(wp.liveOverlay) ? $('thermalMeshToggle').title
        : payload?.reason || '网格预览暂不可用，请检查网格规模与可用内存。',
      version.paused ? '检查后可继续或停止' : mesh ? '可在 2D 用「求解网格」切换显示' : '',
    ].filter(Boolean).join(' · ');
    const button = $('continueThermalSolve');
    button.hidden = !version.paused;
    button.disabled = version.reading || version.resuming || !!version.expired;
    button.textContent = version.resuming ? '正在继续…' : '继续热仿真';
    renderSolveProgressPanel();
    editor2d.render(st);
  });
  // Keep the canvas interactive for zoom, pan and layer changes while locking
  // the inputs needed by the running worker. Move progress out of the canvas.
  wp.locked = [...document.querySelectorAll('#leftShell, #modeSwitch, #btnProjectMenu, #projectMenuPopover, '
    + '#tabView3D, #tabViewMatrix, #ctxEditBar, .cad-toolbar-2d > :not(#btnZoomReset), '
    + '#chkShowHeat2D, #selFieldOverlayMode, #selMoment')].filter(el => !el.inert);
  for (const el of wp.locked) el.inert = true;
  st.meshInspecting = true;
  const viewport = document.querySelector('.viewport-main');
  viewport.parentElement.classList.add('mesh-inspection');
  viewport.before($('solveProgressPanel'));
  wp.showMesh = st.showThermalMesh;
  if (st.view.viewportTab !== '2d') $('tabView2D').click();
  syncThermalMesh(st);
  editor2d.render(st);
}

function endMeshReview(wp) {
  wp.meshReview = null;
  if (wp.reviewAction === 'coupled') stageArchiveOption.clear();
  const st = store.state;
  st.meshInspecting = false;
  for (const el of wp.locked) el.inert = false;
  $('hudSolveSlot').append($('solveProgressPanel'));
  document.querySelector('.right-stage').classList.remove('mesh-inspection');
  $('meshReviewInfo').hidden = true;
  $('continueThermalSolve').hidden = true;
  if (wp.userStopped && wp.reviewKey)
    stoppedMesh = cancelledMixedReview(wp, st, meshInputKey(st.project));
  syncElectricalForm();
  syncThermalMesh(st);
  if (stoppedMesh) {
    syncAutomaticHybrid();
    renderAllViews();
    return;
  }
  // Very short DC jobs may finish before the first desktop status poll.
  // Use only the matching accepted result. Never redisplay a rejected mesh.
  if (wp.solvedMixed && !wp.cancelled && wp.revision === st.projectRevision
      && st.thermalMeshOverlay?.encoding === 'mixed_xy') {
    st.showThermalMesh = $('chkThermalMesh').checked = !wp.meshToggled || wp.showMesh;
  } else if (wp.revision === st.projectRevision && st.thermalMeshOverlay &&
             wp.reviewSource === (['dc','ampacity'].includes(wp.reviewAction) ? st.electricalRuntime : st.result)) {
    // The live preview temporarily hid the previous overlay. A failed or
    // cancelled job leaves that accepted result and its visibility intact.
    st.showThermalMesh = $('chkThermalMesh').checked = wp.priorMeshVisible;
  }
  editor2d.render(st);
}

function syncThermalMesh(st) {
  const live = workProgress?.meshReview ? workProgress : null;
  if (stoppedMesh && !matchesCancelledReview(stoppedMesh,st)) stoppedMesh = null;
  const inspection = stoppedMesh?.active && st.view.viewportTab === '2d' ? stoppedMesh : null;
  const switching = !!inspection !== !!st.cancelledMeshActive;
  st.cancelledMeshActive = !!inspection;
  st.meshInspecting = !!live || !!inspection;
  if (switching) $('hoverBadge2D').textContent = inspection ? inspection.label : '就绪';
  const key = solverProbeInputKey();
  if (meshPreview && (meshPreview.project !== st.project || meshPreview.key !== key)) meshPreview = null;
  const preview = meshPreview?.probe ?? (solverRecommendation?.project === st.project && solverRecommendation.key === key
    ? solverRecommendation.probe : null);
  const { raw, label, reason } = live ? {
    raw: !live.cancelled && live.revision === st.projectRevision ? live.liveOverlay : null,
    label: '本次求解',
    reason: live.cancelled ? '本次求解已取消。' : live.meshVersion?.payload?.reason ||
      (live.meshVersion && !live.meshVersion.reading ? '本次网格预览不可用。' : '正在生成本次求解网格，请稍候。'),
  } : inspection || selectThermalMesh(st, preview);
  const mesh = raw && decodeThermalMesh(raw, st.board?.w ?? st.project.w, st.board?.h ?? st.project.h) ? raw : null;
  const toggle = $('chkThermalMesh');
  const changed = switching || st.thermalMeshOverlay !== mesh;
  st.thermalMeshOverlay = mesh;
  if (!mesh) st.showThermalMesh = false;
  else if (live && changed) st.showThermalMesh = live.showMesh;
  else if (inspection) st.showThermalMesh = inspection.visible;
  // An unavailable overlay still needs a clickable, keyboard-accessible explanation.
  toggle.disabled = false;
  toggle.checked = st.showThermalMesh;
  const availability = solverProbeAvailability(st.project, window.__NATIVE_DESKTOP__);
  toggle.dataset.generate = String(!live && !st.busy && !raw && !reason && !availability);
  const hint = mixedOverlayTooLarge(raw)
    ? '主图预览的节点或单元总数超过 100 万显示上限。此限制只影响绘图，求解状态请看诊断。'
    : raw ? '网格数据与当前板框不匹配，请重新计算。' : reason ||
    (st.busy ? '正在计算，请稍候。' : availability || '点击生成本次电热网格预览，保留当前求解设置。');
  $('thermalMeshToggle').title = mesh
    ? label + ' · ' + mesh.count.toLocaleString() + ' 个平面格，放大查看边界' +
      (mesh.geometry || mesh.leaves ? ' · 紫红框标出网格密集区，与温度无关' : '') : hint;
  return changed;
}

function canRestoreSolverRecommendation(suggestion, project) {
  if (!suggestion?.restore || suggestion.project !== project) return false;
  const settings = suggestion.appliedSettings;
  const selected = solverSettingsSnapshot(project.electrical, settings);
  return Object.keys(settings).every(key => settings[key] === selected[key]);
}

function syncSolverRecommendation() {
  if (!$('elSolverRecommendation')) return;
  const { project, busy, electricalRuntime: rt } = store.state;
  // Thermal controls and heatsink edits can change eligibility without a full form refresh.
  const romAvailable = (project.independent_pitch_mm == null || project.thermal_rom?.enabled === true)
    && thermalRomEligible(project, window.__NATIVE_DESKTOP__);
  $('thermalRomPanel').hidden = !romAvailable;
  $('chkThermalRom').checked = romAvailable && project.thermal_rom?.enabled === true;
  $('chkThermalRom').disabled = busy || !romAvailable;
  const el = project.electrical;
  const effective = effectiveSolverProject(project, window.__SOLVER_CAPS__).electrical;
  const mixedExtras = effective?.action === 'coupled' && effective.thermal_mode === 'smart' && (stageArchiveOption?.selected()
    || (project.runMode === 'pulse' && $('viaHistoryIds').value.trim()));
  const electricalRomAvailable = !mixedExtras && electricalRomEligible(project, effective, window.__NATIVE_DESKTOP__);
  $('elAmpRomHint').hidden = el?.action !== 'ampacity';
  $('elThermalRomPanel').hidden = !electricalRomAvailable;
  $('elThermalRom').disabled = busy || !electricalRomAvailable;
  $('elThermalRom').checked = electricalRomAvailable && el?.thermal_rom?.enabled === true;
  const policyAvailable = window.__NATIVE_DESKTOP__ && supportsSolverPolicy(project);
  const automatic = policyAvailable && el.solver_policy === 'auto_fast';
  $('elSolverPolicyRow').hidden = !policyAvailable;
  $('elSolverPolicy').value = automatic ? 'auto_fast' : 'manual';
  $('elSolverPolicy').disabled = busy;
  $('elSolverAdvanced').hidden = automatic;
  const backendHint = $('elTransientBackendHint');
  backendHint.dataset.defaultHint ??= backendHint.textContent;
  backendHint.textContent = gpuEnclosureHint(project, window.__SOLVER_CAPS__) || backendHint.dataset.defaultHint;
  const enclosure = $('elBorderedAmgCpu');
  const variable = $('elVariableCopperAmg');
  $('elVariableCopperPanel').hidden = !project.nonlinear?.enabled || !project.nonlinear?.copperK?.enabled;
  variable.disabled = !window.__NATIVE_DESKTOP__ || !variableCopperCandidate(project);
  variable.checked = !variable.disabled && el.variable_copper_amg === true;
  const reuse = pulseReuseCandidate(project);
  $('elPulseReusePanel').hidden = !reuse;
  $('elPulseReuse').disabled = !reuse;
  $('elPulseReuse').checked = reuse && el.reuse_thermal_pattern === true;
  const reference = $('elFastPulseReference');
  reference.disabled = !$('elFastPulseCpu').checked || variable.checked || !!el?.additional_networks?.length
    || !!project.sources?.length || el?.thermal_mode !== 'smart' || project.runMode !== 'pulse' || el.action !== 'coupled';
  reference.checked = !reference.disabled && el.fast_pulse_reference === true;
  const block = variableEnclosureBorder(project, window.__SOLVER_CAPS__);
  const enclosureHint = $('elBorderedAmgHint');
  enclosureHint.dataset.defaultHint ??= enclosureHint.textContent;
  const schur = project.runMode === 'pulse' && el?.action === 'coupled' && el.thermal_mode === 'smart'
    && el.transient_backend === 'cpu' && el.fast_pulse_cpu === true && schurBorderForProject(project);
  const largeSchur = largeSchurBorder(project, window.__SOLVER_CAPS__);
  enclosureHint.textContent = largeSchur && !schur
    ? '仅启用大板多核时，固定外壳可在 PCB 本体达到 65 万行后尝试 Schur 补。初算会检查实际节点和内存预算。'
    : enclosureUpgradeHint(project, window.__SOLVER_CAPS__) || enclosureHint.dataset.defaultHint;
  enclosure.disabled = !window.__NATIVE_DESKTOP__ || !(block || schur || largeSchur);
  enclosure.checked = !enclosure.disabled && (block || largeSchur
    ? !el.cpu_opt_out?.includes('bordered_amg_cpu') : el.bordered_amg_cpu === true);
  const history = $('elKrylovHistory');
  history.disabled = !enclosure.checked || el.cpu_chebyshev !== true || schur !== 3;
  $('elKrylovOptions').hidden = history.disabled;
  history.checked = !history.disabled && el.krylov_history === true;
  const suggestion = solverRecommendation;
  const key = solverProbeInputKey();
  const current = suggestion?.key === key ? suggestion : null;
  const availability = solverProbeAvailability(project, window.__NATIVE_DESKTOP__);
  $('elSolverProbe').disabled = busy || Boolean(availability);
  $('elSolverProbe').textContent = solverProbePending ? '正在初算…' : automatic ? '初算检查' : '初算并推荐';
  $('elSolverAdopt').style.display = !automatic && current?.restored ? '' : 'none';
  $('elSolverRestore').style.display = !automatic && canRestoreSolverRecommendation(suggestion, project) ? '' : 'none';
  $('elSolverAdopt').disabled = busy;
  $('elSolverRestore').disabled = busy;
  $('elSolverPlan').hidden = !current;
  $('elSolverEstimate').hidden = !current;
  $('elSolverPlanTitle').textContent = current?.plan.title || '';
  $('elSolverEstimate').textContent = current ? formatSolverProbe(current.probe) : '';

  let reason = availability || '按当前工况初算热矩阵规模和内存，成功后应用推荐。';
  if (!availability && automatic) {
    reason = '可直接运行。按工况、硬件和内存择快，失败时自动切换，保持网格与时间精度。';
  } else if (!availability && project.runMode === 'pulse' && el.action === 'coupled' && el.thermal_mode === 'smart'
      && el.transient_backend !== 'gpu') {
    reason = !$('elVariableCopperPanel').hidden
      ? '铜导热率随温度变化。温变铜多核需在高级设置中手动开启，初算仅检查工况和内存。'
      : '初算会检查多核求解所需的硬件、热矩阵和内存。符合条件时应用仅 CPU、多核、二阶平滑及适用的外壳加速，可恢复原配置。';
  }
  if (solverProbePending) reason = '正在建立电热模型并估算热矩阵规模。';
  else if (solverProbeError?.key === key) reason = solverProbeError.message;
  else if (!availability && suggestion && !current) reason = '工况或求解设置已变化，请重新初算。';
  else if (current) {
    const { plan, probe } = current;
    const status = automatic ? '初算候选。' : plan.blocked ? '待调整求解设置。' : current.restored ? '已恢复原配置。' :
      current.restore ? '已应用推荐。' : '当前配置已符合推荐。';
    const meshNote = probe.reason === 'dense_refinement' ? '局部加密覆盖密集，网格守卫选用整板精算。' : '';
    const zone = probe.load_focus;
    const reduction = zone?.active && zone.method === 'balanced_siblings'
      ? `合并后平面叶格从 ${zone.before_leaves.toLocaleString()} 减到 ${zone.after_leaves.toLocaleString()}。` : '';
    const focusNote = !zone ? '' : zone.active
      ? `已按 ${zone.networks} 路电网、${zone.sources} 个器件分区，${probe.board_nodes.toLocaleString()} 个板内节点。`
      : (zone.reason || '当前工况沿用原网格') + '。';
    const ranking = zone?.active ? loadRankingLabel(zone) : '';
    const protection = highLossResultLabel(probe.protect_high_loss);
    const lossNote = protection ? `高铜耗保护${protection}。` : '';
    reason = `${status}${meshNote}${lossNote}${focusNote}${ranking ? ranking + '。' : ''}${reduction}${plan.reason}${plan.warning}`;
  }
  $('elSolverReason').textContent = reason;

  const result = rt.data;
  const thermal = result && ['coupled', 'ampacity'].includes(rt.action);
  const transient = rt.action === 'coupled' && !rt.stale ? store.state.result.data?.nonlinear_log?.transient : null;
  const backend = thermal ? mixedRoute(result) || actualTransientBackend(result, transient) : '';
  const adaptive = thermal && result.thermal_mesh === 'quadtree' && !backend.startsWith('GPU · ')
    ? adaptiveResultSolver(result, transient) : '';
  const route = [backend || (adaptive ? 'CPU' : ''), adaptive].filter(Boolean).join(' · ');
  const actual = $('elSolverActual');
  actual.title = thermal ? solverRouteLabel(result.adaptive_mesh?.auto_plan) : '';
  actual.textContent = route ? `${rt.stale ? '上次求解（已过期）' : '实际求解'} · ${route}` :
    thermal && result.thermal_mesh && project.runMode === 'steady' && !rt.stale ? '实际求解 · CPU 稳态热求解' : '';
  actual.hidden = !actual.textContent;
}

function applySolverRecommendation(suggestion) {
  if (suggestion.plan.blocked) return;
  const el = ensureElectrical();
  const settings = suggestion.plan.settings;
  const prior = solverSettingsSnapshot(el, settings);
  if (Object.keys(settings).every(key => settings[key] === prior[key])) return;
  updateSolverSettings(el, settings);
  suggestion.restore = { ...prior, ...suggestion.restore };
  suggestion.appliedSettings = solverSettingsSnapshot(el, suggestion.restore);
  suggestion.restored = false;
  store.markProjectDirty();
  suggestion.key = solverProbeInputKey();
}

async function probeSolverRecommendation({ meshOnly = false } = {}) {
  const project = store.state.project;
  if (store.state.busy || solverProbeAvailability(project, window.__NATIVE_DESKTOP__)) return;
  const el = ensureElectrical();
  try {
    commitElectricalLimitEdits(el, readElectricalLimitEdits(el, el.action));
  } catch (err) {
    showToast(err.message, 5000);
    return;
  }
  const jobId = newJobId();
  const key = solverProbeInputKey();
  solverProbePending = true;
  solverProbeError = null;
  try {
    setBusy(true, meshOnly ? '正在生成电热网格预览' : '电热工况初算', jobId);
    await waitForEngineReady();
    if (workProgress?.cancelled || key !== solverProbeInputKey()) return;
    const action = project.electrical.action;
    checkPendingElectricalLimits(el, action);
    const electrical = action === 'coupled' ? coupledElectricalPayload(project) : buildElectricalPayload(project, action);
    if (action === 'coupled') {
      const clearance = validateEnclosureClearance(project.environment, project.thick);
      if (!clearance.ok) throw Error('外壳净空不足：' + clearance.message);
    }
    const payload = buildSolverPayload({ electrical, ...(action === 'coupled' && { mode: 'load' }) });
    const probe = await apiJson('/recommend', payload, { jobId });
    if (workProgress?.cancelled || key !== solverProbeInputKey()) return;
    if (!isSolverProbe(probe)) throw Error('桌面引擎未返回有效的初算数据');
    if (meshOnly) {
      // The display control must never apply solver recommendations or launch a solve.
      meshPreview = { key, project, probe };
      return;
    }
    meshPreview = null;
    const previous = solverRecommendation;
    const caps = window.__SOLVER_CAPS__;
    const effective = effectiveSolverProject(project, caps);
    solverRecommendation = { key, project, probe, plan: recommendSolver(effective, probe, caps) };
    if (effective === project) {
      if (canRestoreSolverRecommendation(previous, project)) {
        solverRecommendation.restore = previous.restore;
        solverRecommendation.appliedSettings = previous.appliedSettings;
      }
      applySolverRecommendation(solverRecommendation);
    }
  } catch (error) {
    if (!workProgress?.cancelled && key === solverProbeInputKey()) {
      solverProbeError = { key, message: `初算失败。${error.message}` };
    }
  } finally {
    if (workProgress?.cancelled && key === solverProbeInputKey()) {
      solverProbeError = { key, message: '初算已取消。' };
    }
    solverProbePending = false;
    setBusy(false);
    syncElectricalForm();
    syncThermalMesh(store.state);
    if (meshOnly) {
      const current = key === solverProbeInputKey() && project === store.state.project;
      const message = !current ? '计算输入已更改，请重新生成网格。' : solverProbeError?.message;
      if (!message && store.state.thermalMeshOverlay) {
        store.state.showThermalMesh = true;
        $('chkThermalMesh').checked = true;
      }
      const coarsen = current && netCoarsenResultLabel(meshPreview?.probe.net_coarsen);
      showToast(message || [$('thermalMeshToggle').title, coarsen && `远处铜边网格 ${coarsen}`].filter(Boolean).join(' · '), 4800);
    }
    editor2d.render(store.state);
  }
}

function syncGpuControls() {
  if (!window.__NATIVE_DESKTOP__) return;
  const caps = window.__SOLVER_CAPS__;
  const hardware = desktopHardwareLabel(caps);
  $('elHardwareHint').textContent = hardware;
  $('elHardwareHint').hidden = !hardware;
  const el = store.state.project.electrical;
  const expanded = el?.solver_policy !== 'auto_fast' && !$('elTreeGpuPanel').hidden && $('elTreeGpuExtended').checked;
  $('elGpuSolverPanel').hidden = !expanded;
  if (!expanded) return;
  if (caps?.amgx_status === 'pending') window.requestAmgxCheck?.();
  const selected = el?.quadtree_amgx === true;
  $('elAmgxOption').disabled = caps?.amgx !== true;
  $('elGpuSolver').value = selected ? 'amgx' : 'cudss';
  $('elGpuSolverHint').textContent = amgxHint(caps, selected);
  $('elRetryAmgx').hidden = !['busy', 'no_memory', 'timeout'].includes(caps?.amgx_status);
  $('elLargeAmgxPanel').hidden = !selected;
  $('elLargeAmgx').checked = selected && el?.large_board_amgx === true;
  $('elLargeAmgx').disabled = caps?.amgx !== true;
}

const electricalLimitInputs = [
  ['inElRiseLimit', 'rise_limit_K'],
  ['inElDropLimit', 'drop_limit_mV'],
];
const electricalLimitDrafts = new WeakMap();

function renderElectricalLimitField(input, field, raw) {
  let value;
  let message = '';
  try {
    value = readElectricalLimit(raw, field);
  } catch (err) {
    message = err.message;
  }
  input.setCustomValidity(message);
  input.setAttribute('aria-invalid', String(Boolean(message)));
  setTextIfChanged($(`${input.id}Error`), message);
  return { value, message };
}

function readElectricalLimitEdits(el, action) {
  if (action !== 'coupled' && action !== 'ampacity') return [];
  const drafts = electricalLimitDrafts.get(el);
  return Object.entries(drafts ?? {}).map(([field, raw]) => [field, readElectricalLimit(raw, field)]);
}

function commitElectricalLimitEdits(el, edits) {
  if (!edits.length) return;
  const drafts = electricalLimitDrafts.get(el);
  let changed = false;
  for (const [field, value] of edits) {
    delete drafts[field];
    if (el[field] === value) continue;
    el[field] = value;
    changed = true;
  }
  if (changed) store.markProjectDirty('excitation');
  syncElectricalForm();
}

function checkPendingElectricalLimits(el, action) {
  if (readElectricalLimitEdits(el, action).some(([field, value]) => el[field] !== value)) {
    throw Error('等待求解期间限值已更改，请确认输入后重新运行。');
  }
}

function syncElectricalForm() {
  const p = store.state.project;
  const el = ensureElectrical();
  if (!$('chkElectrical')) return;

  $('chkElectrical').checked = Boolean(el.enabled);
  $('electricalFields').style.opacity = el.enabled ? '1' : '0.66';
  $('selElAction').value = ['coupled', 'dc', 'ampacity'].includes(el.action) ? el.action : 'coupled';
  const extra = el.additional_networks ??= [];
  if (store.state.view.networkIndex > extra.length) store.state.view.networkIndex = 0;
  const index = store.state.view.networkIndex;
  const net = currentNetwork();
  $('elNetwork').replaceChildren(...[el, ...extra].map((n, i) =>
    new Option([n.name, currentLabel(n), `${n.ports.length} 口`].filter(Boolean).join(' · '), i)));
  $('elNetwork').value = String(index);
  $('elNetName').value = net.name;
  const outlets = net.ports.filter(p => p.role === 'out').length;
  const outTool = document.querySelector('[data-el-tool="el_out"]');
  outTool.textContent = outlets ? '＋出口 OUT' : '出口 OUT';
  outTool.title = '同一入口可继续添加出口。按住 Shift 可在 2D 连续添加。';
  $('elNetRemove').disabled = !index;
  $('elNetAdd').disabled = extra.length >= 7;
  $('elNetInfo').textContent = extra.length
    ? `${1+extra.length} 路同算 · 各路铜网须独立，共用材料、时钟和限值。选网只预览本路。`
    : '最多 8 路独立铜网 · 每路单独设置电流、回流和端口';
  if ([el,...extra].some(n => n.p3_direction || n.p3_current))
    $('elNetInfo').textContent += ' · 电分析按原电流求解，P3 反向、关断和 I(t) 在此无效。';
  syncCurrentProfile(net, extra, p);
  $('btnRunElAmpacity').disabled = extra.length > 0 && !el.search?.fixed_ratio;
  for (const [id, action] of [['btnRunElDc', 'dc'], ['btnRunElAmpacity', 'ampacity'], ['btnRunElCoupled', 'coupled']]) {
    $(id).hidden = $('selElAction').value !== action;
  }
  const byAmps = net.return_mode === 'amps';
  const profiled = !!net.current_profile?.length;
  $('inElCurrent').value = networkCurrent(net) ?? '';
  $('inElCurrent').readOnly = byAmps || profiled || !!editingCurrentNet;
  $('inElCurrent').placeholder = byAmps ? '请填出口' : '请输入';
  $('elAmpsTitle').textContent = byAmps ? '入口合计' : profiled ? '本路标称电流' : '本路电流';
  $('selElReturnMode').value = net.return_mode;
  $('selElReturnMode').querySelector('[value=amps]').disabled = profiled;
  $('elReturnRow').hidden = outlets < 2 && net.return_mode === 'shared';
  $('inElColdTemp').value = el.temperature_C ?? p.ambient ?? 25;
  $('selElEventMode').value = el.event_mode || 'engineering';
  const limitDrafts = electricalLimitDrafts.get(el);
  for (const [id, field] of electricalLimitInputs) {
    const input = $(id);
    const raw = limitDrafts?.[field] ?? el[field];
    const text = raw && typeof raw === 'object' ? JSON.stringify(raw) : String(raw ?? '');
    if (input.value !== text) input.value = text;
    renderElectricalLimitField(input, field, raw);
  }
  const globalLimit = Number(p.nonlinear?.tLimitC ?? 175);
  const effectiveLimit = Number.isFinite(el.rise_limit_K) && el.rise_limit_K > 0
    ? Math.min(globalLimit, Number(p.ambient) + el.rise_limit_K) : globalLimit;
  $('elLimitInfo').textContent = `电热与载流评估使用温限 ${Number(effectiveLimit.toFixed(3))} °C。`
    + (p.sources?.length ? '反推电流时仅铜耗直接随电流更新。请按工况核对器件功耗和温漂。' : '');
  $('inElSearchMax').value = el.search?.max_A ?? 80;
  $('inElSearchTol').value = el.search?.tolerance_A ?? 0.2;
  $('inElSearchTrials').value = el.search?.max_trials ?? 16;
  $('elResponseModel').checked = el.search?.response_model === true;
  $('inElAdaptive').checked = Boolean(el.adaptive_mesh?.enabled);
  const mode = el.thermal_mode ?? 'legacy';
  const meshSelect = $('elThermalMode');
  const legacy = meshSelect.querySelector('[value=legacy]');
  if (mode === 'legacy' && !legacy) {
    const option = new Option('沿用旧工程网格', 'legacy');
    option.disabled = true;
    meshSelect.prepend(option);
  } else if (mode !== 'legacy') legacy?.remove();
  const cold = el.action === 'dc' && !!window.__NATIVE_DESKTOP__;
  meshSelect.parentElement.classList.toggle('dc-enabled', cold);
  meshSelect.labels[0].textContent = cold ? '直流电网格' : '电热网格';
  for (const option of meshSelect.options) {
    option.hidden = cold && !['smart', 'board'].includes(option.value);
  }
  meshSelect.value = cold && mode !== 'smart' ? 'board' : mode;
  $('elMeshReviewPanel').hidden = !window.__NATIVE_DESKTOP__ || !['smart', 'region'].includes(mode)
    || !['pulse', 'steady'].includes(p.runMode) || el.action !== 'coupled';
  $('elAutoContinueMesh').checked = el.pause_after_mesh !== true;
  $('elTransientBackend').value = el.transient_backend ?? 'cpu';
  $('elNativeBackend').style.display = window.__NATIVE_DESKTOP__ ? '' : 'none';
  const smartPulse = mode === 'smart' && p.runMode === 'pulse' && $('selElAction').value === 'coupled';
  const capable = window.__SOLVER_CAPS__?.large_board_cpu === true;
  const largeCpu = $('elLargeBoardCpu');
  $('elLargeBoardPanel').hidden = !(mode === 'smart' && ['pulse','steady'].includes(p.runMode)
    && $('selElAction').value === 'coupled');
  largeCpu.disabled = !capable;
  largeCpu.checked = capable && el.large_board_cpu !== false && !el.cpu_opt_out?.includes('fast_pulse_cpu');
  $('elLargeBoardHint').textContent = largeCpuHint(window.__SOLVER_CAPS__);
  $('elAutoStepPanel').hidden = !smartPulse;
  $('elAutoStep').checked = el.auto_time_step === true;
  $('elRejectStep').disabled = !smartPulse || !el.auto_time_step || el.transient_backend !== 'cpu';
  $('elRejectStep').checked = el.reject_over_target === true && !$('elRejectStep').disabled;
  $('elFastAutoStepPanel').hidden = !window.__NATIVE_DESKTOP__ || $('elRejectStep').disabled;
  $('elFastAutoStep').disabled = $('elFastAutoStepPanel').hidden || $('elRejectStep').checked;
  $('elFastAutoStep').value = el.fast_auto_step === true && !$('elFastAutoStep').disabled
    ? (el.quick_estimate === true ? 'estimate' : 'fast') : 'standard';
  const clockLabel = !el.auto_time_step ? '固定' : $('elRejectStep').checked ? '自动 · 缩步复核'
    : ({ standard:'自动 · 标准', fast:'快速试算', estimate:'快速预估' })[$('elFastAutoStep').value];
  $('elAutoStepPanel').querySelector('summary').textContent = '时间步精度 · ' + clockLabel;
  $('elTimeStepHint').textContent = $('elFastAutoStep').value === 'estimate'
    ? '快速预估适合筛选方案。0.075 K 是温度曲率目标，不能保证温差上限。短脉冲和越限时间请用标准档复核。'
    : $('elFastAutoStep').value === 'fast'
    ? '快速试算将温度曲率目标放宽到 0.025 K，可能减少时间步。临近温限时请用标准档复核。'
    : '根据已接受步的全场温度曲率调整下一步，默认目标 0.01 K。该指标不能保证温差上限。';
  $('elFastPulseCpuPanel').hidden = !smartPulse;
  $('elFastPulseCpu').disabled = el.transient_backend !== 'cpu';
  $('elFastPulseCpu').checked = el.fast_pulse_cpu === true && !$('elFastPulseCpu').disabled;
  $('elTreeGpuPanel').hidden = !smartPulse;
  $('elTreeGpu').disabled = el.transient_backend !== 'gpu';
  $('elTreeGpu').checked = el.quadtree_gpu === true && !$('elTreeGpu').disabled;
  $('elTreeGpuExtended').disabled = !$('elTreeGpu').checked || !window.__NATIVE_DESKTOP__;
  $('elTreeGpuExtended').checked = el.quadtree_gpu_extended === true && !$('elTreeGpuExtended').disabled;
  syncGpuControls();
  $('elGpuCpuFallback').disabled = !$('elTreeGpu').checked || !fixedTreeCoefficients(p);
  $('elGpuCpuFallback').checked = el.gpu_cpu_fallback === true && !$('elGpuCpuFallback').disabled;
  $('elChebyshev').disabled = !$('elFastPulseCpu').checked && !$('elGpuCpuFallback').checked;
  $('elChebyshev').checked = el.cpu_chebyshev === true && !$('elChebyshev').disabled;
  const adaptive = mode === 'smart' || mode === 'region' || (mode === 'legacy' && el.adaptive_mesh?.enabled);
  const forceCg = Boolean(window.__NATIVE_DESKTOP__ && smartPulse && ($('elFastPulseCpu').checked || $('elTreeGpu').checked));
  $('elAdaptiveSolverPanel').style.display = adaptive ? 'flex' : 'none';
  if (viaHistoryProject !== p) {
    viaHistoryProject = p;
    $('viaHistoryIds').value = '';
    $('elRefineVias').checked = false;
    $('elRefineRadius').disabled = true;
    $('elRefineRadius').value = '1';
  }
  const steadyFocus = window.__NATIVE_DESKTOP__ && p.files?.length && mode === 'smart'
    && p.runMode === 'steady' && $('selElAction').value === 'coupled';
  $('elLoadFocusPanel').hidden = !smartPulse && !steadyFocus;
  $('elHighLossPanel').hidden = !highLossCandidate(p, $('selElAction').value);
  $('elHighLoss').checked = !$('elHighLossPanel').hidden && el.adaptive_mesh?.protect_high_loss === true;
  $('elSourceEdgePanel').hidden = !(window.__NATIVE_DESKTOP__ && p.files?.length
    && ['smart','region'].includes(mode) && ['coupled','ampacity'].includes($('selElAction').value));
  $('elSourceEdge').checked = el.adaptive_mesh?.source_edge_detail === true;
  const sourcePatchAction = $('selElAction').value;
  const archivePausesPatch = sourcePatchAction === 'coupled' && stageArchiveOption?.selected();
  $('elSourcePatchPanel').hidden = !sourcePatchCandidate(p, sourcePatchAction);
  $('elSourcePatch').disabled = Boolean(archivePausesPatch);
  $('elSourcePatch').checked = el.adaptive_mesh?.source_patch_detail === true;
  $('elSourcePatchNote').textContent = archivePausesPatch
    ? '本次保留测试数据，暂停局部重采样。'
    : '在器件热源和电流热点附近提高 Gerber 热铜图分辨率。可用于稳态电热耦合和载流反推。';
  $('elLoadFocus').disabled = smartPulse &&
    ((el.transient_backend === 'gpu' && !$('elTreeGpuExtended').checked) || $('elRefineVias').checked);
  $('elLoadFocus').checked = !$('elLoadFocus').disabled && el.adaptive_mesh?.load_focus === true;
  const balancedFocus = window.__NATIVE_DESKTOP__ && p.files?.length && el.transient_backend === 'cpu'
    && !$('elLoadFocusPanel').hidden && $('elLoadFocus').checked;
  $('elBalancedFocusPanel').hidden = !balancedFocus;
  $('elBalancedFocus').checked = !!balancedFocus && el.adaptive_mesh?.balanced_focus === true;
  $('elLoadFocusNote').textContent = $('elLoadFocus').disabled
    ? '请取消单独指定的过孔细化。GPU 脉冲还需启用四叉树 GPU 扩展。'
    : $('elBalancedFocus').checked
    ? '保留通流铜区、过孔和测点细格，热源外至少保护一个长边距离。基础格为铜图像素的 2.5 倍至不足 3 倍时可尝试合并。局部温度可能变化，也可能更慢。定额评估请关闭合并后复算。'
    : '按各路峰值电流和出口分流估算铜耗，保护高损耗区、热源、通流铜区、过孔和测点，仅合并远处均匀热格。初算后可在 2D 查看网格。接近限值时请用原网格复算。';
  const showNetCoarsen = window.__NATIVE_DESKTOP__ && el.enabled && p.files?.length
    && mode === 'smart' && sourcePatchAction === 'coupled' && ['steady', 'pulse'].includes(p.runMode);
  $('elNetCoarsenPanel').hidden = !showNetCoarsen;
  if (showNetCoarsen) {
    const effective = effectiveSolverProject(p, window.__SOLVER_CAPS__);
    const viaRefinement = smartPulse && $('elRefineVias').checked;
    const eligible = !viaRefinement && netCoarsenCandidate(effective);
    $('elNetCoarsen').disabled = !eligible;
    $('elNetCoarsen').checked = eligible && el.adaptive_mesh?.net_coarsen === true;
    $('elNetCoarsenNote').textContent = eligible
      ? '保留热源、过孔和测点附近的细格。接近限值时自动用原网格复核。'
      : '需使用 CPU 和标准网格层级。请关闭 STEP 外壳、指定孔位细化、工况分区及热源局部重采样。';
  }
  $('elGridAdvanced').querySelector('summary').textContent = showNetCoarsen && $('elNetCoarsen').checked
    ? '网格检查 · 已启用远处铜边合并' : '网格检查与实验细化';
  $('elAdaptiveSolver').disabled = forceCg;
  $('elAdaptiveSolver').value = forceCg ? 'cg' : el.adaptive_mesh?.solver ?? 'auto';
  $('legacyAdaptive').style.display = mode === 'legacy' ? '' : 'none';
  $('elFinePanel').style.display = mode === 'full_fine' ? 'flex' : 'none';
  $('elFineMm').value = el.fine_cell_mm ?? 0.5;
  $('elRegionPanel').style.display = mode === 'region' ? 'grid' : 'none';
  regionInputs.forEach((id, i) => { $(id).value = el.region_mm?.[i] ?? ''; });
  const ignoreSub = Boolean(p.ecu?.enabled) || (el.enabled && mode !== 'legacy');
  $('chkSubmodel').disabled = ignoreSub;
  const wholeMixed = window.__NATIVE_DESKTOP__ && !el.enabled && p.submodel?.smart_mesh && p.hybrid_primary !== false;
  $('submodelFields').style.display = !ignoreSub && !wholeMixed && p.submodel?.enabled ? 'flex' : 'none';
  $('elSubNotice').hidden = !el.enabled && !p.ecu?.enabled;
  $('elSubNotice').textContent = p.ecu?.enabled ? 'STEP 外壳使用整板计算，已关闭局部子模型。' : ignoreSub ? '此窗口仅用于纯热分析。电热网格请在电热面板选择。' :
    '旧工程：勾选后电热耦合改为整板细算，窗口外扩无效，载流按钮不跟随。';
  $('elMeshHint').textContent = {
    legacy: '兼容旧工程：子模型开启时电热耦合整板细算，载流反推仍按原整板或自适应设置。选择新模式后两者统一。',
    board: '按整板网格步长计算，不使用纯热子模型。',
    full_fine: '整板取全局步长与精算步长中较小值，内存需求较高。',
    smart: el.action === 'dc'
      ? '按当前端口及电流求解。整板混合电网不适用时采用栅格电网。'
      : `${window.__NATIVE_DESKTOP__ && p.hybrid_primary !== false ? '先尝试整板混合网格，再尝试' : '先尝试'}四叉树。四叉树无法建网时尝试整板规则细网格，细网格建网失败时停止。`,
    region: '左下角为原点。矩形内增加基础级加密，区外仍自动细化，不裁剪电网。密集时可能回退整板细算。',
  }[mode];
  if (window.__NATIVE_DESKTOP__) $('inElPixelMm').step = '0.005';
  $('inElPixelMm').value = el.pixel_mm ?? 0.1;
  $('inElCellMm').value = el.cell_mm ?? 0.2;
  $('inElRho').value = Number(((el.rho_ohm_m ?? 1.724e-8) * 1e9).toFixed(3));
  $('inElRefC').value = el.reference_C ?? 20;
  $('inElAlpha').value = el.alpha_per_K ?? 0.00393;

  $('wrapElColdTemp').style.display = el.action === 'dc' ? 'flex' : 'none';
  $('wrapElEventMode').style.display = el.action === 'coupled' ? 'flex' : 'none';
  $('viaHistoryConfig').hidden = !el.enabled || el.action !== 'coupled' || p.runMode !== 'pulse';
  $('viaRefineBox').hidden = !['smart','region'].includes(mode);
  syncSolverRecommendation();
  $('elSearchBox').style.display = el.action === 'ampacity' ? 'flex' : 'none';
  $('elManualGeomBox').style.display = !(p.files && p.files.length > 0) ? 'flex' : 'none';
  $('thElShare').style.display = net.return_mode !== 'shared' ? '' : 'none';
  $('thElShare').textContent = byAmps ? '出口电流 (A)' : '份额';

  const actLabels = { coupled: '耦合', dc: '直流', ampacity: '载流' };
  $('sumElMeta').textContent = el.enabled
    ? `${actLabels[el.action] || '耦合'} · ${extra.length+1}路 · ${currentLabel(net) || '待填电流'}`
    : '未启用';

  renderElectricalPortsTable();
  renderElectricalManualGeomTables();
}

function renderElectricalPortsTable() {
  const p = store.state.project;
  const el = currentNetwork();
  const tbody = $('tbodyElPorts');
  const hint = $('elPortHint');
  if (!tbody) return;
  const rt = store.state.electricalRuntime;
  const picked = rt.pickedNetworkIndex === store.state.view.networkIndex && rt.networkHighlight;
  const clearPreview = picked && !el.ports.length;
  $('btnElClearPorts').textContent = clearPreview ? '清除高亮' : '清空端口';
  $('btnElClearPorts').title = clearPreview ? '取消铜网预览' : '清空本路所有端口和高亮';
  if (hint) {
    hint.style.display = picked ? 'block' : 'none';
    hint.className = 'closure-bar';
    hint.textContent = picked
      ? `已高亮连通网络：${picked.pixel_count} 个导体像素 · ${picked.via_indices.length} 个连通过孔（点选仅预览，求解前请确认物理接触区）`
      : '';
  }
  const byAmps = el.return_mode === 'amps';
  const isSplit = byAmps || el.return_mode === 'split';
  const layerOpts = (cur) =>
    Array.from({ length: p.layers }, (_, i) => `<option value="${i + 1}" ${i + 1 === cur ? 'selected' : ''}>L${i + 1}</option>`).join('');

  if (!el.ports.length) {
    tbody.innerHTML = `<tr><td colspan="${isSplit ? 7 : 6}" style="color:var(--text-muted);text-align:center;">在 2D 框选接触区或点选过孔，设 1 个入口和至少 1 个出口。</td></tr>`;
    return;
  }

  let hasPointOnly = false;
  let hasLargeElectrode = false;
  const boardArea = Math.max(1, (p.w || 100) * (p.h || 72));
  const vias = store.state.board?.vias || p.vias || [];

  tbody.innerHTML = el.ports
    .map((pt, idx) => {
      const isVia = pt.via_index != null;
      const isRect = !isVia && pt.w_mm > 0 && pt.h_mm > 0;
      if (!isVia && !isRect) hasPointOnly = true;
      if (isRect && pt.w_mm * pt.h_mm > boardArea * 0.25) hasLargeElectrode = true;
      const sizeHtml = isVia
        ? `<label class="el-port-dimension">Via #<input type="number" class="el-pt-in" data-idx="${idx}" data-field="via_index" step="1" min="0" value="${pt.via_index}" aria-label="过孔序号" title="过孔序号"></label>`
        : `<div class="el-port-dimensions">
             <label class="el-port-dimension">W<input type="number" class="el-pt-in" data-idx="${idx}" data-field="w_mm" step="0.5" min="0" value="${pt.w_mm || 0}" aria-label="接触区宽 (mm)" title="接触区宽 (mm)"></label>
             <label class="el-port-dimension">H<input type="number" class="el-pt-in" data-idx="${idx}" data-field="h_mm" step="0.5" min="0" value="${pt.h_mm || 0}" aria-label="接触区高 (mm)" title="接触区高 (mm)"></label>
           </div>`;
      const shareTd = isSplit
        ? `<td class="el-port-share" ${pt.role === 'out' ? '' : 'hidden'}>${
            pt.role === 'out'
              ? byAmps
                ? `<label>出口电流 (A)<input type="number" class="el-pt-in" data-idx="${idx}" data-field="outlet_A" step="any" min="1e-9" max="5000" value="${pt.outlet_A ?? ''}" placeholder="请输入"></label>`
                : `<label>出口份额<input type="number" class="el-pt-in" data-idx="${idx}" data-field="share" step="0.05" min="0.01" max="1" value="${pt.share ?? ''}" placeholder="0.5"></label>`
              : ''
          }</td>`
        : '';
      return `
        <tr>
          <td><button type="button" class="btn btn-locate locate-el-port-btn" data-idx="${idx}" title="在画布居中高亮定位 ${escapeHtml(pt.name)}" aria-label="定位端口 ${escapeHtml(pt.name)}">${LOCATE_SVG}</button></td>
          <td><input type="text" class="el-pt-in" data-idx="${idx}" data-field="name" value="${escapeHtml(pt.name)}"></td>
          <td>
            <select class="el-pt-in" data-idx="${idx}" data-field="role">
              <option value="in" ${pt.role === 'in' ? 'selected' : ''}>IN</option>
              <option value="out" ${pt.role !== 'in' ? 'selected' : ''}>OUT</option>
            </select>
          </td>
          <td><select class="el-pt-in" data-idx="${idx}" data-field="layer">${layerOpts(pt.layer)}</select></td>
          <td><button type="button" class="btn btn-xs el-pt-del" data-idx="${idx}" aria-label="删除端口">×</button></td>
          <td class="el-port-size">${sizeHtml}</td>
          ${shareTd}
        </tr>
      `;
    })
    .join('');

  tbody.querySelectorAll('.locate-el-port-btn').forEach((btn) => {
    btn.onclick = () => {
      const pt = el.ports[Number(btn.dataset.idx)];
      if (!pt) return;
      const viaPt = pt.via_index != null ? vias[pt.via_index] : null;
      const px = viaPt ? viaPt[0] : Number(pt.x_mm || 0);
      const py = viaPt ? viaPt[1] : Number(pt.y_mm || 0);
      focusTargetOnCanvas({
        kind: 'el_port',
        layer: pt.layer || 1,
        x: px,
        y: py,
        w: Math.max(pt.w_mm || 3, 3),
        h: Math.max(pt.h_mm || 3, 3),
        label: pt.name,
      });
    };
  });

  tbody.querySelectorAll('.el-pt-in').forEach((inp) => {
    inp.onchange = () => {
      const idx = Number(inp.dataset.idx);
      const field = inp.dataset.field;
      const pt = el.ports[idx];
      if (!pt) return;
      store.pushUndo('ports');
      if (field === 'name' || field === 'role') {
        pt[field] = inp.value;
      } else if (field === 'layer') {
        pt.layer = Math.max(1, Math.min(p.layers, Math.round(Number(inp.value) || 1)));
      } else if (field === 'via_index') {
        pt.via_index = Math.max(0, Math.round(Number(inp.value) || 0));
        pt.mode = 'via';
      } else if (field === 'outlet_A') {
        pt.outlet_A = inp.validity.valid && inp.value ? inp.valueAsNumber : null;
        if (!inp.validity.valid) showToast('出口电流需大于零且不超过 5000 A');
        delete ensureElectrical().search.fixed_ratio;
      } else if (field === 'share') {
        const v = Number(inp.value);
        pt.share = Number.isFinite(v) && v > 0 ? v : null;
      } else {
        pt[field] = Number(inp.value) || 0;
        if (field === 'w_mm' || field === 'h_mm') {
          pt.mode = pt.w_mm > 0 && pt.h_mm > 0 ? 'rect' : 'point';
        }
      }
      store.markProjectDirty('ports');
      syncElectricalForm();
      renderAllViews();
    };
  });

  tbody.querySelectorAll('.el-pt-del').forEach((btn) => {
    btn.onclick = () => {
      store.pushUndo('ports');
      el.ports.splice(Number(btn.dataset.idx), 1);
      store.markProjectDirty('ports');
      syncElectricalForm();
      renderAllViews();
    };
  });

  if (hint) {
    if (hasPointOnly) {
      hint.style.display = 'block';
      hint.className = 'closure-bar warn';
      hint.textContent = '存在点选预览端口（宽/高为 0）：仅可用于「选网高亮」，运行直流/电热/载流前请填写实际接触区 W×H 或吸附至过孔。';
    } else if (hasLargeElectrode) {
      hint.style.display = 'block';
      hint.className = 'closure-bar warn';
      hint.textContent = '警告：某端口接触区面积超过板面 25%。电极按理想等电位面处理，请确认仅覆盖实际端子/焊盘，避免覆盖整块铜皮。';
    }
  }
}

function renderElectricalManualGeomTables() {
  const p = store.state.project;
  const el = ensureElectrical();
  const rBody = $('tbodyElRects');
  const vBody = $('tbodyElViaArrays');
  if (!rBody || !vBody) return;
  const layerOpts = (cur) =>
    Array.from({ length: p.layers }, (_, i) => `<option value="${i + 1}" ${i + 1 === cur ? 'selected' : ''}>L${i + 1}</option>`).join('');

  rBody.innerHTML = (el.rects || []).length
    ? el.rects
        .map(
          (r, i) => `
          <tr>
            <td><select class="el-rect-in" data-idx="${i}" data-field="layer" style="width:44px;">${layerOpts(r.layer)}</select></td>
            <td><input type="number" class="el-rect-in" data-idx="${i}" data-field="x_mm" step="0.5" value="${r.x_mm}" style="width:42px;"></td>
            <td><input type="number" class="el-rect-in" data-idx="${i}" data-field="y_mm" step="0.5" value="${r.y_mm}" style="width:42px;"></td>
            <td><input type="number" class="el-rect-in" data-idx="${i}" data-field="w_mm" step="0.5" min="0.2" value="${r.w_mm}" style="width:42px;"></td>
            <td><input type="number" class="el-rect-in" data-idx="${i}" data-field="h_mm" step="0.5" min="0.2" value="${r.h_mm}" style="width:42px;"></td>
            <td><button type="button" class="btn btn-xs el-rect-del" data-idx="${i}">×</button></td>
          </tr>`
        )
        .join('')
    : '<tr><td colspan="6" style="color:var(--text-muted);">未添加手动铜皮条（点击「+ 铜条」或在 2D 用「画铜皮」框画）</td></tr>';

  rBody.querySelectorAll('.el-rect-in').forEach((inp) => {
    inp.onchange = () => {
      const r = el.rects[Number(inp.dataset.idx)];
      if (!r) return;
      store.pushUndo();
      const f = inp.dataset.field;
      r[f] = f === 'layer' ? Math.max(1, Math.min(p.layers, Math.round(Number(inp.value) || 1))) : Number(inp.value) || 0;
      store.markProjectDirty();
      renderAllViews();
    };
  });
  rBody.querySelectorAll('.el-rect-del').forEach((btn) => {
    btn.onclick = () => {
      store.pushUndo();
      el.rects.splice(Number(btn.dataset.idx), 1);
      store.markProjectDirty();
      renderElectricalManualGeomTables();
      renderAllViews();
    };
  });

  vBody.innerHTML = (el.via_arrays || []).length
    ? el.via_arrays
        .map(
          (va, i) => `
          <tr>
            <td><input type="number" class="el-va-in" data-idx="${i}" data-field="x_mm" step="0.5" value="${va.x_mm}" style="width:40px;"></td>
            <td><input type="number" class="el-va-in" data-idx="${i}" data-field="y_mm" step="0.5" value="${va.y_mm}" style="width:40px;"></td>
            <td>
              <div class="region-size">
                <input type="number" class="el-va-in" data-idx="${i}" data-field="w_mm" step="0.5" min="0.2" value="${va.w_mm}">
                <input type="number" class="el-va-in" data-idx="${i}" data-field="h_mm" step="0.5" min="0.2" value="${va.h_mm}">
              </div>
            </td>
            <td>
              <div class="region-size">
                <input type="number" class="el-va-in" data-idx="${i}" data-field="nx" step="1" min="1" value="${va.nx}">
                <input type="number" class="el-va-in" data-idx="${i}" data-field="ny" step="1" min="1" value="${va.ny}">
              </div>
            </td>
            <td><input type="number" class="el-va-in" data-idx="${i}" data-field="diameter_mm" step="0.05" min="0.1" value="${va.diameter_mm}" style="width:42px;"></td>
            <td><button type="button" class="btn btn-xs el-va-del" data-idx="${i}">×</button></td>
          </tr>`
        )
        .join('')
    : '<tr><td colspan="6" style="color:var(--text-muted);">未配置手动过孔阵列（多层换层导通时点击「+ 过孔阵」）</td></tr>';

  vBody.querySelectorAll('.el-va-in').forEach((inp) => {
    inp.onchange = () => {
      const va = el.via_arrays[Number(inp.dataset.idx)];
      if (!va) return;
      store.pushUndo();
      const f = inp.dataset.field;
      va[f] = f === 'nx' || f === 'ny' ? Math.max(1, Math.round(Number(inp.value) || 1)) : Number(inp.value) || 0;
      store.markProjectDirty();
      renderAllViews();
    };
  });
  vBody.querySelectorAll('.el-va-del').forEach((btn) => {
    btn.onclick = () => {
      store.pushUndo();
      el.via_arrays.splice(Number(btn.dataset.idx), 1);
      store.markProjectDirty();
      renderElectricalManualGeomTables();
      renderAllViews();
    };
  });
}

function updateMeshCoverageDisplay() {
  const p = store.state.project;
  const stats = computeMeshPresetsAndStats(p.w, p.h, p.layers, p.cell, p.sources);
  const meshRec = recommendMeshForBoard(p.w, p.h, p.layers);

  const covBar = $('meshCoverageBar');
  const p3 = p.independent_pitch_mm != null;
  if (covBar) covBar.style.display = p3 ? 'none' : '';
  $('btnApplyMeshRec').style.display = p3 ? 'none' : '';
  if (p3) {
    $('meshHint').textContent = '上方为基础网格。P3 分层建网请设置下方目标间距，瞬态按每段步数逐步输出。';
    return;
  }
  if (covBar) {
    const srcPart = stats.smallestSource
      ? ` · 最小热源 ${stats.smallestSource.name}: ${stats.smallestSource.cellsX}×${stats.smallestSource.cellsY} 格`
      : '';
    const warnSuffix =
      stats.quality === 'overload'
        ? '（超出浏览器算力上限，请调大网格）'
        : stats.quality === 'coarse'
          ? '（偏粗：热源短边 <1.5 格，建议切至精细或减小单元）'
          : stats.quality === 'warn'
            ? '（建议热源短边 ≥3 格以提升结/焊盘精度）'
            : '（覆盖良好）';
    covBar.className = stats.quality === 'ok' ? 'closure-bar' : 'closure-bar warn';
    covBar.textContent = `网格 ${stats.nx}×${stats.ny}×${p.layers}L = ${(stats.totalCells / 1000).toFixed(1)}k 单元 (~${stats.estRamMB} MB)${srcPart}${warnSuffix}`;
  }

  $('meshHint').textContent = `${meshRec.hint}（快 ${stats.presets.fast} / 工 ${stats.presets.engineering} / 精 ${stats.presets.fine} mm）`;

  document.querySelectorAll('.mesh-preset-btn').forEach((btn) => {
    const tier = btn.dataset.tier;
    const presetVal = stats.presets[tier];
    btn.classList.toggle('btn-active', presetVal !== undefined && Math.abs(Number(p.cell) - presetVal) < 1e-3);
    if (presetVal !== undefined) {
      btn.title = `${btn.textContent} (${presetVal} mm)`;
    }
  });
}

function focusComponentIn2D(comp) {
  if (!comp) return;
  const L = store.state.board?.layers || store.state.project.layers || 2;
  const targetLayerIdx = Math.max(0, Math.min(L - 1, (comp.layer || 1) - 1));
  store.updateView({
    selectedComponentRef: comp.ref,
    activeLayer: targetLayerIdx,
  });
  if (store.state.view.viewportTab !== '2d') {
    $('tabView2D')?.click();
  }
  renderLayerStrip();
  renderComponentsPanel();
  renderAllViews();
  if (editor2d) {
    editor2d.focusOnPoint(comp.x, comp.y, comp.w, comp.h, { animate: true });
  }
  const sideLbl = comp.layer === 1 ? 'L1 顶' : `L${comp.layer} 底`;
  $('hoverBadge2D').textContent = `已定位元件 ${comp.ref} (${sideLbl} · ${comp.x.toFixed(1)}, ${comp.y.toFixed(1)} mm · ${comp.w.toFixed(1)}×${comp.h.toFixed(1)} mm)`;
}

function largeMosPad(comp) {
  return largeThermalPad(comp);
}

function componentSourceName(p, ref) {
  return Object.keys(p.sourcePadRefs || {}).find(key=>p.sourcePadRefs[key] === ref) || ref;
}

function configureComponentPads(comp) {
  const p = store.state.project;
  const ref = comp.ref;
  const name = componentSourceName(p,ref);
  if (p.sourcePadRefs?.[name] && p.sourcePadRefs[name] !== ref) {
    showToast('同名热源已绑定其他位号，请先更名');
    return;
  }
  if (!p.sources.some(s=>s[0] === name) && p.sources.length >= 24) {
    showToast('热源数量已达 24 个上限');
    return;
  }
  const revision = store.state.projectRevision;
  editPadGroup(comp, p, key=>p.packages.some(row=>normalizeCauerPackage(row)?.name === key),
    ({group,power,packagePath}) => {
      if (revision !== store.state.projectRevision) {
        showToast('工程已变化，请重新选择焊盘');
        return;
      }
      store.pushUndo();
      let idx = p.sources.findIndex(row=>row[0] === name);
      if (idx < 0) idx = p.sources.length;
      p.sources[idx] = [name,comp.layer,...group.region,power];
      p.sourcePads = {...p.sourcePads, [name]:group.pads};
      if (packagePath) p.packagePaths = {...p.packagePaths, [name]:packagePath};
      else delete p.packagePaths?.[name];
      p.sourcePadRefs = {...p.sourcePadRefs, [name]:ref};
      pruneOrphanedSourceBindings(p);
      store.updateView({ selectedItem: {kind:'source', index:idx} });
      store.markProjectDirty('geometry');
      syncFormFromState();
      focusComponentIn2D(comp);
      showToast(`${name} · ${group.pads.length} 个焊盘共用 ${power} W`);
    });
}

function openSourcePads(name) {
  const p = store.state.project;
  const comp = store.state.board?.components?.find(c=>c.ref === (p.sourcePadRefs[name] || name));
  if (comp?.pads?.length) configureComponentPads(comp);
  else showToast('未找到对应器件焊盘，请核对板卡和位号');
}

function convertComponentToSource(comp, pad = null) {
  const p = store.state.project;
  const name = componentSourceName(p,comp.ref);
  const existingIdx = p.sources.findIndex((s) => s[0] === name);
  if (p.sourcePadRefs?.[name] && p.sourcePadRefs[name] !== comp.ref) {
    showToast('同名热源已绑定其他位号，请先更名');
    return;
  }
  if (existingIdx < 0 && p.sources.length >= 24) {
    showToast('热源数量已达 24 个上限');
    return;
  }
  store.pushUndo();
  const { x: rx, y: ry, a: rw, c: rh } = pad
    ? fitRegion(pad.x, pad.y, pad.w, pad.h, p.w, p.h)
    : fitRegion(comp.x, comp.y, Math.max(1, comp.w), Math.max(1, comp.h), p.w, p.h);
  if (existingIdx >= 0) {
    delete p.sourcePads[name];
    delete p.packagePaths?.[name];
    delete p.sourcePadRefs[name];
    p.sources[existingIdx][1] = comp.layer;
    p.sources[existingIdx][2] = rx;
    p.sources[existingIdx][3] = ry;
    p.sources[existingIdx][4] = rw;
    p.sources[existingIdx][5] = rh;
  } else {
    p.sources.push([comp.ref, comp.layer, rx, ry, rw, rh, 4.0]);
  }
  store.markProjectDirty();
  syncFormFromState();
  focusComponentIn2D(comp);
  showToast(existingIdx >= 0 ? `已更新热源 ${comp.ref} 的位置与焊盘尺寸` : `已将 ${comp.ref} 设为发热源 (4.0 W)`);
}

function convertComponentToProbe(comp) {
  const p = store.state.project;
  if (p.probes.length >= 24) {
    showToast('测温点数量已达 24 个上限');
    return;
  }
  let baseName = `P_${comp.ref}`;
  let name = baseName;
  let k = 2;
  while (p.probes.some((pr) => pr[0] === name)) {
    name = `${baseName}_${k++}`;
  }
  store.pushUndo();
  const pw = Math.round(Math.min(2.0, Math.max(0.8, comp.w)) * 100) / 100;
  const ph = Math.round(Math.min(2.0, Math.max(0.8, comp.h)) * 100) / 100;
  const { x, y, a, c } = fitRegion(comp.x, comp.y, pw, ph, p.w, p.h);
  p.probes.push([name, comp.layer, x, y, a, c]);
  store.markProjectDirty();
  syncFormFromState();
  focusComponentIn2D(comp);
  showToast(`已添加测温点 ${name}`);
}

function renderComponentsPanel() {
  const box = $('gerberComponentsBox');
  const listEl = $('compList');
  const badge = $('compCountBadge');
  const detailEl = $('compDetail');
  if (!box || !listEl || !badge || !detailEl) return;

  detailEl.hidden = true;
  detailEl.textContent = '';

  const allComps = store.state.board?.components || [];
  if (!allComps.length) {
    box.style.display = 'none';
    listEl.innerHTML = '';
    badge.textContent = '0 项';
    return;
  }

  box.style.display = 'flex';
  const query = (store.state.view.componentSearch || '').trim().toLowerCase();
  const category = $('selComponentType').value;
  const listed =
    category === 'all'
      ? allComps
      : category === 'power'
        ? allComps.filter((comp) => ['mos', 'ic', 'shunt'].includes(componentCategory(comp)))
        : allComps.filter((comp) => componentCategory(comp) === category);
  const filtered = query
    ? listed.filter(
        (c) =>
          String(c.ref || '').toLowerCase().includes(query) ||
          String(c.label || '').toLowerCase().includes(query) ||
          String(c.source || '').toLowerCase().includes(query)
      )
    : listed;

  badge.textContent = query || category !== 'all' ? `${filtered.length}/${allComps.length} 项` : `${allComps.length} 项`;
  const selRef = store.state.view.selectedComponentRef;

  if (!filtered.length) {
    listEl.innerHTML = '<div class="note-hint" style="padding:6px;text-align:center;">未匹配到元件位号或型号</div>';
    return;
  }

  const maxShow = 120;
  const visible = filtered.slice(0, maxShow);
  const selected = visible.find((comp) => comp.ref === selRef);
  if (selected) {
    const { ref, label, layer, w, h, x, y } = selected;
    const categoryLabel = { mos: 'MOS', ic: '功率芯片', shunt: '分流电阻', pad: '焊盘' }[componentCategory(selected)];
    const padCount = Number(selected.pad_count || selected.pads?.length || 0);
    const largePad = largeThermalPad(selected);
    detailEl.textContent = [
      ref, layer === 1 ? 'L1 顶' : `L${layer} 底`, label !== ref && label, categoryLabel,
      `${w.toFixed(1)}×${h.toFixed(1)} mm`,
      padCount > 0 && `${padCount} 焊盘`,
      largePad && `大焊盘 ${largePad.w.toFixed(1)}×${largePad.h.toFixed(1)} mm`,
      `@ (${x.toFixed(1)}, ${y.toFixed(1)}) mm`,
    ].filter(Boolean).join(' · ');
    detailEl.hidden = false;
  }
  const scrollTop = listEl.scrollTop;
  const activeButton = document.activeElement;
  const focusedRef = listEl.contains(activeButton) && activeButton.matches('.comp-focus-btn')
    ? activeButton.dataset.ref
    : null;
  listEl.innerHTML =
    visible
      .map((c, index) => {
        const isSel = selRef === c.ref;
        const sideLbl = c.layer === 1 ? 'L1 顶' : `L${c.layer}`;
        const pad = largeThermalPad(c);
        const escRef = escapeHtml(c.ref);
        return `
          <div class="comp-item ${isSel ? 'active' : ''}" data-ref="${escRef}">
            <button type="button" class="comp-info comp-focus-btn" data-ref="${escRef}" aria-label="定位元件 ${escRef}" aria-pressed="${isSel}" aria-controls="compDetail">
              <span class="comp-ref">${escRef}</span>
              <span class="comp-side">${sideLbl}</span>
            </button>
            <div class="comp-actions">
              ${c.pads?.length > 1 ? `<button type="button" class="btn btn-xs comp-multi-pad" data-comp="${index}">多焊盘</button>` : ''}
              ${pad ? `<button type="button" class="btn btn-xs comp-add-src" data-pad="large" data-ref="${escRef}" title="仅在最大热焊盘注热 · ${pad.w}×${pad.h} mm (${pad.area} mm²)">+大焊盘</button>` : ''}
              <button type="button" class="btn btn-xs comp-add-src" data-ref="${escRef}" aria-label="将 ${escRef} 设为热源">+热源</button>
              <button type="button" class="btn btn-xs comp-add-prb" data-ref="${escRef}" aria-label="在 ${escRef} 添加测点">+测点</button>
            </div>
          </div>
        `;
      })
      .join('') +
    (filtered.length > maxShow
      ? `<div class="note-hint" style="padding:4px 6px;text-align:center;">仅展示前 ${maxShow} 项，请输入位号关键词缩小范围</div>`
      : '');
  listEl.scrollTop = scrollTop;

  const byRef = new Map(visible.map((c) => [c.ref, c]));
  listEl.querySelectorAll('.comp-multi-pad').forEach(btn=>{
    btn.onclick = () => configureComponentPads(visible[Number(btn.dataset.comp)]);
  });
  listEl.querySelectorAll('.comp-focus-btn').forEach((btn) => {
    btn.onclick = () => focusComponentIn2D(byRef.get(btn.dataset.ref));
    btn.closest('.comp-item').onclick = (event) => {
      if (!event.target.closest('button')) btn.click();
    };
    if (btn.dataset.ref === focusedRef) btn.focus({ preventScroll: true });
  });
  listEl.querySelectorAll('.comp-add-src').forEach((btn) => {
    btn.onclick = () => {
      const comp = byRef.get(btn.dataset.ref);
      if (comp) convertComponentToSource(comp, btn.dataset.pad ? largeMosPad(comp) : null);
    };
  });
  listEl.querySelectorAll('.comp-add-prb').forEach((btn) => {
    btn.onclick = () => {
      const comp = byRef.get(btn.dataset.ref);
      if (comp) convertComponentToProbe(comp);
    };
  });
}

function renderStackupEditor() {
  const p = store.state.project;
  const host = $('stackupContainer');
  const rec = recommendStackup(p.thick, p.cu, { symmetric: p.stackupSymmetric });
  const rows = [];

  for (let i = 0; i < p.layers; i++) {
    const cuVal = p.cu[i] ?? 35;
    rows.push(`
      <tr class="stackup-row is-copper">
        <td class="stackup-swatch-cell"><span class="stackup-bar is-copper"></span></td>
        <td class="stackup-name"><strong>L${i + 1}</strong> 铜层</td>
        <td class="stackup-input-cell">
          <input type="number" class="cu-input mono" data-idx="${i}" step="1" min="5" max="400" value="${cuVal}" aria-label="L${i + 1} 铜厚">
          <span class="unit">µm</span>
        </td>
      </tr>
    `);
    if (i < p.layers - 1) {
      const gapLabel = rec.labels[i] || `介质 L${i + 1}-L${i + 2}`;
      const gapVal = p.gaps[i] ?? 0.2;
      rows.push(`
        <tr class="stackup-row is-dielectric">
          <td class="stackup-swatch-cell"><span class="stackup-bar is-dielectric"></span></td>
          <td class="stackup-name">${escapeHtml(gapLabel)}</td>
          <td class="stackup-input-cell">
            <input type="number" class="gap-input mono" data-idx="${i}" step="0.01" min="0.02" max="5" value="${gapVal}" aria-label="${escapeHtml(gapLabel)}">
            <span class="unit">mm</span>
          </td>
        </tr>
      `);
    }
  }
  host.className = 'stackup-table-wrap';
  host.innerHTML = `<table class="stackup-table" aria-label="PCB 叠层明细"><tbody>${rows.join('')}</tbody></table>`;

  host.querySelectorAll('.cu-input').forEach((inp) => {
    inp.addEventListener('change', () => {
      const idx = Number(inp.dataset.idx);
      p.cu[idx] = Math.max(5, Number(inp.value) || 35);
      const nextRec = recommendStackup(p.thick, p.cu, { symmetric: p.stackupSymmetric });
      if (nextRec.valid) p.gaps = nextRec.gaps;
      store.markProjectDirty();
      renderStackupEditor();
      refreshPreview();
    });
  });

  host.querySelectorAll('.gap-input').forEach((inp) => {
    inp.addEventListener('change', () => {
      const idx = Number(inp.dataset.idx);
      p.gaps = rebalanceGaps(p.thick, p.cu, p.gaps, idx, Number(inp.value), p.stackupSymmetric);
      store.markProjectDirty();
      renderStackupEditor();
      refreshPreview();
    });
  });

  const closure = checkThicknessClosure(p.thick, p.cu, p.gaps);
  const bar = $('closureIndicator');
  bar.className = closure.ok ? 'closure-bar' : 'closure-bar warn';
  bar.textContent = closure.ok
    ? `厚度闭合 OK · 铜 ${closure.sumCuMm.toFixed(3)} + 介质 ${closure.sumGapMm.toFixed(3)} = ${closure.actualTotalMm.toFixed(3)} mm`
    : `厚度偏差 ${closure.diffMm > 0 ? '+' : ''}${closure.diffMm.toFixed(3)} mm（目标 ${closure.targetTotalMm} mm）`;
}

function renderHeatsinkList() {
  const p = store.state.project;
  const host = $('heatsinkList');
  const items = [];

  (p.heatsinkBlocks || []).forEach((blk, idx) => {
    const calc = computeHeatsinkEquivalent({
      areaMm2: blk.area_mm2,
      timThickMm: blk.tim_thick_mm,
      timK: blk.tim_k,
      timContactR: blk.tim_contact_r,
      blockHeightMm: blk.block_height_mm,
      blockK: blk.block_k,
      massG: blk.mass_g,
      cp: blk.cp,
      rSinkKW: blk.r_sink_K_W,
    });
    items.push(`
      <div class="heatsink-card">
        <div class="row-between"><strong>${escapeHtml(blk.name)}</strong><div class="row-bar">
          <button type="button" class="btn btn-xs locate-hs-btn" data-idx="${idx}" ${blk.pads?.length ? '' : 'disabled'}>定位</button>
          <button type="button" class="btn btn-xs edit-hs-btn" data-idx="${idx}">编辑</button>
          <button type="button" class="btn btn-xs del-hs-btn" data-idx="${idx}">删除</button>
        </div></div>
        <span class="mono note-hint">${blk.dynamic ? `热容 ${calc.cBlock} J/K` : `等效 h ${calc.hEq} W/m²K`} · 热阻 ${calc.rTotal} K/W</span>
      </div>
    `);
  });

  (p.pads || []).forEach((pad, idx) => {
    items.push(`
      <div class="heatsink-card">
        <div class="row-between"><span class="mono">TIM${idx + 1} · L${pad[0]}</span><div class="row-bar">
          <button type="button" class="btn btn-xs locate-pad-btn" data-idx="${idx}">定位</button>
          <button type="button" class="btn btn-xs del-pad-btn" data-idx="${idx}">删除</button>
        </div></div>
        <div class="pad-geometry">${[[1, 'X'], [2, 'Y'], [3, '宽'], [4, '高'], [5, 'h']].map(([col, label]) =>
          `<label class="region-value">${label}<input type="number" step="0.1" value="${pad[col]}" class="pad-dim" data-idx="${idx}" data-col="${col}" aria-label="TIM ${label}"></label>`).join('')}</div>
        <p class="field-error" role="status"></p>
      </div>
    `);
  });

  host.innerHTML = items.length ? items.join('') : '暂未配置';
  for (const [selector, kind] of [['.locate-pad-btn','pad'], ['.locate-hs-btn','heatsink']]) {
    host.querySelectorAll(selector).forEach(btn => {
      btn.onclick = () => {
        const index = Number(btn.dataset.idx);
        const row = kind === 'pad' ? p.pads[index] : p.heatsinkBlocks[index]?.pads?.[0];
        if (!row) return;
        if (store.state.view.viewportTab !== '2d') $('tabView2D').click();
        focusTargetOnCanvas({kind,index,layer:row[0],x:row[1],y:row[2],w:row[3],h:row[4],label:kind === 'pad' ? `TIM${index+1}` : p.heatsinkBlocks[index].name});
      };
    });
  }
  host.querySelectorAll('.edit-hs-btn').forEach(btn => {btn.onclick = () => openHeatsinkWizard(Number(btn.dataset.idx));});
  host.querySelectorAll('.del-hs-btn').forEach((btn) => {
    btn.onclick = () => {
      store.pushUndo();
      p.heatsinkBlocks.splice(Number(btn.dataset.idx), 1);
      store.markProjectDirty();
      renderHeatsinkList();
      refreshPreview();
    };
  });
  host.querySelectorAll('.pad-dim').forEach((input) => {
    input.onchange = () => {
      const pad = p.pads[Number(input.dataset.idx)];
      const col = Number(input.dataset.col);
      const value = input.valueAsNumber;
      const draft = [...pad];
      draft[col] = value;
      const [, x, y, w, h, film] = draft;
      const error = input.closest('.heatsink-card').querySelector('.field-error');
      if (!Number.isFinite(value) || film < 0 || w <= 0 || h <= 0 || x-w/2 < -1.e-9 || y-h/2 < -1.e-9 || x+w/2 > p.w+1.e-9 || y+h/2 > p.h+1.e-9) {
        input.setAttribute('aria-invalid','true');
        error.textContent = '尺寸须完整位于板框内，换热系数须为非负值。';
        return;
      }
      input.removeAttribute('aria-invalid');
      error.textContent = '';
      if (value === pad[col]) return;
      store.pushUndo();
      pad[col] = value;
      store.markProjectDirty('geometry');
      renderAllViews();
    };
  });
  host.querySelectorAll('.del-pad-btn').forEach((btn) => {
    btn.onclick = () => {
      store.pushUndo();
      p.pads.splice(Number(btn.dataset.idx), 1);
      store.markProjectDirty();
      renderHeatsinkList();
      refreshPreview();
    };
  });
}

function applyRegionInput(kind, idx, col, input) {
  const p = store.state.project;
  const rows = kind === 'source' ? p.sources : p.probes;
  const row = rows[idx];
  if (!row) return false;
  const proposed = col === 0 ? input.value.trim() : Number(input.value);
  const error = input.closest('tr')?.querySelector('.field-error');
  const reject = (message) => {
    input.setAttribute('aria-invalid', 'true');
    if (error) error.textContent = message;
    return false;
  };
  if (col === 0) {
    if (!/^[A-Za-z0-9_\u4e00-\u9fff][A-Za-z0-9_\u4e00-\u9fff-]*$/.test(proposed) || rows.some((r, i) => i !== idx && r[0] === proposed)) {
      return reject('名称须唯一，可用中英文、数字、连字符和下划线');
    }
  } else {
    if (input.value === '' || !Number.isFinite(proposed)) return reject('请输入有效数值');
    if (col === 1 && (!Number.isInteger(proposed) || proposed < 1 || proposed > p.layers)) return reject('层号超出叠层范围');
    if (col === 6 && (proposed < 0 || proposed > 1000)) return reject('功耗须在 0–1000 W 范围内');
  }
  input.removeAttribute('aria-invalid');
  if (error) error.textContent = '';
  if (row[col] === proposed) return false;
  if (kind === 'source' && col === 1 && Object.hasOwn(p.sourcePads, row[0]))
    return reject('焊盘绑定的几何由器件确定，请在「多焊盘」中调整');
  store.pushUndo();
  const previous = row[col];
  row[col] = proposed;
  if (col === 0 && kind === 'source') pruneOrphanedSourceBindings(p, { [previous]: proposed });
    store.markProjectDirty(kind === 'source' && col === 6 ? 'source-power' : 'geometry');
  syncFormFromState();
  renderAllViews();
  return true;
}

function syncSelectedDeviceRows(state) {
  const selected = state.view.selectedItem;
  for (const [kind, id] of [['source', 'tbodySources'], ['probe', 'tbodyProbes']]) {
    $(id).querySelectorAll('tr[data-idx]').forEach(row => {
      row.classList.toggle('selected', selected?.kind === kind && selected.index === Number(row.dataset.idx));
    });
  }
}

function bindDeviceRowSelection(tbody, kind, rows) {
  for (const tr of tbody.querySelectorAll('tr[data-idx]')) {
    const index = Number(tr.dataset.idx);
    const select = () => {
      const hit = store.state.view.selectedItem;
      if (!rows[index] || (hit?.kind === kind && hit.index === index)) return;
      store.updateView({selectedItem:{kind, index}, activeLayer:rows[index][1]-1});
      renderLayerStrip();
      renderAllViews();
    };
    tr.onclick = event => { if (!event.target.closest('button')) select(); };
    tr.onfocusin = event => { if (event.target.matches('input, select, .edit-cauer-btn')) select(); };
  }
}

function renderSourcesTable() {
  const p = store.state.project;
  const tbody = $('tbodySources');
  const sel = store.state.view.selectedItem;
  const pmMap = p.nonlinear?.powerModels || {};

  if (!p.sources.length) {
    tbody.innerHTML =
      '<tr><td class="region-empty">当前无热源</td></tr>';
    return;
  }

  const pkgBySource = new Map();
  for (const row of p.packages || []) {
    const norm = normalizeCauerPackage(row);
    if (norm) pkgBySource.set(norm.name, norm);
  }

  tbody.innerHTML = p.sources
    .map((row, idx) => {
      const [name, l, , , , , pw] = row;
      const isSel = sel?.kind === 'source' && sel?.index === idx;
      const pmLabel = powerModelLabel(pmMap[name]);
      const byTable = p.nonlinear?.enabled && pmLabel === '查表';
      const pkg = pkgBySource.get(name);
      const multiport = Object.hasOwn(p.packagePaths || {}, name);
      const injLabel = multiport ? '结·多端' : pkg ? `结·${pkg.stages.length}阶` : '铜皮';
      const injTitle = multiport ? '功率进入共用结节点，点击编辑多焊盘热路径' : pkg
        ? `功率 100% 注入结节点 Tj_${name}（${pkg.stages.length} 阶 Cauer，点击编辑）`
        : '未绑定 Cauer：当前功率直接注入铜皮焊盘（点击绑定 4 阶 Cauer 改为结注热）';
      const injCls = multiport || pkg ? 'btn btn-xs btn-primary edit-cauer-btn' : 'btn btn-xs edit-cauer-btn';
      const escName = escapeHtml(name);
      return `
        <tr class="${isSel ? 'selected' : ''}" data-idx="${idx}">
          <td><div class="region-identity">
            <button type="button" class="btn btn-locate locate-src-btn" data-idx="${idx}" title="在画布居中高亮定位 ${escName}" aria-label="定位热源 ${escName}">${LOCATE_SVG}</button>
            <input class="name-in src-f" data-col="0" value="${escName}" title="${escName}" aria-label="热源名称">
            <label class="region-value region-power" title="${p.independent_pitch_mm != null && p.runMode === 'multistage' ? '额定值，多段表替代基准功耗，已启用的温漂模型仍生效' : 'P(T) · ' + pmLabel}"><input type="number" class="src-f" data-col="6" step="0.1" min="0" value="${pw}" aria-label="功耗瓦特"
              ${byTable ? 'readonly title="温度功耗表已启用，实际功耗见求解结果。"' : ''}><span>W</span></label>
            <label class="region-value">L<input type="number" class="src-f" data-col="1" min="1" max="${p.layers}" value="${l}" aria-label="铜层"></label>
            <button type="button" class="${injCls}" data-name="${escName}" title="${escapeHtml(injTitle)}">${injLabel}</button>
            <button type="button" class="btn btn-xs del-src-btn" data-idx="${idx}" aria-label="删除热源 ${escName}">×</button>
          </div><p class="field-error" role="status"></p></td>
        </tr>
      `;
    })
    .join('');

  tbody.querySelectorAll('input.src-f').forEach(input => {
    const row = p.sources[Number(input.closest('tr').dataset.idx)];
    if (row && Object.hasOwn(p.sourcePads, row[0]) && input.dataset.col === '1') {
      input.disabled = true;
      input.title = '请在多焊盘中调整器件几何';
    }
  });
  tbody.querySelectorAll('.locate-src-btn').forEach((btn) => {
    btn.onclick = () => {
      const idx = Number(btn.dataset.idx);
      const row = p.sources[idx];
      if (!row) return;
      focusTargetOnCanvas({
        kind: 'source',
        index: idx,
        layer: row[1],
        x: row[2],
        y: row[3],
        w: row[4],
        h: row[5],
        label: row[0],
      });
    };
  });

  bindDeviceRowSelection(tbody, 'source', p.sources);

  tbody.querySelectorAll('.src-f').forEach((inp) => {
    inp.onchange = () => {
      const tr = inp.closest('tr');
      const idx = Number(tr.dataset.idx);
      const col = Number(inp.dataset.col);
      applyRegionInput('source', idx, col, inp);
    };
  });

  tbody.querySelectorAll('.edit-cauer-btn').forEach((btn) => {
    btn.onclick = () => {
      const name = btn.dataset.name;
      if (Object.hasOwn(p.packagePaths || {}, name)) openSourcePads(name);
      else openCauerModal(name, 4);
    };
  });

  tbody.querySelectorAll('.del-src-btn').forEach((btn) => {
    btn.onclick = () => {
      const idx = Number(btn.dataset.idx);
      store.pushUndo();
      p.sources.splice(idx, 1);
      const pruned = pruneOrphanedSourceBindings(p);
      if (store.state.view.selectedItem?.kind === 'source') {
        store.updateView({ selectedItem: null });
      }
      store.markProjectDirty();
      syncFormFromState();
      renderAllViews();
      if (pruned.removedPackages > 0 || pruned.removedPowerModels > 0) {
        showToast(`已删除热源并同步清理 ${pruned.removedPackages} 项失效封装绑定`);
      }
    };
  });

  renderSourceAuditSummary();
}

function renderSourceAuditSummary() {
  const host = $('sourceAuditHost');
  if (!host) return;
  const p = store.state.project;
  const ports = store.state.result?.data?.ports;
  const tbody = $('tbodySources');
  if (tbody) {
    tbody.querySelectorAll('tr.has-audit-warn').forEach((tr) => tr.classList.remove('has-audit-warn'));
  }
  if (!ports || !ports.length) {
    host.textContent = '';
    return;
  }
  const rows = buildSourceAuditRows(p.sources, ports).filter((r) => r.available);
  if (!rows.length) {
    host.textContent = '';
    return;
  }
  const warnNames = new Set(rows.filter((r) => r.warnings.length > 0).map((r) => r.name));
  if (tbody && warnNames.size) {
    tbody.querySelectorAll('tr[data-idx]').forEach((tr) => {
      const idx = Number(tr.dataset.idx);
      const srcName = p.sources[idx]?.[0];
      if (srcName && warnNames.has(srcName)) tr.classList.add('has-audit-warn');
    });
  }
  const warnCount = warnNames.size;
  const wasOpen = Boolean(host.querySelector('.source-audit-details')?.open);
  const summaryCls = warnCount > 0 ? 'source-audit-summary is-warn' : 'source-audit-summary is-ok';
  const summaryTxt = warnCount > 0
    ? `⚠ 热源覆盖校验 · ${warnCount} 项需关注（上次求解）`
    : `✓ 热源覆盖校验 · ${rows.length} 项正常（上次求解）`;
  const items = rows.map((r) => {
    const warnTxt = r.warnings.length ? ` <span class="audit-warn-tag">⚠ ${escapeHtml(r.warnings.join('、'))}</span>` : '';
    const modeTag = r.copperOnly ? '仅铜焊盘' : '几何面';
    const p3 = store.state.result?.data?.independent_thermal;
    const steady = p3?.feedback?.frames?.[0]?.source_W?.[p3.feedback.names.indexOf(r.name)];
    const power = p3?.feedback ? '稳态 ' + formatHeatPower(steady,4)
      : (p3?.schedule ? '平均 ' : '') + r.powerW + ' W';
    return `<div class="mono audit-item-line">` +
      `<strong>${escapeHtml(r.name)}</strong> L${r.layer} ${power} · 铜覆盖 ${r.rawPct ?? '—'}% / 网格 ${r.fillPct ?? '—'}% · ${modeTag} · 过孔 ${r.viaCount ?? 0}${warnTxt}` +
      `</div>`;
  }).join('');
  const details = store.state.result.stale ? '' : ports.filter(pt=>pt.role === 'source' && pt.pad_shares?.length)
    .map(pt=>`<details><summary>${escapeHtml(pt.name)} · 有效焊盘分配（${pt.pad_shares.some(pad => pad.path) ? '组内末端热导' : pt.pad_mode === 'conductance' ? '末级热导' : '功率'}）</summary>
      ${pt.pad_shares.map(pad=>`<div>${pad.path ? escapeHtml(pad.path) + ' · ' : ''}(${Number(pad.x_mm).toFixed(3)}, ${Number(pad.y_mm).toFixed(3)}) mm · ${Number(pad.area_mm2).toFixed(4)} mm² · ${(Number(pad.share)*100).toFixed(2)}%</div>`).join('')}</details>`).join('');
  const showNumber = value => Number.isFinite(value) ? value.toPrecision(5) : '—';
  const pathDetails = store.state.result.stale ? '' : ports
    .filter(pt => pt.role === 'source' && Array.isArray(pt.pad_paths) && pt.pad_paths.length)
    .map(pt => {
      const pathRows = pt.pad_paths.map(row => '<tr><td>' + escapeHtml(row.path) + '</td>' +
        [row.end_W,row.min_W,row.max_W,row.end_pad_C,row.end_node_C]
          .map(value => '<td>' + showNumber(value) + '</td>').join('') + '</tr>').join('');
      return '<details open><summary>' + escapeHtml(pt.name) + ' · 多端热流</summary>' +
        '<p class="note-hint">正值流向板，负值从板回灌。末值取最后一步或稳态。</p>' +
        '<div class="mini-table-wrap"><table class="mini-table"><thead><tr><th>路径</th><th>末值 W</th>' +
        '<th>最小 W</th><th>最大 W</th><th>末端焊盘 °C</th><th>末端节点 °C</th></tr></thead><tbody>' +
        pathRows + '</tbody></table></div></details>';
    }).join('');
  host.innerHTML = `<details class="source-audit-details"${wasOpen ? ' open' : ''}>` +
    `<summary class="${summaryCls}">${summaryTxt}</summary>` +
    `<div class="source-audit-body">${items}${details}${pathDetails}</div></details>`;
}

function renderProbesTable() {
  const p = store.state.project;
  const tbody = $('tbodyProbes');
  const sel = store.state.view.selectedItem;

  if (!p.probes.length) {
    tbody.innerHTML =
      '<tr><td class="region-empty">当前无测点</td></tr>';
    return;
  }

  tbody.innerHTML = p.probes
    .map((row, idx) => {
      const [name, l] = row;
      const isSel = sel?.kind === 'probe' && sel?.index === idx;
      const escName = escapeHtml(name);
      return `
        <tr class="${isSel ? 'selected' : ''}" data-idx="${idx}">
          <td><div class="region-identity region-identity-probe">
            <button type="button" class="btn btn-locate locate-prb-btn" data-idx="${idx}" title="在画布居中高亮定位 ${escName}" aria-label="定位测点 ${escName}">${LOCATE_SVG}</button>
            <input class="name-in prb-f" data-col="0" value="${escName}" title="${escName}" aria-label="测点名称">
            <select class="prb-f probe-layer" data-col="1" aria-label="${escName} 铜层" title="切换 ${escName} 的铜层">
              ${Array.from({length:p.layers}, (_, i) => `<option value="${i+1}"${i+1 === Number(l) ? ' selected' : ''}>L${i+1}</option>`).join('')}
            </select>
            <button type="button" class="btn btn-xs del-prb-btn" data-idx="${idx}" aria-label="删除测点 ${escName}">×</button>
          </div>
          <p class="field-error" role="status"></p></td>
        </tr>
      `;
    })
    .join('');

  tbody.querySelectorAll('.locate-prb-btn').forEach((btn) => {
    btn.onclick = () => {
      const idx = Number(btn.dataset.idx);
      const row = p.probes[idx];
      if (!row) return;
      focusTargetOnCanvas({
        kind: 'probe',
        index: idx,
        layer: row[1],
        x: row[2],
        y: row[3],
        w: Math.max(row[4] || 3, 3),
        h: Math.max(row[5] || 3, 3),
        label: row[0],
      });
    };
  });

  bindDeviceRowSelection(tbody, 'probe', p.probes);

  tbody.querySelectorAll('.prb-f').forEach((inp) => {
    inp.onchange = () => {
      const idx = Number(inp.closest('tr').dataset.idx);
      const col = Number(inp.dataset.col);
      if (applyRegionInput('probe', idx, col, inp) && col === 1) {
        store.updateView({selectedItem:{kind:'probe', index:idx}, activeLayer:Number(inp.value)-1});
        renderLayerStrip();
        renderAllViews();
      }
    };
  });

  tbody.querySelectorAll('.del-prb-btn').forEach((btn) => {
    btn.onclick = () => {
      store.pushUndo();
      p.probes.splice(Number(btn.dataset.idx), 1);
      if (store.state.view.selectedItem?.kind === 'probe') {
        store.updateView({ selectedItem: null });
      }
      store.markProjectDirty();
      syncFormFromState();
      renderAllViews();
    };
  });
}

function renderPackagesTable() {
  const p = store.state.project;
  const tbody = $('tbodyPackages');
  const addBtn = $('btnAddPkg');
  const addBtn6 = $('btnAddPkg6');
  const batchBtn = $('btnBindAllMosCauer');
  const noSrc = p.sources.length === 0;
  for (const b of [addBtn, addBtn6, batchBtn]) {
    if (!b) continue;
    b.disabled = noSrc;
    b.title = noSrc ? '请先添加发热源后再绑定 Cauer 封装' : b.title || '';
  }

  const multiportEntries = Object.entries(p.packagePaths || {});
  if (!p.packages.length && !multiportEntries.length) {
    const emptyMsg = noSrc
      ? '当前无发热源，封装绑定已同步清空（重新添加热源后可再配置）'
      : '尚未配置器件封装（未绑定时功率直接加在铜皮上；点击「+ 4阶封装」或热源表「铜皮」按钮改为结注热）';
    tbody.innerHTML = `<tr><td colspan="6" style="color:var(--text-muted);text-align:center;padding:8px;">${emptyMsg}</td></tr>`;
    return;
  }

  tbody.innerHTML = p.packages
    .map((row, idx) => {
      const norm = normalizeCauerPackage(row);
      if (!norm) return '';
      const sum = summarizeCauerStages(norm.stages);
      const escName = escapeHtml(norm.name);
      return `
      <tr data-idx="${idx}">
        <td class="mono" style="font-weight:600;">${escName}</td>
        <td><span class="mono">${sum.order} 阶${sameLadder(norm.stages, BUK7Q6R0_CAUER) ? ' · BUK7Q6R0-40H 拟合' : ''}</span></td>
        <td class="mono">${sum.totalR.toFixed(3)}</td>
        <td class="mono">${sum.totalC.toFixed(4)}</td>
        <td><button type="button" class="btn btn-xs edit-pkg-btn" data-name="${escName}">编辑</button></td>
        <td><button type="button" class="btn btn-xs del-pkg-btn" data-idx="${idx}" aria-label="删除封装 ${escName}">×</button></td>
      </tr>
    `;
    })
    .join('');

  tbody.insertAdjacentHTML('beforeend', multiportEntries.map(([name, config]) => {
    const esc = escapeHtml(name);
    const count = Object.keys(config.paths).length;
    return '<tr><td class="mono">' + esc + '</td><td>' + count + ' 路</td><td>见各路径</td><td>结 ' +
      config.junction_J_K + '</td><td><button type="button" class="btn btn-xs edit-multiport" data-name="' +
      esc + '">编辑</button></td><td><button type="button" class="btn btn-xs del-multiport" data-name="' +
      esc + '" aria-label="删除多端模型 ' + esc + '">×</button></td></tr>';
  }).join(''));
  tbody.querySelectorAll('.edit-multiport').forEach(btn => {
    btn.onclick = () => openSourcePads(btn.dataset.name);
  });
  tbody.querySelectorAll('.del-multiport').forEach(btn => {
    btn.onclick = () => {
      const name = btn.dataset.name;
      store.pushUndo();
      delete p.packagePaths[name];
      p.sourcePads[name] = p.sourcePads[name].map(({path, ...pad}) => pad);
      store.markProjectDirty();
      syncFormFromState();
      renderAllViews();
    };
  });

  tbody.querySelectorAll('.edit-pkg-btn').forEach((btn) => {
    btn.onclick = () => openCauerModal(btn.dataset.name, 4);
  });
  tbody.querySelectorAll('.del-pkg-btn').forEach((btn) => {
    btn.onclick = () => {
      store.pushUndo();
      p.packages.splice(Number(btn.dataset.idx), 1);
      store.markProjectDirty();
      syncFormFromState();
    };
  });
}

function renderMultistageEditor() {
  const p = store.state.project;
  const host = $('multistageList');
  const sumEl = $('multistageSummary');
  if (!host) return;
  const schedule = p.multistage || [];
  const baseSum = p.sources.reduce((s, r) => s + Number(r[6] || 0), 0);
  const p3 = p.independent_pitch_mm != null;
  const source = $('selStageSource');
  const selected = source.value;
  source.replaceChildren(...p.sources.map(([name]) => new Option(name,name)));
  if (p.sources.some(([name]) => name === selected)) source.value = selected;
  source.onchange = renderMultistageEditor;
  const idxSource = source.selectedIndex;
  $('p3StageHelp').hidden = !p3;
  host.classList.toggle('p3-stages',p3);
  const reset = $('resetStageSources');
  reset.hidden = !p3 || !p.sources.length || (schedule.length >= 2 && schedule.every(row =>
    row.powers && Object.keys(row.powers).length === p.sources.length &&
    p.sources.every(([name]) => Object.hasOwn(row.powers,name))));
  reset.textContent = schedule.length >= 2 ? '保留时间，按当前热源重建功率表' : '新建 0–1 s 零功率表';
  reset.onclick = () => {
    store.pushUndo();
    const rows = schedule.length >= 2 ? schedule : [{t:0},{t:1}];
    p.multistage = rows.map(row => ({t:row.t,powers:Object.fromEntries(
      p.sources.map(([name]) => [name, Object.hasOwn(row.powers ?? {},name) ? row.powers[name] : 0])
    )}));
    store.markProjectDirty();
    renderMultistageEditor();
    showToast(schedule.length >= 2 ? '已保留同名热源的功耗，删除旧名称列并将新增热源设为 0 W，请核对全部热源。' : '已新建 0–1 s 零功率表，请填写各热源功率。');
  };
  let valid = true;

  if (sumEl) {
    if (schedule.length > 0 || p3) {
      const dur = schedule[schedule.length - 1]?.t ?? 0;
      sumEl.style.display = 'block';
      try {
        const count = p3 ? validateP3Schedule(schedule,p.sources,p.steps) : 0;
        const {energyJ, appliedPeakW} = powerProfileStats(schedule);
        sumEl.textContent = `${schedule.length} 点 · ${formatTimeLabel(dur)} · ${Number(energyJ.toPrecision(7))} J · 峰值 ${Number(appliedPeakW.toPrecision(5))} W · 末行仅标记结束`;
        if (p3) sumEl.textContent += ` · 每段 ${p.steps} 步，共 ${count} 步` + (p.independent_dc ? '（另插入 I(t) 断点）' : '');
        if (p3 && p3HasPowerLaw(p)) sumEl.textContent += ' · 表中功率、能量按参考温度统计，温漂后以实际求解为准。';
      } catch (err) {
        valid = false;
        sumEl.textContent = err.message;
      }
    } else {
      sumEl.style.display = 'none';
    }
  }

  const headHtml = `<div class="ms-head"><span>t (s)</span><span>${p3 ? '功耗 (W)' : '倍率 ×P'}</span><span style="text-align:right;">总功率</span><span></span></div>`;
  const rowsHtml = schedule
    .map((st, idx) => {
      const sumP = Object.values(st.powers || {}).reduce((a, b) => a + Number(b || 0), 0);
      const scaleVal = baseSum > 0 ? (sumP / baseSum).toFixed(2) : '1.00';
      const terminal = p3 && idx === schedule.length - 1;
      const watts = st.powers?.[source.value];
      return `
        <div class="ms-row">
          <input type="number" class="ms-t mono" data-idx="${idx}" step="${p3?'any':0.5}" min="0" value="${escapeHtml(st.t)}" aria-label="时间节点 s">
          ${p3 ? `<input type="number" class="ms-watts mono" data-source="${idxSource}" data-idx="${idx}" step="any" min="0" max="1000" value="${Number.isFinite(watts)?watts:''}" ${idxSource < 0?'disabled':''} aria-label="${escapeHtml(source.value)} 功耗 W">`
            : `<input type="number" class="ms-scale mono" data-idx="${idx}" step="0.1" min="0" value="${scaleVal}" aria-label="功率倍率">`}
          <span class="ms-total">${terminal ? '结束' : formatHeatPower(sumP)}</span>
          <button type="button" class="btn btn-xs del-ms-btn" data-idx="${idx}" aria-label="删除节点">×</button>
        </div>
      `;
    })
    .join('');
  host.innerHTML = headHtml + rowsHtml;

  const miniSvg = $('multistageMiniChart');
  if (miniSvg) {
    if (schedule.length >= 2 && valid) {
      const sorted = [...schedule].sort((a, b) => Number(a.t || 0) - Number(b.t || 0));
      const totals = sorted.map((st) =>
        Object.values(st.powers || {}).reduce((a, b) => a + Math.max(0, Number(b || 0)), 0)
      );
      const W = 300;
      const H = 48;
      const padX = 6;
      const padY = 6;
      const tMax = Number(sorted[sorted.length - 1].t || 1);
      const pMax = (totals.slice(0, -1).reduce((max, p) => Math.max(max, p), 0) || 1) * 1.12;
      const xOf = (tv) => padX + (Number(tv || 0) / tMax) * (W - padX * 2);
      const yOf = (pv) => H - padY - (pv / pMax) * (H - padY * 2);
      const pts = heldPowerPoints(sorted, totals, xOf, yOf);
      const areaPts = `${xOf(sorted[0].t).toFixed(1)},${(H - padY).toFixed(1)} ${pts} ${xOf(sorted[sorted.length - 1].t).toFixed(1)},${(H - padY).toFixed(1)}`;
      miniSvg.style.display = 'block';
      miniSvg.innerHTML = `
        <polygon points="${areaPts}" fill="var(--accent-soft)"/>
        <polyline points="${pts}" fill="none" stroke="var(--accent)" stroke-width="1.6" stroke-linejoin="round"/>
      `;
    } else {
      miniSvg.style.display = 'none';
    }
  }

  host.querySelectorAll('.ms-t, .ms-watts').forEach((inp) => {
    inp.onchange = () => {
      const row = p.multistage[Number(inp.dataset.idx)];
      if (p3) {
        const value = inp.valueAsNumber;
        if (!Number.isFinite(value) || !inp.validity.valid) {
          showToast('请输入非负时间或 0–1000 W 功率，已保留原值');
          renderMultistageEditor();
          return;
        }
        store.pushUndo();
        if (inp.classList.contains('ms-watts')) row.powers = {...row.powers,[p.sources[Number(inp.dataset.source)][0]]:value};
        else row.t = value;
      } else row.t = Math.max(0, Number(inp.value) || 0);
      store.markProjectDirty();
      renderMultistageEditor();
      syncSnapshotControls();
    };
  });
  host.querySelectorAll('.ms-scale').forEach((inp) => {
    inp.onchange = () => {
      const idx = Number(inp.dataset.idx);
      const scale = Math.max(0, Number(inp.value) || 0);
      const powers = {};
      for (const s of p.sources) powers[s[0]] = Math.round(Number(s[6]) * scale * 100) / 100;
      p.multistage[idx].powers = powers;
      store.markProjectDirty();
      renderMultistageEditor();
    };
  });
  host.querySelectorAll('.del-ms-btn').forEach((btn) => {
    btn.onclick = () => {
      if (p.multistage.length <= 2) return showToast('多段工况至少保留 2 个时间节点');
      p.multistage.splice(Number(btn.dataset.idx), 1);
      store.markProjectDirty();
      renderMultistageEditor();
      syncSnapshotControls();
    };
  });
}

function selectViewLayer(layer) {
  // Both 3D controls share this path. Preserve the mesh, camera and result snapshot.
  if (store.state.view.viewportTab === '3d') store.updateView3D({ soloLayer: layer });
  else store.updateView({ activeLayer: layer });
  renderLayerStrip();
  renderAllViews({ layerOnly: true });
}

function renderLayerStrip() {
  const { board, project, view } = store.state;
  const L = board?.layers || project.layers || 2;
  const is3d = view.viewportTab === '3d';
  const active = is3d ? view.view3d.soloLayer : view.activeLayer;
  const strip = $('layerStrip');
  const soloSel = $('selSoloLayer');
  // Update buttons in place when changing layers to retain keyboard focus.
  const layout = `${L}:${is3d}`;
  if (strip.dataset.layout !== layout) {
    strip.dataset.layout = layout;
    strip.innerHTML = Array.from({ length: L }, (_, i) => {
      const label = i === 0 ? 'L1 顶' : i === L - 1 ? `L${L} 底` : `L${i + 1}`;
      return `<button type="button" class="layer-btn" data-layer="${i}">${label}</button>`;
    }).join('') + (is3d ? '<button type="button" class="layer-btn" data-layer="-1" title="显示全部铜层（0）">全部</button>' : '');
    for (const button of strip.children) button.onclick = () => selectViewLayer(Number(button.dataset.layer));
    soloSel.innerHTML = '<option value="-1">全部铜层</option>' +
      Array.from({ length: L }, (_, i) => `<option value="${i}">仅看 L${i + 1}</option>`).join('');
  }
  for (const button of strip.children) {
    const selected = Number(button.dataset.layer) === active;
    button.classList.toggle('active', selected);
    button.setAttribute('aria-pressed', String(selected));
  }
  soloSel.value = String(view.view3d.soloLayer);
}

function syncMomentAndCaseSelectors() {
  const res = store.state.result.data;
  const mSel = $('selMoment');
  const cSel = $('selCase');

  const labels = res?.moment_labels || ['持续发热稳态'];
  mSel.innerHTML = labels
    .map((lb, i) => `<option value="${i}" ${i === store.state.view.momentIdx ? 'selected' : ''}>${lb}</option>`)
    .join('');

  const nCases = res?.fields_meta?.cases || 1;
  if (nCases > 1 && isUnitResponse(store.state.result)) {
    cSel.style.display = 'inline-block';
    cSel.innerHTML = store.state.result.snapshotInputs.sources
      .slice(0, nCases)
      .map((s, i) => `<option value="${i}" ${i === store.state.view.caseIdx ? 'selected' : ''}>1W: ${escapeHtml(s[0])}</option>`)
      .join('');
  } else {
    cSel.style.display = 'none';
  }
}

// =========================================================================
// Render All Views (2D, 3D, Colorbar, KPI Strip, Analytical Tabs)
// =========================================================================

function syncLockedColorbar(st, activeMode) {
  const locked = activeMode === 'temperature' && st.view.scaleMode === 'locked';
  $('lockedColorbar').hidden = !locked;
  $('selScaleMode').querySelector('option[value="locked"]').disabled = activeMode !== 'temperature';
  $('btnUseFieldRange').disabled = !thermalGeometry(st);
  for (const [id, value] of [['colorbarMinC', st.view.lockMinC], ['colorbarMaxC', st.view.lockMaxC]]) {
    const input = $(id);
    if (document.activeElement !== input && !input.validity.customError) input.value = String(value);
  }
}

function renderAllViews(options) {
  const st = store.state;
  const res = st.result;

  // Stale result banner
  $('staleBanner').classList.toggle(
    'visible',
    Boolean((res.data && res.stale) || (st.electricalRuntime.data && st.electricalRuntime.stale))
  );

  // Field Overlay Selector & Colorbar (Temperature / Current Density / Voltage Drop)
  const overlaySel = $('selFieldOverlayMode');
  const elMaps = st.electricalRuntime.decodedMaps;
  const hasJ = Boolean(elMaps?.J_A_mm2);
  const hasDrop = Boolean(elMaps?.drop_mV);
  const standalone = standaloneElectricalView(st);
  const geometry = thermalGeometry(st);
  const mismatch = Boolean(res.fieldData && !geometry);
  const noField = st.cancelledMeshActive || (standalone || mismatch) && !hasJ && !hasDrop;
  $('chkShowHeat2D').disabled = noField;
  $('chkShowHeat2D').checked = !noField && st.view.showThermalOverlay;
  $('chkShowHeat2D').parentElement.title = st.cancelledMeshActive ? '请先退出网格检查，再查看温度场。'
    : mismatch && !standalone ? '板几何已变化，请重新仿真后查看温度场'
    : noField ? '本次没有主图云图。试算温度可在「查看混合网格」中核对。' : '';
  if (overlaySel) {
    overlaySel.disabled = noField;
    overlaySel.querySelector('option[value="temperature"]').disabled = Boolean(standalone || mismatch);
    if (standalone && !noField && !elMaps?.[st.view.fieldOverlayMode]) {
      st.view.fieldOverlayMode = hasJ ? 'J_A_mm2' : 'drop_mV';
    }
    const optJ = overlaySel.querySelector('option[value="J_A_mm2"]');
    const optD = overlaySel.querySelector('option[value="drop_mV"]');
    if (optJ) optJ.disabled = !hasJ;
    if (optD) optD.disabled = !hasDrop;
    if ((st.view.fieldOverlayMode === 'J_A_mm2' && !hasJ) || (st.view.fieldOverlayMode === 'drop_mV' && !hasDrop)) {
      st.view.fieldOverlayMode = 'temperature';
    }
    overlaySel.value = noField ? '' : st.view.fieldOverlayMode || 'temperature';
  }
  const hasElCsv = Boolean(st.electricalRuntime.data && !st.electricalRuntime.stale);
  if ($('btnExportElCsv')) {
    $('btnExportElCsv').style.display = hasElCsv ? 'inline-flex' : 'none';
  }
  const elCsvProxy = document.querySelector('[data-export-proxy="btnExportElCsv"]');
  if (elCsvProxy) elCsvProxy.disabled = !hasElCsv;

  const activeMode = st.view.fieldOverlayMode || 'temperature';
  $('colorbarUnit').closest('.colorbar-rail').style.visibility = noField ? 'hidden' : '';
  syncLockedColorbar(st, activeMode);
  const width = st.board?.w ?? st.project.w;
  const height = st.board?.h ?? st.project.h;
  $('canvasBoardReadout').textContent = `L${st.view.activeLayer + 1} · ${+width.toFixed(2)} × ${+height.toFixed(2)} mm`;
  const amb = res.snapshotAmbient ?? st.project.ambient;
  let minVal = amb;
  let maxVal = amb + 50;
  let unitTxt = '°C';
  if ((activeMode === 'J_A_mm2' || activeMode === 'drop_mV') && elMaps?.[activeMode]) {
    const fObj = elMaps[activeMode];
    const b =
      st.view.scaleMode === 'layer' && fObj.layerBounds?.[st.view.activeLayer]
        ? fObj.layerBounds[st.view.activeLayer]
        : { min: fObj.min, max: fObj.max };
    minVal = b.min;
    maxVal = Math.max(minVal + 1e-4, b.max);
    unitTxt = activeMode === 'J_A_mm2' ? 'A/mm²' : 'mV';
  } else if (mismatch) {
    minVal = maxVal = null;
  } else if (st.view.scaleMode === 'locked') {
    minVal = st.view.lockMinC;
    maxVal = st.view.lockMaxC;
  } else if (!standalone && res.fieldData && res.data?.fields_meta) {
      const scope = st.view.scaleMode === 'layer' ? st.view.activeLayer : 'all';
      const momentArg = st.view.scaleMode === 'timeline' ? 'timeline' : st.view.momentIdx;
      const b = computeFieldColorRange(
        res.fieldData,
        res.data.fields_meta,
        momentArg,
        st.view.caseIdx,
        scope,
        amb,
        geometry.fill,
        localFieldMetadata(res.data)
      );
      minVal = b.minC;
      maxVal = b.maxC;
  }
  if ($('colorbarUnit')) $('colorbarUnit').textContent = unitTxt;
  const validScale = Number.isFinite(minVal) && Number.isFinite(maxVal);
  $('colorbarCanvas').hidden = !validScale;
  if (validScale) renderColorbar($('colorbarCanvas'), $('colorbarTicks'), st.view.colormap, minVal, maxVal);
  else $('colorbarTicks').replaceChildren();
  $('colorbarScope').textContent =
    !validScale ? '无有效温度' : activeMode !== 'temperature'
      ? st.view.scaleMode === 'layer'
        ? `L${st.view.activeLayer + 1}`
        : '全网'
      : st.view.scaleMode === 'layer'
        ? `L${st.view.activeLayer + 1}`
        : st.view.scaleMode === 'timeline'
          ? '全时程'
          : st.view.scaleMode === 'locked'
            ? '锁定'
            : '统一';

  // 2D view
  if (editor2d && st.view.viewportTab === '2d') {
    editor2d.render(st);
  }

  // 3D view
  if (viewer3d && st.view.viewportTab === '3d') {
    viewer3d.setThermalField(res, st.view, options?.layerOnly === true);
    viewer3d.resize();
  }

  // Thermal matrix pane
  if (st.view.viewportTab === 'matrix') {
    renderCouplingMatrix($('matrixHost'), res);
  }

  syncTimelineBar();
  updatePickCurveButtons();
  renderKpiStrip();
  renderResultTabs();
  renderSourceAuditSummary();
}

function renderKpiStrip() {
  const st = store.state;
  const res = st.result;
  const dotEl = $('kpiStatusDot');
  const boardDeltaEl = $('kpiMaxBoardDelta');
  const tjDeltaEl = $('kpiMaxTjDelta');
  const standalone = standaloneElectricalView(st);
  $('kpiPowerLabel').textContent = 'ΣP';
  if (!res.data || standalone) {
    // The last thermal solve remains available for comparison. Do not give
    // an independent DC or search result its temperatures or pass verdict.
    for (const id of ['kpiMaxBoard', 'kpiMaxTj', 'kpiMargin', 'kpiBalance', 'kpiStatus']) {
      $(id).textContent = '—';
      $(id).title = '';
    }
    $('kpiMargin').className = 'kpi-val';
    $('kpiPeak').hidden = $('kpiDropMargin').hidden = true;
    $('kpiFrameLabel').textContent = '板面最高';
    const rt = st.electricalRuntime;
    const staged = st.project.independent_pitch_mm != null &&
      (st.project.runMode === 'multistage' || st.project.nonlinear?.enabled);
    const watts = standalone ? (rt.action === 'dc' ? rt.data.copper_W : null) : staged ? null
      : st.project.sources.reduce((s, r) => s + Number(r[6] || 0), 0);
    $('kpiTotalP').textContent = Number.isFinite(watts) ? `${watts.toFixed(standalone ? 4 : 2)} W` : '—';
    $('kpiTotalP').title = standalone && rt.action === 'dc' ? '当前冷态直流铜耗' : staged ? '待求解，实际功耗随工况和温度更新' : '';
    const amp = rt.data?.ampacity;
    const current = reportableAmpacity(amp)
      ? ` · ${amp.fixed_ratio ? '首路 ' : ''}${amp.allowable_A.toFixed(2)} A` : '';
    const label = rt.action === 'dc' ? '冷态直流' : `载流反推${current}`;
    $('kpiStatus').textContent = standalone ? label + (rt.stale ? ' · 已过期' : '') : stoppedMesh ? '已取消 · 无结果' : '待仿真';
    $('kpiStatus').className = '';
    if (dotEl) dotEl.className = 'kpi-status-dot';
    if (boardDeltaEl) boardDeltaEl.hidden = true;
    if (tjDeltaEl) tjDeltaEl.hidden = true;
    return;
  }
  $('kpiTotalP').title = '';

  const amb = res.snapshotAmbient;
  const meta = res.data.fields_meta;
  const geometry = thermalGeometry(st);
  const bAll =
    geometry
      ? computeFieldBounds(
          res.fieldData,
          meta,
          st.view.momentIdx,
          st.view.caseIdx,
          'all',
          amb,
          geometry.fill,
          localFieldMetadata(res.data)
        )
      : { maxC: null };
  const sum = res.snapshotSummary || {};
  const prevSum = res.previousSummary;
  const momentTjC = getMaxTjForMoment(res.data, amb, st.view.momentIdx, st.view.caseIdx, res.snapshotInputs);
  const verdict = solvedVerdict(res);
  const tLimit = verdict.tLimitC;
  const transient = !steadyOnly(res);
  const nl = res.data.nonlinear_log;
  const sub = res.data.submodel;
  const fused = Boolean(nl && (nl.status === 'extreme_temp_fuse' || nl.status === 'thermal_runaway_risk'));
  const converged = nl ? Boolean(nl.converged) : true;
  const stopKey = res.data.stop_reason ?? sub?.stop_reason ?? 'completed';
  const stopTxt = STOP_REASON_LABELS[stopKey] || stopKey;
  const fineCellTxt = sub && Number.isFinite(Number(sub.mesh?.dx_f_mm))
    ? `${Number(sub.mesh.dx_f_mm).toFixed(2)}mm`
    : '';
  const mesh = solvedMesh(res.data);
  const meshTag = mesh.meshLabel + (fineCellTxt ? ` ${fineCellTxt}` : '');
  const meshNote = mesh.meshFallback ? `${meshTag} · 网格回退原因 ${mesh.meshFallback}` : meshTag;

  $('kpiFrameLabel').textContent = transient
    ? (res.data.moment_labels?.[st.view.momentIdx]?.includes('稳态') ? '稳态对照板温' : '当前帧板温') : '板面最高';
  const framePeak = res.data.independent_thermal?.frame_peak_C?.[st.view.momentIdx] ?? bAll.maxC;
  $('kpiMaxBoard').textContent = Number.isFinite(framePeak) ? `${framePeak.toFixed(1)} °C` : '—';
  $('kpiPeak').hidden = !transient || !Number.isFinite(verdict.peakC);
  $('kpiPeak').textContent = Number.isFinite(verdict.peakC) ? `峰值 ${verdict.peakC.toFixed(1)} °C` : '';
  $('kpiDropMargin').hidden = !Number.isFinite(verdict.dropMargin);
  $('kpiDropMargin').textContent = Number.isFinite(verdict.dropMargin)
    ? `压降裕量 ${verdict.dropMargin >= 0 ? '+' : ''}${verdict.dropMargin.toFixed(2)} mV` : '';
  $('kpiDropMargin').className = verdict.overDrop ? 'kpi-val danger' : 'kpi-val';
  $('kpiMaxBoard').title = meshNote;
  $('kpiMaxTj').textContent = momentTjC !== null ? `${momentTjC.toFixed(1)} °C` : '—';
  $('kpiMaxTj').title = momentTjC !== null ? '最高结温 Tj' : '无结温结论（未配器件封装热模型）';
  const feedbackFrame = p3FeedbackFrame(res.data.independent_thermal?.feedback,st.view.momentIdx);
  const powerFrame = feedbackFrame ?? p3PowerFrame(res.data.independent_thermal?.schedule,st.view.momentIdx);
  if (powerFrame) {
    $('kpiPowerLabel').textContent = powerFrame.label;
    $('kpiTotalP').title = feedbackFrame ? '实际功耗，点击查看本帧温度反馈与铜损' : powerFrame.step ? '本步结束前施加的总功耗，点击查看各热源与累计能量' : '按各热源全记录均值计算稳态参考';
  }
  $('kpiTotalP').textContent = formatHeatPower(powerFrame ? powerFrame.total : snapshotHeatPower(res, st.view.caseIdx), feedbackFrame ? 4 : 2);
  $('kpiMargin').textContent = verdict.marginK != null
    ? `${verdict.marginK >= 0 ? '+' : ''}${verdict.marginK.toFixed(1)} K`
    : '无法判定';
  $('kpiMargin').title = `环境 ${amb}°C · 限值 ${tLimit}°C`;
  $('kpiMargin').className = verdict.marginK < 0 || verdict.verdict === 'undetermined'
    ? 'kpi-val danger'
    : (verdict.verdict !== 'pass' || verdict.marginK == null ? 'kpi-val' : verdict.marginK < 15 ? 'kpi-val warn' : 'kpi-val ok');
  $('kpiBalance').title = '稳态与瞬态中最大的绝对能量收支差额，子模型模式仅统计局部内部区域';
  $('kpiBalance').textContent = Number.isFinite(sum.balanceW) ? `${sum.balanceW.toExponential(1)} W` : '—';

  const applyDelta = (el, cur, prev) => {
    if (!el) return;
    if (!Number.isFinite(cur) || !Number.isFinite(prev)) {
      el.hidden = true;
      return;
    }
    const diff = cur - prev;
    if (Math.abs(diff) < 0.05) {
      el.hidden = true;
      return;
    }
    el.hidden = false;
    el.textContent = `${diff > 0 ? '+' : ''}${diff.toFixed(1)} K`;
    el.className = `kpi-delta ${diff < 0 ? 'ok' : 'danger'}`;
  };
  applyDelta(boardDeltaEl, transient ? null : sum.maxBoardC, prevSum?.maxBoardC);
  applyDelta(tjDeltaEl, transient ? null : sum.maxTjC, prevSum?.maxTjC);

  const vCls = res.stale ? 'warn' : (verdict.verdict === 'pass' ? 'ok' : (verdict.verdict === 'exceeded' ? 'danger' : 'warn'));
  const iterSuffix = nl && nl.enabled ? ` · ${nl.iterations}轮` : '';
  const refineSuffix = fused || !converged
    ? ` · ${stopTxt}`
    : (sub ? ` · ${meshTag}` : '');
  const staleSuffix = res.stale ? ' · 已过期' : '';
  const constraint = verdict.overDrop && verdict.verdict === 'exceeded'
    ? (verdict.marginK < 0 ? '温度和压降' : '压降') : '';
  $('kpiStatus').textContent = `${stoppedMesh ? '上次结果 · ' : ''}${transient ? '全程' : ''}${constraint}${verdict.label}${iterSuffix}${refineSuffix}${staleSuffix}`;
  $('kpiStatus').className = vCls;
  if (dotEl) dotEl.className = `kpi-status-dot ${vCls}`;
  $('kpiStatus').title = `限值 ${tLimit}°C · ${meshNote} · ${stopTxt}${momentTjC === null ? ' · 无结温结论（未配器件封装热模型）' : ''}`;
}

function renderResultTabs() {
  const st = store.state;
  const res = st.result;

  // Tab 1: Transient Curves (interactive cursor; syncs 2D/3D/KPI ONLY when timelineSyncBound is ON)
  const chartView = res.fieldData && !thermalGeometry(st) ? { ...st.view, pickedCurves: [] } : st.view;
  renderTransientChart($('chartHost'), res, chartView, st.measuredCsv, {
    onInspectTime: (tSec) => {
      store.updateView({ chartCursorT: tSec });
      renderResultTabs();
    },
    onScrubTime: (tSec) => {
      if (!store.state.view.timelineSyncBound) return;
      stopTimelinePlayback();
      const match = findClosestTransientMoment(res.data?.moment_times_s, tSec);
      if (!match) return;
      store.updateView({ chartCursorT: match.timeSec });
      if (store.state.view.momentIdx !== match.momentIdx) {
        setActiveMoment(match.momentIdx);
      } else {
        renderResultTabs();
      }
    },
    onRemovePickedCurve: (id) => {
      store.removePickedCurve(id);
      renderResultTabs();
    },
    onClearPickedCurves: () => {
      store.clearPickedCurves();
      renderResultTabs();
    },
    onToggleDefaultCurves: () => {
      store.setHideDefaultCurves(!store.state.view.hideDefaultCurves);
      renderResultTabs();
    },
    onToggleSeries: (key) => {
      store.toggleSeriesVisibility(key);
      renderResultTabs();
    },
  });

  // Tab 2: Top-5 Spaced Hotspots & Probe Table
  const hsBody = $('tbodyHotspots');
  const prbBody = $('tbodyProbeSummary');
  $('probeSummaryTitle').textContent = '测点、结温与散热块节点读数' +
    (res.data?.independent_thermal?.schedule ? (res.data.independent_thermal.feedback
      ? ' · 稳态以各源表值均值为基准求温度反馈' : ' · 稳态按各热源全程均值计算') : '');
  if (thermalGeometry(st)) {
    const hasTr = getTransientMomentIndices(res.data).length >= 2;
    const hotspots = boardHotspots(st);
    hsBody.innerHTML = hotspots.length
      ? hotspots
          .map(
            (hs) => `
          <tr class="hotspot-row" data-layer="${hs.layer - 1}" data-x="${hs.xMm}" data-y="${hs.yMm}" data-temp="${hs.tempC}" data-rise="${hs.riseK}" style="cursor:pointer;">
            <td class="mono">#${hs.rank}</td>
            <td class="mono">L${hs.layer}</td>
            <td class="mono">${hs.xMm.toFixed(3)}</td>
            <td class="mono">${hs.yMm.toFixed(3)}</td>
            <td class="mono" style="font-weight:700;color:var(--danger-text);">${hs.tempC.toFixed(2)}</td>
            <td class="mono">+${hs.riseK.toFixed(2)}</td>
            <td class="mono" style="font-size:11px;color:${hs.source === 'submodel' ? 'var(--info-text)' : 'var(--text-muted)'};">${hs.source === 'submodel' ? `子模型 ${hs.cellMm} mm` : `显示格 ${hs.cellMm} mm`}</td>
            <td><button type="button" class="btn btn-xs hs-curve-btn" data-layer="${hs.layer}" data-x="${hs.xMm}" data-y="${hs.yMm}" data-rank="${hs.rank}" ${hasTr ? '' : 'disabled'} title="生成该热点的瞬态温升曲线">+ 曲线</button></td>
          </tr>
        `
          )
          .join('')
      : '<tr><td colspan="8" style="color:var(--text-muted);">当前层无显著热点</td></tr>';

    hsBody.querySelectorAll('.hotspot-row').forEach((tr) => {
      tr.onclick = () => {
        const lIdx = Number(tr.dataset.layer);
        const xMm = Number(tr.dataset.x);
        const yMm = Number(tr.dataset.y);
        const tempC = Number(tr.dataset.temp);
        const riseK = Number(tr.dataset.rise);
        if (!thermalPoint(st, { layer: lIdx + 1, xMm, yMm })) return;
        store.updateView({
          activeLayer: lIdx,
          lastPick: { layer: lIdx + 1, xMm, yMm, tempC, riseK },
        });
        $('hoverBadge2D').textContent = `热点定位 · L${lIdx + 1} (${xMm.toFixed(3)}, ${yMm.toFixed(3)}) mm · T = ${tempC.toFixed(2)} °C (+${riseK.toFixed(2)} K)`;
        if ($('pickBadge3D')) {
          $('pickBadge3D').textContent = `热点定位 · L${lIdx + 1} (${xMm.toFixed(3)}, ${yMm.toFixed(3)}) mm · T = ${tempC.toFixed(2)} °C (+${riseK.toFixed(2)} K)`;
        }
        if (viewer3d && st.view.viewportTab === '3d') {
          viewer3d.focusPoint(lIdx, xMm, yMm);
        } else if (editor2d && st.view.viewportTab === '2d') {
          editor2d.focusOnPoint(xMm, yMm, 6, 6, { animate: true, overlay: { layer: lIdx + 1, x: xMm, y: yMm, w: 3, h: 3 } });
        }
        renderLayerStrip();
        renderAllViews();
      };
    });
    hsBody.querySelectorAll('.hs-curve-btn').forEach((btn) => {
      btn.onclick = (e) => {
        e.stopPropagation();
        const layer = Number(btn.dataset.layer);
        const xMm = Number(btn.dataset.x);
        const yMm = Number(btn.dataset.y);
        const rank = btn.dataset.rank;
        generatePickedPointCurve({ layer, xMm, yMm }, `热点#${rank}`);
      };
    });
  } else {
    hsBody.innerHTML = res.fieldData
      ? '<tr><td colspan="8">板几何已变化，请重新仿真后查看热点</td></tr>'
      : '<tr><td colspan="8" style="color:var(--text-muted);">仿真后自动列出 Top-5 热点</td></tr>';
  }

  if (res.data) {
    const amb = res.snapshotAmbient;
    const cIdx = Math.min((res.data.steady?.length || 1) - 1, st.view.caseIdx);
    const lastZ = steadyOnly(res) ? [] : res.data.z?.at(-1)?.[cIdx] ?? [];
    const steadyZ = res.data.steady?.[cIdx] || [];
    const rows = [];
    const appendReadings = (names, last, steady) => {
      const absolute = rise => Number.isFinite(rise) && Number.isFinite(amb) ? (amb + rise).toFixed(2) : '—';
      names.forEach((name, i) => {
        const delta = steady[i];
        rows.push([name, absolute(last[i]), absolute(delta),
          Number.isFinite(delta) ? (delta >= 0 ? '+' : '') + delta.toFixed(2) : '—']);
      });
    };
    appendReadings(res.snapshotProbes ?? [], lastZ, steadyZ);
    appendReadings(res.data.aux_names ?? [], steadyOnly(res) ? [] : res.data.aux?.at(-1)?.[cIdx] ?? [], res.data.aux_steady?.[cIdx] ?? []);
    prbBody.innerHTML = rows.length
      ? rows.map(row => '<tr>' + row.map(v => `<td class="mono">${escapeHtml(v)}</td>`).join('') + '</tr>').join('')
      : '<tr><td colspan="4" style="color:var(--text-muted);">未配置测温点与封装节点（可在 2D/3D 热图或左侧热点榜查看全板温度）</td></tr>';
  } else {
    prbBody.innerHTML = '<tr><td colspan="4" style="color:var(--text-muted);">待仿真</td></tr>';
  }

  // Tab 3: Multi-device Superposition Mix (only in linear 1W unit mode)
  const mixHost = $('mixHost');
  const probeTemps = mixProbeTemperatures(res, st.project);
  if (!res.data) {
    mixHost.innerHTML = '<p class="note-hint">在「单器件 1 W 矩阵」模式下完成仿真后，可免重算快速试算任意功率组合下的测点温升。</p>';
  } else if (!probeTemps) {
    mixHost.innerHTML = res.snapshotInputs?.mode === 'load' || res.data.electrical || res.data.nonlinearMode
      ? '<p class="note-hint">本次已按实际功率计算，测点温升已包含功耗。快速叠加已停用，修改功率后请重新仿真。</p>'
      : '<p class="note-hint">需要与当前热源和测点匹配的线性 1 W 矩阵，请先重新仿真。</p>';
  } else if (!st.project.probes.length) {
    mixHost.innerHTML = '<p class="note-hint">当前未配置测温点，添加测温点并重新仿真后可查看 1 W 线性叠加试算。</p>';
  } else {
    mixHost.innerHTML = `
      <div class="note-hint" style="margin-bottom:6px;">按本次 1 W 矩阵和当前功率试算。${res.stale ? '仅功率发生变化，温度云图仍为原计算结果。' : ''}</div>
      <div class="row-bar">
        ${probeTemps
          .map(
            (pt) =>
              `<div style="background:var(--bg-card-elev);border:1px solid var(--border-subtle);border-radius:4px;padding:4px 8px;" class="mono">${escapeHtml(pt.name)}: <strong>${pt.temp.toFixed(1)}°C</strong> (+${pt.rise.toFixed(1)}K)</div>`
          )
          .join('')}
      </div>
    `;
  }

  // Tab 4: Convergence & Boundary Heat Flux Log
  if (!res.data || res.stale) $('verifyHost').textContent = '请先按当前参数完成仿真。';
  const logHost = $('logHost');
  const archiveHtml = renderRunArchiveCard();
  if (!res.data) {
    logHost.innerHTML = archiveHtml + '<p class="note-hint">仿真后此处显示 Picard 迭代日志、各边界散热量分配与物理核查提示。</p>';
  } else {
    const flux = res.data.boundary_flux?.[st.view.momentIdx]?.[st.view.caseIdx] || null;
    const nl = res.data.nonlinear_log;
    const sourceNames = (res.data.ports || []).filter(port => port.role === 'source').map(port => port.name);
    const loadSummary = (loads) => loads.map((v, i) => {
      const name = sourceNames[i] ?? (i < st.project.sources.length ? st.project.sources[i][0] : '铜耗');
      return `${escapeHtml(name)} ${Number(Number(v).toPrecision(5))} W`;
    }).join(' · ');
    const tableEntries = Object.entries(nl?.table_feedback || {});
    const pulsePeaks = Object.entries(nl?.transient?.table_peaks || nl?.table_peaks || {});
    const referenceOk = nl?.steady_reference?.converged ?? nl?.converged;
    const lookupHtml = tableEntries.length ? `
      <div class="sub-box">
        <div class="sub-box-title">器件功耗查表 · ${res.data.runMode === 'steady' ? '稳态' : '持续稳态参考'}${referenceOk ? '' : '（未收敛）'}</div>
        <table class="mini-table" id="powerTableResult">
          <thead><tr><th>器件</th><th>反馈点</th><th>查表温度 (°C)</th><th>功耗 (W)</th><th>取值</th></tr></thead>
          <tbody>${tableEntries.map(([name, row]) => `<tr>
            <td>${escapeHtml(name)}</td><td>${row.node === 'Junction' ? '结温' : '焊盘'}</td>
            <td>${Number(row.temperature_C).toFixed(3)}</td><td>${Number(Number(row.power_W).toPrecision(6))}</td>
            <td>${row.clamped ? '<strong style="color:var(--warn-text)">表外取端点</strong>' : '表内'}</td>
          </tr>`).join('')}</tbody>
        </table>
        ${pulsePeaks.length ? `<div class="sub-box-title">瞬态峰值功耗 · 计算步采样</div>
          <table class="mini-table" id="powerTablePeaks">
            <thead><tr><th>器件</th><th>时刻 (s)</th><th>反馈温度 (°C)</th><th>功耗 (W)</th></tr></thead>
            <tbody>${pulsePeaks.map(([name,row]) => `<tr>
              <td>${escapeHtml(name)}</td><td>${Number(Number(row.sample_s).toPrecision(6))}</td>
              <td>${Number(row.temperature_C).toFixed(3)}${row.clamped ? '（表外）' : ''}</td>
              <td>${Number(Number(row.power_W).toPrecision(6))}</td></tr>`).join('')}</tbody>
          </table>` : ''}
        ${nl.transient_end_powers_W ? `<div class="note-hint">最后时间步平均功耗 · ${loadSummary(nl.transient_end_powers_W)}</div>` : ''}
      </div>` : '';
    const p3 = res.data.independent_thermal;
    const schedule = p3?.schedule;
    const watts = p3PowerFrame(schedule,st.view.momentIdx);
    const step = watts?.step;
    const fmt = v => Number.isFinite(v) ? Number(v.toPrecision(6)) : '—';
    const feedback = p3FeedbackLines(res,st.view.momentIdx);
    const feedbackHtml = feedback.length ? `<div id="p3FeedbackResult" class="sub-box" style="overflow-wrap:anywhere">
      <div class="sub-box-title">P3 · 非线性温度反馈 · ${st.view.momentIdx ? '步末' : '稳态'}${res.stale ? ' · 结果已过期' : ''}</div>
      ${feedback.map(line => `<div class="mono">${escapeHtml(line)}</div>`).join('')}
    </div>` : '';
    const feedbackEnergy = feedback.length && schedule ? `<div class="sub-box">
      <div>器件时序表原始积分 ${fmt(schedule.reference_total_J)} J · 温度反馈后全程输入 ${fmt(schedule.total_J)} J</div>
      ${step ? `<div>步末 ${fmt(step.t_s)} s · 累计输入 ${fmt(step.input_J)} J · 储热 ${fmt(step.stored_J)} J · 累计散热 ${fmt(step.rejected_J)} J</div>` : ''}
    </div>` : '';
    const p3Schedule = !feedback.length && watts?.values ? `<div id="p3ScheduleResult" class="sub-box">
      <div class="sub-box-title">P3 · ${step ? '本步结束前的施加功率' : '平均功率稳态参考'}${res.stale ? ' · 结果已过期' : ''}</div>
      <div>从环境温度启动，左端功率保持至下一节点。全程输入 ${fmt(schedule.total_J)} J，稳态按各热源全程均值计算。</div>
      ${step ? `<div>步末 ${fmt(step.t_s)} s · 步长 ${fmt(step.dt_s)} s · 累计输入 ${fmt(step.input_J)} J · 储热 ${fmt(step.stored_J)} J · 累计散热 ${fmt(step.rejected_J)} J</div>` : ''}
      ${schedule.names.map((name,i) => `<div class="mono">${escapeHtml(name)} · ${watts.label} ${fmt(watts.values[i])} W · 全程 ${fmt(schedule.energy_J?.[i])} J</div>`).join('')}
    </div>` : '';
    const frame = p3?.boundary_frames?.[st.view.momentIdx];
    const p3Flux = frame ? `<div class="sub-box">
      <div class="sub-box-title">P3 · 当前帧热流（离开板面为正）</div>
      <div class="mono">系统向环境散热 ${Number(frame.ambient_W).toPrecision(4)} W</div>
      ${p3.contacts.map((c,i) => `<div class="mono">L${Number(c.layer)} · 接触 ${i+1} · ${Number(c.area_mm2).toPrecision(4)} mm² · ${Number(c.conductance_W_K).toPrecision(4)} W/K · ${Number(frame.contact_W[i]).toPrecision(4)} W</div>`).join('')}
      <div class="note-hint">接触热流在板面统计，不能再加到环境散热中。${p3.deduct_tim_occlusion?'已扣除':'未扣除'}接触区对流面积。</div>
    </div>` : '';
    const fluxHtml = flux
      ? `
        <div class="sub-box">
          <div class="sub-box-title">板面散热估算（${res.data.ecu ? '对流至腔内空气，辐射至内壁，接触热流取板侧' : '子模型模式取粗板'}）</div>
          <div class="mono" style="font-size:11.5px;line-height:1.7;">
            顶面散热 Q_top: <strong>${flux.top_W.toFixed(3)} W</strong> (T_mean=${flux.T_top_mean_C}°C)<br>
            底面散热 Q_bot: <strong>${flux.bottom_W.toFixed(3)} W</strong> (T_mean=${flux.T_bot_mean_C}°C)<br>
            侧边散热 Q_side: <strong>${flux.side_W.toFixed(3)} W</strong><br>
            导热垫/散热片 Q_hs: <strong>${flux.heatsink_W.toFixed(3)} W</strong>
          </div>
        </div>
      `
      : '';
    function transientRow(label, log) {
      if (!log) return '';
      const clock = autoTimeStepLabel(log);
      const distribution = picardStepLabel(log);
      return `<div class="mono" style="font-size:11.5px;line-height:1.7;">
        ${label}瞬态 Picard · ${log.steps} 个内部步 · 共 ${log.iterations} 轮 · 单步最多 ${log.max_iterations} 轮<br>
        ${distribution ? `已接受步 · ${escapeHtml(distribution)}<br>` : ''}
        ${clock ? `自动时间步 · ${escapeHtml(clock)}<br>` : ''}
        最大末轮 ΔT ${log.max_dT_K.toPrecision(4)} K · ΔP ${log.max_dP_pct.toPrecision(4)}% · 收支误差 ${log.max_balance_W.toExponential(2)} W<br>
        峰值 ${log.peak_C.toFixed(2)} °C（${log.peak_time_s.toPrecision(5)} s）· 二分重试 ${log.subdivisions} 次 · 矩阵分解 ${log.factorizations} 次
      </div>`;
    }
    const decision = solvedVerdict(res);
    const topVerdict = decision.label;
    const topStopKey = res.data.stop_reason ?? res.data.submodel?.stop_reason ?? 'completed';
    const topStopTxt = STOP_REASON_LABELS[topStopKey] || topStopKey;
    const topMargin = decision.marginK;
    const topMem = formatPeakMemory(res.data.submodel?.perf || res.data.perf);
    const hasTj = Boolean(res.data.has_cauer_tj ?? (res.data.aux_names || []).some((nm) => nm.startsWith('Tj_')));
    const nlHtml =
      nl && nl.enabled
        ? `
        <div class="sub-box">
          <div class="sub-box-title">电热求解状态 (${escapeHtml(nl.status)}) · 结论：${escapeHtml(topVerdict)}</div>
          <div class="mono" style="font-size:11.5px;line-height:1.7;">
            限值 ${decision.tLimitC}°C · 裕量 ${topMargin != null ? `${topMargin >= 0 ? '+' : ''}${Number(topMargin).toFixed(2)} K` : '—'} · 停止原因：${escapeHtml(topStopTxt)} · ${hasTj ? '含器件结温' : '无结温结论'}<br>
            内存统计：${escapeHtml(topMem.summary)}<br>
            稳态 Picard · ${res.data.submodel ? '粗板与局部各项最大值 · ' : ''}轮次 ${nl.iterations} · 末轮 ΔT=${nl.max_dT_K.toPrecision(4)} K · ΔP=${nl.rel_dP_pct.toPrecision(4)}% · 稳态收支误差=${nl.balance_pct.toPrecision(4)}%<br>
            ${res.data.submodel ? '粗板' : '整板'}稳态换热 · h_top=${nl.eff_h?.h_top_eff?.toFixed(2) ?? '—'}, h_bot=${nl.eff_h?.h_bot_eff?.toFixed(2) ?? '—'} W/(m²·K)<br>
            稳态功耗 · ${loadSummary(nl.final_powers_W || [])}
          </div>
          ${lookupHtml}
          ${transientRow('整板', nl.transient)}
          <div class="note-hint">${(res.data.notes || []).map(escapeHtml).join('<br>')}</div>
        </div>
      `
        : `<div class="sub-box"><div class="sub-box-title">求解器记录 · 结论：${escapeHtml(topVerdict)}</div><div class="mono" style="font-size:11.5px;line-height:1.7;">限值 ${decision.tLimitC}°C · 裕量 ${topMargin != null ? `${topMargin >= 0 ? '+' : ''}${Number(topMargin).toFixed(2)} K` : '—'} · 停止原因：${escapeHtml(topStopTxt)} · ${hasTj ? '含器件结温' : '无结温结论'}<br>内存统计：${escapeHtml(topMem.summary)}</div><div class="note-hint">${(res.data.notes || []).map(escapeHtml).join('<br>') || '无附加记录。'}</div></div>`;
    const sub = res.data.submodel;
    let subHtml = '';
    if (sub) {
      const windows = res.data.submodel_windows || [sub];
      const qualityRows = windows.filter((item) => item.quality).map((item, i) => {
        const q = item.quality;
        const mesh = formatSubmodelMesh(item.perf);
        const flux = formatSubmodelFlux(q);
        return `<li>窗口 ${i + 1} · ${escapeHtml(item.sources.join('、'))} ·
          ${q.rating === 'pass' ? '一致性检查通过' : '需复核'} · 最大接缝温差
          ${q.seam_max_K.toFixed(3)} K · 最大净热流差 ${q.max_cut_delta_W.toPrecision(4)} W
          ${flux ? `<br>截断热流差占稳态功率　${escapeHtml(flux)}` : ''}
          ${mesh ? `<br>${escapeHtml(mesh)}` : ''}</li>`;
      }).join('');
      const win = sub.window || {};
      const msh = sub.mesh || {};
      const perf = sub.perf || {};
      const cuts = [sub.q_cut_steady];
      if (res.data.moment_labels.length === 3) cuts.push(sub.q_cut_heat_end);
      cuts.push(sub.q_cut_end);
      const qc = cuts[st.view.momentIdx];
      const sideRows = [
        ['left', '左边 (Left)'],
        ['right', '右边 (Right)'],
        ['bottom', '下边 (Bottom)'],
        ['top', '上边 (Top)'],
      ]
        .map(([k, lbl]) => {
          const isCut = Boolean(win.cut_edges?.[k]);
          const locV = Number(qc?.local_sides?.[k] ?? 0);
          const glbV = Number(qc?.global_sides?.[k] ?? 0);
          const difV = Number(qc?.sides_diff_W?.[k] ?? 0);
          return `<tr>
            <td>${lbl} ${isCut ? '<span style="color:var(--accent-elec);">[截断边]</span>' : '<span style="color:var(--text-muted);">[实边]</span>'}</td>
            <td class="mono">${locV.toFixed(4)}</td>
            <td class="mono">${glbV.toFixed(4)}</td>
            <td class="mono">${difV >= 0 ? '+' : ''}${difV.toFixed(4)}</td>
          </tr>`;
        })
        .join('');
      const cuLoc = Number(qc?.local_by_medium?.copper_W ?? 0);
      const cuGlb = Number(qc?.global_by_medium?.copper_W ?? 0);
      const cuDif = Number(qc?.medium_diff_W?.copper_W ?? 0);
      const diLoc = Number(qc?.local_by_medium?.dielectric_W ?? 0);
      const diGlb = Number(qc?.global_by_medium?.dielectric_W ?? 0);
      const diDif = Number(qc?.medium_diff_W?.dielectric_W ?? 0);
      const seamWarn =
        Number(sub.copper_seam_max_jump || 0) > 0.55
          ? `<div class="closure-bar warn" style="margin-top:6px;">截断边存在明显铜皮覆盖率跳变（Δfill = ${(Number(sub.copper_seam_max_jump) * 100).toFixed(0)}%），建议加大外扩距离以降低插值偏差。</div>`
          : '';
      const picardRows = [['全局', sub.global_picard], ['局部', sub.local_picard]]
        .filter(([, log]) => log)
        .map(([label, log]) => `${label}稳态 Picard · ${log.converged ? '达标' : '未达容差'} · ${log.iterations} 轮 · ΔT ${log.max_dT_K.toPrecision(4)} K · ΔP ${log.rel_dP_pct.toPrecision(4)}% · 收支差额 ${log.balance_error_W.toExponential(3)} W<br>`)
        .join('');
      const energyRows = [sub.energy?.steady, sub.energy?.worst_step].filter(Boolean).map((row) => {
        const label = row.t_s == null ? '稳态' : `瞬态最大绝对误差所在步（止于 ${row.t_s.toPrecision(5)} s）`;
        return `${label} · 输入 ${row.input_W.toPrecision(4)} · 环境 ${row.ambient_W.toPrecision(4)} · 截断面 ${row.cut_W.toPrecision(4)} · 共享节点 ${row.shared_W.toPrecision(4)} · 储热 ${row.storage_W.toPrecision(4)} · 差额 ${row.error_W.toExponential(3)} W<br>`;
      }).join('');
      const outer = sub.outer_feedback || {};
      const outerTxt = outer.enabled
        ? `双向功耗反馈：${escapeHtml(outer.status)}（外层 ${outer.iterations} 轮）`
        : '外层功耗反馈未启用';
      const nCut =
        win.n_cut_edges != null
          ? Number(win.n_cut_edges)
          : ['left', 'right', 'bottom', 'top'].filter((k) => Boolean(win.cut_edges?.[k])).length;
      const boardArea = Math.max(
        1e-6,
        Number(res.data.w || st.project.w || 100) * Number(res.data.h || st.project.h || 72)
      );
      const winArea = Math.max(
        0,
        (Number(win.x_I_max ?? 0) - Number(win.x_I_min ?? 0)) *
          (Number(win.y_I_max ?? 0) - Number(win.y_I_min ?? 0))
      );
      const areaRatio = win.area_ratio != null ? Number(win.area_ratio) : Math.min(1, winArea / boardArea);
      const memInfo = formatPeakMemory(perf);
      const solverSummary = formatSubmodelSolver(perf);
      const trials = sub.margin_trials || [];
      const stratMap = { adaptive: '自适应扩边', fixed: '固定窗口', full_board: '整板细网格' };
      const stratLabel = stratMap[sub.window_strategy] || sub.window_strategy || '固定窗口';
      const subStopTxt = STOP_REASON_LABELS[sub.stop_reason] || sub.stop_reason || 'completed';
      const trialTableHtml = trials.length
        ? `<div style="margin-top:6px;overflow-x:auto;">
            <table class="mini-table" style="font-size:11px;">
              <thead>
                <tr><th>轮次</th><th>外扩 (mm)</th><th>粗网格边界</th><th>接缝 ΔT (K)</th><th>截断热流差占稳态功率</th><th>质量状态</th><th>备注</th></tr>
              </thead>
              <tbody>
                ${trials.map((tr, ti) => {
                  const q0 = (tr.quality || [])[0];
                  const bTxt = (tr.bounds || []).map((b) => `[${b.join(',')}]`).join(' ');
                  const rTxt = tr.skipped ? '跳过重复' : (q0?.rating === 'pass' ? '通过' : '需复核');
                  const noteTxt = tr.skipped
                    ? (STOP_REASON_LABELS[tr.reason] || tr.reason || '边界未变')
                    : ((q0?.reasons || []).join(', ') || '—');
                  return `<tr>
                    <td class="mono">${tr.round ?? ti + 1}</td>
                    <td class="mono">${Number(tr.margin_mm ?? 0).toFixed(1)}</td>
                    <td class="mono">${escapeHtml(bTxt || '—')}</td>
                    <td class="mono">${q0?.seam_max_K != null ? Number(q0.seam_max_K).toFixed(3) : '—'}</td>
                    <td class="mono">${escapeHtml(formatSubmodelFlux(q0) || '—')}</td>
                    <td>${escapeHtml(rTxt)}</td>
                    <td>${escapeHtml(noteTxt)}</td>
                  </tr>`;
                }).join('')}
              </tbody>
            </table>
          </div>`
        : '';
      subHtml = `
        <div class="sub-box" style="grid-column:1 / -1;">
          <div class="sub-box-title">
            <span>Adaptive Thermal Submodeling 工程诊断（${escapeHtml(stratLabel)} · ${escapeHtml(subStopTxt)}）</span>
            <span class="mono" style="color:var(--info-text);">${escapeHtml(sub.coupling_mode || '')}</span>
          </div>
          <div class="mono" style="font-size:11px;line-height:1.65;color:var(--text-primary);">
            ${qualityRows ? `<ul>${qualityRows}</ul>` : ''}
            ${picardRows}
            ${sub.local_eff_h ? `局部稳态换热 · h_top=${sub.local_eff_h.h_top_eff.toFixed(2)} · h_bot=${sub.local_eff_h.h_bot_eff.toFixed(2)} W/(m²·K)<br>` : ''}
            ${transientRow('全局', sub.global_transient)}
            ${transientRow('局部', sub.local_transient)}
            <strong>局部能量收支（W，向外为正，含全部跨界连接）</strong><br>
            ${energyRows}
            <strong>耦合口径</strong>：${escapeHtml(sub.coupling_mode || '')} · <strong>外壳边界</strong>：${escapeHtml(sub.shell_boundary_note || '')}<br>
            <strong>子模型窗口</strong>：X [${Number(win.x_I_min ?? 0).toFixed(1)}, ${Number(win.x_I_max ?? 0).toFixed(1)}] × Y [${Number(win.y_I_min ?? 0).toFixed(1)}, ${Number(win.y_I_max ?? 0).toFixed(1)}] mm（面积占比 ${(areaRatio * 100).toFixed(1)}% · 截断边 ${nCut}/4）<br>
            <strong>细网格与性能</strong>：${['native', 'smart'].includes(perf.mesh?.mode) ? '局部均匀参考网格' : '局部网格'} ${escapeHtml(msh.local_nx)}×${escapeHtml(msh.local_ny)} (${escapeHtml(msh.local_cells)} 单元 · ${escapeHtml(msh.dx_f_mm)}×${escapeHtml(msh.dy_f_mm)} mm · 过孔 ${escapeHtml(msh.vias_in_submodel ?? 0)}) · 耗时 ${escapeHtml(perf.elapsed_ms ?? '—')} ms · ${escapeHtml(memInfo.summary)} · 边界历史 ${escapeHtml(perf.boundary_history_kb ?? '—')} KB<br>
            ${solverSummary ? `<strong>本次计算</strong>　${escapeHtml(solverSummary)}<br>` : ''}
            <strong>窗口策略与终止</strong>：${escapeHtml(stratLabel)} · 试算 ${trials.length || 1} 轮 · 终止原因：${escapeHtml(subStopTxt)}<br>
            ${outerTxt}
            ${outer.history?.length ? ` · 末轮稳态 ΔP ${outer.history.at(-1).steady_dP_pct.toPrecision(4)}% · 瞬态 ΔP ${outer.history.at(-1).transient_dP_pct.toPrecision(4)}%` : ''}
          </div>
          ${trialTableHtml}
          ${
            qc
              ? `
          <div style="margin-top:6px;overflow-x:auto;">
            <table class="mini-table" style="font-size:11px;">
              <thead>
                <tr><th>横向面导热 Q_cut 校核 (W)</th><th>局部细网格</th><th>全局粗网格</th><th>差值 (Local − Global)</th></tr>
              </thead>
              <tbody>
                ${sideRows}
                <tr style="background:var(--bg-card-elev);">
                  <td>铜层导热分项 (Copper)</td>
                  <td class="mono">${cuLoc.toFixed(4)}</td>
                  <td class="mono">${cuGlb.toFixed(4)}</td>
                  <td class="mono">${cuDif >= 0 ? '+' : ''}${cuDif.toFixed(4)}</td>
                </tr>
                <tr style="background:var(--bg-card-elev);">
                  <td>介质导热分项 (Dielectric)</td>
                  <td class="mono">${diLoc.toFixed(4)}</td>
                  <td class="mono">${diGlb.toFixed(4)}</td>
                  <td class="mono">${diDif >= 0 ? '+' : ''}${diDif.toFixed(4)}</td>
                </tr>
                <tr style="font-weight:700;background:var(--info-bg);color:var(--info-text);">
                  <td>净总截断热流 (净差 ${qc.net_rel_pct}% · Σ|单边差| ${qc.sum_abs_side_rel_pct}%)</td>
                  <td class="mono">${Number(qc.local_total_W ?? 0).toFixed(4)}</td>
                  <td class="mono">${Number(qc.global_total_W ?? 0).toFixed(4)}</td>
                  <td class="mono">${Number(qc.net_diff_W ?? 0) >= 0 ? '+' : ''}${Number(qc.net_diff_W ?? 0).toFixed(4)}</td>
                </tr>
              </tbody>
            </table>
          </div>`
              : ''
          }
          ${seamWarn}
        </div>
      `;
    }
    const romLines = thermalRomDiagnostics(res.data.thermal_rom);
    const romHtml = romLines.length ? `<div class="sub-box">
      <div class="sub-box-title">${res.data.thermal_rom.kind === 'coupled' ? '电热耦合降阶模型' : '线性热降阶模型'} · ${escapeHtml(romLines[0])}</div>
      <div class="mono">${romLines.slice(1).map(escapeHtml).join('<br>')}</div>
    </div>` : '';
    const reuse = thermalReuseReport(res.data);
    const reuseHtml = reuse ? `<div id="thermalReuseLog" class="sub-box sp-archive-box">
      <div class="sub-box-title">上次热求解 · 跨次缓存${res.stale ? ' · 结果已过期' : ''}</div>
      <div>${escapeHtml(reuse.summary)}${reuse.detail ? ' · ' + escapeHtml(reuse.detail) : ''}</div>
      <div class="mono">${escapeHtml(reuse.times)}</div>
      <div class="note-hint">${escapeHtml(reuse.kept)}切层或浏览历史结果不会触发求解。</div>
    </div>` : '';
    logHost.innerHTML = feedbackHtml + feedbackEnergy + reuseHtml + p3Schedule + archiveHtml + romHtml + ecuResults(res) + subHtml + p3Flux + fluxHtml + nlHtml;
  }

  // Tab: Electrical, Vias Top-10, Ampacity & Precise Exceedance Event Locator
  renderElectricalResults();
}

let viaSource = null;
let viaHits = [];
let viaHistoryProject = null;
let viaStepSelection = null;

function refreshViaList() {
  const rows = filterVias(viaSource, $('viaSearch').value);
  const list = $('viaList');
  const selected = store.state.electricalRuntime.highlightViaIndex;
  list.replaceChildren(...rows.map(v => new Option(
    `#${v.via_index} · ${v.network_name ? v.network_name + " · " : ""}${v.x_mm.toFixed(4)}, ${v.y_mm.toFixed(4)} mm`, v.via_index
  )));
  if (rows.some(v => v.via_index === selected) && !$('viaSearch').value) list.value = String(selected);
  $('viaCount').textContent = rows.length ? `${rows.length} / ${viaSource.length} 孔` : '无匹配孔号';
  $('viaLocate').disabled = !rows.length;
}

function renderViaInspector() {
  const st = store.state;
  const rt = st.electricalRuntime;
  const rows = rt.data?.vias;
  const hidden = !rows?.length || rt.stale || (rt.action === 'coupled' && st.result.stale);
  $('viaInspector').hidden = hidden;
  if (hidden) {
    viaSource = null;
    viaStepSelection = null;
    $('viaDetail').replaceChildren();
    return;
  }
  if (viaSource !== rows) {
    viaSource = rows;
    viaHits = [];
    viaStepSelection = null;
    $('viaSearch').value = '';
    refreshViaList();
  }
  const selected = rows.find(v => v.via_index === rt.highlightViaIndex);
  if (viaStepSelection && (viaStepSelection.via !== selected || viaStepSelection.moment !== st.view.momentIdx)) {
    viaStepSelection = null;
  }
  const nearby = $('viaNearby');
  nearby.hidden = !selected || viaHits.length < 2 || !viaHits.includes(selected);
  if (!nearby.hidden) {
    nearby.innerHTML = '邻近孔 ' + viaHits.map(v =>
      `<button type="button" class="btn" data-nearby="${Number(v.via_index)}" aria-pressed="${v === selected}">#${Number(v.via_index)}</button>`
    ).join('');
  }
  const detail = $('viaDetail');
  const explicitStep = viaStepSelection?.index;
  detail.innerHTML = selected ? sectionHTML(st, selected, explicitStep) : '';
  if (selected?.network_name) detail.querySelector('strong')?.prepend(selected.network_name + ' · ');
  if (selected) drawViaHistory(detail.querySelector('.via-history-chart'), st, selected, explicitStep);
}

function inspectVia(id, candidates = []) {
  const rt = store.state.electricalRuntime;
  const via = rt.data?.vias?.find(v => v.via_index === id);
  if (rt.stale || !via) return;
  viaHits = candidates;
  rt.highlightDiagnosticId = null;
  rt.highlightViaIndex = id;
  store.updateView({ lastPick: null });
  if (store.state.view.viewportTab !== '2d') $('tabView2D').click();
  document.querySelector('.tab-btn[data-rtab="electrical"]').click();
  if ($('viaSearch').value) {
    $('viaSearch').value = '';
    refreshViaList();
  }
  $('viaList').value = String(id);
  $('rpanel-electrical').parentElement.scrollTop = 0;
  $('hoverBadge2D').textContent = `过孔 #${id} · (${via.x_mm.toFixed(5)}, ${via.y_mm.toFixed(5)}) mm · 截面见电热与过孔`;
  editor2d.focusOnPoint(via.x_mm, via.y_mm, 4, 4, { minZoom: 20 });
  updatePickCurveButtons();
}

function bindViaInspector() {
  const locate = () => {
    if ($('viaList').value !== '') inspectVia(Number($('viaList').value));
  };
  $('viaSearch').oninput = refreshViaList;
  $('viaSearch').onkeydown = event => {
    if (event.key === 'Enter') locate();
  };
  $('viaList').onchange = locate;
  $('viaLocate').onclick = locate;
  const currentVia = () => viaSource?.find(v => v.via_index === store.state.electricalRuntime.highlightViaIndex);
  const selectStep = (index, focusSelector) => {
    const st = store.state;
    const via = currentVia();
    if (!via || !Number.isInteger(index)) return;
    const step = viaHistory(st, via)[index];
    if (!step) return;
    stopTimelinePlayback();
    const moment = viaHistoryMoment(st, step.time_s);
    viaStepSelection = moment < 0 ? { via, index, moment: st.view.momentIdx } : null;
    if (moment >= 0 && moment !== st.view.momentIdx) setActiveMoment(moment);
    else renderViaInspector();
    if (focusSelector) $('viaDetail').querySelector(focusSelector)?.focus({ preventScroll: true });
  };
  $('viaDetail').onchange = event => {
    if (event.target.matches('[data-via-step-number]') && event.target.value && event.target.validity.valid) {
      selectStep(Number(event.target.value) - 1);
    }
  };
  $('viaDetail').onkeydown = event => {
    if (event.key === 'Enter' && event.target.matches('[data-via-step-number]') && event.target.value && event.target.validity.valid) {
      event.preventDefault();
      selectStep(Number(event.target.value) - 1, '[data-via-step-number]');
    }
  };
  $('viaInspector').onclick = event => {
    if (event.target.matches('.via-history-chart')) {
      const via = currentVia();
      if (via) selectStep(pickViaChartStep(event.target, viaHistory(store.state, via), event.clientX));
      return;
    }
    const button = event.target.closest('button');
    if (!button) return;
    const d = button.dataset;
    if (d.viaRecord != null) {
      try {
        const input = $('viaHistoryIds');
        input.value = parseViaHistoryIndices(`${input.value} ${d.viaRecord}`).join(', ');
        syncSolverRecommendation();
        showToast(`下次脉冲电热求解记录过孔 #${d.viaRecord}`);
      } catch (err) {
        showToast(err.message, 5000);
      }
    }
    if (d.viaStep != null) selectStep(Number(d.viaStep), `[data-via-step-number]`);
    if (d.viaFollow != null) {
      viaStepSelection = null;
      renderViaInspector();
    }
    if (d.nearby != null) inspectVia(Number(d.nearby), viaHits);
    if (d.viaFocus != null) inspectVia(store.state.electricalRuntime.highlightViaIndex, viaHits);
    if (d.viaTime != null) {
      stopTimelinePlayback();
      viaStepSelection = null;
      setActiveMoment(Number(d.viaTime));
    }
    if (d.viaLayer != null) {
      if (store.state.view.viewportTab !== '2d') $('tabView2D').click();
      $('layerStrip').querySelector(`[data-layer="${d.viaLayer}"]`)?.click();
      $('viaDetail').querySelector('[aria-pressed="true"]')?.focus({ preventScroll: true });
    }
  };
}

function renderElectricalResults() {
  renderViaInspector();
  const host = $('electricalResultHost');
  if (!host) return;
  const st = store.state;
  const rt = st.electricalRuntime;
  const el = rt.data;
  renderStageArchive($('elStageArchive'), rt.action === 'coupled' && !rt.stale && !st.result.stale
    ? st.result.data?.stage_archive : null);

  if (!el) {
    host.innerHTML =
      '<div class="note-hint">在左侧「电热分析」里选网，设置入口 IN 和出口 OUT 后即可进行冷态直流、电热耦合或载流反推。</div>';
    return;
  }

  if (rt.stale) {
    host.innerHTML = '<div class="note-hint">工程已修改，过孔和电气结果已过期。请重新求解。</div>';
    return;
  }

  const actionLabels = {
    dc: '冷态直流 (DC)',
    coupled: '电热耦合 (Coupled)',
    ampacity: '载流能力反推 (Ampacity)',
    pick: '选网高亮',
  };
  const nets = el.networks || [];
  const selectedNet = nets[st.view.networkIndex] || el;
  const portsArr = Array.isArray(el.ports) ? el.ports : [];
  const cell = v => Number.isFinite(v) ? v.toFixed(4) : '—';
  const networksHtml = nets.length ? `
    <div><strong>各路结果</strong> · 点击网络名称查看本路端口和诊断
    ${nets.some(n => n.current_profile?.length) ? `<div>下表及电气云图取加热结束前（${cell(el.sample_s)} s）的瞬时值，关断网络电流为零。全程最大压降 ${cell(el.max_drop_mV)} mV。持续稳态参考按各路 0 秒时的电流计算。</div>` : ''}
    <div class="mini-table-wrap"><table class="mini-table">
      <thead><tr><th>网络</th><th>电流 A</th><th>铜损 W</th><th>回路压降 mV</th><th>最大压降 mV</th><th>回路电阻 mΩ</th></tr></thead>
      <tbody>${nets.map((n,i) => `<tr>
        <td><button type="button" class="btn btn-xs" data-net-index="${i}" aria-pressed="${n === selectedNet}">${escapeHtml(n.name)}</button></td>
        <td>${cell(n.current_A)}</td><td>${cell(n.copper_W)}</td><td>${cell(n.drop_mV)}</td>
        <td>${cell(n.max_drop_mV)}</td><td>${cell(n.effective_mOhm)}</td>
      </tr>`).join('')}</tbody>
    </table></div></div>` : el.current_profile?.length
      ? `<div class="note-hint">${escapeHtml(el.name || '网络 1')} · 标称 ${cell(el.rated_A)} A。端口、铜损、过孔和电气云图取加热结束前（${cell(el.sample_s)} s）的瞬时值，此时 ${cell(el.current_A)} A。末段关断时可为零。最大压降按全程统计。</div>`
      : '';
  const prefix = nets.length ? escapeHtml(selectedNet.name) + ' · ' : '';
  const inCurrentA = portsArr[0]?.current_A != null ? Math.abs(Number(portsArr[0].current_A)) : null;
  const portDrops = portsArr.map(p => p.drop_mV).filter(Number.isFinite);
  const maxDropMv = el.max_drop_mV ?? el.drop_mV ?? (portDrops.length ? Math.max(...portDrops.map(Math.abs)) : null);
  const peakJ = rt.decodedMaps?.J_A_mm2?.max ?? null;
  const sortedVias = (Array.isArray(el.vias) ? el.vias : [])
    .slice()
    .sort((a, b) => Number(b.peak_A || 0) - Number(a.peak_A || 0));
  const { current: peakViaCurrent, density: peakViaDensity } = viaPeaks(sortedVias);
  const slots = platedSlotTable(el);
  const peakVia = peakViaCurrent || el.via_top10?.[0];
  const transient = rt.action === 'coupled' && !st.result.stale ? st.result.data?.nonlinear_log?.transient : null;
  const actualBackend = mixedRoute(el) || actualTransientBackend(el, transient);
  const clock = autoTimeStepLabel(transient);
  const sourceEdge = sourceEdgeResultLabel(el.adaptive_mesh?.source_edge_detail);
  const sourcePatch = sourcePatchResultLabel(el.adaptive_mesh?.source_patch_detail);
  const coarsen = netCoarsenResultLabel(el.adaptive_mesh?.net_coarsen);
  const highLoss = highLossResultLabel(el.adaptive_mesh?.protect_high_loss);
  const heatMesh = rt.action === 'coupled' ? solvedMesh({ ...st.result.data, electrical: el }) : null;
  const heatMeshDetail = [
    Number.isFinite(el.thermal_cell_mm) ? `参考 ${el.thermal_cell_mm} mm` : '',
    Number.isFinite(el.thermal_nodes) ? `${el.thermal_nodes.toLocaleString()} 节点` : '',
    Number.isFinite(el.adaptive_mesh?.dof_ratio) ? `自由度 ${(100 * el.adaptive_mesh.dof_ratio).toFixed(1)}%` : '',
    el.adaptive_mesh?.reason === 'dense_refinement' ? '密集加密回退' : '',
  ];

  const cards = [
    { label: '分析模式', val: actionLabels[rt.action] || rt.action || '电热' },
    heatMesh ? { label: '实际热网格', val: [heatMesh.meshLabel, ...heatMeshDetail].filter(Boolean).join(' · ') } : null,
    actualBackend ? { label: mixedRoute(el) ? '混合网格 · 实际后端' : '瞬态热求解 · 实际后端', val: actualBackend } : null,
    clock ? { label: '自动时间步', val: clock } : null,
    inCurrentA != null ? { label: '注入总电流', val: `${inCurrentA.toFixed(2)} A` } : null,
    el.copper_W != null ? { label: slots ? '铜皮、过孔及槽孔总损耗' : '铜皮+过孔总损耗', val: `${Number(el.copper_W).toFixed(3)} W` } : null,
    el.effective_mOhm != null ? { label: '等效回路电阻 R_eq', val: `${Number(el.effective_mOhm).toFixed(3)} mΩ` } : null,
    maxDropMv != null ? { label: '相对入口最大压降', val: `${Number(maxDropMv).toFixed(2)} mV` } : null,
    peakJ != null ? { label: '峰值电流密度 J', val: `${Number(peakJ).toFixed(2)} A/mm²` } : null,
    Number.isFinite(peakVia?.peak_A) ? { label: '最大单孔电流',
      val: `#${peakVia.via_index} · ${peakVia.peak_A.toFixed(2)} A` } : null,
    peakViaDensity ? { label: '最大单孔孔壁电流密度',
      val: `#${peakViaDensity.via_index} · ${peakViaDensity.peak_A_mm2.toFixed(1)} A/mm²` } : null,
    !heatMesh && el.thermal_mesh
      ? {
          label: `热网格 · ${meshLabels[el.performance?.requested_mode] || '实际'}`,
          val: el.thermal_mesh === 'mixed' ? `整板混合 · ${el.thermal_nodes} 节点 · 基准 ${el.thermal_cell_mm} mm` : el.thermal_mesh === 'quadtree'
            ? `四叉树 · 参考 ${el.thermal_cell_mm} mm · 自由度 ${(100 * el.adaptive_mesh.dof_ratio).toFixed(1)}%`
            : `${el.thermal_mesh === 'full_fine' ? '整板规则细网格' : '整板规则网格'} · ${el.thermal_cell_mm} mm${el.adaptive_mesh?.reason === 'dense_refinement' ? '（密集加密回退）' : ''}`,
        }
      : null,
    highLoss ? { label: '高铜耗保护', val: highLoss } : null,
    el.adaptive_mesh?.load_focus ? { label: '工况分区', val: el.adaptive_mesh.load_focus.active
      ? (el.adaptive_mesh.load_focus.method === 'balanced_siblings'
        ? `已合并远处均匀格 · 平面叶格 ${el.adaptive_mesh.load_focus.before_leaves.toLocaleString()} → ${el.adaptive_mesh.load_focus.after_leaves.toLocaleString()}`
        : `已启用 · ${el.performance.thermal_nodes.toLocaleString()} 个板内节点`)
      : (el.adaptive_mesh.load_focus.reason || '沿用原网格') } : null,
    el.adaptive_mesh?.load_focus?.active && loadRankingLabel(el.adaptive_mesh.load_focus)
      ? { label: '铜耗分区', val: loadRankingLabel(el.adaptive_mesh.load_focus) } : null,
    sourceEdge ? { label: '热源铜边', val: sourceEdge } : null,
    sourcePatch ? { label: '热源局部重采样', val: sourcePatch } : null,
    coarsen ? { label: '远处铜边网格', val: coarsen } : null,
    el.thermal_mesh === 'quadtree' && !actualBackend.startsWith('GPU · ')
      ? { label: '自适应线性求解', val: adaptiveResultSolver(el, transient) }
      : null,
    el.peak_C != null
      ? {
          label: '电热峰值温度 / 裕量',
          val: `${Number(el.peak_C).toFixed(2)} °C${el.margin_K != null ? ` (${Number(el.margin_K) >= 0 ? '+' : ''}${Number(el.margin_K).toFixed(1)} K)` : ''}`,
        }
      : null,
    el.substeps_accepted != null ? { label: '有效瞬态子步', val: `${el.substeps_accepted} 步` } : null,
  ].filter(Boolean);

  const cardsHtml = `<div class="el-summary-grid">${cards
    .map(
      (c) => `<div class="el-stat-card"><span class="el-stat-label">${escapeHtml(c.label)}</span><span class="el-stat-val ${c.cls || ''}">${escapeHtml(c.val)}</span></div>`
    )
    .join('')}</div>`;

  // Precise Exceedance Event Locator Card (Task A)
  let eventHtml = '';
  const fe = el.first_exceeded || el.ampacity?.first_exceeded || null;
  if (fe && typeof fe === 'object') {
    const constraintLabel =
      fe.constraint === 'drop'
        ? '端口压降 ΔV 限值'
        : fe.kind === 'junction'
          ? '器件结温 Tj 限值'
          : '板面温度 / 温升限值';
    const methodLabels = {
      brentq_rollback: '电热耦合局部回退复算 (brentq)',
      substep_sample: '有效子步精确命中',
      step_start: '子步起点已越限',
      steady: '稳态越限判定',
    };
    const locTxt =
      fe.kind === 'junction' && fe.name
        ? `器件 ${fe.name} (Tj)`
        : fe.layer != null && fe.x_mm != null && fe.y_mm != null
          ? `L${fe.layer} (${Number(fe.x_mm).toFixed(1)}, ${Number(fe.y_mm).toFixed(1)}) mm`
          : fe.constraint === 'drop'
            ? '端口压降'
            : '全板热点';
    const limitTxt =
      fe.limit_C != null
        ? `${Number(fe.limit_C).toFixed(2)} °C`
        : fe.drop_limit_mV != null
          ? `${Number(fe.drop_limit_mV).toFixed(2)} mV`
          : '—';
    const valTxt =
      fe.temperature_C != null
        ? `${Number(fe.temperature_C).toFixed(2)} °C`
        : fe.drop_mV != null
          ? `${Number(fe.drop_mV).toFixed(2)} mV`
          : '—';
    const bracketTxt =
      Array.isArray(fe.bracket_s) && fe.bracket_s.length === 2
        ? `[${formatTimeLabel(fe.bracket_s[0])} ～ ${formatTimeLabel(fe.bracket_s[1])}]`
        : '—';
    const evalCount = fe.evaluations ?? fe.evals ?? 0;
    eventHtml = `
      <div class="el-event-card">
        <div>首次越限位置/器件：<strong>${escapeHtml(locTxt)}</strong></div>
        <div>限制类型：<strong>${escapeHtml(constraintLabel)}</strong></div>
        <div>允许限值 / 实测：<strong>${escapeHtml(limitTxt)} / ${escapeHtml(valTxt)}</strong></div>
        <div>精确越限时间：<strong>${fe.time_s != null ? escapeHtml(formatTimeLabel(fe.time_s)) : '—'}</strong></div>
        <div>时间包围区间：<strong>${escapeHtml(bracketTxt)}</strong></div>
        <div>定位方式：<strong>${escapeHtml(methodLabels[fe.method] || fe.method || '事件检测')}${evalCount ? ` (${evalCount} 次复算)` : ''}</strong></div>
      </div>
    `;
  } else if (rt.action === 'coupled' && el.substeps_accepted > 0 && el.resolved === true &&
             el.exceeded === false && st.result.data && solvedVerdict(st.result).verdict === 'pass') {
    eventHtml = `
      <div class="el-event-card safe">
        <div>瞬态越限检测：<strong>全程未越限</strong></div>
        <div>已检查有效子步：<strong>${el.substeps_accepted} 步</strong></div>
        ${el.peak_C != null ? `<div>瞬态峰值温度：<strong>${Number(el.peak_C).toFixed(2)} °C</strong></div>` : ''}
        ${el.limit_C != null ? `<div>温度限值：<strong>${Number(el.limit_C).toFixed(1)} °C</strong></div>` : ''}
      </div>
    `;
  }

  // Pulse steady-vs-transient honest label
  let pulseBannerHtml = '';
  if (rt.action === 'coupled' && (st.result.data?.runMode ?? st.result.snapshotInputs?.runMode) === 'pulse' && st.result.data?.peak_ref_C != null) {
    pulseBannerHtml = `<div class="el-banner info">脉冲工况判定采用瞬态峰值 <strong>${Number(st.result.data.peak_ref_C).toFixed(2)} °C</strong>；下拉框中的「持续发热稳态」温度场为独立对照帧，不会覆盖脉冲瞬态峰值判定。</div>`;
  }

  // Ampacity Bounds & Trials (ONLY report allowable_A when status === 'bracketed'!)
  let ampHtml = '';
  const amp = el.ampacity;
  if (amp && typeof amp === 'object') {
    const isBracketed = reportableAmpacity(amp);
    const ampBannerCls = isBracketed ? 'info' : 'warn';
    const boundsNote = amp.thermal_rom && amp.thermal_rom.verified_bounds !== true
      ? '上下界尚未完成全阶复核' : '未形成有效包围区间';
    const elCfg = st.project.electrical || {};
    const condParts = [
      st.project.runMode ? `工况 ${st.project.runMode}` : null,
      st.project.ambient != null ? `T_amb=${st.project.ambient}°C` : null,
      amp.trials?.[0]?.limit_C != null ? `温限 ${Number(amp.trials[0].limit_C)} °C` : null,
      Number.isFinite(elCfg.rise_limit_K) && elCfg.rise_limit_K > 0 ? `ΔT≤${elCfg.rise_limit_K}K` : null,
      Number.isFinite(elCfg.drop_limit_mV) && elCfg.drop_limit_mV > 0 ? `ΔV≤${elCfg.drop_limit_mV}mV` : null,
      [elCfg, ...(elCfg.additional_networks || [])].some(n => n.return_mode === 'amps')
        ? '按已填出口电流的比例同步缩放，允许值指首路入口总电流' : null,
      [elCfg, ...(elCfg.additional_networks || [])].some(n => n.current_profile?.length)
        ? '按原曲线倍率同步缩放，允许值指首路标称电流' : null,
      ({ shared: '等电位自动分流', split: '指定出口份额' })[elCfg.return_mode],
    ].filter(Boolean);
    const trials = Array.isArray(amp.trials) ? amp.trials : [];
    const romLines = thermalRomDiagnostics(amp.thermal_rom);
    const showMethod = trials.some(t => t.method === 'full' || t.method === 'reduced');
    const hasTables = trials.some(t => t.table_feedback);
    const tableWarning = trials.some(t => Object.values(t.table_feedback || {}).some(row => row.clamped)
      || t.power_warnings?.length);
    ampHtml = `
      <div class="el-banner ${ampBannerCls}">
        ${hasTables ? '<div>器件按固定负载 P(T) 查表。试算电流通过温度影响器件功耗，未调整器件的负载基准。</div>' : ''}
        ${tableWarning ? '<div>部分试算超出功耗表范围或有温漂提示，请先复核工况与实测数据。</div>' : ''}
        ${amp.fixed_ratio ? `<strong>固定比例联合反推 · 仅适用于本次组合与曲线</strong>
          <div>${amp.networks.map(n => `${escapeHtml(n.name)} 基准 ${Number(n.rated_A)} A${isBracketed ? ' → 允许标称 ' + Number(n.allowable_A) + ' A' : ''}`).join(' · ')}</div>
          <div>下列区间与试算电流均指首路标称值。</div>` : ''}
        ${
          amp.fixed_ratio && isBracketed
            ? `<strong>首路安全下界 ${Number(amp.lower_A)} A · 超限上界 ${Number(amp.upper_A)} A</strong>`
            : isBracketed
            ? `<strong>载流能力已收敛 (bracketed)：允许电流 ${Number(amp.allowable_A).toFixed(2)} A</strong> · 安全下界 ${Number(amp.lower_A).toFixed(2)} A · 超限上界 ${Number(amp.upper_A).toFixed(2)} A${amp.margin_A != null ? ` · 当前裕量 ${Number(amp.margin_A) >= 0 ? '+' : ''}${Number(amp.margin_A).toFixed(2)} A` : ''}`
            : `<strong>载流反推状态：${escapeHtml(amp.status || 'undetermined')}（${boundsNote}，不报告单一允许电流）</strong> · 下界 ${amp.lower_A != null ? Number(amp.lower_A).toFixed(2) + ' A' : '—'} · 上界 ${amp.upper_A != null ? Number(amp.upper_A).toFixed(2) + ' A' : '—'}`
        }
        ${amp.reason ? `<div style="margin-top:2px;">说明：${escapeHtml(amp.reason)}</div>` : ''}
        ${condParts.length ? `<div style="margin-top:2px;opacity:0.9;">适用条件：${escapeHtml(condParts.join(' · '))}</div>` : ''}
      </div>
      ${romLines.length ? `<div class="sub-box"><div class="sub-box-title">载流反推降阶模型 · ${escapeHtml(romLines[0])}</div>
        <div class="mono">${romLines.slice(1).map(escapeHtml).join('<br>')}</div></div>` : ''}
      ${
        trials.length
          ? `<div class="mini-table-wrap" style="max-height:115px;">
              <table class="mini-table">
                <thead><tr><th>#</th><th>试算 I (A)</th>${showMethod ? '<th>热求解</th>' : ''}<th>峰值 (°C)</th><th>限值 (°C)</th><th>压降 (mV)</th>${hasTables ? '<th>稳态参考查表功耗 (W)</th>' : ''}<th>是否越限</th><th>状态</th></tr></thead>
                <tbody>
                  ${trials
                    .map(
                      (t, i) => `<tr>
                        <td class="mono">${i + 1}</td>
                        <td class="mono">${amp.fixed_ratio ? Number(t.current_A) : Number(t.current_A).toFixed(2)}</td>
                        ${showMethod ? `<td>${t.method === 'full' ? '全阶' : t.method === 'reduced' ? '降阶' : '—'}</td>` : ''}
                        <td class="mono">${t.peak_C != null ? Number(t.peak_C).toFixed(2) : '—'}</td>
                        <td class="mono">${t.limit_C != null ? Number(t.limit_C).toFixed(1) : '—'}</td>
                        <td class="mono">${t.max_drop_mV != null ? Number(t.max_drop_mV).toFixed(2) : '—'}</td>
                        ${hasTables ? `<td>${Object.entries(t.table_feedback || {}).map(([name, row]) =>
                          `${escapeHtml(name)} ${Number(Number(row.power_W).toPrecision(5))}${row.clamped ? '（表外）' : ''}`).join('<br>') || '—'}</td>` : ''}
                        <td class="mono" style="color:${t.exceeded ? '#b91c1c' : '#15803d'};">${t.resolved ? (t.exceeded ? '超限' : '通过') : '未收敛'}</td>
                        <td>${escapeHtml(t.status || '')}</td>
                      </tr>`
                    )
                    .join('')}
                </tbody>
              </table>
            </div>`
          : ''
      }
    `;
  }

  // Warnings / Errors
  const warnings = [...(el.warnings || []), ...(el.notes || [])].filter(Boolean);
  const warnHtml = warnings.length
    ? `<div class="el-banner warn">${warnings.map(escapeHtml).join('<br>')}</div>`
    : '';

  // Ports Table
  const ports = selectedNet.ports || [];
  const portsTableHtml = `
    <div>
      <div style="font-weight:600;font-size:12px;margin-bottom:4px;">${prefix}端口电流、电位与相对压降</div>
      <div class="mini-table-wrap" style="max-height:135px;">
        <table class="mini-table">
          <thead><tr><th>端口</th><th>电流 (A)</th><th>电位 (mV)</th><th>相对入口压降 (mV)</th></tr></thead>
          <tbody>
            ${
              ports.length
                ? ports
                    .map(
                      (pt, idx) => `<tr>
                        <td class="mono"><span class="el-port-tag ${idx === 0 ? 'in' : 'out'}">${idx === 0 ? 'IN' : 'OUT'}</span> ${escapeHtml(pt.name)}</td>
                        <td class="mono">${Number(pt.current_A ?? 0).toFixed(3)}</td>
                        <td class="mono">${Number(pt.potential_mV ?? 0).toFixed(3)}</td>
                        <td class="mono">${Number(pt.drop_mV ?? 0).toFixed(3)}</td>
                      </tr>`
                    )
                    .join('')
                : '<tr><td colspan="4" style="color:var(--text-muted);">暂无端口结果</td></tr>'
            }
          </tbody>
        </table>
      </div>
    </div>
  `;

  // Vias Top-10 Table (click row to focus & highlight in 2D!)
  const vias = (Array.isArray(el.vias) ? el.vias : [])
    .slice()
    .sort((a, b) => Number(b.peak_A || 0) - Number(a.peak_A || 0))
    .slice(0, 10);
  const viasTableHtml = `
    <div>
      <div style="font-weight:600;font-size:12px;margin-bottom:4px;">过孔电流 Top-10（${Number.isFinite(el.sample_s) ? el.sample_s + " s 快照" : "求解快照"} · 点行查看截面）</div>
      <div class="mini-table-wrap" style="max-height:135px;">
        <table class="mini-table">
          <thead><tr><th>孔#</th><th>坐标 (mm)</th><th>峰流 (A)</th><th>孔壁 J (A/mm²)</th><th>损耗 (W)</th><th>各段电流 (A)</th></tr></thead>
          <tbody>
            ${
              vias.length
                ? vias
                    .map(
                      (v) => `<tr class="el-via-row" data-via="${Number(v.via_index)}">
                        <td class="mono">#${Number(v.via_index)} ${escapeHtml(v.network_name)}</td>
                        <td class="mono">(${Number(v.x_mm).toFixed(1)}, ${Number(v.y_mm).toFixed(1)})</td>
                        <td class="mono" style="font-weight:700;">${Number(v.peak_A ?? 0).toFixed(3)}</td>
                        <td class="mono">${Number(v.peak_A_mm2 ?? 0).toFixed(1)}</td>
                        <td class="mono">${Number(v.copper_W ?? 0).toFixed(4)}</td>
                        <td class="mono" style="font-size:10.5px;">${(v.segments_A || []).map((x) => Number(x).toFixed(2)).join(' / ') || '—'}</td>
                      </tr>`
                    )
                    .join('')
                : '<tr><td colspan="6" style="color:var(--text-muted);">当前网络无导通负载过孔</td></tr>'
            }
          </tbody>
        </table>
      </div>
    </div>
  `;

  const slotsTableHtml = slots ? `
    <div style="grid-column:1/-1;min-width:0;">
      <div style="font-weight:600;font-size:12px;margin-bottom:4px;">${escapeHtml(slots.title)}</div>
      <div class="mini-table-wrap" style="max-height:135px;">
        <table class="mini-table">
          <thead><tr>${slots.columns.map(label => `<th>${escapeHtml(label)}</th>`).join('')}</tr></thead>
          <tbody>${slots.rows.map(row => `<tr>${row.map(value => `<td class="mono">${escapeHtml(value)}</td>`).join('')}</tr>`).join('')}</tbody>
        </table>
      </div>
      <div class="note-hint">层间净电流从上层流向下层为正。槽孔损耗已计入总铜损。</div>
    </div>` : '';

  // Automatic Copper Necking & Via Bottleneck Diagnostics (Task B)
  let diagHtml = '';
  const diag = selectedNet.diagnostics;
  if (diag && typeof diag === 'object') {
    const allFindings = Array.isArray(diag.findings) ? diag.findings : [];
    const ds = diag.summary || {};
    const activeFilter = rt.diagFilter || 'all';
    const visibleFindings =
      activeFilter === 'all' ? allFindings : allFindings.filter((f) => f.category === activeFilter);
    const total = ds.total ?? allFindings.length;
    const displayed = ds.displayed ?? allFindings.length;
    const countCategory = category => ds.counts_by_category?.[category] ?? allFindings.filter(f => f.category === category).length;
    const categoryTotal = activeFilter === 'all' ? total : countCategory(activeFilter);
    const sevLabels = { critical: '严重', warning: '警告', info: '提示' };
    const filterDefs = [
      { key: 'all', label: `全部 (${total})` },
      { key: 'copper_necking', label: `铜线缩颈 (${countCategory('copper_necking')})` },
      { key: 'via_bottleneck', label: `过孔瓶颈 (${countCategory('via_bottleneck')})` },
      { key: 'current_crowding', label: `电流拥挤 (${countCategory('current_crowding')})` },
      { key: 'thermal_bottleneck', label: `散热瓶颈 (${countCategory('thermal_bottleneck')})` },
    ];
    const summaryBadges = [
      ds.critical ? `<span class="el-diag-badge critical">严重 ${ds.critical}</span>` : '',
      ds.warning ? `<span class="el-diag-badge warning">警告 ${ds.warning}</span>` : '',
      ds.info ? `<span class="el-diag-badge info">提示 ${ds.info}</span>` : '',
      !total ? '<span class="el-diag-badge info">未检出明显瓶颈</span>' : '',
    ]
      .filter(Boolean)
      .join(' ');
    const cardsListHtml = visibleFindings.length
      ? `<div class="el-diag-list">
          ${visibleFindings
            .map((f) => {
              const isSelected = rt.highlightDiagnosticId === f.id;
              const locTxt = f.layer != null
                ? `L${f.layer} (${Number(f.x_mm).toFixed(1)}, ${Number(f.y_mm).toFixed(1)}) mm`
                : `跨层 (${Number(f.x_mm).toFixed(1)}, ${Number(f.y_mm).toFixed(1)}) mm`;
              const coHtml = (f.co_causes || []).length
                ? `<span class="el-diag-badge cocause">伴随：${escapeHtml(f.co_causes.join(' / '))}</span>`
                : '';
              return `<div class="el-diag-card ${escapeHtml(f.severity || 'info')} ${isSelected ? 'active' : ''}" data-diag-id="${escapeHtml(f.id)}">
                <div class="el-diag-card-top">
                  <div class="el-diag-badges">
                    <span class="el-diag-badge ${escapeHtml(f.severity || 'info')}">${escapeHtml(f.id)} · ${escapeHtml(sevLabels[f.severity] || f.severity)}</span>
                    <span class="el-diag-badge cat">${escapeHtml(f.category_label || f.category)}</span>
                    ${coHtml}
                  </div>
                  <span class="el-diag-loc">定位 ${escapeHtml(locTxt)} ↗</span>
                </div>
                <div class="el-diag-card-title">${escapeHtml(f.title || '')}</div>
                <div class="el-diag-reason">${escapeHtml(f.reason || '')}</div>
                <div class="el-diag-suggestion"><strong>建议：</strong>${escapeHtml(f.suggestion || '')}</div>
                ${f.estimated_gain ? `<div class="el-diag-gain"><strong>预期收益：</strong>${escapeHtml(f.estimated_gain)}</div>` : ''}
              </div>`;
            })
            .join('')}
        </div>`
      : `<div style="font-size:11.5px;color:var(--text-muted);padding:2px 0;">${
          categoryTotal ? `当前类别检出 ${categoryTotal} 项，详情未进入全局风险前 ${displayed} 项。`
            : total ? '当前类别无诊断项。' : '当前结果未检出明显瓶颈。'
        }</div>`;

    diagHtml = `
      <div class="el-diag-section">
        <div class="el-diag-header">
          <div class="el-diag-title">
            <span>${prefix}铜线缩颈与过孔瓶颈自动诊断</span>
            ${summaryBadges}
          </div>
          <div class="el-diag-filters">
            ${filterDefs
              .map(
                (fd) => `<button type="button" class="el-diag-filter-btn ${activeFilter === fd.key ? 'active' : ''}" data-diag-filter="${fd.key}">${escapeHtml(fd.label)}</button>`
              )
              .join('')}
          </div>
        </div>
        ${displayed < total ? `<div class="note-hint">当前显示 ${visibleFindings.length} / ${categoryTotal} 项详情 · 全局按风险保留前 ${displayed} 项</div>` : ''}
        ${cardsListHtml}
      </div>
    `;
  }

  const meshFallbackHtml = heatMesh?.meshFallback
    ? `<div class="el-banner warn"><strong>网格回退原因</strong> · ${escapeHtml(heatMesh.meshFallback)}</div>` : '';
  host.innerHTML = `${meshFallbackHtml}${cardsHtml}${networksHtml}${eventHtml}${pulseBannerHtml}${ampHtml}${warnHtml}${diagHtml}<div class="el-tables-grid">${portsTableHtml}${viasTableHtml}${slotsTableHtml}</div>`;

  host.querySelectorAll('[data-net-index]').forEach(btn => {
    btn.onclick = () => selectNetwork(Number(btn.dataset.netIndex));
  });

  host.querySelectorAll('.el-diag-filter-btn').forEach((btn) => {
    btn.onclick = () => {
      store.state.electricalRuntime.diagFilter = btn.dataset.diagFilter || 'all';
      renderElectricalResults();
    };
  });

  host.querySelectorAll('.el-diag-card').forEach((card) => {
    card.onclick = () => {
      const diagId = card.dataset.diagId;
      const found = (diag?.findings || []).find((f) => f.id === diagId);
      if (!found) return;
      store.state.electricalRuntime.highlightDiagnosticId = found.id;
      store.state.electricalRuntime.highlightViaIndex =
        Array.isArray(found.via_indices) && found.via_indices.length === 1 ? found.via_indices[0] : null;
      if (store.state.view.viewportTab !== '2d') {
        $('tabView2D')?.click();
      }
      if (found.layer != null) {
        const layerIdx = Math.max(0, Math.min(store.state.project.layers - 1, Number(found.layer) - 1));
        store.updateView({ activeLayer: layerIdx });
        renderLayerStrip();
      }
      if (editor2d && Number.isFinite(found.x_mm) && Number.isFinite(found.y_mm)) {
        const bb = Array.isArray(found.bbox_mm) && found.bbox_mm.length === 4 ? found.bbox_mm : null;
        const spanW = bb ? Math.max(4, bb[2] - bb[0] + 4) : 6;
        const spanH = bb ? Math.max(4, bb[3] - bb[1] + 4) : 6;
        editor2d.focusOnPoint(found.x_mm, found.y_mm, spanW, spanH, { animate: true });
      }
      $('hoverBadge2D').textContent = `已定位诊断 ${found.id} · ${found.title}`;
      renderAllViews();
    };
  });

  host.querySelectorAll('.el-via-row').forEach(row => {
    row.onclick = () => inspectVia(Number(row.dataset.via));
  });
}

// =========================================================================
// Modals & Wizards (Heatsink Wizard, Power P(T) CSV, Shunt I^2R)
// =========================================================================

let heatsinkDraft = null;

function fillHeatsinkRect({x, y, a, c}) {
  for (const [id, value] of [['hsX', x], ['hsY', y], ['hsW', a], ['hsH', c]]) $(id).value = String(value);
}

function openHeatsinkWizard(index = null) {
  const p = store.state.project;
  const block = p.heatsinkBlocks?.[index];
  if (index !== null && !block) return;
  const pad = block?.pads?.[0];
  const multi = Boolean(block && block.pads?.length !== 1);
  heatsinkDraft = {project:p, index, block, multi, picking:false};
  for (const [id, value] of [
    ['hsName', block?.name ?? nextRegionName(p.heatsinkBlocks.map(b => [b.name]), 'HS')],
    ['hsLayer', pad?.[0] === 1 ? 'top' : 'bottom'], ['hsDynamic', block?.dynamic === false ? 'fast' : 'dynamic'],
    ['hsTimT', block?.tim_thick_mm ?? 1], ['hsTimK', block?.tim_k ?? 3], ['hsTimRc', block?.tim_contact_r ?? 50],
    ['hsBlkH', block?.block_height_mm ?? 5], ['hsMassG', block?.mass_g ?? 35], ['hsRSink', block?.r_sink_K_W ?? 2.5],
  ]) $(id).value = String(value);
  const materials = $('hsMat');
  materials.querySelector('option[value="custom"]')?.remove();
  const material = Object.entries(HEATSINK_MATERIALS).find(([, m]) => m.k === block?.block_k && m.cp === block?.cp);
  if (block && !material) materials.add(new Option('当前工程材料', 'custom'));
  materials.value = material?.[0] ?? (block ? 'custom' : 'al6063');
  const rounded = v => Math.round(v * 100) / 100;
  fillHeatsinkRect(pad ? {x:pad[1], y:pad[2], a:pad[3], c:pad[4]} :
    fitRegion(rounded(p.w/2), rounded(p.h*.55), rounded(p.w*.55), rounded(p.h*.36), p.w, p.h));
  for (const id of ['hsX', 'hsY', 'hsW', 'hsH', 'hsLayer', 'hsPickRect']) $(id).disabled = multi;
  $('hsGeometryNote').hidden = !multi;
  $('dlgHeatsink').querySelector('h2').textContent = block ? '编辑散热片与导热垫' : '添加散热片与导热垫';
  $('btnConfirmHeatsink').textContent = block ? '保存修改' : '添加到板卡';
  updateHeatsinkPreview();
  $('dlgHeatsink').showModal();
}

function updateHeatsinkPreview() {
  const p = store.state.project;
  const {block, multi} = heatsinkDraft || {};
  const mat = HEATSINK_MATERIALS[$('hsMat').value] || (block && {k:block.block_k, cp:block.cp}) || HEATSINK_MATERIALS.al6063;
  const [x, y, w, h] = ['hsX', 'hsY', 'hsW', 'hsH'].map(id => $(id).valueAsNumber);
  const area = multi ? block.area_mm2 : w * h;
  const inside = multi || [x, y, w, h].every(Number.isFinite) && w > 0 && h > 0 &&
    x-w/2 >= -1.e-9 && x+w/2 <= p.w+1.e-9 && y-h/2 >= -1.e-9 && y+h/2 <= p.h+1.e-9;
  const parameters = [['hsTimT', 0], ['hsTimK', .05], ['hsTimRc', 0], ['hsBlkH', 0], ['hsMassG', 0], ['hsRSink', 0]];
  const invalid = parameters.filter(([id, min]) => !Number.isFinite($(id).valueAsNumber) || $(id).valueAsNumber < min);
  for (const [id] of parameters) $(id).setAttribute('aria-invalid', String(invalid.some(([key]) => key === id)));
  for (const id of ['hsX', 'hsY', 'hsW', 'hsH']) $(id).setAttribute('aria-invalid', String(!inside));
  const error = inside ? invalid.length ? '请修正热阻参数。' : '' : '贴合宽高须为正，且接触区完整位于板框范围内。';
  $('hsFormError').textContent = error;
  $('btnConfirmHeatsink').disabled = Boolean(error);
  if (error) {
    $('hsResistanceBar').replaceChildren();
    $('hsResistanceLabels').replaceChildren();
    $('hsPreviewCalc').textContent = '';
    return null;
  }
  const calc = computeHeatsinkEquivalent({
    areaMm2: area,
    timThickMm: Number($('hsTimT').value),
    timK: Number($('hsTimK').value),
    timContactR: Number($('hsTimRc').value),
    blockHeightMm: Number($('hsBlkH').value),
    blockK: mat.k,
    massG: Number($('hsMassG').value),
    cp: mat.cp,
    rSinkKW: Number($('hsRSink').value),
  });
  const terms = [['TIM', calc.rTim], ['接触', calc.rContact], ['散热块', calc.rBlock], ['环境', calc.rSink]];
  $('hsResistanceBar').innerHTML = terms.map(([label, value], i) =>
    `<span data-term="${i}" style="flex-grow:${value}" title="${label} ${value} K/W"></span>`).join('');
  $('hsResistanceLabels').innerHTML = terms.map(([label, value], i) =>
    `<span data-term="${i}">${label} ${value} K/W</span>`).join('');
  $('hsPreviewCalc').textContent = `接触 ${+area.toFixed(2)} mm² · 总热阻 ${calc.rTotal} K/W · 等效 h ${calc.hEq} W/(m²·K) · 热容 ${calc.cBlock} J/K`;
  return { mat, area, calc };
}

let cauerDraftStages = [];
let cauerLibrary = null;

function sameLadder(actual, reference) {
  return actual.length === reference.length &&
    actual.every(([r,c], i) => r === reference[i][0] && c === reference[i][1]);
}

function syncCauerPreset() {
  renderCauerDiagram(cauerDraftStages);
  const valid = cauerDraftStages.every(([r, c]) => Number.isFinite(r) && Number.isFinite(c) && r > 0 && c > 0);
  $('cauerStatus').dataset.state = valid ? 'ok' : 'invalid';
  $('cauerStatus').textContent = valid ? $('cauerDiagramTotal').textContent : '各级热阻和热容均须为正值';
  $('btnSaveCauer').disabled = !valid;
  const fitted = sameLadder(cauerDraftStages, BUK7Q6R0_CAUER);
  $('cauerBukNote').hidden = !fitted;
  $('btnCauerBuk7Q6R0').setAttribute('aria-pressed', String(fitted));
  $('btnCauerBuk7Q6R0').classList.toggle('btn-primary', fitted);
  for (const order of [2,4,6]) {
    const button = $(`btnCauerPreset${order}`);
    const active = sameLadder(cauerDraftStages, CAUER_PRESETS[order].stages);
    button.classList.toggle('btn-primary', active);
    button.setAttribute('aria-pressed', String(active));
  }
}

function renderCauerStagesEditor() {
  const tbody = $('tbodyCauerStages');
  const sumEl = $('cauerSummary');
  const addBtn = $('btnCauerAddStage');
  if (!tbody) return;
  const n = cauerDraftStages.length;
  const labels = CAUER_PRESETS[n] && sameLadder(cauerDraftStages, CAUER_PRESETS[n].stages)
    ? CAUER_PRESETS[n].stageLabels
    : Array.from({ length: n }, (_, i) => i === 0 ? '结节点 (Tj)' : `等效节点 ${i + 1}`);
  tbody.innerHTML = cauerDraftStages
    .map(([r, c], i) => {
      const tau = Number(r) * Number(c);
      const tauTxt = Number.isFinite(tau) && tau > 0 ? (tau < 1e-3 ? `${(tau * 1e6).toFixed(0)} μs` : tau < 1 ? `${(tau * 1e3).toFixed(2)} ms` : `${tau.toFixed(3)} s`) : '—';
      return `
        <tr data-idx="${i}">
          <td class="mono" style="text-align:center;">${i + 1}</td>
          <td style="font-size:11.5px;color:var(--text-secondary);">${escapeHtml(labels[i] || `第 ${i + 1} 级`)}</td>
          <td><input type="number" class="cauer-in" data-idx="${i}" data-col="0" step="0.01" min="0.0001" value="${r}" style="width:92px;"></td>
          <td><input type="number" class="cauer-in" data-idx="${i}" data-col="1" step="0.0001" min="0.000001" value="${c}" style="width:96px;"></td>
          <td class="mono" style="font-size:11px;color:var(--text-secondary);">${tauTxt}</td>
          <td><button type="button" class="btn btn-xs cauer-del-stage" data-idx="${i}" ${n <= 1 ? 'disabled' : ''} aria-label="删除第 ${i + 1} 级">×</button></td>
        </tr>
      `;
    })
    .join('');

  tbody.querySelectorAll('.cauer-in').forEach((inp) => {
    inp.oninput = () => {
      const i = Number(inp.dataset.idx);
      const col = Number(inp.dataset.col);
      cauerDraftStages[i][col] = Number(inp.value);
      syncCauerPreset();
      const sum = summarizeCauerStages(cauerDraftStages);
      const tau = cauerDraftStages[i][0] * cauerDraftStages[i][1];
      const tauCell = inp.closest('tr').children[4];
      if (tauCell) {
        tauCell.textContent = Number.isFinite(tau) && tau > 0 ? (tau < 1e-3 ? `${(tau * 1e6).toFixed(0)} μs` : tau < 1 ? `${(tau * 1e3).toFixed(2)} ms` : `${tau.toFixed(3)} s`) : '—';
      }
      if (sumEl) {
        sumEl.textContent = `当前 ${sum.order} 阶 · ΣR_th(j-b) = ${sum.totalR.toFixed(4)} K/W · ΣC_th = ${sum.totalC.toFixed(4)} J/K · τ 范围 ${sum.minTau ? sum.minTau.toExponential(2) : '—'} ~ ${sum.maxTau ? sum.maxTau.toExponential(2) : '—'} s`;
      }
    };
  });

  tbody.querySelectorAll('.cauer-del-stage').forEach((btn) => {
    btn.onclick = () => {
      if (cauerDraftStages.length <= 1) return;
      cauerDraftStages.splice(Number(btn.dataset.idx), 1);
      renderCauerStagesEditor();
    };
  });

  if (addBtn) addBtn.disabled = n >= CAUER_MAX_STAGES;
  syncCauerPreset();
  if (sumEl) {
    const sum = summarizeCauerStages(cauerDraftStages);
    sumEl.textContent = `当前 ${sum.order} 阶 · ΣR_th(j-b) = ${sum.totalR.toFixed(4)} K/W · ΣC_th = ${sum.totalC.toFixed(4)} J/K · τ 范围 ${sum.minTau ? sum.minTau.toExponential(2) : '—'} ~ ${sum.maxTau ? sum.maxTau.toExponential(2) : '—'} s`;
  }
}

function openCauerModal(sourceName, defaultOrder = 4) {
  const p = store.state.project;
  if (!p.sources.length) return showToast('请先添加发热源后再绑定 Cauer 封装');
  if (Object.hasOwn(p.packagePaths || {}, sourceName))
    return showToast('该器件已使用多端热模型，请到「多焊盘」编辑');
  const eligible = p.sources.filter(row => !Object.hasOwn(p.packagePaths || {}, row[0]));
  if (!eligible.length) return showToast('所有热源均已使用多端热模型');
  const sel = $('cauerSrcSelect');
  const target = eligible.some(row => row[0] === sourceName) ? sourceName : eligible[0][0];
  sel.innerHTML = eligible
    .map((s) => `<option value="${escapeHtml(s[0])}" ${s[0] === target ? 'selected' : ''}>${escapeHtml(s[0])} (${s[6]} W · L${s[1]})</option>`)
    .join('');
  const existing = (p.packages || []).map(normalizeCauerPackage).find((pkg) => pkg && pkg.name === target);
  cauerDraftStages = existing
    ? existing.stages.map(([r, c]) => [Number(r), Number(c)])
    : createCauerPackage(target, defaultOrder).stages;
  if ($('fosterConvMsg')) $('fosterConvMsg').textContent = '';
  renderCauerStagesEditor();
  cauerLibrary?.refresh();
  $('dlgCauer').showModal();
}

function openPowerModelModal(sourceName, tab = 'single') {
  const p = store.state.project;
  // The frozen browser bundle predates absolute P(T) tables.
  const desktop = !!window.__NATIVE_DESKTOP__;
  $('pmMeasuredMode').querySelector('[value=table]').disabled = !desktop;
  $('pmKind').querySelector('[value=power_table]').disabled = !desktop;
  if (!desktop) $('pmMeasuredMode').value = 'fit';
  const sel = $('pmSrcSelect');
  sel.innerHTML = p.sources
    .map((s) => `<option value="${escapeHtml(s[0])}" ${s[0] === sourceName ? 'selected' : ''}>${escapeHtml(s[0])} (基准 ${Number(s[6])} W)</option>`)
    .join('');
  loadSinglePowerModelForm(sel.value);
  selectPowerTab(tab);
  $('dlgPowerModel').showModal();
}

function loadSinglePowerModelForm(name) {
  const p = store.state.project;
  const src = p.sources.find((s) => s[0] === name);
  const baseP = src ? Number(src[6]) : 4.0;
  const pm = p.nonlinear.powerModels?.[name];

  $('pmKind').value = pm && pm.enabled !== false ? pm.kind : 'off';
  $('pmNode').value = pm?.tempNode || 'Junction';
  $('pmTRef').value = pm?.tRef ?? 25;
  renderPmParamFields(baseP, pm);
}

function updatePowerFeedbackNote() {
  const p = store.state.project;
  const name = $('pmSrcSelect').value;
  const hasJunction = Object.hasOwn(buildCauerSolverDict(p.sources, p.packages), name)
    || Object.hasOwn(p.packagePaths || {}, name);
  $('pmFeedbackNote').textContent =
    $('pmKind').value !== 'off' && $('pmNode').value === 'Junction' && !hasJunction
      ? '此器件未绑定封装，求解时将采用焊盘加权温度。需要结温反馈时请配置 Cauer 或多热路模型。' : '';
}

function previewPowerTable() {
  const out = $('pmTablePreview');
  try {
    const points = parsePowerTable($('pmPowerTable').value);
    const { watts, clamped } = lookupPower(points, $('pmTestTemperature').valueAsNumber);
    out.dataset.state = clamped ? 'warning' : 'ok';
    if (clamped && store.state.project.independent_pitch_mm != null) {
      out.textContent = '超出表内温区，P3 会停止求解。';
      return;
    }
    out.textContent = `${Number(watts.toPrecision(6))} W · ${clamped ? '表外，取端点' : points.length + ' 个实测点'}`;
  } catch (err) {
    out.dataset.state = 'invalid';
    out.textContent = err.message;
  }
}

function renderPmParamFields(baseP, pm) {
  const kind = $('pmKind').value;
  const grid = $('pmParamsGrid');
  const krWrap = $('pmKrWrap');
  krWrap.style.display = kind === 'mos_split' ? 'flex' : 'none';
  $('pmKrTable').value = rdsTableText(pm);
  const table = kind === 'power_table';
  const staged = store.state.project.runMode === 'multistage';
  $('pmTRef').closest('.field').style.display = table && !staged ? 'none' : '';
  $('pmTableWrap').style.display = table ? 'flex' : 'none';
  $('pmScheduleNote').hidden = !staged;
  const p3 = store.state.project.independent_pitch_mm != null;
  $('pmTableHint').textContent = p3
    ? '总功耗表替代热源基准值。P3 超出表内温区将停止求解。'
    : '表中总功耗替代热源基准值。表外取最近端点并提示。负载变化时请更换对应工况的表。';
  $('pmKrHint').textContent = (p3
    ? '固定工况下按导通电流及占空比折算 P_cond。三项损耗替代基准功耗，勿重复计入 PCB 铜损。按 T_ref 归一化，P3 超出表内温区将停止求解。'
    : '按导通基准功耗对应的温度归一化。输入至少两个不同温度，表外按端点斜率外推。') + '留空时用线性温漂。';
  $('pmPowerTable').value = Array.isArray(pm?.powerTable)
    ? pm.powerTable.map(row => Array.isArray(row) ? row.join(', ') : '').join('\n') : '';
  updatePowerFeedbackNote();

  if (table) {
    grid.replaceChildren();
    previewPowerTable();
  } else if (kind === 'off') {
    grid.innerHTML = '<div class="note-hint" style="grid-column:1/-1;">当前器件采用恒定功耗。</div>';
  } else if (kind === 'alpha') {
    grid.innerHTML = `
      <div class="field"><label>基准 P0 <span class="unit">W</span></label><input id="pmP0" type="number" step="0.1" value="${pm?.p0 ?? baseP}"></div>
      <div class="field"><label>温漂系数 α <span class="unit">1/K</span></label><input id="pmAlpha" type="number" step="0.0005" value="${pm?.alpha ?? 0.0045}"></div>
    `;
  } else if (kind === 'beta') {
    grid.innerHTML = `
      <div class="field"><label>基准 P0 <span class="unit">W</span></label><input id="pmP0" type="number" step="0.1" value="${pm?.p0 ?? baseP}"></div>
      <div class="field"><label>线性斜率 β <span class="unit">W/K</span></label><input id="pmBeta" type="number" step="0.005" value="${pm?.beta ?? 0.02}"></div>
    `;
  } else {
    grid.innerHTML = `
      <div class="field"><label>导通基准 P_cond <span class="unit">W</span></label><input id="pmPCond" type="number" step="0.1" value="${pm?.pCond ?? (baseP * 0.7).toFixed(2)}"></div>
      <div class="field"><label>开关损耗 P_sw <span class="unit">W</span></label><input id="pmPSw" type="number" step="0.1" value="${pm?.pSw ?? (baseP * 0.3).toFixed(2)}"></div>
      <div class="field"><label>其他损耗 P_other <span class="unit">W</span></label><input id="pmPOther" type="number" step="0.1" value="${pm?.pOther ?? 0}"></div>
    `;
    grid.insertAdjacentHTML('beforeend', `<div class="field"><label>无倍率表时 α <span class="unit">1/K</span></label><input id="pmCondAlpha" type="number" step="0.0001" value="${Number(pm?.kind === 'mos_split' ? pm.alpha ?? 0.004 : 0.004)}"></div>`);
  }
}

// =========================================================================
// Gerber ZIP Import
// =========================================================================

function showGerberReport(lines, open = false) {
  $('gerberReport').hidden = !lines.length;
  $('gerberReport').open = open && lines.length > 0;
  $('gerberReportItems').replaceChildren(...lines.map((line) => {
    const li = document.createElement('li');
    li.textContent = line;
    return li;
  }));
}

async function importGerberZip(fileOrUint8, displayName = 'Gerber.zip', { isSample = false } = {}) {
  if (store.state.busy) return showToast('当前任务完成后再导入 Gerber');
  try {
    if (projectLibrary && !await projectLibrary.canLeave()) return;
  } catch (error) {
    return showToast(error.message, 5000);
  }
  const seq = ++previewSeq; // Invalidate any in-flight older preview immediately
  showGerberReport([]);
  try {
    setBusy(true, '等候 Gerber 解析');
    await waitForEngineReady();
    setWorkStage('识别铜层、板框和钻孔');

    // 1. Parse ZIP archive in worker BEFORE mutating current project state
    const res = await window.localRequest('/archive', { body: fileOrUint8 });
    const parsed = await res.json();
    const parsedFiles = Array.isArray(parsed.files) ? parsed.files : [];
    showGerberReport([...(parsed.report ?? [])]);
    if (parsedFiles.length > 12) throw Error(`识别到 ${parsedFiles.length} 个铜层，求解器支持 2 至 12 层`);
    if (parsedFiles.length < 2) {
      throw new Error('压缩包中未识别到至少 2 个有效铜层 Gerber 文件');
    }

    const p = store.state.project;
    const newLayers = parsedFiles.length;
    const newCu = Array.from({ length: newLayers }, (_, i) => (i === 0 || i === newLayers - 1 ? 70 : 35));
    const newThick = Math.max(0.4, Number(p.thick || 1.6));
    const recStack = recommendStackup(newThick, newCu, { symmetric: p.stackupSymmetric });
    const newGaps = recStack.gaps;

    // 2. Run initial /preview on candidate Gerber payload to discover exact board w × h
    const probeCell = 2.0;
    const probePayload = buildSolverPayload({
      ...(window.__NATIVE_DESKTOP__ ? { _thermal_cache_scope: '' } : {}),
      files: parsedFiles,
      sources: [], sourcePads: {}, packages: {}, packagePaths: {},
      edge: parsed.edge || null,
      drill: parsed.drill || null,
      pth: parsed.pth !== false,
      parts: parsed.parts || {},
      silkscreen: parsed.silkscreen || { top: null, bottom: null },
      layers: newLayers,
      cu: newCu,
      thick: newThick,
      gaps: newGaps,
      cell: probeCell,
      vias: [],
      pads: [],
      heatsinkBlocks: [],
    }, true);
    setWorkStage('核对板框、层叠与网格');
    let prev = await apiJson('/preview', probePayload);

    const newW = Math.round(prev.w * 100) / 100;
    const newH = Math.round(prev.h * 100) / 100;
    const recMesh = recommendMeshForBoard(newW, newH, prev.layers);

    // Re-preview once if recommended mesh differs so FVM grid & preview stay 1:1
    if (Math.abs(recMesh.cellMm - probeCell) > 1e-4) {
      prev = await apiJson('/preview', { ...probePayload, cell: recMesh.cellMm });
    }
    if (seq !== previewSeq) return;

    const replacingBoard = p.files?.length || p.sources.length || p.probes.length || p.ecu || p.pcba || signalPanel?.getDraft();
    const keepReference = !p.files?.length && p.pcba?.detached;
    if (replacingBoard) projectLibrary?.newBoard(displayName);
    // 3. Atomically replace project Gerber + wipe ALL previous board results, components & hardware
    store.clearResult({ clearBoard: true });
    store.updateView({ selectedComponentRef: null, componentSearch: '' });
    if ($('inCompSearch')) $('inCompSearch').value = '';
    store.state.measuredCsv = null;

    p.files = parsedFiles;
    p.edge = parsed.edge || null;
    p.drill = parsed.drill || null;
    p.pth = parsed.pth !== false;
    p.parts = parsed.parts || {};
    p.silkscreen = parsed.silkscreen || { top: null, bottom: null };
    p.w = newW;
    p.h = newH;
    p.layers = prev.layers;
    p.cu = newCu;
    p.gaps = newGaps;
    p.cell = recMesh.cellMm;

    // Wipe previous board's manual vias, TIM pads, heatsinks, packages, P(T) overrides, and electrical ports
    p.vias = [];
    delete p.ecu;
    if (!keepReference) delete p.pcba;
    p.pads = [];
    p.heatsinkBlocks = [];
    p.nonlinear.powerModels = {};
    if (p.submodel) p.submodel.target_source = '';
    revalidateElectricalPorts(ensureElectrical(), { clearAll: true });

    // Place clean starter sources/probes sized to the newly imported board (zero leftover demo items!)
    const starter = buildStarterBoardItems(newW, newH, prev.layers, isSample);
    p.sources = starter.sources;
    p.sourcePads = {};
    p.packagePaths = {};
    p.sourcePadRefs = {};
    store.state.history = { undo: [], redo: [] };
    p.probes = starter.probes;
    p.packages = starter.packages;
    p.multistage = starter.multistage;

    // Update enclosure dimensions cleanly if user later toggles sealed ECU housing
    p.environment.length = Math.round((newW + 20) * 10) / 10;
    p.environment.width = Math.round((newH + 18) * 10) / 10;

    // 4. Commit fresh board preview & sync 2D + 3D + UI selectors
    store.setBoardPreview(prev);
    store.markProjectDirty('geometry');
    showGerberReport([
      `铜层 ${parsedFiles.length} 个 · ${parsedFiles.map((file) => file.name).join('、')}`,
      `铜厚暂按 ${newCu.join(' / ')} µm 设置。请按板厂成品叠层核对铜厚、介质厚度和孔壁镀铜厚度。`,
      parsed.edge ? `板框 · ${parsed.edge.name}` : '缺少独立板框，使用铜图包围框',
      parsed.drill ? `钻孔 · ${parsed.drill.name}` : '未识别钻孔文件。如有过孔，请将钻孔文件与铜层一起打包后重新导入。',
      ...new Set([...(parsed.report ?? []), ...(prev.notes ?? [])]),
    ], !parsed.edge || !parsed.drill);
    const compCnt = prev.components?.length || 0;
    $('gerberStatus').textContent = `已导入 ${displayName} (${p.w}×${p.h} mm · ${p.layers}L · ${prev.vias?.length || 0} 过孔${compCnt ? ` · ${compCnt} 元件` : ''})`;
    $('hoverBadge2D').textContent = `${displayName} · 就绪`;
    $('pickBadge3D').textContent = `${displayName} · 3D 就绪`;

    if (viewer3d) {
      viewer3d.setBoard(prev, p, store.state.view);
      viewer3d.setThermalField(store.state.result, store.state.view);
      viewer3d.setCameraPreset('iso');
    }

    syncMomentAndCaseSelectors();
    syncFormFromState();
    renderAllViews();
    const cleanNote = isSample ? '' : '，已自动清空热源与测点';
    showToast(`已替换为 ${displayName}（${p.w}×${p.h} mm，${p.layers} 层，${prev.vias?.length || 0} 过孔${compCnt ? `，识别 ${compCnt} 个元件` : ''}${cleanNote}）`);
  } catch (err) {
    showGerberReport([`导入失败 · ${err.message}`, ...Array.from($('gerberReportItems').children, (li) => li.textContent)], true);
    showToast('Gerber 导入失败: ' + err.message, 6000);
  } finally {
    setBusy(false);
  }
}

// =========================================================================
// Event Wiring & Initialization
// =========================================================================

function bindEvents() {
  // Top header actions
  $('btnRunSolve').onclick = runSimulation;
  $('btnReRunStale').onclick = runSimulation;

  const load = async (raw, label, fields) => {
    if (store.state.busy) throw Error('当前任务仍在运行');
    if (raw) validateProjectFile(raw);
    if (raw?.ecu?.enabled && !window.__NATIVE_DESKTOP__) throw Error('含启用的 STEP 外壳，请在 Windows 桌面版打开');
    signalPanel?.validateDraft?.(raw?.workspace?.signal);
    stopTimelinePlayback();
    clearTimeout(recoveryTimer);
    if (fields) store.loadProject(raw, fields);
    else await store.loadArchive(raw);
    signalPanel?.restoreDraft(raw?.workspace?.signal ?? null);
    showGerberReport([]);
    $('gerberStatus').textContent = raw?.files?.length ? `工程含 ${raw.files.length} 个 Gerber 铜层` : '手动矩形板';
    $('hoverBadge2D').textContent = 'L1 · 就绪';
    $('pickBadge3D').textContent = '3D · 就绪';
    $('workOutcome').textContent = '';
    $('verifyHost').textContent = '';
    $('inCompSearch').value = store.state.view.componentSearch = '';
    syncMomentAndCaseSelectors();
    syncFormFromState();
    refreshRunButtonLabel();
    switchResultTab(raw?.savedElectrical ? 'electrical' : 'curves');
    await refreshPreview({ resetCamera: true });
    const { result, electricalRuntime } = store.state;
    const detail = result.fieldData && !thermalGeometry(store.state) ? '板几何不匹配，请重新求解'
      : result.stale || electricalRuntime.stale ? '上次结果已过期，请重新求解'
      : electricalRuntime.decodedMaps ? (result.fieldData ? '已恢复温度场、曲线与电气云图' : '已恢复电气云图')
      : result.fieldData ? '已恢复温度场和曲线'
      : result.data || electricalRuntime.data ? '已恢复结果摘要，完整云图需重新求解' : '';
    showToast(detail ? label + ' · ' + detail : label);
  };

  const external = (raw, label, name) => projectLibrary
    ? projectLibrary.external(raw, label, name) : load(raw, label);
  const showError = err => showToast(err.message, 5500);
  const local = action => () => Promise.resolve().then(action).catch(showError);
  $('btnProjectLibrary').onclick = local(() => projectLibrary.show());
  $('btnNewLocalProject').onclick = local(() => projectLibrary.create());
  $('btnSaveLocalProject').onclick = local(() => projectLibrary.save());
  $('btnSaveAsProject').onclick = local(() => projectLibrary.save(true));

  function setupLibrary() {
    if (projectLibrary) return;
    // This stylesheet and storage API are desktop-only.
    const css = document.createElement('link');
    css.rel = 'stylesheet';
    css.href = '/web/project-library.css';
    document.head.append(css);
    for (const id of ['btnProjectLibrary','btnNewLocalProject','btnSaveLocalProject','btnSaveAsProject',
      'projectLibraryDivider']) $(id).hidden = false;
    $('btnSaveProject').textContent = '导出工程 JSON…';
    $('btnSaveAsProject').title = 'Ctrl+Shift+S';
    const title = document.title;
    projectLibrary = createProjectLibrary({
      store, request: window.desktopProjectRequest, createUI: createProjectLibraryUI,
      onIdentityChange: () => resetThermalScope(store.state.project),
      panel: signalPanel, load, notify: showToast, recover: scheduleRecovery,
      thumbnail: () => store.state.board && boardThumbnail($('canvas2d')),
      onStatus(name, dirty, saving) {
        const caption = (dirty ? '* ' : '') + name;
        document.title = caption + ' · ' + title;
        const mark = $('headerProjectName');
        mark.textContent = name;
        mark.hidden = !name;
        mark.classList.toggle('is-dirty', dirty);
        mark.title = dirty ? `${name} · 有未保存的修改` : name;
        $('btnProjectMenu').title = caption;
        $('btnQuickSave').title = saving ? '正在保存…' : '保存到本地 (Ctrl+S) · ' + caption;
        $('btnSaveLocalProject').disabled = saving;
        $('btnSaveAsProject').disabled = saving;
      },
    });
    window.addEventListener('beforeunload', event => {
      if (!projectLibrary.dirty()) return;
      event.preventDefault();
      event.returnValue = true;
    });
  }
  // setupSignalIntegrity runs immediately after bindEvents in the same tick.
  if (window.__NATIVE_DESKTOP__) queueMicrotask(setupLibrary);
  else window.addEventListener('pcb-desktop-ready', setupLibrary, { once: true });
  window.addEventListener('pcb-desktop-recovered', () => refreshPreview());

  $('btnRecoverProject').onclick = async () => {
    try {
      const saved = await readRecovery();
      if (!saved) throw Error('没有可恢复的副本');
      if (!(await confirmAction('恢复本地副本', `恢复 ${new Date(saved.savedAt).toLocaleString('zh-CN')} 的本地工程？`, '恢复副本', false))) return;
      await external(JSON.parse(saved.project), '已恢复本地工程', '恢复的工程');
    } catch (err) {
      showToast('恢复失败 · ' + err.message, 5000);
    }
  };
  $('btnOpenProject').onclick = () => $('fileOpenProject').click();
  $('fileOpenProject').onchange = async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    try {
      const obj = JSON.parse(await f.text());
      await external(obj, `已打开工程 ${f.name}`, f.name.replace(/\.json$/i, '').slice(0, 120));
    } catch (err) {
      showToast('打开工程失败: ' + err.message, 5000);
    }
    e.target.value = '';
  };

  $('btnSaveProject').onclick = async () => {
    if (projectLibrary) {
      try {
        await projectLibrary.exportFile();
        showToast('已导出当前工程 JSON');
      } catch (error) { showError(error); }
      return;
    }
    saveRecovery(store.serializeProject({ includeSimulation: false })).then(updateRecoveryStatus).catch(() => {});
    const hasResult = Boolean(store.state.result.data);
    let payloadStr;
    try { payloadStr = JSON.stringify(await store.archiveProject()); }
    catch (error) { showError(error); return; }
    const blob = new Blob([payloadStr], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `bldc_thermal_v1_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast(hasResult ? '工程配置与仿真结果已保存导出' : '工程文件已导出');
  };

  $('btnLoadSampleZip').onclick = async () => {
    try {
      let buf;
      if (typeof window.__SAMPLE_BLDC_ZIP_B64__ === 'string' && window.__SAMPLE_BLDC_ZIP_B64__.length > 0) {
        const bin = atob(window.__SAMPLE_BLDC_ZIP_B64__);
        buf = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
      } else {
        const resp = await fetch('/sample/BLDC.zip');
        if (!resp.ok) throw new Error('无法获取示例包');
        buf = new Uint8Array(await resp.arrayBuffer());
      }
      await importGerberZip(buf, 'BLDC.zip (示例)', { isSample: true });
    } catch (err) {
      showToast('示例 Gerber 加载失败: ' + err.message, 5000);
    }
  };

  $('btnResetDemo').onclick = local(() => external(null, '已恢复默认 4 层 BLDC 三相桥示例', 'BLDC 三相桥示例'));

  $('btnGuide').onclick = () => $('dlgGuide').showModal();

  setupDialogs();

  // Gerber dropzone & picker
  $('btnPickGerber').onclick = () => $('fileGerber').click();
  $('fileGerber').onchange = (e) => {
    const f = e.target.files?.[0];
    if (f) importGerberZip(f, f.name);
    e.target.value = '';
  };
  const dz = $('gerberDropzone');
  dz.ondragover = (e) => {
    e.preventDefault();
    dz.classList.add('dragover');
  };
  dz.ondragleave = () => dz.classList.remove('dragover');
  dz.ondrop = (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    const f = e.dataTransfer?.files?.[0];
    if (f) importGerberZip(f, f.name);
  };

  $('selComponentType').onchange = renderComponentsPanel;
  if ($('inCompSearch')) {
    $('inCompSearch').oninput = () => {
      store.updateView({ componentSearch: $('inCompSearch').value });
      renderComponentsPanel();
    };
  }
  const compPickerDlg = $('dlgComponentPicker');
  const renderComponentPicker = () => {
    const tbody = $('tbodyCompPicker');
    const countEl = $('compPickerCount');
    if (!tbody || !compPickerDlg) return;
    const allComps = store.state.board?.components || [];
    const q = ($('inCompPickerSearch')?.value || '').trim().toLowerCase();
    const cat = $('selCompPickerType')?.value || 'all';
    const listed = cat === 'all'
      ? allComps
      : cat === 'power'
        ? allComps.filter((c) => ['mos', 'ic', 'shunt'].includes(componentCategory(c)))
        : allComps.filter((c) => componentCategory(c) === cat);
    const filtered = q
      ? listed.filter((c) =>
          String(c.ref || '').toLowerCase().includes(q) ||
          String(c.label || '').toLowerCase().includes(q) ||
          String(c.source || '').toLowerCase().includes(q)
        )
      : listed;
    if (countEl) countEl.textContent = `${filtered.length}/${allComps.length} 项`;
    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:18px;">未匹配到元件位号或型号</td></tr>';
      return;
    }
    const catNames = { mos: 'MOS/IGBT', ic: '功率芯片', shunt: '分流电阻', pad: '焊盘', other: '其他' };
    tbody.innerHTML = filtered.slice(0, 400).map((c, idx) => {
      const side = c.layer === 1 ? 'L1 顶' : `L${c.layer}`;
      const pad = largeThermalPad(c);
      const escRef = escapeHtml(c.ref);
      const catLbl = catNames[componentCategory(c)] || '其他';
      const subLbl = c.label && c.label !== c.ref ? `${escapeHtml(c.label)} · ${catLbl}` : catLbl;
      const padCount = Number(c.pad_count || c.pads?.length || 0);
      return `<tr data-cp-idx="${idx}">
        <td class="mono" style="font-weight:600;">${escRef}</td>
        <td>${subLbl}</td>
        <td class="mono">${side}</td>
        <td class="mono">${c.w.toFixed(2)}×${c.h.toFixed(2)}</td>
        <td class="mono">${padCount || '—'}</td>
        <td class="mono">(${c.x.toFixed(2)}, ${c.y.toFixed(2)})</td>
        <td><div class="row-bar cp-actions">
          <button type="button" class="btn btn-xs cp-locate">定位</button>
          ${c.pads?.length > 1 ? '<button type="button" class="btn btn-xs cp-multi">多焊盘</button>' : ''}
          ${pad ? '<button type="button" class="btn btn-xs cp-large">+大焊盘</button>' : ''}
          <button type="button" class="btn btn-xs cp-src">+热源</button>
          <button type="button" class="btn btn-xs cp-prb">+测点</button>
        </div></td>
      </tr>`;
    }).join('');
    const shown = filtered.slice(0, 400);
    tbody.querySelectorAll('tr[data-cp-idx]').forEach((tr) => {
      const comp = shown[Number(tr.dataset.cpIdx)];
      if (!comp) return;
      tr.querySelector('.cp-locate')?.addEventListener('click', () => {
        compPickerDlg.close();
        focusComponentIn2D(comp);
      });
      tr.querySelector('.cp-multi')?.addEventListener('click', () => {
        compPickerDlg.close();
        configureComponentPads(comp);
      });
      tr.querySelector('.cp-large')?.addEventListener('click', () => {
        convertComponentToSource(comp, largeMosPad(comp));
      });
      tr.querySelector('.cp-src')?.addEventListener('click', () => {
        convertComponentToSource(comp, null);
      });
      tr.querySelector('.cp-prb')?.addEventListener('click', () => {
        convertComponentToProbe(comp);
      });
    });
  };
  if ($('btnExpandComponents') && compPickerDlg) {
    $('btnExpandComponents').onclick = () => {
      if ($('inCompPickerSearch')) $('inCompPickerSearch').value = $('inCompSearch')?.value || '';
      if ($('selCompPickerType')) $('selCompPickerType').value = $('selComponentType')?.value || 'all';
      renderComponentPicker();
      compPickerDlg.showModal();
    };
    $('inCompPickerSearch')?.addEventListener('input', renderComponentPicker);
    $('selCompPickerType')?.addEventListener('change', renderComponentPicker);
    compPickerDlg.querySelectorAll('.modal-close').forEach((b) => {
      b.onclick = () => compPickerDlg.close();
    });
  }

  // Board geometry & stackup
  const bindNum = (id, setter, needsPreview = false) => {
    $(id).onchange = () => {
      const v = Number($(id).value);
      if (!Number.isFinite(v)) return;
      if (['inBoardW','inBoardH'].includes(id)) {
        const p = store.state.project;
        const axis = id === 'inBoardW' ? 2 : 3;
        const extent = Math.max(10, Math.min(200, v));
        if (p.sources.some(row=>Object.hasOwn(p.sourcePads, row[0]) && row[axis] + row[axis+2]/2 > extent+1e-7)) {
          $(id).value = axis === 2 ? p.w : p.h;
          showToast('板框将截断已确认的焊盘，请先调整对应器件');
          return;
        }
      }
      setter(v);
      store.markProjectDirty('project');
      syncFormFromState();
      if (needsPreview) refreshPreview();
      else renderAllViews();
    };
  };

  bindNum(
    'inBoardW',
    (v) => {
      const p = store.state.project;
      p.w = Math.max(10, Math.min(200, v));
      const rv = revalidateElectricalPorts(ensureElectrical(), { layers: p.layers, w: p.w, h: p.h });
      if (rv.cleared) showToast(rv.reason, 4500);
    },
    true
  );
  bindNum(
    'inBoardH',
    (v) => {
      const p = store.state.project;
      p.h = Math.max(10, Math.min(200, v));
      const rv = revalidateElectricalPorts(ensureElectrical(), { layers: p.layers, w: p.w, h: p.h });
      if (rv.cleared) showToast(rv.reason, 4500);
    },
    true
  );
  bindNum(
    'inBoardThick',
    (v) => {
      const p = store.state.project;
      p.thick = Math.max(0.4, Math.min(6, v));
      const rec = recommendStackup(p.thick, p.cu, { symmetric: p.stackupSymmetric });
      if (rec.valid) p.gaps = rec.gaps;
    },
    true
  );
  bindNum('inViaD', (v) => (store.state.project.viaD = Math.max(0.1, v)));
  bindNum('inViaWall', (v) => (store.state.project.viaWall = Math.max(5, v)));

  $('selLayers').onchange = () => {
    const p = store.state.project;
    const L = Number($('selLayers').value);
    if (L !== p.layers && Object.keys(p.sourcePads).length) {
      $('selLayers').value = String(p.layers);
      showToast('切换叠层会移除器件定位，请先删除多焊盘热源或改为普通热源');
      return;
    }
    if (p.files && p.files.length > 0 && L !== p.files.length) {
      // Clear Gerber files cleanly when user manually overrides layer count
      p.files = [];
      delete p.ecu;
      if (p.pcba) { p.pcba.detached = true; p.pcba.visible = false; store.emit('pcba'); }
      p.edge = null;
      p.drill = null;
      p.parts = {};
      p.silkscreen = { top: null, bottom: null };
      $('gerberStatus').textContent = '已切换为手动矩形板（如需使用 Gerber 请重新导入）';
      store.clearResult({ clearBoard: true });
      syncMomentAndCaseSelectors();
    }
    p.layers = L;
    p.cu = Array.from({ length: L }, (_, i) => (i === 0 || i === L - 1 ? 70 : 35));
    const rec = recommendStackup(p.thick, p.cu, { symmetric: p.stackupSymmetric });
    p.gaps = rec.gaps;
    // Keep sources/probes within layer count
    p.sources.forEach((s) => (s[1] = Math.min(L, s[1])));
    p.probes.forEach((pr) => (pr[1] = Math.min(L, pr[1])));
    const rv = revalidateElectricalPorts(ensureElectrical(), { layers: L, w: p.w, h: p.h });
    if (rv.cleared) showToast(rv.reason, 4500);
    store.markProjectDirty();
    syncFormFromState();
    refreshPreview({ resetCamera: true });
  };

  $('selCuPreset').onchange = () => {
    const p = store.state.project;
    const preset = $('selCuPreset').value;
    if (preset === 'custom') return;
    const map = {
      '2oz_1oz': (i, L) => (i === 0 || i === L - 1 ? 70 : 35),
      '2oz_all': () => 70,
      '3oz_2oz': (i, L) => (i === 0 || i === L - 1 ? 105 : 70),
      '1oz_all': () => 35,
    };
    const fn = map[preset];
    if (fn) {
      p.cu = Array.from({ length: p.layers }, (_, i) => fn(i, p.layers));
      const rec = recommendStackup(p.thick, p.cu, { symmetric: p.stackupSymmetric });
      if (rec.valid) p.gaps = rec.gaps;
      store.markProjectDirty();
      syncFormFromState();
      refreshPreview();
    }
  };

  $('chkSymmetric').onchange = () => {
    store.state.project.stackupSymmetric = $('chkSymmetric').checked;
    if (store.state.project.stackupSymmetric) {
      const rec = recommendStackup(store.state.project.thick, store.state.project.cu, { symmetric: true });
      if (rec.valid) store.state.project.gaps = rec.gaps;
    }
    store.markProjectDirty();
    renderStackupEditor();
  };

  $('btnRecommendStackup').onclick = () => {
    const p = store.state.project;
    const rec = recommendStackup(p.thick, p.cu, { symmetric: p.stackupSymmetric });
    p.gaps = rec.gaps;
    store.markProjectDirty();
    renderStackupEditor();
    refreshPreview();
    showToast(`已应用推荐叠层：${rec.message}`);
  };

  // Materials & Nonlinear
  $('btnApplyMatPreset').onclick = () => {
    const preset = MATERIAL_PRESETS[$('selMatPreset').value];
    if (!preset) return;
    Object.assign(store.state.project, {
      kCu: preset.kCu,
      kFr4: preset.kFr4,
      kZ: preset.kZ,
      rho: preset.rho,
      cp: preset.cp,
      rhoCu: preset.rhoCu,
      cpCu: preset.cpCu,
    });
    store.markProjectDirty();
    syncFormFromState();
    showToast(`已应用材料预设：${preset.label}`);
  };

  bindNum('inKCu', (v) => (store.state.project.kCu = v));
  bindNum('inKFr4', (v) => (store.state.project.kFr4 = v));
  bindNum('inKZ', (v) => (store.state.project.kZ = v));
  bindNum('inRho', (v) => (store.state.project.rho = v));
  bindNum('inCp', (v) => (store.state.project.cp = v));
  bindNum('inRhoCu', (v) => (store.state.project.rhoCu = v));
  bindNum('inCpCu', (v) => (store.state.project.cpCu = v));

  $('chkNonlinear').onchange = () => {
    const p = store.state.project;
    p.nonlinear.enabled = $('chkNonlinear').checked;
    if (p.nonlinear.enabled) {
      p.mode = 'load';
      // Ensure at least copper k(T) is active if user hasn't configured anything yet
      if (
        p.independent_pitch_mm == null &&
        !p.nonlinear.copperK.enabled &&
        !p.nonlinear.radiation.enabled &&
        !p.nonlinear.autoNaturalConv &&
        Object.keys(p.nonlinear.powerModels || {}).length === 0
      ) {
        p.nonlinear.copperK.enabled = true;
      }
    }
    store.markProjectDirty();
    syncFormFromState();
  };
  $('chkCopperK').onchange = () => {
    store.state.project.nonlinear.copperK.enabled = $('chkCopperK').checked;
    store.markProjectDirty();
  };
  bindNum('inKRef', (v) => (store.state.project.nonlinear.copperK.kRef = v));
  bindNum('inAK', (v) => (store.state.project.nonlinear.copperK.aK = v));
  $('selKLevel').onchange = () => {
    store.state.project.nonlinear.copperK.level = Number($('selKLevel').value);
    store.markProjectDirty();
  };
  $('selConvInputMode').onchange = () => {
    const mode = $('selConvInputMode').value;
    store.state.project.nonlinear.convectionInputMode = mode;
    if (mode === 'combined') {
      store.state.project.nonlinear.radiation.enabled = false;
    }
    store.markProjectDirty();
    syncFormFromState();
  };
  bindNum('inEmissivity', (v) => (store.state.project.nonlinear.radiation.emissivity = v));
  $('chkRadiation').onchange = () => {
    const nl = store.state.project.nonlinear;
    if (nl.autoNaturalConv) nl.autoRadiation = $('chkRadiation').checked;
    else nl.radiation.enabled = $('chkRadiation').checked;
    store.markProjectDirty();
  };
  $('chkAutoNatConv').onchange = () => {
    const nl = store.state.project.nonlinear;
    nl.autoNaturalConv = $('chkAutoNatConv').checked;
    store.markProjectDirty();
    syncFormFromState();
  };
  $('selNatOrientation').onchange = () => {
    store.state.project.nonlinear.orientation = $('selNatOrientation').value;
    store.markProjectDirty();
  };
  $('chkTimOcc').onchange = () => {
    store.state.project.nonlinear.deductTimOcclusion = $('chkTimOcc').checked;
    store.markProjectDirty();
  };
  bindNum('inTolT', (v) => (store.state.project.nonlinear.tolT = v));
  bindNum('inRelax', (v) => (store.state.project.nonlinear.relax = v));
  bindNum('inTLimit', (v) => (store.state.project.nonlinear.tLimitC = v));

  // Boundaries & Convection Presets
  const applyConvPreset = (key) => {
    const check = validateEnvironmentCombo(store.state.project.environment?.mode, key);
    if (!check.ok) {
      showToast(check.message, 5000);
      return;
    }
    const pr = CONVECTION_PRESETS[key];
    Object.assign(store.state.project, { topH: pr.topH, botH: pr.botH, sideH: pr.sideH });
    store.markProjectDirty();
    syncFormFromState();
    if (viewer3d) viewer3d.setBoard(store.state.board, store.state.project, store.state.view);
    showToast(`已应用对流预设：${pr.label}`);
  };
  $('btnConvBare').onclick = () => applyConvPreset('bare_natural');
  $('btnConvSealed').onclick = () => applyConvPreset('sealed_cavity');
  $('btnConvFan').onclick = () => applyConvPreset('mild_airflow');

  bindNum('inAmbient', (v) => (store.state.project.ambient = v));
  bindNum('inTopH', (v) => (store.state.project.topH = v), true);
  bindNum('inBotH', (v) => (store.state.project.botH = v), true);
  bindNum('inSideH', (v) => (store.state.project.sideH = v), true);

  $('selEnvMode').onchange = () => {
    const nextMode = $('selEnvMode').value;
    const env = store.state.project.environment;
    const prevMode = env.mode === 'sealed' ? 'metal' : env.mode;
    env.mode = nextMode;
    if ((nextMode === 'plastic' || nextMode === 'metal') && prevMode !== nextMode) {
      const preset = ENCLOSURE_MATERIAL_PRESETS[nextMode];
      if (preset) Object.assign(env, preset);
    }
    store.markProjectDirty();
    syncFormFromState();
    if (viewer3d) viewer3d.setBoard(store.state.board, store.state.project, store.state.view);
    refreshPreview();
  };
  bindNum('inEncL', (v) => (store.state.project.environment.length = v), true);
  bindNum('inEncW', (v) => (store.state.project.environment.width = v), true);
  bindNum('inEncH', (v) => { store.state.project.environment.height = v; syncFormFromState(); }, true);
  bindNum('inEncWall', (v) => { store.state.project.environment.wall = v; syncFormFromState(); });
  bindNum('inEncTopGap', (v) => { store.state.project.environment.topGap = Math.max(0, v); syncFormFromState(); }, true);
  bindNum('inEncBotGap', (v) => { store.state.project.environment.botGap = Math.max(0, v); syncFormFromState(); }, true);
  if ($('inEncInH')) bindNum('inEncInH', (v) => (store.state.project.environment.inside = Math.max(0.1, v)));
  bindNum('inEncOutH', (v) => (store.state.project.environment.outH = Math.max(0.1, v)));
  bindNum('inEncWallK', (v) => (store.state.project.environment.wallK = Math.max(0.01, v)));
  if ($('inEncWallRho')) bindNum('inEncWallRho', (v) => (store.state.project.environment.wallRho = Math.max(100, v)));
  if ($('inEncWallCp')) bindNum('inEncWallCp', (v) => (store.state.project.environment.wallCp = Math.max(100, v)));
  if ($('inEncBaseG')) bindNum('inEncBaseG', (v) => (store.state.project.environment.base = Math.max(0, v)));
  if ($('inEncGrams')) bindNum('inEncGrams', (v) => (store.state.project.environment.grams = Math.max(0, v)));

  // Heatsink Wizard
  $('btnOpenHeatsinkWizard').onclick = () => openHeatsinkWizard();
  $('hsPickRect').onclick = () => {
    if (!heatsinkDraft || heatsinkDraft.multi) return;
    heatsinkDraft.picking = true;
    $('dlgHeatsink').close();
    if (store.state.view.viewportTab !== '2d') $('tabView2D').click();
    const layer = $('hsLayer').value === 'top' ? 0 : store.state.project.layers-1;
    store.updateView({activeLayer:layer, tool2d:'heatsink'});
    renderLayerStrip();
    editor2d.render(store.state);
  };
  $('dlgHeatsink').addEventListener('close', () => {
    if (!$('dlgHeatsink').open && !heatsinkDraft?.picking) heatsinkDraft = null;
  });
  ['hsX', 'hsY', 'hsW', 'hsH', 'hsTimT', 'hsTimK', 'hsTimRc', 'hsMat', 'hsBlkH', 'hsMassG', 'hsRSink'].forEach((id) => {
    $(id).oninput = updateHeatsinkPreview;
  });
  $('btnConfirmHeatsink').onclick = () => {
    const p = store.state.project;
    const input = updateHeatsinkPreview();
    if (!input || heatsinkDraft?.project !== p) return;
    const { mat, area, calc } = input;
    const { index, block, multi } = heatsinkDraft;
    const layer = $('hsLayer').value === 'top' ? 1 : p.layers;
    const dynamic = $('hsDynamic').value === 'dynamic';
    const geometry = ['hsX', 'hsY', 'hsW', 'hsH'].map(id => $(id).valueAsNumber);
    const film = dynamic ? calc.hTimOnly : calc.hEq;

    store.pushUndo();
    const saved = {
      ...block,
      name: $('hsName').value.trim() || nextRegionName(p.heatsinkBlocks.map(b => [b.name]), 'HS'),
      dynamic,
      area_mm2: area,
      tim_thick_mm: Number($('hsTimT').value),
      tim_k: Number($('hsTimK').value),
      tim_contact_r: Number($('hsTimRc').value),
      block_height_mm: Number($('hsBlkH').value),
      block_k: mat.k,
      mass_g: Number($('hsMassG').value),
      cp: mat.cp,
      r_sink_K_W: Number($('hsRSink').value),
      pads: multi ? block.pads.map(pad => [...pad.slice(0, 5), film, ...pad.slice(6)]) : [[layer, ...geometry, film]],
    };
    if (index === null) p.heatsinkBlocks.push(saved);
    else p.heatsinkBlocks[index] = saved;
    $('dlgHeatsink').close();
    store.markProjectDirty('geometry');
    renderHeatsinkList();
    refreshPreview();
    showToast(index === null ? '已添加散热片' : '已更新散热片');
  };

  // Sources, Probes, Packages, Power CSV, Shunt Helper
  $('btnAddSource').onclick = () => {
    const p = store.state.project;
    if (p.sources.length >= 24) return showToast('热源数量已达 24 个上限');
    store.pushUndo();
    const { x, y, a, c } = fitRegion(p.w / 2, p.h / 2, 6, 5, p.w, p.h);
    p.sources.push([nextRegionName(p.sources, 'U'), store.state.view.activeLayer + 1, x, y, a, c, 3]);
    store.markProjectDirty();
    syncFormFromState();
    renderAllViews();
  };
  if ($('btnClearSources')) {
    $('btnClearSources').onclick = async () => {
      const p = store.state.project;
      if (!p.sources.length) return showToast('当前热源列表已为空');
      if (!(await confirmAction('清空热源', `清空全部 ${p.sources.length} 个热源？关联的功耗模型、焊盘与封装绑定也会移除。`, '清空热源')) ||
          p !== store.state.project) return;
      store.pushUndo();
      p.sources = [];
      const pruned = pruneOrphanedSourceBindings(p);
      if (store.state.view.selectedItem?.kind === 'source') {
        store.updateView({ selectedItem: null });
      }
      store.markProjectDirty();
      syncFormFromState();
      renderAllViews();
      showToast(
        pruned.removedPackages > 0
          ? `已清空所有热源，并同步清理 ${pruned.removedPackages} 项失效 Cauer 封装绑定`
          : p.independent_dc ? '已清空器件热源，板铜损耗仍已启用' : '已清空所有热源（仿真前请重新添加至少 1 个热源）'
      );
    };
  }
  $('btnAddProbe').onclick = () => {
    const p = store.state.project;
    if (p.probes.length >= 24) return showToast('测温点数量已达 24 个上限');
    store.pushUndo();
    const { x, y, a, c } = fitRegion(p.w / 2, p.h / 2, 1.5, 1.5, p.w, p.h);
    p.probes.push([nextRegionName(p.probes, 'P'), store.state.view.activeLayer + 1, x, y, a, c]);
    store.markProjectDirty();
    syncFormFromState();
    renderAllViews();
  };
  if ($('btnClearProbes')) {
    $('btnClearProbes').onclick = async () => {
      const p = store.state.project;
      if (!p.probes.length) return showToast('当前测温点列表已为空');
      if (!(await confirmAction('清空测温点', `清空全部 ${p.probes.length} 个测温点？仍可仿真全板温度场。`, '清空测温点')) ||
          p !== store.state.project) return;
      store.pushUndo();
      p.probes = [];
      if (store.state.view.selectedItem?.kind === 'probe') {
        store.updateView({ selectedItem: null });
      }
      store.markProjectDirty();
      syncFormFromState();
      renderAllViews();
      showToast('已清空所有测温点（仍可直接仿真全板温度场）');
    };
  }
  $('btnGenEdgeProbes').onclick = () => {
    const p = store.state.project;
    if (!p.sources.length) return showToast('请先添加至少 1 个发热源后再生成边缘测点');
    store.pushUndo();
    const added = [];
    for (const s of p.sources) {
      const name = `${s[0]}_edge`;
      if (p.probes.some((pr) => pr[0] === name)) continue;
      const ex = Math.min(p.w - 1.5, s[2] + s[4] / 2 + 0.8);
      p.probes.push([name, s[1], Math.round(ex * 100) / 100, s[3], 1.5, 1.5]);
      added.push(name);
      if (p.probes.length >= 24) break;
    }
    store.markProjectDirty();
    syncFormFromState();
    renderAllViews();
    showToast(added.length ? `已为 ${added.length} 个热源生成焊盘边缘测点` : '所有热源已有边缘测点');
  };

  const bindAddCauer = (order) => {
    const p = store.state.project;
    if (!p.sources.length) return showToast('请先添加发热源后再绑定 Cauer 封装');
    const boundNames = new Set([...(p.packages || []).map(getPackageName), ...Object.keys(p.packagePaths || {})]);
    const nextSrc = p.sources.find((s) => !boundNames.has(s[0])) || p.sources[0];
    openCauerModal(nextSrc[0], order);
  };
  $('btnAddPkg').onclick = () => bindAddCauer(4);
  if ($('btnAddPkg6')) $('btnAddPkg6').onclick = () => bindAddCauer(6);
  if ($('btnBindAllMosCauer')) {
    $('btnBindAllMosCauer').onclick = () => {
      const p = store.state.project;
      if (!p.sources.length) return showToast('请先添加发热源后再绑定 Cauer 封装');
      const boundNames = new Set([...(p.packages || []).map(getPackageName), ...Object.keys(p.packagePaths || {})]);
      let added = 0;
      store.pushUndo();
      for (const s of p.sources) {
        const name = String(s[0] || '');
        if (/^(Q\d|U\d|MOS|FET)/i.test(name) && !boundNames.has(name)) {
          p.packages.push(createCauerPackage(name, 4));
          boundNames.add(name);
          added++;
        }
      }
      if (!added) {
        return showToast('所有 MOS 热源均已绑定 Cauer 封装');
      }
      store.markProjectDirty();
      syncFormFromState();
      showToast(`已为 ${added} 个 MOS 热源批量绑定 4 阶 Cauer（功率注入结 Tj）`);
    };
  }
  if ($('cauerSrcSelect')) {
    cauerLibrary = setupPackageLibrary({
      getDraft: () => cauerDraftStages,
      setDraft: (stages) => {
        cauerDraftStages = stages;
        $('fosterConvMsg').textContent = '';
        renderCauerStagesEditor();
      },
    });
    $('cauerSrcSelect').onchange = () => {
      const target = $('cauerSrcSelect').value;
      const existing = (store.state.project.packages || []).map(normalizeCauerPackage).find((pkg) => pkg && pkg.name === target);
      cauerDraftStages = existing
        ? existing.stages.map(([r, c]) => [Number(r), Number(c)])
        : createCauerPackage(target, 4).stages;
      $('fosterConvMsg').textContent = '';
      cauerLibrary.refresh();
      renderCauerStagesEditor();
    };
  }
  for (const order of [2, 4, 6]) {
    const btn = $(`btnCauerPreset${order}`);
    if (btn) {
      btn.onclick = () => {
        cauerDraftStages = CAUER_PRESETS[order].stages.map(([r, c]) => [Number(r), Number(c)]);
        renderCauerStagesEditor();
      };
    }
  }
  $('btnCauerBuk7Q6R0').onclick = () => {
    cauerDraftStages = BUK7Q6R0_CAUER.map(([r,c]) => [r,c]);
    $('fosterConvMsg').textContent = '';
    renderCauerStagesEditor();
  };
  if ($('btnCauerAddStage')) {
    $('btnCauerAddStage').onclick = () => {
      if (cauerDraftStages.length >= CAUER_MAX_STAGES) return;
      const last = cauerDraftStages[cauerDraftStages.length - 1] || [0.4, 0.05];
      cauerDraftStages.push([Number((last[0] * 1.1).toFixed(4)), Number((last[1] * 2.5).toFixed(5))]);
      renderCauerStagesEditor();
    };
  }
  if ($('btnConvertFoster')) {
    $('btnConvertFoster').onclick = () => {
      const msg = $('fosterConvMsg');
      const lines = ($('txtFosterInput')?.value || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      try {
        const csv = ['R_K_W,tau_s', ...lines.map((line) => line.includes(',') ? line : line.replace(/[\s;]+/g, ','))].join('\n');
        const [model] = parsePackageLibrary(csv);
        cauerDraftStages = model.stages;
        renderCauerStagesEditor();
        const errorPct = (model.conversion.maxRelativeError * 100).toExponential(1);
        if (msg) msg.textContent = `已转换为 ${model.stages.length} 阶 Cauer · 采样误差 ${errorPct}%`;
      } catch (err) {
        if (msg) msg.textContent = `转换失败：${err.message}`;
      }
    };
  }
  if ($('btnSaveCauer')) {
    $('btnSaveCauer').onclick = () => {
      const p = store.state.project;
      const name = $('cauerSrcSelect').value;
      if (Object.hasOwn(p.packagePaths || {}, name)) return showToast('该器件已使用多端热模型');
      const validStages = cauerDraftStages
        .map(([r, c]) => [Number(r), Number(c)])
        .filter(([r, c]) => Number.isFinite(r) && Number.isFinite(c) && r > 0 && c > 0);
      if (!name || !validStages.length) {
        return showToast('请填写至少 1 级有效的正值 R_i / C_i 参数');
      }
      if (validStages.length !== cauerDraftStages.length) {
        return showToast('存在零/负/无效的 R_i 或 C_i，请检查后再保存');
      }
      store.pushUndo();
      const idx = (p.packages || []).findIndex((row) => getPackageName(row) === name);
      const nextObj = { name, stages: validStages };
      if (idx >= 0) p.packages[idx] = nextObj;
      else p.packages.push(nextObj);
      $('dlgCauer').close();
      store.markProjectDirty();
      syncFormFromState();
      showToast(`已保存 ${name} 的 ${validStages.length} 阶 Cauer 结温模型（功率注入结 Tj）`);
    };
  }

  // Power P(T) CSV & Single Model Modal
  $('btnImportPowerCsv').onclick = () => {
    if (!store.state.project.sources.length) return showToast('请先添加发热源后再配置 P(T) 温漂模型');
    openPowerModelModal(store.state.project.sources[0]?.[0], 'csv');
  };
  $('btnPickPowerCsvFile').onclick = () => $('filePowerCsv').click();
  $('filePowerCsv').onchange = async (e) => {
    const f = e.target.files?.[0];
    if (f) $('txtPowerCsv').value = await f.text();
    e.target.value = '';
  };
  $('btnApplyPowerCsv').onclick = () => {
    const parsed = parsePowerCsv($('txtPowerCsv').value, $('pmMeasuredMode').value);
    const p = store.state.project;
    const names = new Set(p.sources.map(row => row[0]));
    for (const ref of Object.keys(parsed.models)) {
      if (!names.has(ref)) {
        parsed.warnings.push(`未找到热源 ${ref}，已跳过`);
        delete parsed.models[ref];
      }
    }
    const count = Object.keys(parsed.models).length;
    if (!count) {
      $('csvFitSummary').textContent = parsed.warnings.join('；') || '未解析到有效模型';
      return;
    }
    Object.assign(p.nonlinear.powerModels, parsed.models);
    p.nonlinear.enabled = true;
    p.mode = 'load';
    const fitLines = Object.entries(parsed.models).map(([ref, m]) => {
      if (m.kind === 'power_table') return `${ref} 查表 · ${m.powerTable.length} 点 · ${m.tempNode === 'Pad' ? '焊盘' : '结温'}`;
      const slope = m.kind === 'beta' ? `β=${m.beta} W/K` : `α=${m.alpha}/K`;
      const fit = m.r2 !== undefined ? `，R²=${m.r2}，最大残差 ${formatHeatPower(m.maxResidual, 4)}` : '';
      return `${ref} P0=${m.p0} W，${slope}，${m.tempNode}${fit}`;
    });
    $('csvFitSummary').textContent = `已导入 ${count} 个器件：${fitLines.join(' | ')}${
      parsed.warnings.length ? ' · 提示: ' + parsed.warnings.join('；') : ''
    }`;
    store.markProjectDirty();
    syncFormFromState();
    if (!Object.hasOwn(parsed.models, $('pmSrcSelect').value)) $('pmSrcSelect').value = Object.keys(parsed.models)[0];
    loadSinglePowerModelForm($('pmSrcSelect').value);
    selectPowerTab('single');
    $('pmStatus').textContent = `已导入 ${count} 个模型并启用非线性求解` +
      (parsed.warnings.length ? ` · ${parsed.warnings.length} 条提示，请查看 CSV 页` : '');
  };
  $('pmSrcSelect').onchange = () => loadSinglePowerModelForm($('pmSrcSelect').value);
  $('pmPowerTable').oninput = $('pmTestTemperature').oninput = previewPowerTable;
  $('pmNode').onchange = updatePowerFeedbackNote;
  $('pmKind').onchange = () => {
    const name = $('pmSrcSelect').value;
    const src = store.state.project.sources.find((s) => s[0] === name);
    renderPmParamFields(src ? Number(src[6]) : 4, store.state.project.nonlinear.powerModels?.[name]);
  };
  $('btnSaveSinglePm').onclick = () => {
    const p = store.state.project;
    const error = message => {
      $('pmStatus').dataset.state = 'invalid';
      $('pmStatus').textContent = message;
    };
    const name = $('pmSrcSelect').value;
    const kind = $('pmKind').value;
    if (kind === 'off') {
      delete p.nonlinear.powerModels[name];
    } else {
      const tRef = $('pmTRef').valueAsNumber;
      if (!Number.isFinite(tRef) && (kind !== 'power_table' || p.runMode === 'multistage'))
        return error('请填写参考温度');
      const model = {
        enabled: true,
        kind,
        tempNode: $('pmNode').value,
        tRef: Number.isFinite(tRef) ? tRef : 25,
      };
      if (kind === 'power_table') {
        try {
          model.powerTable = parsePowerTable($('pmPowerTable').value);
          if (p.runMode === 'multistage') {
            const ref = lookupPower(model.powerTable, tRef);
            if (ref.clamped || ref.watts <= 0) throw Error('多阶段工况需要表内参考温度，且对应功耗须大于零');
          }
        } catch (err) {
          $('pmTablePreview').dataset.state = 'invalid';
          $('pmTablePreview').textContent = err.message;
          return error(err.message);
        }
      } else if (kind === 'alpha') {
        model.p0 = Number($('pmP0').value);
        model.alpha = Number($('pmAlpha').value);
      } else if (kind === 'beta') {
        model.p0 = Number($('pmP0').value);
        model.beta = Number($('pmBeta').value);
      } else {
        model.pCond = Number($('pmPCond').value);
        model.pSw = Number($('pmPSw').value);
        model.pOther = Number($('pmPOther').value);
        model.alpha = $('pmCondAlpha').valueAsNumber;
        try {
          model.krTable = parseRdsOnTable($('pmKrTable').value);
        } catch (err) {
          return error(err.message);
        }
      }
      if ([...$('pmParamsGrid').querySelectorAll('input')].some(el => !Number.isFinite(el.valueAsNumber)))
        return error('请填写完整的功耗参数');
      if ([model.pCond, model.pSw, model.pOther, model.p0].some(v => v < 0))
        return error('基准功耗和各项损耗不能为负');
      p.nonlinear.powerModels[name] = model;
      p.nonlinear.enabled = true;
      p.mode = 'load';
    }
    store.markProjectDirty();
    syncFormFromState();
    $('pmStatus').dataset.state = 'ok';
    $('pmStatus').textContent = `已保存 ${name} 的功耗温漂模型`;
  };

  // Shunt I^2R helper
  const updateShuntPreview = () => {
    const p = store.state.project;
    const row = p.sources[$('shuntTarget').selectedIndex];
    const button = $('btnApplyShunt');
    try {
      if (!row) throw new Error('请选择写入热源');
      const entry = shuntPowerInput($('shuntI').valueAsNumber, $('shuntR').valueAsNumber,
                                    p.nonlinear.powerModels?.[row[0]]);
      const note = entry.model ? `，请使用 ${entry.model.tRef ?? 25} °C 下的阻值` : '';
      $('shuntResult').textContent = `P = I²·R = ${Number(entry.watts.toPrecision(9))} W${note}`;
      button.textContent = entry.model ? '写入功耗并同步 P0' : '写入功耗';
      $('shuntStatus').textContent = row[0] + ' · ' + Number(entry.watts.toPrecision(9)) + ' W';
      button.disabled = false;
      return {row, ...entry};
    } catch (error) {
      $('shuntResult').textContent = error.message;
      $('shuntStatus').textContent = '请检查输入参数';
      button.disabled = true;
      return null;
    }
  };
  $('btnShuntCalc').onclick = () => {
    const p = store.state.project;
    if (!p.sources.length) return showToast('请先添加至少 1 个发热源后再写入分流电阻功耗');
    $('shuntTarget').innerHTML = p.sources
      .map((s, i) => `<option value="${i}" ${/^r/i.test(s[0]) ? 'selected' : ''}>${escapeHtml(s[0])}</option>`)
      .join('');
    updateShuntPreview();
    $('dlgShunt').showModal();
  };
  $('shuntI').oninput = updateShuntPreview;
  $('shuntR').oninput = updateShuntPreview;
  $('shuntTarget').onchange = updateShuntPreview;
  $('btnApplyShunt').onclick = () => {
    const entry = updateShuntPreview();
    if (!entry) return;
    const { row, watts, model } = entry;
    row[6] = watts;
    if (model) store.state.project.nonlinear.powerModels[row[0]] = model;
    $('dlgShunt').close();
    store.markProjectDirty();
    syncFormFromState();
    renderAllViews();
    showToast(`已写入 ${row[0]} 的基准功耗 ${Number(watts.toPrecision(9))} W${model ? '，已同步 P0' : ''}`);
  };

  // Operating conditions & Mesh
  $('selRunMode').onchange = () => {
    const p = store.state.project;
    p.runMode = $('selRunMode').value;
    if ((p.runMode === 'multistage' || p.runMode === 'periodic') && p.mode === 'unit') {
      p.mode = 'load';
    }
    store.markProjectDirty();
    syncFormFromState();
  };
  $('selSolveMode').onchange = () => {
    const p = store.state.project;
    p.mode = $('selSolveMode').value;
    if (p.mode === 'unit' && p.nonlinear.enabled) {
      p.nonlinear.enabled = false;
      showToast('切换为 1 W 线性矩阵模式时已自动关闭非线性耦合');
    }
    store.markProjectDirty();
    syncFormFromState();
  };

  bindNum('inHeatS', (v) => {
    const p = store.state.project;
    if (p.independent_pitch_mm != null && (v < 1e-9 || v > 1e5)) {
      showToast('P3 加热时间须为 1 ns–100000 s，已恢复原值');
      return;
    }
    p.heat = p.independent_pitch_mm != null ? v : Math.max(0.01,v);
    syncSnapshotControls();
  });
  bindNum('inCoolS', (v) => { store.state.project.cool = Math.max(0, v); syncSnapshotControls(); });
  bindNum('inPerPeriod', (v) => {
    store.state.project.periodic.period_s = v;
    if ($('periodicPwmHint')) $('periodicPwmHint').style.display = v < 0.005 ? 'block' : 'none';
    syncSnapshotControls();
  });

  // TXT / CSV / Excel Power Profile Import Wiring
  const triggerProfilePick = () => $('fileProfile')?.click();
  if ($('btnImportProfile')) $('btnImportProfile').onclick = triggerProfilePick;
  if ($('btnImportProfileQuick')) $('btnImportProfileQuick').onclick = triggerProfilePick;
  if ($('fileProfile')) {
    $('fileProfile').onchange = async (e) => {
      await openProfileImportFile(Array.from(e.target.files || []));
      e.target.value = '';
    };
  }
  $('dlgProfileImport').addEventListener('close', () => {
    _profileImportState = null;
    $('p3ProfileMapping').replaceChildren();
  });
  ['selProfileTimeUnit', 'selProfileTwoColMode', 'chkProfileDecimate', 'inProfileMaxPts'].forEach((id) => {
    const node = $(id);
    if (node) node.onchange = () => refreshProfileImportPreview();
  });
  if ($('btnConfirmProfileImport')) {
    $('btnConfirmProfileImport').onclick = () => {
      const res = refreshProfileImportPreview();
      if (!res || res.blocked || !res.schedule?.length) return;
      const p = store.state.project;
      store.pushUndo();
      p.multistage = res.schedule;
      if (!p.ecu?.enabled) p.runMode = 'multistage';
      if (p.mode === 'unit') p.mode = 'load';
      store.markProjectDirty();
      syncFormFromState();
      $('dlgProfileImport')?.close();
      showToast(`已导入 ${_profileImportState?.fileName || '功率曲线'}（${res.schedule.length} 节点 · ${Number(res.energyJ.toPrecision(7))} J · 峰值 ${Number(res.appliedPeakW.toPrecision(5))} W）`, 4200);
    };
  }
  bindNum('inPerDuty', (v) => (store.state.project.periodic.duty_pct = v));
  bindNum('inPerPeak', (v) => (store.state.project.periodic.peak_scale = v));
  bindNum('inPerValley', (v) => (store.state.project.periodic.valley_scale = v));
  bindNum('inPerCycles', (v) => { store.state.project.periodic.cycles = Math.round(v); syncSnapshotControls(); });
  bindNum('inPerDur', (v) => { store.state.project.periodic.duration_s = v; syncSnapshotControls(); });
  bindNum('inCellMm', (v) => { store.state.project.cell = Math.max(0.25, v); syncSnapshotControls(); }, true);
  bindNum('inSteps', (v) => (store.state.project.steps = Math.max(4, Math.min(60, Math.round(v)))));
  if ($('inFocusMm')) {
    bindNum('inFocusMm', (v) => (store.state.project.focus = Math.max(0, Math.min(200, v))));
  }

  // Transient snapshot step controls (auto-recommended + manual override)
  if ($('chkSnapAuto')) {
    $('chkSnapAuto').onchange = () => {
      const p = store.state.project;
      if (!p.snapshot) p.snapshot = { auto: true, stepSec: 0.2, unit: 'ms' };
      p.snapshot.auto = $('chkSnapAuto').checked;
      store.markProjectDirty();
      syncSnapshotControls();
    };
  }
  const applyManualSnapStep = () => {
    const p = store.state.project;
    if (!p.snapshot) p.snapshot = { auto: false, stepSec: 0.2, unit: 'ms' };
    const unit = $('selSnapUnit')?.value === 's' ? 's' : 'ms';
    const raw = Number($('inSnapStep')?.value);
    if (!Number.isFinite(raw) || raw <= 0) return;
    p.snapshot.auto = false;
    p.snapshot.unit = unit;
    p.snapshot.stepSec = Math.max(1e-4, unit === 'ms' ? raw / 1000 : raw);
    store.markProjectDirty();
    syncSnapshotControls();
  };
  if ($('inSnapStep')) $('inSnapStep').onchange = applyManualSnapStep;
  if ($('selSnapUnit')) {
    $('selSnapUnit').onchange = () => {
      const p = store.state.project;
      if (!p.snapshot) p.snapshot = { auto: false, stepSec: 0.2, unit: 'ms' };
      const unit = $('selSnapUnit').value === 's' ? 's' : 'ms';
      p.snapshot.auto = false;
      p.snapshot.unit = unit;
      const raw = Number($('inSnapStep')?.value);
      if (Number.isFinite(raw) && raw > 0) {
        p.snapshot.stepSec = Math.max(1e-4, unit === 'ms' ? raw / 1000 : raw);
      }
      store.markProjectDirty();
      syncSnapshotControls();
    };
  }

  document.querySelectorAll('.mesh-preset-btn').forEach((btn) => {
    btn.onclick = () => {
      const p = store.state.project;
      const tier = btn.dataset.tier;
      const stats = computeMeshPresetsAndStats(p.w, p.h, p.layers, p.cell, p.sources);
      const nextCell = stats.presets[tier];
      if (!nextCell) return;
      p.cell = nextCell;
      store.markProjectDirty();
      syncFormFromState();
      refreshPreview();
      showToast(`已切换为「${btn.textContent}」网格 (${nextCell} mm)`);
    };
  });

  $('btnAddStage').onclick = () => {
    const p = store.state.project;
    const lastT = p.multistage.length ? p.multistage[p.multistage.length - 1].t : 0;
    const powers = Object.fromEntries(p.sources.map(s => [s[0],p.independent_pitch_mm == null ? Number(s[6]) : 0]));
    if (p.independent_pitch_mm != null) {
      store.pushUndo();
      if (p.multistage.length) showToast('原结束行开始生效，已追加 0 W 结束行。请核对原结束行的各路功率。');
    }
    p.multistage.push({ t: p.independent_pitch_mm != null && !p.multistage.length ? 0 : lastT + 2.0, powers });
    store.markProjectDirty();
    renderMultistageEditor();
    syncSnapshotControls();
  };

  $('btnApplyMeshRec').onclick = () => {
    const p = store.state.project;
    const rec = recommendMeshForBoard(p.w, p.h, p.layers);
    p.cell = rec.cellMm;
    store.markProjectDirty();
    syncFormFromState();
    refreshPreview();
    showToast(`已应用工程推荐网格 ${rec.cellMm} mm`);
  };

  if ($('chkCopperOnly')) {
    $('chkCopperOnly').onchange = () => {
      store.state.project.copperOnly = $('chkCopperOnly').checked;
      store.markProjectDirty();
      syncFormFromState();
    };
  }

  $('chkThermalRom').onchange = event => {
    store.state.project.thermal_rom = { enabled: event.target.checked };
    store.markProjectDirty();
  };

  // Adaptive Thermal Submodeling controls
  if ($('chkSubmodel')) {
    const ensureSub = () => (store.state.project.submodel ??= createDefaultProject().submodel);
    const showDesktopOptions = () => { $('subDesktopOptions').hidden = false; };
    if (window.__NATIVE_DESKTOP__) showDesktopOptions();
    else window.addEventListener('pcb-desktop-ready', () => {
      showDesktopOptions();
      syncElectricalForm();
    }, { once: true });
    $('p3DcRails').onclick = event => {
      const {importCurrent,clearCurrent} = event.target.dataset;
      if (store.state.busy) return;
      if (importCurrent != null) {
        try { editP3Current(store,Number(importCurrent),syncElectricalForm); }
        catch (err) { showToast(err.message,6000); }
      } else if (clearCurrent != null) {
        const el = store.state.project.electrical;
        const net = [el,...el.additional_networks][Number(clearCurrent)];
        if (!net?.p3_current || !window.confirm('删除本路 I(t)，恢复冷态直流中配置的正向电流？')) return;
        store.pushUndo();
        delete net.p3_current;
        store.markProjectDirty('excitation');
        syncElectricalForm();
      }
    };
    $('p3DcRails').onchange = event => {
      const el = store.state.project.electrical;
      const net = [el,...el.additional_networks][Number(event.target.dataset.railIndex)];
      if (!net) return;
      store.pushUndo();
      if (event.target.value === 'forward') delete net.p3_direction;
      else net.p3_direction = event.target.value;
      store.markProjectDirty('excitation');
      syncElectricalForm();
    };
    $('chkP3Dc').onchange = event => {
      if (event.target.checked) store.state.project.independent_dc = true;
      else delete store.state.project.independent_dc;
      store.markProjectDirty();
    };
    $('selP3Pitch').onchange = event => {
      store.state.project.independent_pitch_mm = Number(event.target.value);
      store.markProjectDirty();
    };
    $('selPureThermalMesh').onchange = event => {
      store.state.project.independent_pitch_mm = event.target.value === 'p3' ? Number($('selP3Pitch').value) : null;
      if (event.target.value !== 'p3') delete store.state.project.independent_dc;
      const sub = ensureSub();
      if (store.state.project.ecu?.enabled) {
        sub.ecu_smart_board = event.target.value === 'smart';
      } else {
        sub.enabled = ['smart','local'].includes(event.target.value);
        sub.smart_mesh = event.target.value === 'smart';
      }
      if (sub.enabled && store.state.project.mode === 'unit') store.state.project.mode = 'load';
      store.markProjectDirty();
      syncFormFromState();
    };
    $('stepPcbFineMm').onchange = event => {
      ensureSub().fine_cell_mm = Number(event.target.value);
      store.markProjectDirty();
    };
    $('subAutoContinueMesh').onchange = event => {
      ensureSub().pause_after_mesh = !event.target.checked;
      store.markProjectDirty();
    };
    $('selSubCpuSolver').onchange = () => {
      ensureSub().cpu_solver = $('selSubCpuSolver').value;
      store.markProjectDirty();
    };
    $('chkSubReuseCache').onchange = () => {
      ensureSub().reuse_cache = $('chkSubReuseCache').checked;
      if (!$('chkSubReuseCache').checked) resetThermalScope(store.state.project);
      store.markProjectDirty();
      renderAllViews();
    };
    $('chkSubmodel').onchange = () => {
      const sub = ensureSub();
      sub.enabled = $('chkSubmodel').checked;
      if (sub.enabled && store.state.project.mode === 'unit') {
        store.state.project.mode = 'load';
      }
      store.markProjectDirty();
      syncFormFromState();
    };
    if ($('selSubStrategy')) {
      $('selSubStrategy').onchange = () => {
        const sub = ensureSub();
        sub.window_strategy = $('selSubStrategy').value;
        sub.adaptive = sub.window_strategy === 'adaptive';
        store.markProjectDirty();
        syncFormFromState();
      };
    }
    $('selSubMargin').onchange = () => {
      ensureSub().margin_mm = Number($('selSubMargin').value);
      store.markProjectDirty();
      syncFormFromState();
    };
    $('selSubFineCell').onchange = () => {
      ensureSub().fine_cell_mm = Number($('selSubFineCell').value);
      store.markProjectDirty();
      syncFormFromState();
    };
    $('selSubTarget').onchange = () => {
      ensureSub().target_source = $('selSubTarget').value;
      store.markProjectDirty();
    };
    if ($('inSubFluxTol')) {
      bindNum('inSubFluxTol', (v) => (ensureSub().flux_tol_pct = Math.max(0.1, Math.min(50, v))));
    }
    if ($('inSubSeamTol')) {
      bindNum('inSubSeamTol', (v) => (ensureSub().seam_tol_K = Math.max(0.05, Math.min(20, v))));
    }
    if ($('inSubMaxTrials')) {
      bindNum('inSubMaxTrials', (v) => (ensureSub().max_margin_trials = Math.max(1, Math.min(5, Math.round(v)))));
    }
    $('chkSubMulti').onchange = () => {
      ensureSub().multi_window = $('chkSubMulti').checked;
      store.markProjectDirty();
    };
    $('chkSubBidir').onchange = () => {
      ensureSub().bidirectional_power = $('chkSubBidir').checked;
      store.markProjectDirty();
    };
  }

  // Main Viewport Tabs (2D / 3D / Matrix) — Pure view mutation, NEVER clears results!
  const switchViewportTab = (tab) => {
    store.updateView({ viewportTab: tab });
    const stage = document.querySelector('.right-stage');
    if (stage) stage.dataset.viewportTab = tab;
    renderLayerStrip();
    $('tabView2D').classList.toggle('active', tab === '2d');
    $('tabView2D').setAttribute('aria-selected', String(tab === '2d'));
    $('tabView3D').classList.toggle('active', tab === '3d');
    $('tabView3D').setAttribute('aria-selected', String(tab === '3d'));
    $('tabViewMatrix').classList.toggle('active', tab === 'matrix');
    $('tabViewMatrix').setAttribute('aria-selected', String(tab === 'matrix'));
    $('pane2D').classList.toggle('active', tab === '2d');
    $('pane3D').classList.toggle('active', tab === '3d');
    $('paneMatrix').classList.toggle('active', tab === 'matrix');

    if (tab === '3d') {
      ensureViewer3D();
      viewer3d.setBoard(store.state.board, store.state.project, store.state.view);
      viewer3d.setThermalField(store.state.result, store.state.view);
      viewer3d.resize();
    }
    renderAllViews();
  };
  $('tabView2D').onclick = () => switchViewportTab('2d');
  $('tabView3D').onclick = () => switchViewportTab('3d');
  $('tabViewMatrix').onclick = () => switchViewportTab('matrix');

  // Section 7: Electrical & Electrothermal Controls
  if ($('chkElectrical')) {
    const set2dTool = (tool) => {
      document.querySelectorAll('.tool2d-btn').forEach((b) => b.classList.toggle('btn-active', b.dataset.tool === tool));
      store.updateView({ tool2d: tool });
      if (store.state.view.viewportTab !== '2d') $('tabView2D')?.click();
    };
    $('btnElRegionPick').onclick = () => {
      set2dTool(store.state.view.tool2d === 'el_region' ? 'select' : 'el_region');
    };
    $('chkElectrical').onchange = () => {
      const el = ensureElectrical();
      el.enabled = $('chkElectrical').checked;
      if (el.enabled && store.state.project.mode === 'unit') {
        store.state.project.mode = 'load';
      }
      store.markProjectDirty();
      syncFormFromState();
      renderAllViews();
    };
    $('selElAction').onchange = () => {
      ensureElectrical().action = $('selElAction').value;
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elNetwork').onchange = () => selectNetwork(Number($('elNetwork').value));
    $('elFixedRatio').onchange = () => {
      ensureElectrical().search.fixed_ratio = $('elFixedRatio').checked;
      store.markProjectDirty();
      syncElectricalForm();
    };
    function refreshExcitation() {
      delete ensureElectrical().search.fixed_ratio;
      store.markProjectDirty('excitation');
      syncElectricalForm();
    }
    $('elCurrentTable').onclick = () => {
      if (store.state.project.runMode === 'steady') {
        $('selRunMode').value = 'pulse';
        $('selRunMode').dispatchEvent(new Event('change'));
      }
      toggleCurrentTable(editingCurrentNet ? null : currentNetwork());
      if (editingCurrentNet) $('elCurrentTableText').focus();
    };
    $('elCurrentTableImport').onclick = () => $('elCurrentTableFile').click();
    $('elCurrentTableFile').onchange = async ({ target }) => {
      const file = target.files?.[0];
      target.value = '';
      if (!file || !editingCurrentNet) return;
      const version = ++currentTableRead;
      $('elCurrentTableApply').disabled = true;
      $('elCurrentTableError').textContent = '';
      try {
        const text = await readCurrentTableFile(file);
        if (version !== currentTableRead || editingCurrentNet !== currentNetwork()) return;
        $('elCurrentTableText').value = text;
        parseCurrentTable(text, store.state.project.heat);
        $('elCurrentTableApply').disabled = false;
      } catch (err) {
        if (version === currentTableRead) $('elCurrentTableError').textContent = err.message;
      }
    };
    $('elCurrentTableText').oninput = () => {
      ++currentTableRead;
      $('elCurrentTableApply').disabled = false;
      $('elCurrentTableError').textContent = '';
    };
    $('elCurrentTableApply').onclick = () => {
      const el = ensureElectrical(), net = currentNetwork(), project = store.state.project;
      if (editingCurrentNet !== net) return;
      let patch;
      try {
        patch = parseCurrentTable($('elCurrentTableText').value, project.heat);
        const trial = net === el ? { ...el, ...patch }
          : { ...el, additional_networks: el.additional_networks.map(n => n === net ? { ...n, ...patch } : n) };
        validateProfiles(project, trial, el.action);
      } catch (err) {
        $('elCurrentTableError').textContent = err.message;
        return;
      }
      store.pushUndo();
      Object.assign(net, patch);
      toggleCurrentTable(null);
      refreshExcitation();
    };
    $('elProfileClear').onclick = () => {
      const net = currentNetwork();
      store.pushUndo();
      delete net.current_profile;
      net.current_A = null;
      toggleCurrentTable(null);
      refreshExcitation();
    };
    $('elNetAdd').onclick = () => {
      const el = ensureElectrical();
      const extra = el.additional_networks;
      if (extra.length >= 7) return;
      store.pushUndo();
      let i = 2;
      while ([el, ...extra].some(n => n.name === `网络 ${i}`)) i++;
      extra.push({ name: `网络 ${i}`, current_A: null, return_mode: 'shared', ports: [] });
      delete el.search.fixed_ratio;
      el.enabled = true;
      store.markProjectDirty();
      selectNetwork(extra.length);
      $('elNetName').select();
    };
    $('elNetRemove').onclick = () => {
      const index = store.state.view.networkIndex;
      if (!index) return;
      store.pushUndo();
      ensureElectrical().additional_networks.splice(index-1, 1);
      delete ensureElectrical().search.fixed_ratio;
      store.markProjectDirty();
      selectNetwork(index-1);
    };
    $('elNetName').onchange = () => {
      const net = currentNetwork();
      const name = $('elNetName').value.trim();
      const el = ensureElectrical();
      if (!name || name.length > 64 || [el, ...el.additional_networks].some(n => n !== net && n.name === name)) {
        $('elNetName').value = net.name;
        showToast('请填写不重复的网络名称');
        return;
      }
      store.pushUndo();
      net.name = name;
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('inElCurrent').onchange = ({ target }) => {
      const net = currentNetwork();
      if (target.readOnly || editingCurrentNet) return;
      if (!target.validity.valid) {
        target.value = net.current_A ?? '';
        showToast('电流需大于零且不超过 5000 A，已恢复原值');
        return;
      }
      store.pushUndo();
      net.current_A = target.value === '' ? null : target.valueAsNumber;
      refreshExcitation();
    };
    $('selElReturnMode').onchange = ({ target }) => {
      const net = currentNetwork();
      const converting = net.return_mode === 'amps' && target.value === 'split';
      try {
        if (target.value === 'amps' && editingCurrentNet) toggleCurrentTable(null);
        store.pushUndo();
        setReturnMode(net, target.value);
      } catch (err) {
        showToast(err.message);
        syncElectricalForm();
        return;
      }
      if (converting) showToast('已按出口电流换算份额，保留原分流比例');
      refreshExcitation();
    };
    bindNum('inElColdTemp', (v) => (ensureElectrical().temperature_C = v));
    $('selElEventMode').onchange = () => {
      ensureElectrical().event_mode = $('selElEventMode').value;
      store.markProjectDirty('excitation');
    };
    const bindOptLimit = (id, field) => {
      const input = $(id);
      const update = (commit) => {
        const el = ensureElectrical();
        const drafts = electricalLimitDrafts.get(el) ?? {};
        drafts[field] = input.value;
        electricalLimitDrafts.set(el, drafts);
        const { value, message } = renderElectricalLimitField(input, field, input.value);
        if (commit && !message) commitElectricalLimitEdits(el, [[field, value]]);
      };
      input.oninput = () => update(false);
      input.onchange = () => update(true);
    };
    for (const [id, field] of electricalLimitInputs) bindOptLimit(id, field);
    bindNum('inElSearchMax', (v) => (ensureElectrical().search.max_A = Math.max(0.1, v)));
    bindNum('inElSearchTol', (v) => (ensureElectrical().search.tolerance_A = Math.max(0.001, v)));
    bindNum('inElSearchTrials', (v) => (ensureElectrical().search.max_trials = Math.max(3, Math.min(64, Math.round(v)))));
    $('elSolverProbe').onclick = probeSolverRecommendation;
    $('elSolverPolicy').onchange = () => {
      const policy = $('elSolverPolicy').value;
      ensureElectrical().solver_policy = policy;
      $('elSolverAdvanced').open = policy === 'manual';
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elAutoContinueMesh').onchange = () => {
      ensureElectrical().pause_after_mesh = !$('elAutoContinueMesh').checked;
      store.markProjectDirty();
    };
    stageArchiveOption = bindStageArchiveOption($('elSaveStageData'), () => store.state.project);
    $('elSaveStageData').addEventListener('change', syncElectricalForm);
    $('continueThermalSolve').onclick = () => {
      const wp = workProgress;
      if (!wp?.meshReview || wp.cancelled) return;
      if (!wp.matchesRequest()) return cancelChangedMesh(wp);
      void wp.meshReview.resume();
    };
    $('elSolverAdopt').onclick = () => {
      if (store.state.busy || solverRecommendation?.key !== solverProbeInputKey()) return;
      applySolverRecommendation(solverRecommendation);
      syncElectricalForm();
    };
    $('elSolverRestore').onclick = () => {
      const suggestion = solverRecommendation;
      if (store.state.busy || !canRestoreSolverRecommendation(suggestion, store.state.project)) return;
      const current = suggestion.key === solverProbeInputKey();
      updateSolverSettings(ensureElectrical(), suggestion.restore);
      suggestion.restore = null;
      suggestion.restored = true;
      store.markProjectDirty();
      if (current) suggestion.key = solverProbeInputKey();
      syncElectricalForm();
    };
    $('elAdaptiveSolver').onchange = () => {
      const el = ensureElectrical();
      updateSolverSettings(el, { adaptive_solver: $('elAdaptiveSolver').value });
      store.markProjectDirty();
    };
    $('elThermalRom').onchange = () => {
      ensureElectrical().thermal_rom = { enabled: $('elThermalRom').checked };
      store.markProjectDirty();
    };
    $('elTransientBackend').onchange = () => {
      selectTransientBackend(store.state.project, $('elTransientBackend').value, window.__SOLVER_CAPS__);
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elAutoStep').onchange = () => {
      ensureElectrical().auto_time_step = $('elAutoStep').checked;
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elLargeBoardCpu').onchange = () => {
      const el = ensureElectrical();
      el.large_board_cpu = $('elLargeBoardCpu').checked;
      if (el.large_board_cpu && el.cpu_opt_out?.includes('fast_pulse_cpu')) {
        el.cpu_opt_out = el.cpu_opt_out.filter(key => key !== 'fast_pulse_cpu');
      }
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elFastAutoStep').onchange = () => {
      const el = ensureElectrical();
      const mode = $('elFastAutoStep').value;
      el.fast_auto_step = mode === 'fast' || mode === 'estimate';
      el.quick_estimate = mode === 'estimate';
      store.markProjectDirty();
      syncElectricalForm();
    };
    for (const [id, key] of [['elRejectStep','reject_over_target'], ['elChebyshev','cpu_chebyshev'],
                            ['elLargeAmgx','large_board_amgx'],
                            ['elVariableCopperAmg','variable_copper_amg'],
                            ['elPulseReuse','reuse_thermal_pattern'],
                            ['elBorderedAmgCpu','bordered_amg_cpu'],
                            ['elKrylovHistory','krylov_history'],
                            ['elGpuCpuFallback','gpu_cpu_fallback']]) {
      $(id).onchange = () => {
        const el = ensureElectrical();
        if (key === 'cpu_chebyshev' || key === 'bordered_amg_cpu') setCpuOption(el, key, $(id).checked);
        else el[key] = $(id).checked;
        if (key === 'reject_over_target' && el.reject_over_target) {
          el.fast_auto_step = false;
          el.quick_estimate = false;
        }
        store.markProjectDirty();
        syncElectricalForm();
      };
    }
    $('elResponseModel').onchange = () => {
      ensureElectrical().search.response_model = $('elResponseModel').checked;
      store.markProjectDirty();
    };
    const refreshRefinement = () => {
      syncSolverRecommendation();
      if (syncThermalMesh(store.state)) editor2d.render(store.state);
    };
    $('elRefineVias').onchange = () => {
      $('elRefineRadius').disabled = !$('elRefineVias').checked;
      syncElectricalForm();
      refreshRefinement();
    };
    $('elRefineRadius').addEventListener('input', refreshRefinement);
    $('viaHistoryIds').addEventListener('input', refreshRefinement);
    $('elFastPulseCpu').onchange = () => {
      const el = ensureElectrical();
      setCpuOption(el, 'fast_pulse_cpu', $('elFastPulseCpu').checked);
      if (el.fast_pulse_cpu) selectTransientBackend(store.state.project, 'cpu', window.__SOLVER_CAPS__);
      if (!el.fast_pulse_cpu) {
        el.variable_copper_amg = false;
        el.fast_pulse_reference = false;
        el.bordered_amg_cpu = false;
        el.krylov_history = false;
      }
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elFastPulseReference').onchange = () => {
      ensureElectrical().fast_pulse_reference = $('elFastPulseReference').checked;
      store.markProjectDirty();
    };
    window.addEventListener('pcb-amgx-ready', syncGpuControls);
    $('elRetryAmgx').onclick = () => {
      window.__SOLVER_CAPS__.amgx_status = 'pending';
      syncGpuControls();
    };
    $('elTreeGpu').onchange = () => {
      const el = ensureElectrical();
      el.quadtree_gpu = $('elTreeGpu').checked;
      if (!el.quadtree_gpu) el.quadtree_gpu_extended = el.quadtree_amgx = el.large_board_amgx = false;
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elTreeGpuExtended').onchange = () => {
      const el = ensureElectrical();
      el.quadtree_gpu_extended = $('elTreeGpuExtended').checked;
      if (!el.quadtree_gpu_extended) el.quadtree_amgx = el.large_board_amgx = false;
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elGpuSolver').onchange = () => {
      const el = ensureElectrical();
      el.quadtree_amgx = $('elGpuSolver').value === 'amgx' && window.__SOLVER_CAPS__?.amgx === true
        && el.quadtree_gpu_extended === true && el.transient_backend === 'gpu';
      if (!el.quadtree_amgx) el.large_board_amgx = false;
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elThermalMode').onchange = () => {
      const el = ensureElectrical();
      el.thermal_mode = $('elThermalMode').value;
      if (el.thermal_mode !== 'region' && store.state.view.tool2d === 'el_region') set2dTool('select');
      if (el.thermal_mode === 'region' && !el.region_mm) {
        const { w, h } = store.state.project;
        el.region_mm = [w / 2, h / 2, Math.min(10, w), Math.min(10, h)];
      }
      store.markProjectDirty('region');
      syncFormFromState();
      editor2d.render(store.state);
    };
    $('elFineMm').onchange = () => {
      ensureElectrical().fine_cell_mm = Number($('elFineMm').value);
      store.markProjectDirty();
      syncFormFromState();
    };
    for (const id of regionInputs) $(id).onchange = () => {
      store.pushUndo('region');
      ensureElectrical().region_mm = regionInputs.map((key) => $(key).value === '' ? null : Number($(key).value));
      store.markProjectDirty('region');
      editor2d.render(store.state);
    };
    $('elHighLoss').onchange = (event) => {
      const el = ensureElectrical();
      el.adaptive_mesh = { ...el.adaptive_mesh, protect_high_loss:event.target.checked };
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elLoadFocus').onchange = (event) => {
      const el = ensureElectrical();
      el.adaptive_mesh = { ...el.adaptive_mesh, load_focus:event.target.checked };
      if (!event.target.checked) delete el.adaptive_mesh.balanced_focus;
      if (event.target.checked) delete el.adaptive_mesh.net_coarsen;
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elBalancedFocus').onchange = (event) => {
      const el = ensureElectrical();
      el.adaptive_mesh = { ...el.adaptive_mesh, balanced_focus:event.target.checked };
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elSourceEdge').onchange = (event) => {
      const el = ensureElectrical();
      el.adaptive_mesh = { ...el.adaptive_mesh, source_edge_detail:event.target.checked };
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elSourcePatch').onchange = (event) => {
      const el = ensureElectrical();
      el.adaptive_mesh = { ...el.adaptive_mesh, source_patch_detail:event.target.checked };
      if (event.target.checked) delete el.adaptive_mesh.net_coarsen;
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('elNetCoarsen').onchange = (event) => {
      const el = ensureElectrical();
      el.adaptive_mesh = { ...el.adaptive_mesh, net_coarsen:event.target.checked };
      store.markProjectDirty();
      syncElectricalForm();
    };
    $('inElAdaptive').onchange = (event) => {
      const el = ensureElectrical();
      el.adaptive_mesh = { ...el.adaptive_mesh, enabled: event.target.checked };
      store.markProjectDirty();
    };
    bindNum('inElPixelMm', (v) => (ensureElectrical().pixel_mm = Math.max(0.005, Math.min(0.2, v))));
    bindNum('inElCellMm', (v) => (ensureElectrical().cell_mm = Math.max(0.005, Math.min(2.0, v))));
    bindNum('inElRho', (v) => (ensureElectrical().rho_ohm_m = Math.max(1e-10, v * 1e-9)));
    bindNum('inElRefC', (v) => (ensureElectrical().reference_C = v));
    bindNum('inElAlpha', (v) => (ensureElectrical().alpha_per_K = Math.max(0, Math.min(0.02, v))));

    $('btnElPickTool').onclick = () => {
      ensureElectrical().enabled = true;
      set2dTool('el_pick');
      syncElectricalForm();
      showToast('请在 2D 铜皮或过孔上点击预览连通网络');
    };
    $('btnElClearPorts').onclick = () => {
      const el = currentNetwork();
      resetPickStatus();
      if (!el.ports.length) {
        store.clearNetworkHighlight();
        renderElectricalPortsTable();
        editor2d.render(store.state);
        return;
      }
      store.pushUndo();
      el.ports = [];
      store.clearElectricalRuntime({ clearHighlight: true });
      store.markProjectDirty();
      syncElectricalForm();
      renderAllViews();
    };
    $('btnElAddRect').onclick = () => {
      const p = store.state.project;
      const el = ensureElectrical();
      el.enabled = true;
      store.pushUndo();
      el.rects.push({
        layer: store.state.view.activeLayer + 1,
        x_mm: Number((p.w * 0.5).toFixed(1)),
        y_mm: Number((p.h * 0.5).toFixed(1)),
        w_mm: Number(Math.min(50, p.w * 0.7).toFixed(1)),
        h_mm: 4,
      });
      store.markProjectDirty();
      syncElectricalForm();
      renderAllViews();
    };
    $('btnElAddViaArr').onclick = () => {
      const p = store.state.project;
      const el = ensureElectrical();
      el.enabled = true;
      store.pushUndo();
      el.via_arrays.push({
        x_mm: Number((p.w * 0.5).toFixed(1)),
        y_mm: Number((p.h * 0.5).toFixed(1)),
        w_mm: 2,
        h_mm: 4,
        nx: 1,
        ny: 2,
        diameter_mm: Number(p.viaD || 0.4),
      });
      store.markProjectDirty();
      syncElectricalForm();
      renderAllViews();
    };

    $('btnRunElPick').onclick = () => runElectricalAction('pick');
    for (const [id, action] of [['btnRunElDc', 'dc'], ['btnRunElAmpacity', 'ampacity'], ['btnRunElCoupled', 'coupled']]) {
      $(id).onclick = () => {
        document.querySelector(`[data-solve-mode="${action}"]`).click();
        $('btnRunSolve').click();
      };
    }
  }

  if ($('selFieldOverlayMode')) {
    $('selFieldOverlayMode').onchange = () => {
      store.updateView({ fieldOverlayMode: $('selFieldOverlayMode').value });
      renderAllViews();
    };
  }
  if ($('btnExportElCsv')) {
    $('btnExportElCsv').onclick = () => {
      if (store.state.electricalRuntime.stale) return showToast('电气结果已过期，请重新求解');
      const elData = store.state.electricalRuntime.data;
      if (!elData) return showToast('尚无电热计算结果可导出');
      downloadResult(buildElectricalCsv(elData), 'text/csv;charset=utf-8', `electrothermal_${Date.now()}.csv`);
    };
  }

  // Moment, Case, Colormap, Scale Mode — Pure view mutations!
  $('selMoment').onchange = () => {
    stopTimelinePlayback();
    store.updateView({ momentIdx: Number($('selMoment').value) });
    renderAllViews();
  };
  $('selCase').onchange = () => {
    store.updateView({ caseIdx: Number($('selCase').value) });
    renderAllViews();
  };
  $('selColormap').onchange = () => {
    store.updateView({ colormap: $('selColormap').value });
    renderAllViews();
  };
  $('selScaleMode').onchange = () => {
    store.updateView({ scaleMode: $('selScaleMode').value });
    renderAllViews();
  };
  const minColorbar = $('colorbarMinC');
  const maxColorbar = $('colorbarMaxC');
  const applyColorbarRange = () => {
    const [lockMinC, lockMaxC] = [minColorbar.valueAsNumber, maxColorbar.valueAsNumber];
    const valid = Number.isFinite(lockMinC) && Number.isFinite(lockMaxC) && lockMinC < lockMaxC;
    const message = valid ? '' : '请输入有效的上下限，下限须小于上限。';
    $('colorbarRangeError').textContent = message;
    for (const input of [minColorbar, maxColorbar]) {
      input.setCustomValidity(message);
      input.setAttribute('aria-invalid', String(!valid));
    }
    if (!valid) return;
    store.updateView({ lockMinC, lockMaxC });
    renderAllViews();
  };
  minColorbar.oninput = maxColorbar.oninput = applyColorbarRange;
  $('btnUseFieldRange').onclick = () => {
    const { result, view, project } = store.state;
    const geometry = thermalGeometry(store.state);
    if (!geometry) return;
    const scope = view.viewportTab === '2d' || (view.viewportTab === '3d' && view.view3d.soloLayer >= 0)
      ? view.activeLayer : 'all';
    const bounds = computeFieldColorRange(result.fieldData, result.data.fields_meta, view.momentIdx, view.caseIdx,
      scope, result.snapshotAmbient ?? project.ambient, geometry.fill, localFieldMetadata(result.data));
    if (!Number.isFinite(bounds.minC) || !Number.isFinite(bounds.maxC)) return showToast('无有效温度，无法锁定色标');
    minColorbar.value = String(Math.floor(bounds.minC * 100) / 100);
    maxColorbar.value = String(Math.ceil(Math.max(bounds.minC + 0.01, bounds.maxC) * 100) / 100);
    applyColorbarRange();
  };

  // Timeline bar controls (Prev / Play / Next / Scrubber / Jump / Opt-in Bind Sync — NO speed control)
  if ($('btnFramePrev')) $('btnFramePrev').onclick = () => stepTimeline(-1);
  if ($('btnFrameNext')) $('btnFrameNext').onclick = () => stepTimeline(1);
  if ($('btnFramePlay')) $('btnFramePlay').onclick = toggleTimelinePlayback;
  if ($('rngTimeline')) {
    $('rngTimeline').oninput = () => {
      stopTimelinePlayback();
      const tr = getTransientMomentIndices(store.state.result.data);
      const pos = Math.max(0, Math.min(tr.length - 1, Number($('rngTimeline').value)));
      if (tr[pos] != null) setActiveMoment(tr[pos]);
    };
  }
  if ($('btnJumpTime')) {
    const jumpToInputTime = () => {
      stopTimelinePlayback();
      const raw = Number($('inJumpTime')?.value);
      if (!Number.isFinite(raw) || raw < 0) return showToast('请输入有效的目标时刻');
      const unit = $('selJumpUnit')?.value === 's' ? 's' : 'ms';
      const targetSec = unit === 'ms' ? raw / 1000 : raw;
      const match = findClosestTransientMoment(store.state.result.data?.moment_times_s, targetSec);
      if (!match) return showToast('当前结果无瞬态时间帧');
      setActiveMoment(match.momentIdx);
      showToast(`已跳转至最接近帧 ${formatTimeLabel(match.timeSec)}`);
    };
    $('btnJumpTime').onclick = jumpToInputTime;
    if ($('inJumpTime')) {
      $('inJumpTime').onkeydown = (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          jumpToInputTime();
        }
      };
    }
  }
  if ($('btnBindSync')) {
    $('btnBindSync').onclick = () => {
      const next = !store.state.view.timelineSyncBound;
      store.state.project.timelineSyncBound = next;
      store.updateView({ timelineSyncBound: next });
      syncTimelineBar();
      renderResultTabs();
      showToast(next ? '已绑定曲线与云图双向联动' : '已解除联动（点击曲线仅移动局部游标）');
    };
  }
  if ($('btnPickCurve2D')) $('btnPickCurve2D').onclick = () => generatePickedPointCurve();
  if ($('btnPickCurve3D')) $('btnPickCurve3D').onclick = () => generatePickedPointCurve();

  // 2D CAD tools
  document.querySelectorAll('.tool2d-btn').forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll('.tool2d-btn').forEach((b) => b.classList.remove('btn-active'));
      btn.classList.add('btn-active');
      store.updateView({ tool2d: btn.dataset.tool });
    };
  });
  $('selCanvasSnap').onchange = event => store.updateView({snap2d:Number(event.target.value)});
  $('chkMarkerLabels').onchange = event => {
    store.updateView({showMarkerLabels:event.target.checked});
    editor2d.render(store.state);
  };
  $('btnUndo').onclick = () => {
    if (store.undo()) {
      syncFormFromState();
      renderAllViews();
    }
  };
  $('btnRedo').onclick = () => {
    if (store.redo()) {
      syncFormFromState();
      renderAllViews();
    }
  };
  $('chkThermalMesh').onchange = (event) => {
    const requested = event.target.checked;
    syncThermalMesh(store.state);
    if (requested && !store.state.thermalMeshOverlay) {
      if (event.target.dataset.generate === 'true') {
        void probeSolverRecommendation({ meshOnly: true });
        return;
      }
      showToast($('thermalMeshToggle').title, 5200);
      return;
    }
    store.state.showThermalMesh = event.target.checked = requested;
    if (store.state.cancelledMeshActive) stoppedMesh.visible = requested;
    if (workProgress?.meshReview) {
      workProgress.meshToggled = true;
      workProgress.showMesh = requested;
    }
    editor2d.render(store.state);
    if (requested) showToast($('thermalMeshToggle').title);
  };
  $('chkShowHeat2D').onchange = () => {
    store.updateView({ showThermalOverlay: $('chkShowHeat2D').checked });
    renderAllViews();
  };
  if ($('chkShowSilk2D')) {
    $('chkShowSilk2D').onchange = () => {
      store.updateView({ showSilkscreen: $('chkShowSilk2D').checked });
      renderAllViews();
    };
  }
  $('btnZoomReset').onclick = () => {
    store.updateView({ zoom2d: 1, pan2d: [0, 0] });
    renderAllViews();
  };

  // 3D Viewer Dock Controls
  document.querySelectorAll('.cam3d-btn').forEach((btn) => {
    btn.onclick = () => viewer3d && viewer3d.setCameraPreset(btn.dataset.cam);
  });
  $('sel3dMode').onchange = () => {
    store.updateView3D({ displayMode: $('sel3dMode').value });
    if (viewer3d) viewer3d.applyViewOptions(store.state.view);
  };
  $('selSoloLayer').onchange = () => selectViewLayer(Number($('selSoloLayer').value));
  $('rngZScale').oninput = () => {
    const v = Number($('rngZScale').value);
    $('lblZScale').textContent = `${v.toFixed(1)}×`;
    store.updateView3D({ zScale: v });
    if (viewer3d) {
      viewer3d.applyViewOptions(store.state.view);
      viewer3d.setThermalField(store.state.result, store.state.view);
    }
  };
  $('rngExplode').oninput = () => {
    const v = Number($('rngExplode').value);
    $('lblExplode').textContent = `${v}mm`;
    store.updateView3D({ explode: v });
    if (viewer3d) {
      viewer3d.applyViewOptions(store.state.view);
      viewer3d.setThermalField(store.state.result, store.state.view);
    }
  };
  [
    ['chk3dDiel', 'showDielectric'],
    ['chk3dComp', 'showComponents'],
    ['chk3dVias', 'showVias'],
    ['chk3dBnd', 'showBoundaries'],
    ['chk3dEnc', 'showEnclosure'],
  ].forEach(([id, key]) => {
    $(id).onchange = () => {
      store.updateView3D({ [key]: $(id).checked });
      if (viewer3d) viewer3d.applyViewOptions(store.state.view);
    };
  });

  // Bottom Result Tabs
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.res-panel').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      $(`rpanel-${btn.dataset.rtab}`).classList.add('active');
      store.updateView({ resultTab: btn.dataset.rtab });
      renderResultTabs();
    };
  });

  // Verification & Export
  const peakRiseForVerify = (resObj, fieldObj, momentIdx = 0) => {
    const locals = localFieldMetadata(resObj);
    if (locals.length && fieldObj) {
      let peak = -Infinity;
      for (const meta of locals) {
        const start = meta.offset_floats + momentIdx * meta.layers * meta.nx * meta.ny;
        const end = start + meta.layers * meta.nx * meta.ny;
        for (let i = start; i < end; i++) if (Number.isFinite(fieldObj[i])) peak = Math.max(peak, fieldObj[i]);
      }
      if (!Number.isFinite(peak)) throw Error('局部温度场缺失');
      return { label: '局部板面峰值', val: peak };
    }
    const probeVals = momentIdx === 0 ? resObj.steady?.[0] || [] : resObj.z?.at(-1)?.[0] || [];
    const finiteProbes = probeVals.filter(Number.isFinite);
    if (finiteProbes.length > 0) return { label: '主测点', val: Math.max(...finiteProbes) };
    if (fieldObj && resObj.fields_meta) {
      const m = Math.min(momentIdx, (resObj.fields_meta.moments || 1) - 1);
      const b = computeFieldBounds(fieldObj, resObj.fields_meta, m, 0, 'all', 0, null, localFieldMetadata(resObj));
      if (!Number.isFinite(b.maxC)) throw Error('全板无有效温度，无法复核');
      return { label: '全板峰值', val: b.maxC };
    }
    throw Error('缺少可复核的测点或温度场');
  };

  async function verify(kind) {
    const result = store.state.result;
    if (store.state.busy) return;
    $('verifyHost').textContent = '';
    if (!result.data || result.stale) return showToast('请先按当前参数完成主仿真');
    if (result.data.independent_thermal || store.state.project.independent_pitch_mm != null) {
      const reason = '自动加密复核不支持 P3。请保持 P3 模式，手动调整目标间距或每段步数后重新求解并比较。';
      $('verifyHost').textContent = reason;
      return showToast(reason,5500);
    }
    if (result.data.electrical) return showToast('自动复核仅适用于纯热分析。请保持端口和电流不变，调整电热网格或时间步后重新仿真。');
    const mesh = kind === 'mesh';
    const title = mesh ? '网格复核' : '时间步复核';
    const jobId = newJobId();
    const revision = store.state.projectRevision;
    let archiveStatus = 'done';
    let archiveErr = '';
    setBusy(true, title + '…', jobId, revision);
    try {
      const request = verificationRequest(buildSolverPayload({ auto_hybrid: false }), result.data, kind);
      const fine = await apiJson(request.path, request.body, { jobId });
      if (result.stale || result !== store.state.result) throw Error('工程已变化，请重新仿真');
      if ([result.data, fine].some((r) => r.nonlinear_log && r.nonlinear_log.status !== 'converged')) {
        throw Error('存在未收敛或超限工况，请先检查迭代日志');
      }
      let label = request.label;
      if (mesh && result.data.submodel) {
        const a = result.data.submodel.mesh;
        const b = fine.submodel.mesh;
        if (b.dx_f_mm >= a.dx_f_mm && b.dy_f_mm >= a.dy_f_mm) throw Error('实际局部网格未加密');
        label += ` ${a.dx_f_mm}×${a.dy_f_mm} → ${b.dx_f_mm}×${b.dy_f_mm} mm`;
      }
      if (!mesh && fine.t.length <= result.data.t.length) throw Error('实际时间步数未增加');
      const moment = mesh ? 0 : (result.data.fields_meta?.moments || 2) - 1;
      const base = peakRiseForVerify(result.data, result.fieldData, moment);
      const next = peakRiseForVerify(fine, fine.fieldData, moment);
      const delta = Math.abs(next.val - base.val);
      const pct = Math.abs(base.val) > 1e-6 ? 100 * delta / Math.abs(base.val) : null;
      const change = pct == null ? `绝对差 ${delta.toPrecision(3)} K` : `相对差 ${pct.toFixed(2)}%`;
      $('verifyHost').innerHTML = `<div class="closure-bar ${pct > (mesh ? 5 : 3) ? 'warn' : ''}">${title}（${label}）· ${base.label}${mesh ? '稳态' : '末刻'}温升 ${base.val.toFixed(2)} K → ${next.val.toFixed(2)} K，${change}</div>`;
    } catch (err) {
      const msg = String(err?.message || '');
      archiveStatus = /已停止|已取消|cancelled|abort/i.test(msg) ? 'cancelled' : 'error';
      archiveErr = msg;
      showToast(title + '失败 · ' + err.message, 5000);
    } finally {
      await finalizeAndArchiveProgress(jobId, archiveStatus, archiveErr);
      setBusy(false);
    }
  }

  $('btnVerifyMesh').onclick = () => verify('mesh');
  $('btnVerifySteps').onclick = () => verify('steps');

  $('btnLoadMeasuredCsv').onclick = () => $('fileMeasuredCsv').click();
  $('fileMeasuredCsv').onchange = async (e) => {
    const input = e.currentTarget;
    const file = input.files?.[0];
    if (!file) return;
    const project = store.state.project;
    const status = $('verifyHost');
    let text;
    try {
      text = await file.text();
      if (input.files?.[0] !== file || store.state.project !== project) return;
    } catch {
      if (input.files?.[0] === file && store.state.project === project) {
        status.textContent = '无法读取实测 CSV，已保留原有实测数据。';
        showToast(status.textContent, 5000);
      }
      return;
    } finally {
      if (input.files?.[0] === file) input.value = '';
    }

    const { points, skipped } = parseMeasuredCsv(text);
    if (points.length) {
      store.state.measuredCsv = points;
      renderResultTabs();
    }
    const result = points.length
      ? `已叠加 ${points.length} 个实测温度点`
      : '未找到有效实测温度点，已保留原有实测数据';
    const message = `${result}，跳过 ${skipped.length} 行。`;
    status.textContent = message;
    if (skipped.length) {
      const details = document.createElement('details');
      const summary = document.createElement('summary');
      summary.textContent = '查看跳过的行';
      details.append(summary);
      const linesByReason = new Map();
      for (const { line, reason } of skipped) {
        if (!linesByReason.has(reason)) linesByReason.set(reason, []);
        linesByReason.get(reason).push(line);
      }
      for (const [reason, lines] of linesByReason) {
        const row = document.createElement('div');
        row.textContent = `${reason} · 第 ${lines.join('、')} 行`;
        details.append(row);
      }
      status.append(details);
    }
    showToast(message, skipped.length || !points.length ? 5000 : 3200);
  };

  const exportSnapshot = (callback) => {
    const snapshot = store.state.result;
    if (!snapshot.data) return showToast('请先完成仿真');
    if (snapshot.stale) showToast('正在导出上次仿真的结果快照');
    callback(snapshot);
  };
  $('btnExportCsv').onclick = () => exportSnapshot((snapshot) => {
    downloadResult(resultCsv(snapshot, store.state.view.caseIdx), 'text/csv;charset=utf-8', `thermal_curves_${Date.now()}.csv`);
  });
  $('btnPrintReport').onclick = () => exportSnapshot((snapshot) => {
    const win = window.open('', '_blank');
    if (!win) return showToast('浏览器拦截了报告窗口');
    const report = calculationReport(snapshot);
    const doc = win.document;
    doc.title = 'PCB Thermal 计算报告';
    doc.documentElement.lang = 'zh-CN';
    const add = (tag, value) => {
      const node = doc.createElement(tag);
      node.textContent = value;
      doc.body.append(node);
      return node;
    };
    add('h1', doc.title);
    add('p', `计算时间 ${report.solvedAt} · 环境温度 ${report.ambient_C} °C`);
    if (snapshot.stale) add('p', '本报告来自上次仿真快照，当前工程参数已更改。');
    const inputs = report.inputs ?? {};
    const stopTxt = STOP_REASON_LABELS[report.stopReason] || report.stopReason || 'completed';
    const memInfo = formatPeakMemory(report.perf);
    add('p', `判定结论：${report.verdictLabel} · 温度限值 ${report.tLimit_C} °C · 温度裕量 ${report.designMargin_K != null ? `${report.designMargin_K >= 0 ? '+' : ''}${Number(report.designMargin_K).toFixed(2)} K` : '—'}${report.dropMargin_mV == null ? '' : ` · 压降裕量 ${report.dropMargin_mV.toFixed(3)} mV`} · 停止原因：${stopTxt} · 细化状态：${report.refinementStatus}`);
    add('p', `结温结论：${report.hasCauerTj ? '已配置器件封装热模型' : '无结温结论'} · 温度来源：${report.meshLabel}`);
    const mesh = report.meshDetails;
    if (mesh?.thermal_nodes != null) add('p', `PCB 热节点 ${mesh.thermal_nodes} · 平面三角形 ${mesh.thermal_xy_tri ?? '—'} · 四边形 ${mesh.thermal_xy_quad ?? '—'}`);
    if (report.meshSource === 'independent' && mesh) {
      add('p', `P3 独立分层目标间距 ${mesh.pitch_mm} mm · 云图由真实网格插值`);
      for (const line of p3FeedbackLines(snapshot,0)) add('p',line);
      for (const layer of mesh.display_mesh?.layers ?? [])
        add('p', `L${layer.layer} · 节点 ${layer.vertices} · 三角形 ${layer.triangles} · 四边形 ${layer.quads} · 控制量 ${layer.controls}`);
    } else if (mesh?.pitch_mm != null) add('p', `混合网格目标步长 ${mesh.pitch_mm} mm`);
    if (mesh?.fine_cell_mm != null) add('p', `细网格步长 ${mesh.fine_cell_mm} mm`);
    if (mesh?.ecu_pitch_mm != null) add('p', `STEP 外壳步长 ${mesh.ecu_pitch_mm} mm · 外壳节点 ${mesh.ecu_nodes ?? '—'}`);
    if (report.meshFallback) add('p', `混合网格回退原因为${report.meshFallback}`);
    add('p', `板卡 ${inputs.width} × ${inputs.height} mm · ${inputs.layers} 层 · ${inputs.runMode} · 工程基础步长 ${inputs.cell} mm · 环境模式 ${report.environment?.mode || 'bare'}`);
    const boardPeak = snapshot.data.transient_board_peak_C ?? snapshot.data.electrical?.board_peak_C ?? report.summary?.maxBoardC;
    add('p', `判定峰值 ${report.peakRef_C?.toFixed(2) ?? '—'} °C · 板面峰值 ${boardPeak?.toFixed(2) ?? '—'} °C · ${inputs.mode === 'unit' ? '每工况独立激励' : mesh?.feedback ? '反馈后稳态总功率' : mesh?.schedule ? '全程平均总功率' : '总功率'} ${formatHeatPower(report.summary?.totalP, 3)} · 能量差额 ${report.summary?.balanceW?.toExponential(3) ?? '—'} W`);
    if (mesh?.schedule) add('p', `时序表按左端值保持，末行仅结束。从环境温度启动，总输入 ${Number(mesh.schedule.total_J.toPrecision(7))} J。` +
      (mesh.feedback ? '基准功率按温度反馈修正。' : '稳态参考按各源全程平均值计算。'));
    add('p', `内存统计：${memInfo.summary}`);
    if ((report.sourceAudit || []).length) {
      add('h2', '热源铜皮/焊盘与过孔校验');
      report.sourceAudit.forEach((pt) => {
        const wTxt = (pt.warnings || []).length ? ` · ⚠ ${pt.warnings.join('、')}` : '';
        const row = report.nonlinear_log?.table_feedback?.[pt.name];
        const feedbackW = mesh?.feedback?.frames?.[0]?.source_W?.[mesh.feedback.names.indexOf(pt.name)];
        const watts = mesh?.feedback ? '稳态 ' + formatHeatPower(feedbackW,4) : row ? `稳态参考 ${row.node === 'Junction' ? '结温' : '焊盘'} ${Number(row.temperature_C).toFixed(2)} °C · ${Number(Number(row.power_W).toPrecision(6))} W${row.clamped ? '（表外取端点）' : ''}`
          : `${mesh?.schedule ? '平均 ' : ''}${pt.power_W ?? pt.powerW ?? '—'} W`;
        add('p', `${pt.name} (L${pt.layer}, ${watts}) · 铜覆盖 ${(Number(pt.raw ?? 0) * 100).toFixed(1)}% / 网格 ${(Number(pt.fill ?? 0) * 100).toFixed(1)}% · ${pt.copperOnly ? '仅铜焊盘' : '几何面'} · 过孔 ${pt.via_count ?? 0}${wTxt}`);
      });
    }
    const windows = report.submodel_windows || (report.submodel ? [report.submodel] : []);
    const solverSummary = formatSubmodelSolver(report.submodel?.perf);
    if (solverSummary) add('p', solverSummary);
    windows.forEach((item, index) => {
      const q = item.quality;
      add('p', `局部窗口 ${index + 1} · ${item.sources.join('、')} · ${q?.rating === 'pass' ? '通过一致性检查' : '需复核'} · 接缝最大温差 ${q?.seam_max_K?.toFixed(3) ?? '—'} K`);
      const mesh = formatSubmodelMesh(item.perf);
      if (mesh) add('p', mesh);
      const flux = formatSubmodelFlux(q);
      if (flux) add('p', `截断热流差占稳态功率　${flux}`);
    });
    if ((report.marginTrials || []).length) {
      add('h2', '子模型扩边试算轮次');
      report.marginTrials.forEach((tr, ti) => {
        const q0 = (tr.quality || [])[0];
        const statusTxt = tr.skipped ? `跳过重复（${STOP_REASON_LABELS[tr.reason] || tr.reason}）` : (q0?.rating === 'pass' ? '通过' : '需复核');
        add('p', `第 ${tr.round ?? ti + 1} 轮 · 外扩 ${Number(tr.margin_mm ?? 0).toFixed(1)} mm · ${statusTxt} · 接缝 ΔT ${q0?.seam_max_K?.toFixed(3) ?? '—'} K`);
      });
    }
    (report.notes ?? []).forEach((note) => add('p', note));
    add('button', '打印 / 保存为 PDF').onclick = () => {
      const rule = doc.createElement('style');
      rule.textContent = '@media print { button { display:none } }';
      doc.head.append(rule);
      win.print();
    };
  });
  $('btnExportReport').onclick = () => exportSnapshot((snapshot) => {
    downloadResult(JSON.stringify(calculationReport(snapshot), null, 2), 'application/json', `thermal_report_${Date.now()}.json`);
  });

  // Resizable left split pane
  const handle = $('splitHandle');
  const tree = $('leftTree');
  let resizing = false;
  handle.onpointerdown = (e) => {
    resizing = true;
    handle.classList.add('dragging');
    handle.setPointerCapture(e.pointerId);
  };
  const setDrawerWidth = width => {
    tree.style.width = width == null ? '' : `${Math.max(300,Math.min(580,width))}px`;
    handle.setAttribute('aria-valuenow', String(Math.round(tree.getBoundingClientRect().width)));
    editor2d?.render();
    viewer3d?.resize();
  };
  handle.onpointermove = e => {
    if (resizing) setDrawerWidth(e.clientX - tree.getBoundingClientRect().left);
  };
  handle.onpointerup = handle.onpointercancel = handle.onlostpointercapture = () => {
    resizing = false;
    handle.classList.remove('dragging');
  };
  handle.ondblclick = () => setDrawerWidth(null);
  handle.onkeydown = e => {
    if (!['ArrowLeft','ArrowRight','Home'].includes(e.key)) return;
    e.preventDefault();
    setDrawerWidth(e.key === 'Home' ? null : tree.getBoundingClientRect().width + (e.key === 'ArrowLeft' ? -16 : 16));
  };
}

function temperatureSampleTag(info) {
  if (!info.cellMm) return '';
  return `${info.source === 'submodel' ? '子模型' : '显示格'} ${info.cellMm} mm · 插值`;
}

function ensureViewer3D() {
  if (viewer3d) return viewer3d;
  viewer3d = new PCBViewer3D($('viewer3dHost'), {
    triadCanvas: $('triad3d'),
    onPresetChange: (preset) => {
      document.querySelectorAll('.cam3d-btn').forEach((btn) => {
        btn.classList.toggle('active', Boolean(preset) && btn.dataset.cam === preset);
      });
    },
    onPick: (info) => {
      store.updateView({ lastPick: info });
      const resTag = temperatureSampleTag(info);
      $('pickBadge3D').textContent =
        info.tempC !== null
          ? `3D 测温 · L${info.layer} (${Number(info.xMm).toFixed(3)}, ${Number(info.yMm).toFixed(3)}) mm · ${info.momentLabel} · T = ${info.tempC.toFixed(2)} °C (ΔT = +${info.riseK.toFixed(2)} K${resTag ? ` · ${resTag}` : ''})`
          : `3D 坐标 · L${info.layer} (${Number(info.xMm).toFixed(3)}, ${Number(info.yMm).toFixed(3)}) mm · 尚未仿真`;
      updatePickCurveButtons();
    },
  });
  return viewer3d;
}

// Pointer gestures and numeric edits share the same bounds, history and invalidation.
function commitCanvasRect(hit, rect) {
  const st = store.state;
  const { project: p, view } = st;
  const original = markerRect(st, hit);
  if (!original || original.locked || st.meshInspecting ||
      original.layer !== view.activeLayer+1 || view.selectedItem?.kind !== hit.kind ||
      view.selectedItem?.index !== hit.index) return false;
  const { kind, index } = hit;
  const keys = ['x', 'y', 'a', 'c'];
  const point = kind === 'el_port' && !original.a && !original.c;
  const minimum = Math.min(rect?.a, rect?.c);
  if (!keys.every(key => Number.isFinite(rect?.[key])) ||
      (point ? rect.a !== 0 || rect.c !== 0 : minimum < 0 || (minimum === 0 && kind !== 'probe'))) return false;
  const fitted = fitRegion(rect.x, rect.y, rect.a, rect.c, st.board?.w || p.w, st.board?.h || p.h);
  if (keys.some(key => Math.abs(rect[key]-fitted[key]) > 1e-8)) return false;
  if (keys.every(key => Math.abs(original[key]-fitted[key]) < 1e-8)) return true;
  const { x, y, a, c } = fitted;
  const edit = kind === 'el_region' ? 'region' : kind === 'el_port' ? 'ports' : 'geometry';
  store.pushUndo(edit);
  if (kind === 'el_region') {
    p.electrical.region_mm = [x, y, a, c];
  } else if (kind === 'el_rect' || kind === 'el_port') {
    const row = kind === 'el_port' ? currentNetwork().ports[index] : p.electrical.rects[index];
    Object.assign(row, { x_mm: x, y_mm: y, w_mm: a, h_mm: c });
  } else if (kind === 'heatsink') {
    const block = p.heatsinkBlocks[index];
    const pad = block.pads[0];
    pad.splice(1, 4, x, y, a, c);
    if (a !== original.a || c !== original.c) {
      block.area_mm2 = a*c;
      const calc = computeHeatsinkEquivalent({
        areaMm2: block.area_mm2, timThickMm: block.tim_thick_mm, timK: block.tim_k,
        timContactR: block.tim_contact_r, blockHeightMm: block.block_height_mm,
        blockK: block.block_k, massG: block.mass_g, cp: block.cp, rSinkKW: block.r_sink_K_W,
      });
      pad[5] = block.dynamic ? calc.hTimOnly : calc.hEq;
    }
  } else if (kind === 'pad') {
    p.pads[index].splice(1, 4, x, y, a, c);
  } else {
    (kind === 'source' ? p.sources : p.probes)[index].splice(2, 4, x, y, a, c);
  }
  store.markProjectDirty(edit);
  syncFormFromState();
  renderAllViews();
  return true;
}

function init() {
  bindViaInspector();
  editor2d = new PCBEditor2D($('canvas2d'), {
    onSelect: (hit) => {
      const hadSelectedComponent = store.state.view.selectedComponentRef != null;
      store.updateView({ selectedItem: hit, selectedComponentRef: null });
      if (hadSelectedComponent) renderComponentsPanel();
      editor2d.render(store.state);
    },
    onSelectComponent: (comp) => {
      store.updateView({ selectedComponentRef: comp ? comp.ref : null, selectedItem: null });
      renderComponentsPanel();
      if (comp) {
        const sideLbl = comp.layer === 1 ? 'L1 顶' : `L${comp.layer}`;
        $('hoverBadge2D').textContent = `已选中元件 ${comp.ref} (${sideLbl} · ${comp.x.toFixed(1)}, ${comp.y.toFixed(1)} mm · ${comp.w.toFixed(1)}×${comp.h.toFixed(1)} mm)`;
      }
      editor2d.render(store.state);
    },
    onAddRect: (kind, rect) => {
      const p = store.state.project;
      if (kind === 'heatsink') {
        if (heatsinkDraft?.project !== p || !heatsinkDraft.picking) return;
        heatsinkDraft.picking = false;
        fillHeatsinkRect(rect);
        document.querySelector('.tool2d-btn[data-tool="select"]').click();
        updateHeatsinkPreview();
        $('dlgHeatsink').showModal();
        return;
      }
      if (kind === 'hybrid_win') {
        if (hybridWinDraft?.project !== p || !hybridWinDraft.picking) return;
        hybridWinDraft.picking = false;
        document.querySelector('.tool2d-btn[data-tool="select"]').click();
        hybridPatchApi?.applyPickedWindow(rect);
        return;
      }
      if ((kind === 'source' ? p.sources : kind === 'probe' ? p.probes : []).length >= 24) {
        return showToast('区域数量已达 24 个上限');
      }
      const fitted = fitRegion(rect.x, rect.y, rect.a, rect.c, p.w, p.h);
      rect = { ...rect, ...fitted };
      store.pushUndo();
      let nextSel = null;
      if (kind === 'source') {
        p.sources.push([nextRegionName(p.sources, 'U'), rect.layer, rect.x, rect.y, rect.a, rect.c, 3.0]);
        nextSel = { kind: 'source', index: p.sources.length - 1 };
      } else if (kind === 'probe') {
        p.probes.push([nextRegionName(p.probes, 'P'), rect.layer, rect.x, rect.y, rect.a, rect.c]);
        nextSel = { kind: 'probe', index: p.probes.length - 1 };
      } else if (kind === 'pad') {
        const layer = rect.layer === 1 ? 1 : p.layers;
        p.pads.push([layer, rect.x, rect.y, rect.a, rect.c, 800]);
        nextSel = { kind: 'pad', index: p.pads.length - 1 };
      }
      if (!rect.shiftKey) {
        document.querySelectorAll('.tool2d-btn').forEach((b) => b.classList.toggle('btn-active', b.dataset.tool === 'select'));
        store.updateView({ tool2d: 'select', selectedItem: nextSel });
      } else if (nextSel) {
        store.updateView({ selectedItem: nextSel });
      }
      store.markProjectDirty();
      syncFormFromState();
      renderAllViews();
    },
    onTransformRect: commitCanvasRect,
    onContextMenu: (hit, {clientX, clientY}) => {
      document.dispatchEvent(new CustomEvent('pcb-marker-menu', {detail: {hit, clientX, clientY}}));
    },
    onViaPick: hits => inspectVia(hits[0].via_index, hits),
    onPickTemp: (info) => {
      store.updateView({ lastPick: info });
      const resTag = temperatureSampleTag(info);
      $('hoverBadge2D').textContent =
        info.tempC !== null
          ? `点选 · L${info.layer} (${Number(info.xMm).toFixed(3)}, ${Number(info.yMm).toFixed(3)}) mm · T = ${info.tempC.toFixed(2)} °C (ΔT = +${info.riseK.toFixed(2)} K${resTag ? ` · ${resTag}` : ''})`
          : `坐标 · L${info.layer} (${Number(info.xMm).toFixed(3)}, ${Number(info.yMm).toFixed(3)}) mm`;
      updatePickCurveButtons();
      editor2d.render(store.state);
    },
    onHover: (info) => {
      if (store.state.meshInspecting) return;
      if (store.state.view.lastPick && store.state.view.tool2d === 'inspect') return;
      const resTag = temperatureSampleTag(info);
      const elParts = [];
      if (info.elSample?.inNet) {
        if (Number.isFinite(info.elSample.J)) elParts.push(`J = ${info.elSample.J.toFixed(2)} A/mm²`);
        if (Number.isFinite(info.elSample.drop_mV)) elParts.push(`ΔV = ${info.elSample.drop_mV.toFixed(2)} mV`);
      }
      const elTxt = elParts.length ? ` · ${elParts.join(' · ')}` : '';
      $('hoverBadge2D').textContent =
        info.tempC !== null
          ? `L${info.layer} (${Number(info.xMm).toFixed(3)}, ${Number(info.yMm).toFixed(3)}) mm · T = ${info.tempC.toFixed(2)} °C (ΔT = +${info.riseK.toFixed(2)} K${resTag ? ` · ${resTag}` : ''})${elTxt}`
          : elTxt
            ? `L${info.layer} (${Number(info.xMm).toFixed(3)}, ${Number(info.yMm).toFixed(3)}) mm${elTxt}`
            : `L${info.layer} (${Number(info.xMm).toFixed(3)}, ${Number(info.yMm).toFixed(3)}) mm · 移动鼠标定位，仿真后查看温度`;
    },
    onElectricalAction: (kind, payload) => {
      const p = store.state.project;
      const el = ensureElectrical();
      if (kind === 'el_region') {
        if (!el.enabled || el.thermal_mode !== 'region') return;
        store.pushUndo('region');
        el.region_mm = payload.region_mm;
        document.querySelector('.tool2d-btn[data-tool="select"]').click();
        store.updateView({ selectedItem: { kind: 'el_region', index: 0 } });
        store.markProjectDirty('region');
        syncElectricalForm();
        renderAllViews();
        return;
      }
      if (kind === 'el_rect' && p.files?.length) return showToast('导入的铜层不支持手画铜条');
      el.enabled = true;
      if (kind === 'el_pick') {
        const probePort = {
          name: 'PICK',
          role: 'in',
          mode: payload.via_index != null ? 'via' : 'point',
          layer: payload.layer,
          x_mm: payload.x_mm,
          y_mm: payload.y_mm,
          w_mm: 0,
          h_mm: 0,
          via_index: payload.via_index ?? null,
          share: null,
        };
        runElectricalAction('pick', { portsOverride: [probePort] });
        return;
      }
      if (kind === 'el_rect') {
        store.pushUndo();
        el.rects.push({
          layer: payload.layer,
          x_mm: payload.x_mm,
          y_mm: payload.y_mm,
          w_mm: payload.w_mm,
          h_mm: payload.h_mm,
        });
        if (!payload.shiftKey) {
          document.querySelector('.tool2d-btn[data-tool="select"]').click();
        }
        store.updateView({ selectedItem: { kind, index: el.rects.length-1 } });
        store.markProjectDirty('geometry');
        syncElectricalForm();
        renderAllViews();
        showToast(`已在 L${payload.layer} 添加铜皮条 (${payload.w_mm}×${payload.h_mm} mm)`);
        return;
      }
      if (kind === 'el_in' || kind === 'el_out') {
        const isIn = kind === 'el_in';
        store.pushUndo('ports');
        const net = currentNetwork();
        const outCount = net.ports.filter((pt) => pt.role !== 'in').length;
        const portObj = {
          name: isIn ? 'IN' : `OUT${outCount + 1}`,
          role: isIn ? 'in' : 'out',
          mode: payload.mode || 'rect',
          layer: payload.layer,
          x_mm: payload.x_mm,
          y_mm: payload.y_mm,
          w_mm: payload.w_mm || 0,
          h_mm: payload.h_mm || 0,
          via_index: payload.via_index ?? null,
          share: null,
        };
        if (isIn) {
          const existingIn = net.ports.findIndex((pt) => pt.role === 'in');
          if (existingIn >= 0) net.ports[existingIn] = portObj;
          else net.ports.unshift(portObj);
        } else {
          net.ports.push(portObj);
        }
        if (!payload.shiftKey) {
          document.querySelector('.tool2d-btn[data-tool="select"]').click();
        }
        store.updateView({ selectedItem: { kind: 'el_port', index: net.ports.indexOf(portObj) } });
        store.markProjectDirty('ports');
        syncElectricalForm();
        renderAllViews();
        if (portObj.via_index != null) {
          showToast(`已将 ${portObj.name} 吸附至过孔 #${portObj.via_index}`);
        } else if (portObj.mode === 'point') {
          showToast(`已添加点选预览 ${portObj.name}（求解前请框选实际物理接触区或修改 W×H）`, 4500);
        } else {
          const areaRatio = (portObj.w_mm * portObj.h_mm) / Math.max(1, (p.w || 100) * (p.h || 72));
          showToast(
            areaRatio > 0.25
              ? `已添加 ${portObj.name}，警告：接触区面积较大，电极按理想等电位面处理`
              : `已添加 ${portObj.name} (${portObj.w_mm}×${portObj.h_mm} mm · L${portObj.layer})`
          );
        }
      }
    },
  });

  bindEvents();
  syncThermalMesh(store.state);
  document.addEventListener('keydown', event => {
    if (!workProgress?.meshReview) return;
    // Inert controls still respond to programmatic .click() from editor shortcuts.
    if (event.key.toLowerCase() !== 'f' || event.ctrlKey || event.metaKey) event.stopImmediatePropagation();
  }, { capture: true });
  signalPanel = setupSignalIntegrity();
  setupHybridPatch();
  setupEcu();
  pcbaPanel = setupPcba();
  if ($('btnSpToggle')) {
    $('btnSpToggle').onclick = () => {
      if (!workProgress) return;
      workProgress.expanded = !workProgress.expanded;
      renderSolveProgressPanel();
    };
  }
  if ($('btnSpStop')) {
    $('btnSpStop').onclick = () => {
      if (workProgress) workProgress.userStopped = workProgress.cancelled = true;
      window.restartThermalEngine?.();
    };
  }
  const cancelBtn = $('cancelWork');
  if (cancelBtn) {
    cancelBtn.addEventListener('click', () => {
      if (workProgress) workProgress.userStopped = workProgress.cancelled = true;
    }, { capture: true });
  }
  primeDesktopMemoryOnce();
  updateRecoveryStatus();
  if ($('deviceGeometryEditor')) {
    bindDeviceGeometryEditor(store, $('deviceGeometryEditor'), renderAllViews, openPowerModelModal, openSourcePads);
  }
  const offEl = $('offline');
  if (offEl && typeof MutationObserver !== 'undefined') {
    new MutationObserver(() => syncEngineChip(null, { force: true }))
      .observe(offEl, { attributes: true, attributeFilter: ['data-state'], childList: true, characterData: true, subtree: true });
  }
  window.addEventListener('pcb-desktop-ready', () => {
    document.body.classList.add('is-native-desktop');
    syncEngineChip(null, { force: true });
  }, { once: true });
  if (window.__NATIVE_DESKTOP__) document.body.classList.add('is-native-desktop');
  syncEngineChip(null, { force: true });
  let hadMask = false;
  store.subscribe((state, channel) => {
    syncSelectedDeviceRows(state);
    if (heatsinkDraft?.picking && (state.project !== heatsinkDraft.project || state.view.tool2d !== 'heatsink')) {
      if (state.project === heatsinkDraft.project) {
        heatsinkDraft.picking = false;
        $('dlgHeatsink').showModal();
      } else heatsinkDraft = null;
    }
    if (hybridWinDraft?.picking && (state.project !== hybridWinDraft.project || state.view.tool2d !== 'hybrid_win')) {
      if (state.project === hybridWinDraft.project) {
        hybridWinDraft.picking = false;
        hybridPatchApi?.reopen();
      } else hybridWinDraft = null;
    }
    if (channel === 'project-loaded' || channel === 'result-cleared') {
      lastRunDiagnostics = null;
      $('workOutcome').textContent = '';
      stageArchiveOption.clear();
    } else if (channel === 'geometry') stageArchiveOption.selected();
    if (channel === 'board' || channel === 'result-cleared') renderLayerStrip();
    // A change in feedback options can leave the board outline unchanged.
    // Mark the accepted power diagnostics stale before any async preview.
    if (state.result.stale && state.result.data?.independent_thermal?.feedback &&
        (channel === 'project' || channel === 'geometry')) {
      renderKpiStrip();
      renderResultTabs();
    }
    // Disable old readings immediately, even while the preview request is pending or fails.
    if (['project', 'geometry', 'board'].includes(channel) &&
        state.result.fieldData && !thermalGeometry(state)) {
      $('hoverBadge2D').textContent = $('pickBadge3D').textContent = '板几何已变化，请重新仿真后测温';
      if (channel === 'project' || channel === 'geometry') renderAllViews();
    }
    if (channel === 'board' || (channel === 'result-cleared' && !state.board)) syncViaDiameters(state);
    if (workProgress?.meshReview && workProgress.revision !== state.projectRevision) cancelChangedMesh(workProgress);
    const inspectingStopped = state.cancelledMeshActive;
    const hadStoppedMesh = !!stoppedMesh;
    if (syncThermalMesh(state) || hadStoppedMesh !== !!stoppedMesh) {
      if (inspectingStopped !== state.cancelledMeshActive || hadStoppedMesh !== !!stoppedMesh) renderAllViews();
      else editor2d.render(state);
    }
    const regionButton = $('btnElRegionPick');
    const picking = state.view.tool2d === 'el_region';
    if (picking && (!state.project.electrical?.enabled || state.project.electrical.thermal_mode !== 'region')) {
      document.querySelector('.tool2d-btn[data-tool="select"]').click();
    } else if (regionButton.getAttribute('aria-pressed') !== String(picking)) {
      regionButton.setAttribute('aria-pressed', String(picking));
      regionButton.classList.toggle('btn-active', picking);
      regionButton.textContent = picking ? '拖动框选 · Esc 取消' : '在 2D 框选加密区';
      editor2d.render(state);
    }
    const lostMask = hadMask && !state.electricalRuntime.networkHighlight;
    hadMask = Boolean(state.electricalRuntime.networkHighlight);
    if (lostMask) {
      renderElectricalPortsTable();
      editor2d.render(state);
    }
    if (['geometry', 'project', 'project-loaded', 'electrical', 'result-cleared'].includes(channel)) syncSolverRecommendation();
    if (state.electricalRuntime.stale && viaSource) renderElectricalResults();
    if (!projectLibrary && ['geometry', 'project'].includes(channel)) scheduleRecovery();
  });
  syncViaDiameters(store.state);
  syncFormFromState();
  renderAllViews();

  initUiShell({
    store,
    commitCanvasRect,
    getEditor2d: () => editor2d,
    getViewer3d: () => viewer3d,
    syncFormFromState,
    renderAllViews,
    renderResultTabs,
    runSimulation,
    runElectricalAction,
    showToast,
    ensureElectrical,
    focusTargetOnCanvas,
    openHeatsinkWizard,
    openPowerModelModal,
    openSourcePads,
    openCauerModal,
  });

  // Trigger initial FVM preview as soon as Pyodide finishes booting
  refreshPreview({ resetCamera: true });
}

document.addEventListener('DOMContentLoaded', init);
