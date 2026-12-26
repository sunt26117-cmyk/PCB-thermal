// BLDC PCB Thermal CAE v1.0.0 — Main Workbench Controller
// Connects StateStore, Pyodide FVM Worker (/bridge.js), 2D Editor, Three.js 3D Viewer, and Charts.

import { StateStore } from './state.js';
import { validateProjectFile, saveRecovery, readRecovery, componentCategory, nextRegionName, fitRegion } from './project-tools.js';
import { resultCsv, calculationReport, downloadResult } from './result-export.js';
import { PCBEditor2D } from './canvas2d.js';
import { PCBViewer3D } from './viewer3d.js';
import { renderColorbar, renderCouplingMatrix, renderTransientChart } from './charts.js';
import {
  CONVECTION_PRESETS,
  HEATSINK_MATERIALS,
  MATERIAL_PRESETS,
  buildStarterBoardItems,
  checkThicknessClosure,
  computeFieldBounds,
  localFieldMetadata,
  computeHeatsinkEquivalent,
  computeMeshPresetsAndStats,
  findTopHotspots,
  parsePowerCsv,
  parseRdsOnTable,
  pruneOrphanedSourceBindings,
  rebalanceGaps,
  recommendMeshForBoard,
  verificationRequest,
  recommendStackup,
} from './physics-utils.js';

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
let toastTimer = 0;
let previewSeq = 0;
let workProgress = null;
let lastSolve = null;
let recoveryTimer = 0;

function renderWorkProgress() {
  if (!workProgress) return;
  const seconds = (performance.now() - workProgress.start) / 1000;
  const remaining = workProgress.previousMs == null ? null : workProgress.previousMs / 1000 - seconds;
  const estimate = remaining == null ? '预计剩余时间暂无'
    : remaining > 0 ? `预计剩余约 ${Math.ceil(remaining)} 秒（参考上次同参数）` : '已超过上次同参数用时';
  $('workProgressText').textContent = `${workProgress.stage} · 已用 ${seconds.toFixed(1)} 秒 · ${estimate}`;
}

function setWorkStage(stage, previousMs = null) {
  if (!workProgress) return;
  workProgress.stage = stage;
  workProgress.previousMs = previousMs;
  renderWorkProgress();
}

function monitorDesktopMemory() {
  const panel = $('nativeMemory');
  let running = false;
  const refresh = async () => {
    if (running || document.hidden || !window.__NATIVE_DESKTOP__ || !window.readDesktopStatus) return;
    running = true;
    const miB = (value) => Number.isFinite(value) ? `${(value / 1048576).toFixed(0)} MiB` : '—';
    try {
      const info = await window.readDesktopStatus(AbortSignal.timeout(3000));
      if (!info) return;
      panel.hidden = false;
      panel.textContent = `主进程 ${miB(info.launcher?.current)} · 求解进程 ${miB(info.solver?.current)} · 求解峰值 ${miB(info.solver?.peak)}`;
    } catch {
      panel.hidden = false;
      panel.textContent = '暂时无法读取进程内存';
    } finally {
      running = false;
    }
  };
  setInterval(refresh, 1500);
  refresh();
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

function showToast(msg, ms = 3200) {
  const el = $('statusToast');
  if (!el) return;
  el.textContent = msg;
  el.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('visible'), ms);
}

function setBusy(busy, label = '') {
  store.state.busy = busy;
  $('workProgress').hidden = !busy;
  if (busy) {
    if (!workProgress) {
      workProgress = { start: performance.now(), stage: label, previousMs: null };
      workProgress.timer = setInterval(renderWorkProgress, 250);
    }
    setWorkStage(label);
  } else if (workProgress) {
    clearInterval(workProgress.timer);
    workProgress = null;
  }
  const runBtn = $('btnRunSolve');
  const cancelBtn = $('cancelWork');
  if (runBtn) {
    runBtn.disabled = busy;
    runBtn.textContent = busy ? label || '计算中…' : '开始仿真';
  }
  if (cancelBtn) {
    cancelBtn.style.display = busy ? 'inline-flex' : 'none';
  }
}

async function apiJson(path, payload) {
  const res = await window.localRequest(path, {
    body: JSON.stringify(payload),
  });
  return res.json();
}

function buildSolverPayload(overrides = {}) {
  const p = store.state.project;
  // Convert Cauer package array [[name, r_jc, r_cb, c_j, c_c], ...] -> { [name]: [[r_jc, c_j], [r_cb, c_c]] }
  const pkgDict = {};
  const validSourceNames = new Set((p.sources || []).map((s) => s[0]));
  for (const row of p.packages || []) {
    const [name, r1, r2, c1, c2] = row;
    if (name && validSourceNames.has(name) && r1 > 0 && c1 > 0) {
      const stages = [[Number(r1), Number(c1)]];
      if (r2 > 0 && c2 > 0) stages.push([Number(r2), Number(c2)]);
      pkgDict[name] = stages;
    }
  }

  const env = p.environment || {};
  const envPayload =
    env.mode === 'sealed' || env.mode === 'metal' || env.mode === 'plastic'
      ? {
          mode: env.mode === 'plastic' ? 'plastic' : 'metal',
          length: Number(env.length || p.w + 20),
          width: Number(env.width || p.h + 18),
          height: Number(env.height || 28),
          wall: Number(env.wall || 2.5),
          density: Number(env.wallRho || 2700),
          specific: Number(env.wallCp || 900),
          conductivity: Number(env.wallK || 150),
          inside: 5.0,
          outside: Number(env.outH || 10),
          base: 0,
          grams: 0,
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
    focus: p.focus,
    copperOnly: p.copperOnly,
    files: p.files || [],
    edge: p.edge || null,
    drill: p.drill || null,
    pth: p.pth !== false,
    parts: p.parts || {},
    silkscreen: p.silkscreen || { top: null, bottom: null },
    sources: p.sources,
    probes: p.probes,
    pads: p.pads,
    heatsinkBlocks: p.heatsinkBlocks,
    packages: pkgDict,
    environment: envPayload,
    multistage: p.multistage,
    periodic: p.periodic,
    nonlinear: p.nonlinear,
    submodel: {
      enabled: Boolean(p.submodel?.enabled),
      margin_mm: Number(p.submodel?.margin_mm || 15),
      fine_cell_mm: Number(p.submodel?.fine_cell_mm || 0.5),
      bidirectional_power: p.submodel?.bidirectional_power !== false,
      adaptive: Boolean(p.submodel?.adaptive),
      multi_window: Boolean(p.submodel?.multi_window),
      target_names: p.submodel?.target_source ? [p.submodel.target_source] : [],
    },
    ...overrides,
  };
}

async function waitForEngineReady(maxWaitMs = 45000) {
  const start = Date.now();
  while (Date.now() - start < maxWaitMs) {
    const el = $('offline');
    if (el && el.dataset.state === 'ready') return true;
    if (el && el.dataset.state === 'error') {
      throw new Error(el.textContent || 'FVM 引擎启动失败');
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error('等待 Pyodide FVM 引擎超时');
}

async function refreshPreview({ resetCamera = false } = {}) {
  const seq = ++previewSeq;
  try {
    await waitForEngineReady();
    const data = await apiJson('/preview', buildSolverPayload());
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

async function runSimulation() {
  if (store.state.busy) return;
  const p = store.state.project;
  if (!p.sources || p.sources.length === 0) {
    showToast('当前无发热源，请先添加至少 1 个热源后再开始仿真', 4500);
    return;
  }
  try {
    setBusy(true, '等待求解器');
    await waitForEngineReady();
    // Enforce strict physics rule: nonlinear / multistage / periodic / submodel must use simultaneous 'load' mode
    const useSubmodel = Boolean(p.submodel?.enabled);
    if ((p.nonlinear.enabled || p.runMode === 'multistage' || p.runMode === 'periodic' || useSubmodel) && p.mode === 'unit') {
      p.mode = 'load';
      syncFormFromState();
      showToast('已自动切换至「同时发热」实际功耗直算模式');
    }
    setWorkStage('检查网格与材料');
    const revision = store.state.projectRevision;
    const payload = buildSolverPayload();

    // Ensure board preview matches current board parameters before solving
    const prevData = await apiJson('/preview', payload);
    if (revision !== store.state.projectRevision) throw Error('计算期间工程已更改');
    store.setBoardPreview(prevData);

    setWorkStage(useSubmodel ? '局部子模型求解中' : 'FVM 求解中',
      lastSolve?.revision === revision ? lastSolve.duration : null);
    const res = await apiJson(useSubmodel ? '/submodel' : '/run', payload);
    if (revision !== store.state.projectRevision) throw Error('计算期间工程已更改');
    lastSolve = { revision, duration: performance.now() - workProgress.start };
    setWorkStage('整理结果');
    const fieldData = res.fieldData || null;
    const summary = computeResultSummary(res, fieldData, p);
    $('verifyHost').textContent = '';
    const { files, edge, drill, silkscreen, parts, ...modelInputs } = payload;
    const artifacts = { copper: files.map((file) => file.name), outline: edge?.name, drill: drill?.name };
    store.setResult(res, fieldData, summary, structuredClone({ ...modelInputs, artifacts }));
    const rounds = res.nonlinear_log?.iterations;
    $('workOutcome').textContent = `上次完成 · ${(lastSolve.duration / 1000).toFixed(1)} 秒${Number.isFinite(rounds) ? ` · 稳态 Picard ${rounds} 轮` : ''}`;

    if (viewer3d) {
      viewer3d.setBoard(prevData, store.state.project, store.state.view);
      viewer3d.setThermalField(store.state.result, store.state.view);
    }
    syncMomentAndCaseSelectors();
    renderAllViews();
    const subTag = res.submodel ? `（子模型 ${res.submodel.mesh?.dx_f_mm}mm）` : '';
    showToast(`仿真完成${subTag} · 最高板温 ${summary.maxBoardC.toFixed(1)} °C`);
  } catch (err) {
    showToast('仿真失败: ' + err.message, 6000);
  } finally {
    setBusy(false);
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
      const val = amb + Number(row[idx] || 0);
      if (mx === null || val > mx) mx = val;
    }
    return mx;
  };

  if (momentIdx === 0 || label.includes('稳态')) {
    const steadyRow = res.aux_steady?.[cIdx] || res.aux_steady?.[0];
    const v = pickFromRow(steadyRow);
    if (v !== null) return v;
  }

  const auxSeries = res.aux || [];
  if (!auxSeries.length) {
    return pickFromRow(res.aux_steady?.[cIdx] || res.aux_steady?.[0]);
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

  // Peak moment or fallback: maximum Tj over the full transient history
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
  const mIdx = meta && meta.moments > 1 ? 1 : 0;
  let maxBoardC = amb;
  if (fieldData && meta) {
    const b = computeFieldBounds(
      fieldData,
      meta,
      mIdx,
      0,
      'all',
      amb,
      store.state.board?.fill,
      localFieldMetadata(res)
    );
    maxBoardC = b.maxC;
  }

  const maxTjC = getMaxTjForMoment(res, amb, mIdx, 0, project);

  const nlPowers = res.nonlinear_log?.final_powers_W;
  const totalP = nlPowers
    ? nlPowers.reduce((a, b) => a + b, 0)
    : (res.power_W || []).reduce((a, b) => a + b, 0);

  return {
    maxBoardC,
    maxTjC,
    totalP,
    ambient: amb,
    balanceW: Math.max(Math.abs(res.balance ?? 0), Math.abs(res.transient_balance_W ?? 0)),
    nlStatus: res.nonlinear_log?.status || 'linear',
    nlIters: res.nonlinear_log?.iterations || 0,
  };
}

// =========================================================================
// Sync Left Parameter Tree UI <-> State
// =========================================================================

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
  $('inRhoCu').value = p.rhoCu;

  // Nonlinear settings
  const nl = p.nonlinear;
  $('chkNonlinear').checked = Boolean(nl.enabled);
  $('nonlinearFields').style.opacity = nl.enabled ? '1' : '0.62';
  $('chkCopperK').checked = Boolean(nl.copperK?.enabled);
  $('inKRef').value = nl.copperK?.kRef ?? 398;
  $('inAK').value = nl.copperK?.aK ?? -0.13;
  $('selKLevel').value = String(nl.copperK?.level ?? 1);
  $('selConvInputMode').value = nl.convectionInputMode || 'combined';
  $('inEmissivity').value = nl.radiation?.emissivity ?? 0.9;
  $('chkRadiation').checked = Boolean(nl.radiation?.enabled);
  $('chkRadiation').disabled = (nl.convectionInputMode || 'combined') === 'combined';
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
  const env = p.environment;
  $('selEnvMode').value = env.mode || 'bare';
  $('enclosureFields').style.display = env.mode === 'sealed' ? 'flex' : 'none';
  $('inEncL').value = env.length;
  $('inEncW').value = env.width;
  $('inEncH').value = env.height;
  $('inEncWall').value = env.wall;
  $('inEncTopGap').value = env.topGap;
  $('inEncBotGap').value = env.botGap;
  $('inEncOutH').value = env.outH;
  $('inEncWallK').value = env.wallK;

  // Run Mode & Mesh
  $('selRunMode').value = p.runMode || 'pulse';
  $('selSolveMode').value = p.mode || 'load';
  $('modePulsePanel').style.display = p.runMode === 'pulse' ? 'flex' : 'none';
  $('modeMultistagePanel').style.display = p.runMode === 'multistage' ? 'flex' : 'none';
  $('modePeriodicPanel').style.display = p.runMode === 'periodic' ? 'flex' : 'none';
  $('inHeatS').value = p.heat;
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

  // Submodeling settings
  const sub = p.submodel || { enabled: false, margin_mm: 15, fine_cell_mm: 0.5, bidirectional_power: true, target_source: '' };
  if ($('chkSubmodel')) {
    $('chkSubmodel').checked = Boolean(sub.enabled);
    $('submodelFields').style.opacity = sub.enabled ? '1' : '0.62';
    $('selSubMargin').value = String(sub.margin_mm ?? 15);
    $('selSubFineCell').value = String(sub.fine_cell_mm ?? 0.5);
    $('chkSubBidir').checked = sub.bidirectional_power !== false;
    $('chkSubAdaptive').checked = Boolean(sub.adaptive);
    $('chkSubMulti').checked = Boolean(sub.multi_window);
    for (const input of $('submodelFields').querySelectorAll('input, select')) input.disabled = !sub.enabled;
    const tgtSel = $('selSubTarget');
    const curTgt = sub.target_source || '';
    tgtSel.innerHTML =
      `<option value="" ${curTgt === '' ? 'selected' : ''}>全部热源</option>` +
      (p.sources || [])
        .map((s) => `<option value="${escapeHtml(s[0])}" ${s[0] === curTgt ? 'selected' : ''}>仅 ${escapeHtml(s[0])}</option>`)
        .join('');
  }

  // Summary badges in collapsible headers
  $('sumBoardMeta').textContent = `${p.w}×${p.h} mm · ${p.layers}L`;
  $('sumMatMeta').textContent = nl.enabled ? '电热非线性 (Picard)' : '线性 FVM';
  $('sumBndMeta').textContent = `${env.mode === 'sealed' ? '密闭壳' : '裸板'} · ${p.ambient}°C`;
  $('sumSrcMeta').textContent = `${p.sources.length} 热源 · ${p.probes.length} 测点`;
  $('sumPkgMeta').textContent = `${p.packages.length} 器件`;
  const modeLabels = {
    steady: '纯稳态',
    pulse: `脉冲 ${p.heat}s+${p.cool}s`,
    multistage: `多段 (${p.multistage.length}点)`,
    periodic: `周期 ${p.periodic.period_s}s`,
  };
  $('sumRunMeta').textContent = (modeLabels[p.runMode] || '脉冲') + (sub.enabled ? ` · 子模型${sub.fine_cell_mm}mm` : '');

  updateMeshCoverageDisplay();
  renderComponentsPanel();
  renderStackupEditor();
  renderHeatsinkList();
  renderSourcesTable();
  renderProbesTable();
  renderPackagesTable();
  renderMultistageEditor();
  renderLayerStrip();
}

function updateMeshCoverageDisplay() {
  const p = store.state.project;
  const stats = computeMeshPresetsAndStats(p.w, p.h, p.layers, p.cell, p.sources);
  const meshRec = recommendMeshForBoard(p.w, p.h, p.layers);

  const covBar = $('meshCoverageBar');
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
  if (componentCategory(comp) !== 'mos' || !Array.isArray(comp.pads)) return null;
  const pads = comp.pads.filter(pad => Array.isArray(pad) && pad.length === 4 &&
    pad.every(Number.isFinite) && pad[2] > 0 && pad[3] > 0);
  const area = pad => pad[2] * pad[3];
  pads.sort((a, b) => area(b) - area(a));
  if (pads.length < 2 || area(pads[0]) < 2 * area(pads[1])) return null;
  const [x, y, w, h] = pads[0];
  if (Math.abs(x - comp.x) > comp.w / 2 || Math.abs(y - comp.y) > comp.h / 2) return null;
  return { x, y, w, h };
}

function convertComponentToSource(comp, pad = null) {
  const p = store.state.project;
  const existingIdx = p.sources.findIndex((s) => s[0] === comp.ref);
  if (existingIdx < 0 && p.sources.length >= 24) {
    showToast('热源数量已达 24 个上限');
    return;
  }
  store.pushUndo();
  const { x: rx, y: ry, a: rw, c: rh } = pad
    ? fitRegion(pad.x, pad.y, pad.w, pad.h, p.w, p.h)
    : fitRegion(comp.x, comp.y, Math.max(1, comp.w), Math.max(1, comp.h), p.w, p.h);
  if (existingIdx >= 0) {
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
  if (!box || !listEl || !badge) return;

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
  const listed = category === 'all' ? allComps : allComps.filter((comp) => componentCategory(comp) === category);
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
  listEl.innerHTML =
    visible
      .map((c) => {
        const isSel = selRef === c.ref;
        const sideLbl = c.layer === 1 ? 'L1 顶' : `L${c.layer}`;
        const metaTxt = `${c.label && c.label !== c.ref ? `${c.label} · ` : ''}${({ mos: 'MOS 候选 · ', shunt: '分流候选 · ', pad: '焊盘候选 · ' })[componentCategory(c)] || ''}${c.w.toFixed(1)}×${c.h.toFixed(1)}mm @ (${c.x.toFixed(1)},${c.y.toFixed(1)})`;
        const escRef = escapeHtml(c.ref);
        const pad = largeMosPad(c);
        return `
          <div class="comp-item ${isSel ? 'active' : ''}" data-ref="${escRef}">
            <button type="button" class="comp-info comp-focus-btn" data-ref="${escRef}" aria-label="定位元件 ${escRef}" style="background:none;border:none;padding:0;text-align:left;cursor:pointer;color:inherit;">
              <div class="comp-ref-row">
                <span class="comp-ref">${escRef}</span>
                <span class="comp-side">${sideLbl}</span>
              </div>
              <div class="comp-meta">${escapeHtml(metaTxt)}</div>
            </button>
            <div class="comp-actions">
              ${pad ? `<button type="button" class="btn btn-xs comp-add-src" data-pad="large" data-ref="${escRef}" title="仅在最大焊盘注热 · ${pad.w}×${pad.h} mm · 请核对封装">+大焊盘</button>` : ''}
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

  const byRef = new Map(visible.map((c) => [c.ref, c]));
  listEl.querySelectorAll('.comp-focus-btn').forEach((btn) => {
    btn.onclick = () => focusComponentIn2D(byRef.get(btn.dataset.ref));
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
  let html = '';

  for (let i = 0; i < p.layers; i++) {
    html += `
      <div class="field">
        <label>L${i + 1} 铜厚 <span class="unit">µm</span></label>
        <input type="number" class="cu-input" data-idx="${i}" step="1" min="5" max="400" value="${p.cu[i] ?? 35}">
      </div>
    `;
    if (i < p.layers - 1) {
      const gapLabel = rec.labels[i] || `介质 L${i + 1}-L${i + 2}`;
      html += `
        <div class="field">
          <label>${gapLabel} <span class="unit">mm</span></label>
          <input type="number" class="gap-input" data-idx="${i}" step="0.01" min="0.02" max="5" value="${p.gaps[i] ?? 0.2}">
        </div>
      `;
    }
  }
  host.innerHTML = html;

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
      <div class="row-between" style="padding:4px 0;border-bottom:1px solid #e2e8f0;font-size:11.5px;">
        <div>
          <strong>${escapeHtml(blk.name)}</strong>
          <span class="mono" style="color:#475569;">(${blk.dynamic ? `动态 C=${calc.cBlock} J/K` : `等效 h=${calc.hEq} W/m²K`} · R_tot=${calc.rTotal} K/W)</span>
        </div>
        <button type="button" class="btn btn-xs del-hs-btn" data-idx="${idx}">删除</button>
      </div>
    `);
  });

  (p.pads || []).forEach((pad, idx) => {
    items.push(`
      <div class="row-between" style="padding:4px 0;border-bottom:1px solid #e2e8f0;font-size:11.5px;">
        <span class="mono">TIM${idx + 1} · L${pad[0]} (${pad[1]},${pad[2]})</span>
        <div class="region-size">${[[3, '宽度'], [4, '高度'], [5, '换热系数']].map(([col, label]) =>
          `<input type="number" step="0.1" value="${pad[col]}" class="pad-dim" data-idx="${idx}" data-col="${col}" aria-label="TIM ${label}">`).join('')}</div>
        <button type="button" class="btn btn-xs del-pad-btn" data-idx="${idx}">删除</button>
      </div>
    `);
  });

  host.innerHTML = items.length ? items.join('') : '尚未配置导热垫或铝散热块。';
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
      const value = Number(input.value);
      const edge = col === 3
        ? 2 * Math.min(pad[1], p.w - pad[1]) : 2 * Math.min(pad[2], p.h - pad[2]);
      if (!input.value || !Number.isFinite(value) || (col === 5 ? value < 0 : value < .001 || value > edge)) {
        input.value = pad[col];
        return showToast('尺寸须位于板框内，换热系数须为非负值');
      }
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
  const proposed = col === 0 ? input.value.trim() : Number(input.value);
  const reject = (message) => {
    input.value = row[col];
    showToast(message);
    return false;
  };
  if (col === 0) {
    if (!/^[A-Za-z0-9_\u4e00-\u9fff]+$/.test(proposed) || rows.some((r, i) => i !== idx && r[0] === proposed)) {
      return reject('名称须唯一，可用中英文、数字和下划线');
    }
  } else {
    if (input.value === '' || !Number.isFinite(proposed)) return reject('请输入有效数值');
    if (col === 1 && (!Number.isInteger(proposed) || proposed < 1 || proposed > p.layers)) return reject('层号超出叠层范围');
    if (col === 6 && (proposed < 0 || proposed > 1000)) return reject('功耗须在 0–1000 W 范围内');
    if (col >= 2 && col <= 5) {
      const dimensions = row.slice(2, 6);
      dimensions[col - 2] = proposed;
      const [x, y, a, c] = dimensions;
      if (a < 0.001 || c < 0.001 || x < a / 2 || y < c / 2 || x + a / 2 > p.w || y + c / 2 > p.h) {
        return reject('区域尺寸须为正且完整位于板框范围内');
      }
    }
  }
  if (row[col] === proposed) return false;
  store.pushUndo();
  const previous = row[col];
  row[col] = proposed;
  if (col === 0 && kind === 'source') pruneOrphanedSourceBindings(p, { [previous]: proposed });
  store.markProjectDirty('geometry');
  syncFormFromState();
  renderAllViews();
  return true;
}

function renderSourcesTable() {
  const p = store.state.project;
  const tbody = $('tbodySources');
  const sel = store.state.view.selectedItem;
  const pmMap = p.nonlinear?.powerModels || {};

  if (!p.sources.length) {
    tbody.innerHTML =
      '<tr><td colspan="8" style="color:#64748b;text-align:center;padding:8px;">当前无发热源（点击「+ 热源」或从 Gerber 元件列表添加；仿真至少需要 1 个热源）</td></tr>';
    return;
  }

  tbody.innerHTML = p.sources
    .map((row, idx) => {
      const [name, l, x, y, a, c, pw] = row;
      const isSel = sel?.kind === 'source' && sel?.index === idx;
      const pm = pmMap[name];
      const pmLabel = pm && pm.enabled ? (pm.kind === 'mos_split' ? 'MOS' : pm.kind === 'beta' ? 'β' : 'α') : '恒定';
      const escName = escapeHtml(name);
      return `
        <tr class="${isSel ? 'selected' : ''}" data-idx="${idx}">
          <td><input class="name-in src-f" data-col="0" value="${escName}"></td>
          <td><input type="number" class="src-f" data-col="1" min="1" max="${p.layers}" value="${l}" style="width:36px;"></td>
          <td><input type="number" class="src-f" data-col="2" step="0.5" value="${x}"></td>
          <td><input type="number" class="src-f" data-col="3" step="0.5" value="${y}"></td>
          <td><div class="region-size">
            <input type="number" class="src-f" data-col="4" min="0.001" step="0.1" value="${a}" aria-label="区域宽度">
            <input type="number" class="src-f" data-col="5" min="0.001" step="0.1" value="${c}" aria-label="区域高度">
          </div></td>
          <td><input type="number" class="src-f" data-col="6" step="0.1" min="0" value="${pw}"></td>
          <td><button type="button" class="btn btn-xs edit-pm-btn" data-name="${escName}">${pmLabel}</button></td>
          <td><button type="button" class="btn btn-xs del-src-btn" data-idx="${idx}" aria-label="删除热源 ${escName}">×</button></td>
        </tr>
      `;
    })
    .join('');

  tbody.querySelectorAll('.src-f').forEach((inp) => {
    inp.onchange = () => {
      const tr = inp.closest('tr');
      const idx = Number(tr.dataset.idx);
      const col = Number(inp.dataset.col);
      applyRegionInput('source', idx, col, inp);
    };
  });

  tbody.querySelectorAll('.edit-pm-btn').forEach((btn) => {
    btn.onclick = () => openPowerModelModal(btn.dataset.name);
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
}

function renderProbesTable() {
  const p = store.state.project;
  const tbody = $('tbodyProbes');
  const sel = store.state.view.selectedItem;

  if (!p.probes.length) {
    tbody.innerHTML =
      '<tr><td colspan="6" style="color:#64748b;text-align:center;padding:8px;">当前无测温点（允许 0 测点直接运行全板热场仿真）</td></tr>';
    return;
  }

  tbody.innerHTML = p.probes
    .map((row, idx) => {
      const [name, l, x, y, a, c] = row;
      const isSel = sel?.kind === 'probe' && sel?.index === idx;
      const escName = escapeHtml(name);
      return `
        <tr class="${isSel ? 'selected' : ''}" data-idx="${idx}">
          <td><input class="name-in prb-f" data-col="0" value="${escName}"></td>
          <td><input type="number" class="prb-f" data-col="1" min="1" max="${p.layers}" value="${l}" style="width:36px;"></td>
          <td><input type="number" class="prb-f" data-col="2" step="0.5" value="${x}"></td>
          <td><input type="number" class="prb-f" data-col="3" step="0.5" value="${y}"></td>
          <td><div class="region-size">
            <input type="number" class="prb-f" data-col="4" min="0.001" step="0.1" value="${a}" aria-label="区域宽度">
            <input type="number" class="prb-f" data-col="5" min="0.001" step="0.1" value="${c}" aria-label="区域高度">
          </div></td>
          <td><button type="button" class="btn btn-xs del-prb-btn" data-idx="${idx}" aria-label="删除测点 ${escName}">×</button></td>
        </tr>
      `;
    })
    .join('');

  tbody.querySelectorAll('.prb-f').forEach((inp) => {
    inp.onchange = () => {
      const idx = Number(inp.closest('tr').dataset.idx);
      const col = Number(inp.dataset.col);
      applyRegionInput('probe', idx, col, inp);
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
  if (addBtn) {
    addBtn.disabled = p.sources.length === 0;
    addBtn.title = p.sources.length === 0 ? '请先添加发热源后再绑定 Cauer 封装' : '为热源添加 Cauer 结温封装模型';
  }

  if (!p.packages.length) {
    const emptyMsg =
      p.sources.length === 0
        ? '当前无发热源，封装绑定已同步清空（重新添加热源后可再配置）'
        : '尚未配置器件封装（点击「+ 封装」绑定 R_jc / C_j 以计算芯片结温 Tj）';
    tbody.innerHTML = `<tr><td colspan="6" style="color:#64748b;text-align:center;padding:8px;">${emptyMsg}</td></tr>`;
    return;
  }

  tbody.innerHTML = p.packages
    .map(
      (row, idx) => `
      <tr data-idx="${idx}">
        <td>
          <select class="pkg-f" data-col="0" style="width:74px;">
            ${p.sources.map((s) => `<option value="${escapeHtml(s[0])}" ${s[0] === row[0] ? 'selected' : ''}>${escapeHtml(s[0])}</option>`).join('')}
          </select>
        </td>
        <td><input type="number" class="pkg-f" data-col="1" step="0.1" value="${row[1]}"></td>
        <td><input type="number" class="pkg-f" data-col="2" step="0.1" value="${row[2]}"></td>
        <td><input type="number" class="pkg-f" data-col="3" step="0.005" value="${row[3]}"></td>
        <td><input type="number" class="pkg-f" data-col="4" step="0.01" value="${row[4]}"></td>
        <td><button type="button" class="btn btn-xs del-pkg-btn" data-idx="${idx}" aria-label="删除封装 ${escapeHtml(row[0])}">×</button></td>
      </tr>
    `
    )
    .join('');

  tbody.querySelectorAll('.pkg-f').forEach((el) => {
    el.onchange = () => {
      const idx = Number(el.closest('tr').dataset.idx);
      const col = Number(el.dataset.col);
      p.packages[idx][col] = col === 0 ? el.value : Number(el.value);
      store.markProjectDirty();
    };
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
  if (!host) return;
  host.innerHTML = (p.multistage || [])
    .map((st, idx) => {
      const sumP = Object.values(st.powers || {}).reduce((a, b) => a + Number(b || 0), 0);
      return `
        <div class="row-between" style="background:#fff;border:1px solid #e2e8f0;border-radius:4px;padding:4px 6px;">
          <label style="font-size:11px;">t=<input type="number" class="ms-t mono" data-idx="${idx}" step="0.5" min="0" value="${st.t}" style="width:52px;"> s</label>
          <label style="font-size:11px;">比例缩放 <input type="number" class="ms-scale mono" data-idx="${idx}" step="0.1" min="0" value="${
            p.sources.reduce((s, r) => s + Number(r[6]), 0) > 0
              ? (sumP / p.sources.reduce((s, r) => s + Number(r[6]), 0)).toFixed(2)
              : 1
          }" style="width:48px;">×P (${sumP.toFixed(1)}W)</label>
          <button type="button" class="btn btn-xs del-ms-btn" data-idx="${idx}">×</button>
        </div>
      `;
    })
    .join('');

  host.querySelectorAll('.ms-t').forEach((inp) => {
    inp.onchange = () => {
      p.multistage[Number(inp.dataset.idx)].t = Math.max(0, Number(inp.value) || 0);
      store.markProjectDirty();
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
    };
  });
}

function renderLayerStrip() {
  const L = store.state.board?.layers || store.state.project.layers || 2;
  const active = Math.min(L - 1, store.state.view.activeLayer);
  const strip = $('layerStrip');
  strip.innerHTML = Array.from({ length: L }, (_, i) => {
    const label = i === 0 ? 'L1 顶' : i === L - 1 ? `L${L} 底` : `L${i + 1}`;
    return `<button type="button" class="layer-btn ${i === active ? 'active' : ''}" data-layer="${i}">${label}</button>`;
  }).join('');

  strip.querySelectorAll('.layer-btn').forEach((btn) => {
    btn.onclick = () => {
      // CRITICAL: Pure view mutation — NEVER clears or invalidates simulation results!
      const nextLayer = Number(btn.dataset.layer);
      store.updateView({ activeLayer: nextLayer });
      renderLayerStrip();
      renderAllViews();
    };
  });

  // Also sync 3D Solo Layer dropdown
  const soloSel = $('selSoloLayer');
  const curSolo = store.state.view.view3d.soloLayer;
  soloSel.innerHTML =
    `<option value="-1" ${curSolo === -1 ? 'selected' : ''}>全部铜层</option>` +
    Array.from({ length: L }, (_, i) => `<option value="${i}" ${curSolo === i ? 'selected' : ''}>仅看 L${i + 1}</option>`).join('');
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
  if (nCases > 1) {
    cSel.style.display = 'inline-block';
    cSel.innerHTML = store.state.project.sources
      .slice(0, nCases)
      .map((s, i) => `<option value="${i}" ${i === store.state.view.caseIdx ? 'selected' : ''}>1W: ${s[0]}</option>`)
      .join('');
  } else {
    cSel.style.display = 'none';
  }
}

// =========================================================================
// Render All Views (2D, 3D, Colorbar, KPI Strip, Analytical Tabs)
// =========================================================================

function renderAllViews() {
  const st = store.state;
  const res = st.result;

  // Stale result banner
  $('staleBanner').classList.toggle('visible', Boolean(res.data && res.stale));

  // Colorbar calculation
  const amb = res.snapshotAmbient ?? st.project.ambient;
  let minC = amb;
  let maxC = amb + 50;
  if (res.fieldData && res.data?.fields_meta) {
    if (st.view.scaleMode === 'locked') {
      minC = st.view.lockMinC;
      maxC = st.view.lockMaxC;
    } else {
      const scope = st.view.scaleMode === 'layer' ? st.view.activeLayer : 'all';
      const b = computeFieldBounds(
        res.fieldData,
        res.data.fields_meta,
        st.view.momentIdx,
        st.view.caseIdx,
        scope,
        amb,
        st.board?.fill,
        localFieldMetadata(res.data)
      );
      minC = b.minC;
      maxC = b.maxC;
    }
  }
  renderColorbar($('colorbarCanvas'), $('colorbarTicks'), st.view.colormap, minC, maxC);
  $('colorbarScope').textContent =
    st.view.scaleMode === 'layer' ? `L${st.view.activeLayer + 1}` : st.view.scaleMode === 'locked' ? '锁定' : '统一';

  // 2D view
  if (editor2d && st.view.viewportTab === '2d') {
    editor2d.render(st);
  }

  // 3D view
  if (viewer3d && st.view.viewportTab === '3d') {
    viewer3d.setThermalField(res, st.view);
    viewer3d.resize();
  }

  // Thermal matrix pane
  if (st.view.viewportTab === 'matrix') {
    renderCouplingMatrix($('matrixHost'), res.data, st.project);
  }

  renderKpiStrip();
  renderResultTabs();
}

function renderKpiStrip() {
  const st = store.state;
  const res = st.result;
  if (!res.data) {
    $('kpiMaxBoard').textContent = '—';
    $('kpiMaxTj').textContent = '—';
    $('kpiTotalP').textContent = `${st.project.sources.reduce((s, r) => s + Number(r[6] || 0), 0).toFixed(2)} W`;
    $('kpiMargin').textContent = `${st.project.ambient}°C / 待算`;
    $('kpiBalance').textContent = '—';
    $('kpiStatus').textContent = '待仿真';
    $('kpiStatus').className = 'kpi-val';
    return;
  }

  const amb = res.snapshotAmbient;
  const meta = res.data.fields_meta;
  const bAll =
    res.fieldData && meta
      ? computeFieldBounds(
          res.fieldData,
          meta,
          st.view.momentIdx,
          st.view.caseIdx,
          'all',
          amb,
          st.board?.fill,
          localFieldMetadata(res.data)
        )
      : { maxC: amb };
  const sum = res.snapshotSummary;
  const momentTjC = getMaxTjForMoment(res.data, amb, st.view.momentIdx, st.view.caseIdx, st.project);
  const tLimit = Number(st.project.nonlinear?.tLimitC || 175);
  const peakRef = momentTjC !== null ? momentTjC : bAll.maxC;
  const margin = tLimit - peakRef;

  $('kpiMaxBoard').textContent = `${bAll.maxC.toFixed(1)} °C`;
  $('kpiMaxTj').textContent = momentTjC !== null ? `${momentTjC.toFixed(1)} °C` : '未配封装';
  $('kpiTotalP').textContent = `${sum.totalP.toFixed(2)} W`;
  $('kpiMargin').textContent = `${amb}°C / ${margin >= 0 ? '+' : ''}${margin.toFixed(1)} K`;
  $('kpiMargin').className = margin < 0 ? 'kpi-val danger' : margin < 15 ? 'kpi-val warn' : 'kpi-val ok';
  $('kpiBalance').title = '稳态与瞬态中最大的绝对能量收支差额，子模型模式仅统计局部内部区域';
  $('kpiBalance').textContent = `${sum.balanceW.toExponential(1)} W`;

  const nl = res.data.nonlinear_log;
  const sub = res.data.submodel;
  if (nl && nl.enabled) {
    const map = {
      converged: ['已收敛', 'ok'],
      limit_exceeded: ['超温限值', 'danger'],
      thermal_runaway_risk: ['热失控风险', 'danger'],
      divergence_guard_stopped: ['松弛保护停止', 'warn'],
      not_converged: ['未达容差', 'warn'],
    };
    const [txt, cls] = map[nl.status] || ['完成', 'ok'];
    $('kpiStatus').textContent = sub
      ? `子模型${txt} (${nl.iterations}轮 · ${sub.mesh?.dx_f_mm}mm)`
      : `${txt} (${nl.iterations}轮)`;
    $('kpiStatus').className = `kpi-val ${cls}`;
  } else if (sub) {
    $('kpiStatus').textContent = `子模型完成 (${sub.mesh?.dx_f_mm}mm)`;
    $('kpiStatus').className = 'kpi-val ok';
  } else {
    $('kpiStatus').textContent = `线性求解完成`;
    $('kpiStatus').className = 'kpi-val ok';
  }
}

function renderResultTabs() {
  const st = store.state;
  const res = st.result;

  // Tab 1: Transient Curves
  renderTransientChart($('chartHost'), res.data, st.project, st.view, st.measuredCsv);

  // Tab 2: Top-5 Spaced Hotspots & Probe Table
  const hsBody = $('tbodyHotspots');
  const prbBody = $('tbodyProbeSummary');
  if (res.fieldData && res.data?.fields_meta) {
    const w = st.board?.w || st.project.w;
    const h = st.board?.h || st.project.h;
    const hotspots = findTopHotspots(
      res.fieldData,
      res.data.fields_meta,
      st.view.momentIdx,
      st.view.caseIdx,
      st.view.activeLayer,
      w,
      h,
      res.snapshotAmbient,
      st.board?.fill?.[st.view.activeLayer],
      { count: 5, minDistMm: 5.0 }
    );
    hsBody.innerHTML = hotspots.length
      ? hotspots
          .map(
            (hs) => `
          <tr class="hotspot-row" data-layer="${hs.layer - 1}" data-x="${hs.xMm}" data-y="${hs.yMm}" style="cursor:pointer;">
            <td class="mono">#${hs.rank}</td>
            <td class="mono">L${hs.layer}</td>
            <td class="mono">${hs.xMm.toFixed(1)}</td>
            <td class="mono">${hs.yMm.toFixed(1)}</td>
            <td class="mono" style="font-weight:700;color:#b91c1c;">${hs.tempC.toFixed(2)}</td>
            <td class="mono">+${hs.riseK.toFixed(2)}</td>
          </tr>
        `
          )
          .join('')
      : '<tr><td colspan="6" style="color:#64748b;">当前层无显著热点</td></tr>';

    hsBody.querySelectorAll('.hotspot-row').forEach((tr) => {
      tr.onclick = () => {
        const lIdx = Number(tr.dataset.layer);
        const xMm = Number(tr.dataset.x);
        const yMm = Number(tr.dataset.y);
        store.updateView({
          activeLayer: lIdx,
          lastPick: { layer: lIdx + 1, xMm, yMm, tempC: null, riseK: null },
        });
        if (viewer3d && st.view.viewportTab === '3d') {
          viewer3d.focusPoint(lIdx, xMm, yMm);
        }
        renderLayerStrip();
        renderAllViews();
      };
    });
  } else {
    hsBody.innerHTML = '<tr><td colspan="6" style="color:#64748b;">仿真后自动列出 Top-5 热点</td></tr>';
  }

  if (res.data) {
    const amb = res.snapshotAmbient;
    const cIdx = Math.min((res.data.steady?.length || 1) - 1, st.view.caseIdx);
    const lastZ = res.data.z?.[res.data.z.length - 1]?.[cIdx] || [];
    const steadyZ = res.data.steady?.[cIdx] || [];
    const rows = [];
    st.project.probes.forEach((pRow, i) => {
      rows.push([pRow[0], amb + Number(lastZ[i] || 0), amb + Number(steadyZ[i] || 0), Number(steadyZ[i] || 0)]);
    });
    const auxNames = res.data.aux_names || [];
    const lastAux = res.data.aux?.[res.data.aux.length - 1]?.[cIdx] || [];
    const steadyAux = res.data.aux_steady?.[cIdx] || [];
    auxNames.forEach((aname, i) => {
      rows.push([aname, amb + Number(lastAux[i] || 0), amb + Number(steadyAux[i] || 0), Number(steadyAux[i] || 0)]);
    });
    prbBody.innerHTML = rows.length
      ? rows
          .map(
            (r) =>
              `<tr><td class="mono">${escapeHtml(r[0])}</td><td class="mono">${r[1].toFixed(2)}</td><td class="mono">${r[2].toFixed(2)}</td><td class="mono">+${r[3].toFixed(2)}</td></tr>`
          )
          .join('')
      : '<tr><td colspan="4" style="color:#64748b;">未配置测温点与封装节点（可在 2D/3D 热图或左侧热点榜查看全板温度）</td></tr>';
  } else {
    prbBody.innerHTML = '<tr><td colspan="4" style="color:#64748b;">待仿真</td></tr>';
  }

  // Tab 3: Multi-device Superposition Mix (only in linear 1W unit mode)
  const mixHost = $('mixHost');
  if (!res.data) {
    mixHost.innerHTML = '<p class="note-hint">在「单器件 1 W 矩阵」模式下完成仿真后，可免重算快速试算任意功率组合下的测点温升。</p>';
  } else if (res.data.nonlinearMode || res.data.steady.length !== st.project.sources.length) {
    mixHost.innerHTML =
      '<p class="note-hint">当前为「同时发热 / 非线性电热耦合」实际负载直算模式。根据物理守恒规则，已禁用 1 W 线性叠加，修改功耗后请直接重新仿真。</p>';
  } else if (!st.project.probes.length) {
    mixHost.innerHTML = '<p class="note-hint">当前未配置测温点，添加测温点并重新仿真后可查看 1 W 线性叠加试算。</p>';
  } else {
    const amb = res.snapshotAmbient;
    const mat = res.data.steady;
    const pVec = st.project.sources.map((s) => Number(s[6] || 0));
    const probeTemps = st.project.probes.map((prb, j) => {
      let rise = 0;
      for (let i = 0; i < pVec.length; i++) rise += pVec[i] * Number(mat[i]?.[j] || 0);
      return { name: prb[0], rise, temp: amb + rise };
    });
    mixHost.innerHTML = `
      <div class="note-hint" style="margin-bottom:6px;">线性叠加试算（基于当前各热源功率 P，实时叠加 Z_ij 矩阵）：</div>
      <div class="row-bar">
        ${probeTemps
          .map(
            (pt) =>
              `<div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;padding:4px 8px;" class="mono">${escapeHtml(pt.name)}: <strong>${pt.temp.toFixed(1)}°C</strong> (+${pt.rise.toFixed(1)}K)</div>`
          )
          .join('')}
      </div>
    `;
  }

  // Tab 4: Convergence & Boundary Heat Flux Log
  if (!res.data || res.stale) $('verifyHost').textContent = '请先按当前参数完成仿真。';
  const logHost = $('logHost');
  if (!res.data) {
    logHost.innerHTML = '<p class="note-hint">仿真后此处显示 Picard 迭代日志、各边界散热量分配与物理核查提示。</p>';
  } else {
    const flux = res.data.boundary_flux?.[st.view.momentIdx]?.[st.view.caseIdx] || null;
    const nl = res.data.nonlinear_log;
    const fluxHtml = flux
      ? `
        <div class="sub-box">
          <div class="sub-box-title">板面散热估算（相对环境温度，子模型模式取粗板）</div>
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
      return `<div class="mono" style="font-size:11.5px;line-height:1.7;">
        ${label}瞬态 Picard · ${log.steps} 个内部步 · 共 ${log.iterations} 轮 · 单步最多 ${log.max_iterations} 轮<br>
        最大末轮 ΔT ${log.max_dT_K.toPrecision(4)} K · ΔP ${log.max_dP_pct.toPrecision(4)}% · 收支误差 ${log.max_balance_W.toExponential(2)} W<br>
        峰值 ${log.peak_C.toFixed(2)} °C（${log.peak_time_s.toPrecision(5)} s）· 二分重试 ${log.subdivisions} 次 · 矩阵分解 ${log.factorizations} 次
      </div>`;
    }
    const nlHtml =
      nl && nl.enabled
        ? `
        <div class="sub-box">
          <div class="sub-box-title">电热求解状态 (${nl.status})</div>
          <div class="mono" style="font-size:11.5px;line-height:1.7;">
            稳态 Picard · ${res.data.submodel ? '粗板与局部各项最大值 · ' : ''}轮次 ${nl.iterations} · 末轮 ΔT=${nl.max_dT_K.toPrecision(4)} K · ΔP=${nl.rel_dP_pct.toPrecision(4)}% · 稳态收支误差=${nl.balance_pct.toPrecision(4)}%<br>
            ${res.data.submodel ? '粗板' : '整板'}稳态换热 · h_top=${nl.eff_h?.h_top_eff?.toFixed(2) ?? '—'}, h_bot=${nl.eff_h?.h_bot_eff?.toFixed(2) ?? '—'} W/(m²·K)<br>
            稳态功耗 (W): [${(nl.final_powers_W || []).map((v, i) => `${st.project.sources[i]?.[0]}:${v.toFixed(2)}`).join(', ')}]
          </div>
          ${transientRow('整板', nl.transient)}
          <div class="note-hint">${(res.data.notes || []).map(escapeHtml).join('<br>')}</div>
        </div>
      `
        : `<div class="sub-box"><div class="sub-box-title">求解器记录</div><div class="note-hint">${(res.data.notes || []).map(escapeHtml).join('<br>') || '无附加记录。'}</div></div>`;
    const sub = res.data.submodel;
    let subHtml = '';
    if (sub) {
      const windows = res.data.submodel_windows || [sub];
      const qualityRows = windows.filter((item) => item.quality).map((item, i) => {
        const q = item.quality;
        return `<li>窗口 ${i + 1} · ${escapeHtml(item.sources.join('、'))} ·
          ${q.rating === 'pass' ? '一致性检查通过' : '需复核'} · 最大接缝温差
          ${q.seam_max_K.toFixed(3)} K · 最大热流差 ${q.max_cut_delta_W.toPrecision(4)} W</li>`;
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
            <td>${lbl} ${isCut ? '<span style="color:#0284c7;">[截断边]</span>' : '<span style="color:#64748b;">[实边]</span>'}</td>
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
      subHtml = `
        <div class="sub-box" style="grid-column:1 / -1;">
          <div class="sub-box-title">
            <span>Adaptive Thermal Submodeling 工程诊断</span>
            <span class="mono" style="color:#0369a1;">${escapeHtml(sub.coupling_mode || '')}</span>
          </div>
          <div class="mono" style="font-size:11px;line-height:1.65;color:#1e293b;">
            ${qualityRows ? `<ul>${qualityRows}</ul>` : ''}
            ${picardRows}
            ${sub.local_eff_h ? `局部稳态换热 · h_top=${sub.local_eff_h.h_top_eff.toFixed(2)} · h_bot=${sub.local_eff_h.h_bot_eff.toFixed(2)} W/(m²·K)<br>` : ''}
            ${transientRow('全局', sub.global_transient)}
            ${transientRow('局部', sub.local_transient)}
            <strong>局部能量收支（W，向外为正，含全部跨界连接）</strong><br>
            ${energyRows}
            <strong>耦合口径</strong>：${escapeHtml(sub.coupling_mode || '')} · <strong>外壳边界</strong>：${escapeHtml(sub.shell_boundary_note || '')}<br>
            <strong>子模型窗口</strong>：X [${Number(win.x_I_min ?? 0).toFixed(1)}, ${Number(win.x_I_max ?? 0).toFixed(1)}] × Y [${Number(win.y_I_min ?? 0).toFixed(1)}, ${Number(win.y_I_max ?? 0).toFixed(1)}] mm（面积占比 ${(areaRatio * 100).toFixed(1)}% · 截断边 ${nCut}/4）<br>
            <strong>细网格与性能</strong>：局部 ${msh.local_nx}×${msh.local_ny} (${msh.local_cells} 单元 · ${msh.dx_f_mm}×${msh.dy_f_mm} mm · 过孔 ${msh.vias_in_submodel ?? 0}) · 耗时 ${perf.elapsed_ms ?? '—'} ms · Python 跟踪峰值 ${perf.peak_python_mb ?? '—'} MB · 边界历史 ${perf.boundary_history_kb ?? '—'} KB<br>
            ${outerTxt}
            ${outer.history?.length ? ` · 末轮稳态 ΔP ${outer.history.at(-1).steady_dP_pct.toPrecision(4)}% · 瞬态 ΔP ${outer.history.at(-1).transient_dP_pct.toPrecision(4)}%` : ''}
          </div>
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
                <tr style="background:#f8fafc;">
                  <td>铜层导热分项 (Copper)</td>
                  <td class="mono">${cuLoc.toFixed(4)}</td>
                  <td class="mono">${cuGlb.toFixed(4)}</td>
                  <td class="mono">${cuDif >= 0 ? '+' : ''}${cuDif.toFixed(4)}</td>
                </tr>
                <tr style="background:#f8fafc;">
                  <td>介质导热分项 (Dielectric)</td>
                  <td class="mono">${diLoc.toFixed(4)}</td>
                  <td class="mono">${diGlb.toFixed(4)}</td>
                  <td class="mono">${diDif >= 0 ? '+' : ''}${diDif.toFixed(4)}</td>
                </tr>
                <tr style="font-weight:700;background:#eff6ff;">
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
    logHost.innerHTML = subHtml + fluxHtml + nlHtml;
  }
}

// =========================================================================
// Modals & Wizards (Heatsink Wizard, Power P(T) CSV, Shunt I^2R)
// =========================================================================

function updateHeatsinkPreview() {
  const mat = HEATSINK_MATERIALS[$('hsMat').value] || HEATSINK_MATERIALS.al6063;
  const area = Math.max(1, Number($('hsW').value) * Number($('hsH').value));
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
  $('hsPreviewCalc').textContent = `接触面积 ${area.toFixed(0)} mm² · R_TIM=${calc.rTim} + R_c=${calc.rContact} + R_blk=${calc.rBlock} + R_sink=${calc.rSink} = ${calc.rTotal} K/W · 等效 h_eq=${calc.hEq} W/(m²·K) · 热容 C_block=${calc.cBlock} J/K`;
  return { mat, area, calc };
}

function openPowerModelModal(sourceName) {
  const p = store.state.project;
  const sel = $('pmSrcSelect');
  sel.innerHTML = p.sources
    .map((s) => `<option value="${s[0]}" ${s[0] === sourceName ? 'selected' : ''}>${s[0]} (基准 ${s[6]} W)</option>`)
    .join('');
  loadSinglePowerModelForm(sel.value);
  $('dlgPowerModel').showModal();
}

function loadSinglePowerModelForm(name) {
  const p = store.state.project;
  const src = p.sources.find((s) => s[0] === name);
  const baseP = src ? Number(src[6]) : 4.0;
  const pm = p.nonlinear.powerModels?.[name];

  $('pmKind').value = pm && pm.enabled ? pm.kind : 'off';
  $('pmNode').value = pm?.tempNode || 'Junction';
  $('pmTRef').value = pm?.tRef ?? 25;
  renderPmParamFields(baseP, pm);
}

function renderPmParamFields(baseP, pm) {
  const kind = $('pmKind').value;
  const grid = $('pmParamsGrid');
  const krWrap = $('pmKrWrap');
  krWrap.style.display = kind === 'mos_split' ? 'flex' : 'none';

  if (kind === 'off') {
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
    if (pm?.krTable?.length) {
      $('pmKrTable').value = pm.krTable.map((pt) => `${pt[0]}, ${pt[1]}`).join('\n');
    }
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
      files: parsedFiles,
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
    });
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

    // Wipe previous board's manual vias, TIM pads, heatsinks, packages, and P(T) overrides
    p.vias = [];
    p.pads = [];
    p.heatsinkBlocks = [];
    p.nonlinear.powerModels = {};
    if (p.submodel) p.submodel.target_source = '';

    // Place clean starter sources/probes sized to the newly imported board (zero leftover demo items!)
    const starter = buildStarterBoardItems(newW, newH, prev.layers, isSample);
    p.sources = starter.sources;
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
      parsed.edge ? `板框 · ${parsed.edge.name}` : '缺少独立板框，使用铜图包围框',
      parsed.drill ? `钻孔 · ${parsed.drill.name}` : '未识别钻孔文件，请核对是否需要手动加过孔',
      ...new Set([...(parsed.report ?? []), ...(prev.notes ?? [])]),
    ], !parsed.edge || !parsed.drill);
    const compCnt = prev.components?.length || 0;
    $('gerberStatus').textContent = `已导入 ${displayName} (${p.w}×${p.h} mm · ${p.layers}L · ${prev.vias?.length || 0} 过孔${compCnt ? ` · ${compCnt} 元件` : ''})`;
    $('hoverBadge2D').textContent = `已加载 ${displayName} · 滚轮以指针居中缩放，右键/空白拖动平移`;
    $('pickBadge3D').textContent = `已加载 ${displayName} · 拖曳旋转，仿真后点击表面测温`;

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

  const load = async (raw, label) => {
    if (store.state.busy) throw Error('当前任务仍在运行');
    validateProjectFile(raw);
    store.loadProject(raw);
    showGerberReport([]);
    $('gerberStatus').textContent = raw.files?.length ? `工程含 ${raw.files.length} 个 Gerber 铜层` : '手动矩形板';
    syncMomentAndCaseSelectors();
    syncFormFromState();
    await refreshPreview({ resetCamera: true });
    showToast(label);
  };
  $('btnRecoverProject').onclick = async () => {
    try {
      const saved = await readRecovery();
      if (!saved) throw Error('没有可恢复的副本');
      if (!window.confirm(`恢复 ${new Date(saved.savedAt).toLocaleString('zh-CN')} 的本地工程？`)) return;
      await load(JSON.parse(saved.project), '已恢复本地工程');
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
      await load(obj, `已打开工程 ${f.name}`);
    } catch (err) {
      showToast('打开工程失败: ' + err.message, 5000);
    }
    e.target.value = '';
  };

  $('btnSaveProject').onclick = () => {
    saveRecovery(store.serializeProject()).then(updateRecoveryStatus).catch(() => {});
    const blob = new Blob([store.serializeProject()], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `bldc_thermal_v1_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast('工程文件已导出');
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

  $('btnResetDemo').onclick = async () => {
    if (store.state.busy) return;
    store.loadProject(null);
    showGerberReport([]);
    $('gerberStatus').textContent = '支持拖放 ZIP，免 BOM / STEP 即可建模';
    $('hoverBadge2D').textContent = '移动鼠标定位，仿真后显示精确浮点温度';
    $('pickBadge3D').textContent = '左键拖曳旋转 · 滚轮缩放 · 点击板面读取精确浮点温度';
    syncMomentAndCaseSelectors();
    syncFormFromState();
    await refreshPreview({ resetCamera: true });
    showToast('已恢复默认 4 层 BLDC 三相桥示例');
  };

  $('btnGuide').onclick = () => $('dlgGuide').showModal();

  // Close buttons for all dialogs
  document.querySelectorAll('.modal-close').forEach((btn) => {
    btn.onclick = () => btn.closest('dialog')?.close();
  });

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

  // Board geometry & stackup
  const bindNum = (id, setter, needsPreview = false) => {
    $(id).onchange = () => {
      const v = Number($(id).value);
      if (!Number.isFinite(v)) return;
      setter(v);
      store.markProjectDirty();
      syncFormFromState();
      if (needsPreview) refreshPreview();
      else renderAllViews();
    };
  };

  bindNum('inBoardW', (v) => (store.state.project.w = Math.max(10, Math.min(200, v))), true);
  bindNum('inBoardH', (v) => (store.state.project.h = Math.max(10, Math.min(200, v))), true);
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
    if (p.files && p.files.length > 0 && L !== p.files.length) {
      // Clear Gerber files cleanly when user manually overrides layer count
      p.files = [];
      p.edge = null;
      p.drill = null;
      p.parts = {};
      p.silkscreen = { top: null, bottom: null };
      $('gerberStatus').textContent = '已切换为手动矩形板（如需使用 Gerber 请重新导入）';
      store.clearResult({ clearBoard: true });
      syncMomentAndCaseSelectors();
    } else {
      store.markProjectDirty();
    }
    p.layers = L;
    p.cu = Array.from({ length: L }, (_, i) => (i === 0 || i === L - 1 ? 70 : 35));
    const rec = recommendStackup(p.thick, p.cu, { symmetric: p.stackupSymmetric });
    p.gaps = rec.gaps;
    // Keep sources/probes within layer count
    p.sources.forEach((s) => (s[1] = Math.min(L, s[1])));
    p.probes.forEach((pr) => (pr[1] = Math.min(L, pr[1])));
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

  $('chkNonlinear').onchange = () => {
    const p = store.state.project;
    p.nonlinear.enabled = $('chkNonlinear').checked;
    if (p.nonlinear.enabled) {
      p.mode = 'load';
      // Ensure at least copper k(T) is active if user hasn't configured anything yet
      if (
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
    store.state.project.nonlinear.radiation.enabled = $('chkRadiation').checked;
    store.markProjectDirty();
  };
  $('chkAutoNatConv').onchange = () => {
    store.state.project.nonlinear.autoNaturalConv = $('chkAutoNatConv').checked;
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
    store.state.project.environment.mode = $('selEnvMode').value;
    store.markProjectDirty();
    syncFormFromState();
    refreshPreview();
  };
  bindNum('inEncL', (v) => (store.state.project.environment.length = v), true);
  bindNum('inEncW', (v) => (store.state.project.environment.width = v), true);
  bindNum('inEncH', (v) => (store.state.project.environment.height = v), true);
  bindNum('inEncWall', (v) => (store.state.project.environment.wall = v));
  bindNum('inEncTopGap', (v) => (store.state.project.environment.topGap = v), true);
  bindNum('inEncBotGap', (v) => (store.state.project.environment.botGap = v), true);
  bindNum('inEncOutH', (v) => (store.state.project.environment.outH = v));
  bindNum('inEncWallK', (v) => (store.state.project.environment.wallK = v));

  // Heatsink Wizard
  $('btnOpenHeatsinkWizard').onclick = () => {
    const p = store.state.project;
    $('hsX').value = Math.round(p.w * 0.5);
    $('hsY').value = Math.round(p.h * 0.55);
    $('hsW').value = Math.round(p.w * 0.55);
    $('hsH').value = Math.round(p.h * 0.36);
    updateHeatsinkPreview();
    $('dlgHeatsink').showModal();
  };
  ['hsW', 'hsH', 'hsTimT', 'hsTimK', 'hsTimRc', 'hsMat', 'hsBlkH', 'hsMassG', 'hsRSink'].forEach((id) => {
    $(id).oninput = updateHeatsinkPreview;
  });
  $('btnConfirmHeatsink').onclick = () => {
    const p = store.state.project;
    const { mat, area, calc } = updateHeatsinkPreview();
    const layer = $('hsLayer').value === 'top' ? 1 : p.layers;
    const dynamic = $('hsDynamic').value === 'dynamic';
    const x = Number($('hsX').value);
    const y = Number($('hsY').value);
    const w = Number($('hsW').value);
    const h = Number($('hsH').value);

    store.pushUndo();
    p.heatsinkBlocks.push({
      name: $('hsName').value.trim() || `HS${p.heatsinkBlocks.length + 1}`,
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
      pads: [[layer, x, y, w, h, dynamic ? calc.hTimOnly : calc.hEq]],
    });
    $('dlgHeatsink').close();
    store.markProjectDirty();
    renderHeatsinkList();
    refreshPreview();
    showToast(`已添加散热片 (${dynamic ? '动态热容节点' : '等效 h'})`);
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
    $('btnClearSources').onclick = () => {
      const p = store.state.project;
      if (!p.sources.length) return showToast('当前热源列表已为空');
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
          : '已清空所有热源（仿真前请重新添加至少 1 个热源）'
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
    $('btnClearProbes').onclick = () => {
      const p = store.state.project;
      if (!p.probes.length) return showToast('当前测温点列表已为空');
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

  $('btnAddPkg').onclick = () => {
    const p = store.state.project;
    if (!p.sources.length) return showToast('请先添加发热源后再绑定 Cauer 封装');
    store.pushUndo();
    p.packages.push([p.sources[0][0], 0.8, 1.2, 0.015, 0.06]);
    store.markProjectDirty();
    syncFormFromState();
  };

  // Power P(T) CSV & Single Model Modal
  $('btnImportPowerCsv').onclick = () => {
    if (!store.state.project.sources.length) return showToast('请先添加发热源后再配置 P(T) 温漂模型');
    openPowerModelModal(store.state.project.sources[0]?.[0]);
  };
  $('btnPickPowerCsvFile').onclick = () => $('filePowerCsv').click();
  $('filePowerCsv').onchange = async (e) => {
    const f = e.target.files?.[0];
    if (f) $('txtPowerCsv').value = await f.text();
    e.target.value = '';
  };
  $('btnApplyPowerCsv').onclick = () => {
    const parsed = parsePowerCsv($('txtPowerCsv').value);
    const count = Object.keys(parsed.models).length;
    if (!count) {
      $('csvFitSummary').textContent = parsed.warnings.join('；') || '未解析到有效模型';
      return;
    }
    const p = store.state.project;
    Object.assign(p.nonlinear.powerModels, parsed.models);
    p.nonlinear.enabled = true;
    p.mode = 'load';
    const fitLines = Object.entries(parsed.models).map(([ref, m]) =>
      m.r2 !== undefined
        ? `${ref}: P0=${m.p0}W, β=${m.beta}W/K, R²=${m.r2}`
        : `${ref}: P0=${m.p0}W, α=${m.alpha}/K`
    );
    $('csvFitSummary').textContent = `已导入 ${count} 个器件：${fitLines.join(' | ')}${
      parsed.warnings.length ? ' · 提示: ' + parsed.warnings.join('；') : ''
    }`;
    store.markProjectDirty();
    syncFormFromState();
    loadSinglePowerModelForm($('pmSrcSelect').value);
    showToast(`已导入 ${count} 个器件 P(T) 模型并启用非线性求解`);
  };
  $('pmSrcSelect').onchange = () => loadSinglePowerModelForm($('pmSrcSelect').value);
  $('pmKind').onchange = () => {
    const name = $('pmSrcSelect').value;
    const src = store.state.project.sources.find((s) => s[0] === name);
    renderPmParamFields(src ? Number(src[6]) : 4, store.state.project.nonlinear.powerModels?.[name]);
  };
  $('btnSaveSinglePm').onclick = () => {
    const p = store.state.project;
    const name = $('pmSrcSelect').value;
    const kind = $('pmKind').value;
    if (kind === 'off') {
      delete p.nonlinear.powerModels[name];
    } else {
      const model = {
        enabled: true,
        kind,
        tempNode: $('pmNode').value,
        tRef: Number($('pmTRef').value) || 25,
      };
      if (kind === 'alpha') {
        model.p0 = Number($('pmP0').value);
        model.alpha = Number($('pmAlpha').value);
      } else if (kind === 'beta') {
        model.p0 = Number($('pmP0').value);
        model.beta = Number($('pmBeta').value);
      } else {
        model.pCond = Number($('pmPCond').value);
        model.pSw = Number($('pmPSw').value);
        model.pOther = Number($('pmPOther').value);
        model.krTable = parseRdsOnTable($('pmKrTable').value);
      }
      p.nonlinear.powerModels[name] = model;
      p.nonlinear.enabled = true;
      p.mode = 'load';
    }
    store.markProjectDirty();
    syncFormFromState();
    showToast(`已保存 ${name} 的功耗温漂模型`);
  };

  // Shunt I^2R helper
  const updateShuntPreview = () => {
    const I = Number($('shuntI').value) || 0;
    const Rm = Number($('shuntR').value) || 0;
    const P = I * I * Rm * 1e-3;
    $('shuntResult').textContent = `P = I²·R = ${P.toFixed(3)} W`;
    return P;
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
  $('btnApplyShunt').onclick = () => {
    const idx = Number($('shuntTarget').value);
    const P = Math.round(updateShuntPreview() * 1000) / 1000;
    store.state.project.sources[idx][6] = P;
    $('dlgShunt').close();
    store.markProjectDirty();
    syncFormFromState();
    renderAllViews();
    showToast(`已写入分流电阻功耗 ${P} W`);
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

  document.querySelectorAll('.pulse-preset').forEach((btn) => {
    btn.onclick = () => {
      store.state.project.heat = Number(btn.dataset.heat);
      store.state.project.cool = Number(btn.dataset.cool);
      store.markProjectDirty();
      syncFormFromState();
    };
  });

  bindNum('inHeatS', (v) => (store.state.project.heat = Math.max(0.01, v)));
  bindNum('inCoolS', (v) => (store.state.project.cool = Math.max(0, v)));
  bindNum('inPerPeriod', (v) => (store.state.project.periodic.period_s = v));
  bindNum('inPerDuty', (v) => (store.state.project.periodic.duty_pct = v));
  bindNum('inPerPeak', (v) => (store.state.project.periodic.peak_scale = v));
  bindNum('inPerValley', (v) => (store.state.project.periodic.valley_scale = v));
  bindNum('inPerCycles', (v) => (store.state.project.periodic.cycles = Math.round(v)));
  bindNum('inPerDur', (v) => (store.state.project.periodic.duration_s = v));
  bindNum('inCellMm', (v) => (store.state.project.cell = Math.max(0.25, v)), true);
  bindNum('inSteps', (v) => (store.state.project.steps = Math.max(4, Math.min(60, Math.round(v)))));
  if ($('inFocusMm')) {
    bindNum('inFocusMm', (v) => (store.state.project.focus = Math.max(0, Math.min(200, v))));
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
    const powers = {};
    for (const s of p.sources) powers[s[0]] = Number(s[6]);
    p.multistage.push({ t: lastT + 2.0, powers });
    store.markProjectDirty();
    renderMultistageEditor();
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

  // Adaptive Thermal Submodeling controls
  if ($('chkSubmodel')) {
    $('chkSubmodel').onchange = () => {
      const p = store.state.project;
      if (!p.submodel) p.submodel = { enabled: false, margin_mm: 15, fine_cell_mm: 0.5, bidirectional_power: true, target_source: '' };
      p.submodel.enabled = $('chkSubmodel').checked;
      if (p.submodel.enabled && p.mode === 'unit') {
        p.mode = 'load';
      }
      store.markProjectDirty();
      syncFormFromState();
    };
    $('selSubMargin').onchange = () => {
      store.state.project.submodel.margin_mm = Number($('selSubMargin').value);
      store.markProjectDirty();
      syncFormFromState();
    };
    $('selSubFineCell').onchange = () => {
      store.state.project.submodel.fine_cell_mm = Number($('selSubFineCell').value);
      store.markProjectDirty();
      syncFormFromState();
    };
    $('selSubTarget').onchange = () => {
      store.state.project.submodel.target_source = $('selSubTarget').value;
      store.markProjectDirty();
    };
    for (const [id, key] of [['chkSubAdaptive', 'adaptive'], ['chkSubMulti', 'multi_window']]) {
      $(id).onchange = () => {
        store.state.project.submodel[key] = $(id).checked;
        store.markProjectDirty();
      };
    }
    $('chkSubBidir').onchange = () => {
      store.state.project.submodel.bidirectional_power = $('chkSubBidir').checked;
      store.markProjectDirty();
    };
  }

  // Main Viewport Tabs (2D / 3D / Matrix) — Pure view mutation, NEVER clears results!
  const switchViewportTab = (tab) => {
    store.updateView({ viewportTab: tab });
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

  // Moment, Case, Colormap, Scale Mode — Pure view mutations!
  $('selMoment').onchange = () => {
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

  // 2D CAD tools
  document.querySelectorAll('.tool2d-btn').forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll('.tool2d-btn').forEach((b) => b.classList.remove('btn-active'));
      btn.classList.add('btn-active');
      store.updateView({ tool2d: btn.dataset.tool });
    };
  });
  document.addEventListener('keydown', (event) => {
    if (!(event.ctrlKey || event.metaKey) || event.altKey ||
        event.target.closest('input, textarea, select, [contenteditable]')) return;
    const key = event.key.toLowerCase();
    if (key === 'z' || key === 'y') {
      event.preventDefault();
      $(key === 'y' || event.shiftKey ? 'btnRedo' : 'btnUndo').click();
    }
  });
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
  $('selSoloLayer').onchange = () => {
    store.updateView3D({ soloLayer: Number($('selSoloLayer').value) });
    if (viewer3d) viewer3d.applyViewOptions(store.state.view);
  };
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
    if (probeVals.length > 0) return { label: '主测点', val: Math.max(...probeVals) };
    if (fieldObj && resObj.fields_meta) {
      const m = Math.min(momentIdx, (resObj.fields_meta.moments || 1) - 1);
      const b = computeFieldBounds(fieldObj, resObj.fields_meta, m, 0, 'all', 0, null, resObj.submodel_fields_meta || null);
      return { label: '全板峰值', val: b.maxC };
    }
    throw Error('缺少可复核的测点或温度场');
  };

  async function verify(kind) {
    const result = store.state.result;
    if (store.state.busy) return;
    $('verifyHost').textContent = '';
    if (!result.data || result.stale) return showToast('请先按当前参数完成主仿真');
    const mesh = kind === 'mesh';
    const title = mesh ? '网格复核' : '时间步复核';
    setBusy(true, title + '…');
    try {
      const request = verificationRequest(buildSolverPayload(), result.data, kind);
      const fine = await apiJson(request.path, request.body);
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
      showToast(title + '失败 · ' + err.message, 5000);
    } finally {
      setBusy(false);
    }
  }

  $('btnVerifyMesh').onclick = () => verify('mesh');
  $('btnVerifySteps').onclick = () => verify('steps');

  $('btnLoadMeasuredCsv').onclick = () => $('fileMeasuredCsv').click();
  $('fileMeasuredCsv').onchange = async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const txt = await f.text();
    const pts = [];
    for (const line of txt.split(/\r?\n/)) {
      const parts = line.trim().split(/[,\t;]+/).map(Number);
      if (parts.length >= 2 && Number.isFinite(parts[0]) && Number.isFinite(parts[1])) {
        pts.push({ t: parts[0], tempC: parts[1] });
      }
    }
    store.state.measuredCsv = pts;
    renderResultTabs();
    showToast(`已叠加 ${pts.length} 个实测温度点`);
    e.target.value = '';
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
    const inputs = report.inputs;
    add('p', `板卡 ${inputs.width} × ${inputs.height} mm · ${inputs.layers} 层 · ${inputs.runMode} · 网格 ${inputs.cell} mm`);
    add('p', `板面峰值 ${report.summary.maxBoardC.toFixed(2)} °C · 总功率 ${report.summary.totalP.toFixed(3)} W · 能量差额 ${report.summary.balanceW.toExponential(3)} W`);
    const windows = report.submodel_windows || (report.submodel ? [report.submodel] : []);
    windows.forEach((item, index) => {
      const q = item.quality;
      add('p', `局部窗口 ${index + 1} · ${item.sources.join('、')} · ${q?.rating === 'pass' ? '通过一致性检查' : '需复核'} · 接缝最大温差 ${q?.seam_max_K?.toFixed(3) ?? '—'} K`);
    });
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
  handle.onpointermove = (e) => {
    if (!resizing) return;
    const w = Math.max(310, Math.min(560, e.clientX));
    tree.style.width = `${w}px`;
    if (editor2d) editor2d.render();
    if (viewer3d) viewer3d.resize();
  };
  handle.onpointerup = () => {
    resizing = false;
    handle.classList.remove('dragging');
  };
}

function ensureViewer3D() {
  if (viewer3d) return viewer3d;
  viewer3d = new PCBViewer3D($('viewer3dHost'), {
    onPick: (info) => {
      store.updateView({ lastPick: info });
      const resTag =
        info.source === 'submodel'
          ? `局部加密 ${info.cellMm}mm`
          : info.cellMm
            ? `整板 ${info.cellMm}mm`
            : '';
      $('pickBadge3D').textContent =
        info.tempC !== null
          ? `3D 测温 · L${info.layer} (${info.xMm}, ${info.yMm}) mm · ${info.momentLabel} · T = ${info.tempC.toFixed(2)} °C (ΔT = +${info.riseK.toFixed(2)} K${resTag ? ` · ${resTag}` : ''})`
          : `3D 坐标 · L${info.layer} (${info.xMm}, ${info.yMm}) mm · 尚未仿真`;
    },
  });
  return viewer3d;
}

function init() {
  editor2d = new PCBEditor2D($('canvas2d'), {
    onSelect: (hit) => {
      store.updateView({ selectedItem: hit });
      renderSourcesTable();
      renderProbesTable();
      editor2d.render(store.state);
    },
    onSelectComponent: (comp) => {
      store.updateView({ selectedComponentRef: comp ? comp.ref : null });
      renderComponentsPanel();
      if (comp) {
        const sideLbl = comp.layer === 1 ? 'L1 顶' : `L${comp.layer}`;
        $('hoverBadge2D').textContent = `已选中元件 ${comp.ref} (${sideLbl} · ${comp.x.toFixed(1)}, ${comp.y.toFixed(1)} mm · ${comp.w.toFixed(1)}×${comp.h.toFixed(1)} mm)`;
      }
      editor2d.render(store.state);
    },
    onAddRect: (kind, rect) => {
      const p = store.state.project;
      if ((kind === 'source' ? p.sources : kind === 'probe' ? p.probes : []).length >= 24) {
        return showToast('区域数量已达 24 个上限');
      }
      const fitted = fitRegion(rect.x, rect.y, rect.a, rect.c, p.w, p.h);
      rect = { ...rect, ...fitted };
      store.pushUndo();
      if (kind === 'source') {
        p.sources.push([nextRegionName(p.sources, 'U'), rect.layer, rect.x, rect.y, rect.a, rect.c, 3.0]);
      } else if (kind === 'probe') {
        p.probes.push([nextRegionName(p.probes, 'P'), rect.layer, rect.x, rect.y, rect.a, rect.c]);
      } else if (kind === 'pad') {
        const layer = rect.layer === 1 ? 1 : p.layers;
        p.pads.push([layer, rect.x, rect.y, rect.a, rect.c, 800]);
      }
      store.markProjectDirty();
      syncFormFromState();
      renderAllViews();
    },
    onMoveRect: (hit, nx, ny, finished, firstMove = false) => {
      const p = store.state.project;
      const w = store.state.board?.w || p.w;
      const h = store.state.board?.h || p.h;
      const isPad = hit.kind === 'pad';
      const row = (isPad ? p.pads : hit.kind === 'source' ? p.sources : p.probes)[hit.index];
      if (!row) return;
      if (firstMove) {
        store.pushUndo();
        store.markProjectDirty('geometry');
      }
      const xIndex = isPad ? 1 : 2;
      const moved = fitRegion(nx, ny, row[xIndex + 2], row[xIndex + 3], w, h);
      row[xIndex] = moved.x;
      row[xIndex + 1] = moved.y;
      if (finished) {
        store.markProjectDirty();
        syncFormFromState();
      }
    },
    onPickTemp: (info) => {
      store.updateView({ lastPick: info });
      const resTag =
        info.source === 'submodel'
          ? `子模型 ${info.cellMm}mm`
          : info.cellMm
            ? `整板 ${info.cellMm}mm`
            : '';
      $('hoverBadge2D').textContent =
        info.tempC !== null
          ? `点选 · L${info.layer} (${info.xMm}, ${info.yMm}) mm · T = ${info.tempC.toFixed(2)} °C (ΔT = +${info.riseK.toFixed(2)} K${resTag ? ` · ${resTag}` : ''})`
          : `坐标 · L${info.layer} (${info.xMm}, ${info.yMm}) mm`;
      editor2d.render(store.state);
    },
    onHover: (info) => {
      if (store.state.view.lastPick && store.state.view.tool2d === 'inspect') return;
      const resTag =
        info.source === 'submodel'
          ? `子模型 ${info.cellMm}mm`
          : info.cellMm
            ? `整板 ${info.cellMm}mm`
            : '';
      $('hoverBadge2D').textContent =
        info.tempC !== null
          ? `L${info.layer} (${info.xMm}, ${info.yMm}) mm · T = ${info.tempC.toFixed(2)} °C (ΔT = +${info.riseK.toFixed(2)} K${resTag ? ` · ${resTag}` : ''})`
          : `L${info.layer} (${info.xMm}, ${info.yMm}) mm · 移动鼠标定位，仿真后查看温度`;
    },
  });

  bindEvents();
  monitorDesktopMemory();
  updateRecoveryStatus();
  store.subscribe((state, channel) => {
    if (!['geometry', 'project'].includes(channel)) return;
    clearTimeout(recoveryTimer);
    recoveryTimer = setTimeout(() => {
      saveRecovery(store.serializeProject()).then(updateRecoveryStatus).catch(() => {
        $('btnRecoverProject').title = '本地自动保存失败，可使用「保存工程」导出副本';
      });
    }, 450);
  });
  syncFormFromState();
  renderAllViews();

  // Trigger initial FVM preview as soon as Pyodide finishes booting
  refreshPreview({ resetCamera: true });
}

document.addEventListener('DOMContentLoaded', init);
