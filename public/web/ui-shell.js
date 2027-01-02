// Workstation UI Shell: theme switch, 5-step left rail, popovers, unified solve mode,
// resizable results dock, contextual 2D micro-editor, Gerber 3-step guide, and shortcuts.

import { setupCanvasContext } from './canvas-context.js';

const THEME_KEY = 'pcb_thermal_theme';
const STAGE_BG_KEY = 'pcb_thermal_stage_bg';
const SOUND_KEY = 'pcb_thermal_sound';
const DOCK_DEFAULT_H = 232;
const DOCK_EXPAND_RATIO = 0.52;

let _audioCtx = null;
let _soundEnabled = true;
try {
  _soundEnabled = localStorage.getItem(SOUND_KEY) !== 'off';
} catch {
  _soundEnabled = true;
}

function getAudioContext() {
  if (_audioCtx) return _audioCtx;
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return null;
  try {
    _audioCtx = new Ctx();
  } catch {
    return null;
  }
  return _audioCtx;
}

export function unlockAudio() {
  if (!_soundEnabled) return;
  const ctx = getAudioContext();
  if (ctx && ctx.state === 'suspended') {
    ctx.resume().catch(() => {});
  }
}

export function playSolveSound(kind = 'success', { force = false } = {}) {
  if (!force && !_soundEnabled) return;
  const ctx = getAudioContext();
  if (!ctx) return;
  if (ctx.state === 'suspended') {
    ctx.resume().catch(() => {});
  }
  try {
    const now = ctx.currentTime + 0.01;
    const notes = kind === 'error' ? [330, 247] : [784, 1046.5];
    const stepDur = kind === 'error' ? 0.14 : 0.11;
    const tail = kind === 'error' ? 0.2 : 0.26;
    notes.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = kind === 'error' ? 'triangle' : 'sine';
      osc.frequency.setValueAtTime(freq, now + idx * stepDur);
      const t0 = now + idx * stepDur;
      gain.gain.setValueAtTime(0.0001, t0);
      gain.gain.exponentialRampToValueAtTime(0.24, t0 + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + tail);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t0);
      osc.stop(t0 + tail + 0.02);
    });
  } catch {
    // Audio playback blocked or unavailable; fail silently
  }
}

function el(id) {
  return document.getElementById(id);
}

function flashTarget(node) {
  if (!node) return;
  node.classList.remove('pulse-highlight');
  // Force reflow to retrigger animation
  void node.offsetWidth;
  node.classList.add('pulse-highlight');
  node.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
}

let _refreshRunButtonLabelFn = () => {};

export function refreshRunButtonLabel() {
  _refreshRunButtonLabelFn();
}

export function initUiShell(ctx) {
  const {
    store,
    getEditor2d,
    getViewer3d,
    syncFormFromState,
    renderAllViews,
    renderResultTabs,
    runSimulation,
    runElectricalAction,
    showToast,
    ensureElectrical,
  } = ctx;

  // -----------------------------------------------------------------
  // 1. Follow the system until the user explicitly picks an appearance.
  // -----------------------------------------------------------------
  const systemLight = window.matchMedia('(prefers-color-scheme: light)');
  let preference;
  try { preference = localStorage.getItem(THEME_KEY); } catch { /* file:// */ }
  if (!['dark', 'light'].includes(preference)) preference = null;
  const applyTheme = () => {
    const next = preference ?? (systemLight.matches ? 'light' : 'dark');
    const root = document.documentElement;
    root.classList.add('theme-switching');
    root.dataset.theme = next;
    void root.offsetHeight;
    requestAnimationFrame(() => root.classList.remove('theme-switching'));
    const btn = el('btnThemeToggle');
    if (btn) {
      btn.setAttribute('aria-pressed', next === 'light' ? 'true' : 'false');
      btn.title = (next === 'dark' ? '切换浅色银白主题' : '切换深色石墨主题') +
        (preference ? ' · Shift + 单击恢复跟随系统' : ' · 当前跟随系统');
      const sun = btn.querySelector('.icon-sun');
      const moon = btn.querySelector('.icon-moon');
      if (sun && moon) {
        sun.style.display = next === 'dark' ? 'block' : 'none';
        moon.style.display = next === 'light' ? 'block' : 'none';
      }
    }
    getEditor2d()?.render?.();
    getViewer3d()?.updateTheme?.();
    renderResultTabs?.();
  };

  applyTheme();
  systemLight.addEventListener('change', () => {
    if (!preference) applyTheme();
  });
  const themeBtn = el('btnThemeToggle');
  if (themeBtn) {
    themeBtn.onclick = event => {
      preference = event.shiftKey ? null : document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
      try {
        if (preference) localStorage.setItem(THEME_KEY, preference);
        else localStorage.removeItem(THEME_KEY);
      } catch { /* Keep this window's choice in restricted file:// contexts. */ }
      applyTheme();
    };
  }

  // 1b. Independent 2D/3D Canvas Background Switcher
  const stageBgSel = el('selStageBg');
  const applyStageBg = (bgKey) => {
    const allowed = ['slate', 'midgray', 'light', 'black'];
    const next = allowed.includes(bgKey) ? bgKey : 'slate';
    document.documentElement.dataset.stageBg = next;
    if (stageBgSel && stageBgSel.value !== next) stageBgSel.value = next;
    try {
      localStorage.setItem(STAGE_BG_KEY, next);
    } catch {
      // ignore storage errors
    }
    getEditor2d()?.render?.();
    getViewer3d()?.updateTheme?.();
  };
  let savedStageBg = 'slate';
  try {
    savedStageBg = localStorage.getItem(STAGE_BG_KEY) || 'slate';
  } catch {
    savedStageBg = 'slate';
  }
  applyStageBg(savedStageBg);
  if (stageBgSel) {
    stageBgSel.onchange = () => applyStageBg(stageBgSel.value);
  }

  // 1c. Completion Sound Toggle (volume follows OS system mixer)
  const soundBtn = el('btnSoundToggle');
  const syncSoundBtn = () => {
    if (!soundBtn) return;
    soundBtn.setAttribute('aria-pressed', String(_soundEnabled));
    soundBtn.title = _soundEnabled ? '仿真完成提示音：开（音量跟随系统）' : '仿真完成提示音：已静音';
    const onIcon = soundBtn.querySelector('.icon-sound-on');
    const offIcon = soundBtn.querySelector('.icon-sound-off');
    if (onIcon && offIcon) {
      onIcon.style.display = _soundEnabled ? 'block' : 'none';
      offIcon.style.display = _soundEnabled ? 'none' : 'block';
    }
  };
  syncSoundBtn();
  if (soundBtn) {
    soundBtn.onclick = () => {
      _soundEnabled = !_soundEnabled;
      try {
        localStorage.setItem(SOUND_KEY, _soundEnabled ? 'on' : 'off');
      } catch {
        // ignore storage errors
      }
      syncSoundBtn();
      if (_soundEnabled) {
        unlockAudio();
        playSolveSound('success', { force: true });
      }
    };
  }

  // -----------------------------------------------------------------
  // 2. Popovers & Project Dropdown Menu
  // -----------------------------------------------------------------
  const popoverPairs = [
    ['btnProjectMenu', 'projectMenuPopover'],
    ['btnExportMenu', 'exportMenuPopover'],
    ['btnEngineStatus', 'engineStatusPopover'],
  ];

  const closeAllPopovers = (exceptId = null) => {
    for (const [btnId, popId] of popoverPairs) {
      if (popId === exceptId) continue;
      const pop = el(popId);
      const btn = el(btnId);
      if (pop) pop.hidden = true;
      if (btn) btn.setAttribute('aria-expanded', 'false');
    }
  };

  for (const [btnId, popId] of popoverPairs) {
    const btn = el(btnId);
    const pop = el(popId);
    if (!btn || !pop) continue;
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const willOpen = pop.hidden;
      closeAllPopovers(willOpen ? popId : null);
      pop.hidden = !willOpen;
      btn.setAttribute('aria-expanded', String(willOpen));
    });
    pop.addEventListener('click', (e) => {
      if ((popId === 'projectMenuPopover' || popId === 'exportMenuPopover') && e.target.closest('button, a')) {
        closeAllPopovers();
      } else {
        e.stopPropagation();
      }
    });
  }
  document.addEventListener('click', () => closeAllPopovers());

  const quickSave = el('btnQuickSave');
  const saveProject = () => {
    if (document.querySelector('dialog.si-modal[open]') && el('si-save-project')) {
      el('si-save-project').click();
      return;
    }
    el(window.__NATIVE_DESKTOP__ ? 'btnSaveLocalProject' : 'btnSaveProject')?.click();
  };
  if (quickSave) {
    quickSave.onclick = saveProject;
  }

  // Right Contextual Inspector (Properties / 3D View / Colorbar)
  const rightInspector = el('rightInspector');
  const btnInspectorToggle = el('btnInspectorToggle');
  const btnCloseInspector = el('btnCloseInspector');
  const inspectorTabs = [...document.querySelectorAll('.inspector-tab[data-inspector-tab]')];
  const inspectorPanels = {
    props: el('inspPanelProps'),
    view3d: el('inspPanelView3d'),
    colorbar: el('inspPanelColorbar'),
  };
  let activeInspectorTab = 'props';

  const setInspectorOpen = (open, tab = null) => {
    if (!rightInspector) return;
    if (tab && inspectorPanels[tab]) activeInspectorTab = tab;
    rightInspector.classList.toggle('is-collapsed', !open);
    btnInspectorToggle?.setAttribute('aria-expanded', String(open));
    btnInspectorToggle?.classList.toggle('btn-active', open);
    inspectorTabs.forEach((b) => {
      const on = b.dataset.inspectorTab === activeInspectorTab;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', String(on));
    });
    Object.entries(inspectorPanels).forEach(([key, panel]) => {
      if (panel) panel.hidden = key !== activeInspectorTab;
    });
    el('btn3dLayersToggle')?.setAttribute('aria-expanded', String(open && activeInspectorTab === 'view3d'));
    el('btnColorbarCfg')?.setAttribute('aria-expanded', String(open && activeInspectorTab === 'colorbar'));
    requestAnimationFrame(() => {
      getEditor2d()?.render?.();
      getViewer3d()?.resize?.();
    });
  };

  inspectorTabs.forEach((btn) => {
    btn.addEventListener('click', () => setInspectorOpen(true, btn.dataset.inspectorTab));
  });
  if (btnInspectorToggle) {
    btnInspectorToggle.onclick = () => {
      const isClosed = rightInspector?.classList.contains('is-collapsed');
      const fallbackTab = store.state.view.viewportTab === '3d' && !store.state.view.selectedItem ? 'view3d' : activeInspectorTab;
      setInspectorOpen(Boolean(isClosed), fallbackTab);
    };
  }
  if (btnCloseInspector) {
    btnCloseInspector.onclick = () => setInspectorOpen(false);
  }
  el('btn3dLayersToggle')?.addEventListener('click', (e) => {
    e.stopPropagation();
    const isSameOpen = !rightInspector?.classList.contains('is-collapsed') && activeInspectorTab === 'view3d';
    setInspectorOpen(!isSameOpen, 'view3d');
  });
  el('btnColorbarCfg')?.addEventListener('click', (e) => {
    e.stopPropagation();
    const isSameOpen = !rightInspector?.classList.contains('is-collapsed') && activeInspectorTab === 'colorbar';
    setInspectorOpen(!isSameOpen, 'colorbar');
  });

  // Wire Verify & Export card proxy buttons
  document.querySelectorAll('[data-export-proxy]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = el(btn.dataset.exportProxy);
      target?.click();
    });
  });
  el('btnVerifyHybridOpen')?.addEventListener('click', () => {
    el('btnHybridPatch')?.click();
  });

  // Keep header busy class synced without pulsing strobe animation
  const header = document.querySelector('.cae-header');
  const cancelBtn = el('cancelWork');
  if (header && cancelBtn && typeof MutationObserver !== 'undefined') {
    const syncBusy = () => {
      header.classList.toggle('is-busy', cancelBtn.style.display !== 'none' && !cancelBtn.hidden);
    };
    syncBusy();
    new MutationObserver(syncBusy).observe(cancelBtn, { attributes: true, attributeFilter: ['style', 'hidden'] });
  }

  // -----------------------------------------------------------------
  // 3. Left 5-Step Icon Rail + Collapsible Focused Parameter Drawer
  // -----------------------------------------------------------------
  const leftShell = el('leftShell');
  const leftTree = el('leftTree');
  const railButtons = [...document.querySelectorAll('.rail-btn[data-rail]')];
  const paramGroups = [...document.querySelectorAll('#leftTree > .param-group[data-nav-group]')];
  const btnRailAll = el('btnRailAll');
  const btnCollapseLeft = el('btnCollapseLeft');

  let activeRail = 'board';
  let showAllGroups = false;

  const resizeViewports = () => {
    getEditor2d()?.render?.();
    getViewer3d()?.resize?.();
  };

  const setActiveRail = (key, { expandIfCollapsed = true } = {}) => {
    activeRail = key;
    if (expandIfCollapsed && leftShell?.classList.contains('collapsed')) {
      leftShell.classList.remove('collapsed');
      btnCollapseLeft?.setAttribute('aria-expanded', 'true');
      if (btnCollapseLeft) btnCollapseLeft.title = '折叠参数栏 ([)';
      setTimeout(resizeViewports, 0);
    }
    if (showAllGroups && leftTree) {
      showAllGroups = false;
      leftTree.classList.remove('show-all');
      btnRailAll?.classList.remove('active');
    }
    railButtons.forEach((b) => {
      const on = b.dataset.rail === key;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    paramGroups.forEach((g) => {
      const match = g.dataset.navGroup === key;
      g.dataset.railHidden = match ? 'false' : 'true';
      if (match) g.open = g.dataset.defaultCollapsed !== 'true';
    });
    if (leftTree) leftTree.scrollTop = 0;
  };

  railButtons.forEach((btn) => {
    btn.addEventListener('click', () => setActiveRail(btn.dataset.rail));
  });

  if (btnRailAll) {
    btnRailAll.onclick = () => {
      showAllGroups = !showAllGroups;
      btnRailAll.classList.toggle('active', showAllGroups);
      btnRailAll.setAttribute('aria-pressed', String(showAllGroups));
      if (leftTree) leftTree.classList.toggle('show-all', showAllGroups);
      paramGroups.forEach((g) => {
        if (showAllGroups) {
          g.dataset.railHidden = 'false';
        } else {
          const match = g.dataset.navGroup === activeRail;
          g.dataset.railHidden = match ? 'false' : 'true';
          if (match) g.open = true;
        }
      });
    };
  }

  const toggleLeftCollapsed = () => {
    if (!leftShell) return;
    const isCollapsed = leftShell.classList.toggle('collapsed');
    if (btnCollapseLeft) {
      btnCollapseLeft.setAttribute('aria-expanded', String(!isCollapsed));
      btnCollapseLeft.title = isCollapsed ? '展开参数栏 ([)' : '折叠参数栏 ([)';
    }
    resizeViewports();
  };
  if (btnCollapseLeft) btnCollapseLeft.onclick = toggleLeftCollapsed;

  // Initialize default view on "board"
  setActiveRail('board', { expandIfCollapsed: false });

  // -----------------------------------------------------------------
  // 4. Unified 3-State Solve Mode Switcher + Frontend Pre-Check
  // -----------------------------------------------------------------
  let solveMode = 'thermal';
  const modeBtns = [...document.querySelectorAll('.mode-btn[data-solve-mode]')];
  const runBtn = el('btnRunSolve');
  const staleBtn = el('btnReRunStale');

  const updateRunButtonLabel = () => {
    const elCfg = store.state.project?.electrical;
    if (elCfg?.enabled && ['dc', 'coupled', 'ampacity'].includes(elCfg.action)) {
      solveMode = elCfg.action;
    } else if (!elCfg?.enabled && solveMode !== 'thermal') {
      solveMode = 'thermal';
    }
    if (!runBtn) return;
    const labels = {
      thermal: '开始热仿真',
      dc: '运行冷态直流',
      coupled: '运行电热耦合',
      ampacity: '反推最大载流',
    };
    if (!store.state.busy) {
      el('runSolveLabel').textContent = labels[solveMode] || '开始仿真';
    }
    if (document.querySelector('dialog.si-modal[open]')) {
      runBtn.closest('header').dataset.domain = 'si';
      runBtn.classList.remove('mode-elec');
      modeBtns.forEach((b) => {
        b.classList.remove('active');
        b.setAttribute('aria-selected', 'false');
        b.tabIndex = -1;
      });
      const siBtn = el('btnSignalIntegrity');
      if (siBtn) {
        siBtn.classList.add('active');
        siBtn.setAttribute('aria-selected', 'true');
        siBtn.tabIndex = 0;
      }
      return;
    }
    const siBtn = el('btnSignalIntegrity');
    if (siBtn) {
      siBtn.classList.remove('active');
      siBtn.setAttribute('aria-selected', 'false');
      siBtn.tabIndex = -1;
    }
    runBtn.closest('header').dataset.domain = solveMode === 'thermal' ? 'thermal' : 'electrical';
    runBtn.classList.toggle('mode-elec', solveMode !== 'thermal');
    modeBtns.forEach((b) => {
      const on = b.dataset.solveMode === solveMode;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', String(on));
      b.tabIndex = on ? 0 : -1;
    });
  };
  _refreshRunButtonLabelFn = updateRunButtonLabel;
  window.addEventListener('pcb-si-state', updateRunButtonLabel);

  const setSolveMode = (mode) => {
    if (store.state.busy) return;
    const siDialog = document.querySelector('dialog.si-modal[open]');
    if (siDialog) siDialog.close();
    solveMode = ['thermal', 'dc', 'coupled', 'ampacity'].includes(mode) ? mode : 'thermal';
    const elCfg = ensureElectrical();
    if (solveMode === 'thermal') {
      if (elCfg.enabled) {
        elCfg.enabled = false;
        store.emit('mode');
        syncFormFromState();
      }
    } else {
      if (!elCfg.enabled || elCfg.action !== solveMode) {
        elCfg.enabled = true;
        elCfg.action = solveMode;
        store.emit('mode');
        syncFormFromState();
      }
    }
    if (solveMode !== 'thermal') setActiveRail('electrical');
    updateRunButtonLabel();
  };

  modeBtns.forEach((btn, index) => {
    btn.addEventListener('click', () => setSolveMode(btn.dataset.solveMode));
    btn.addEventListener('keydown', e => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key) || store.state.busy) return;
      const n = modeBtns.length;
      const next = e.key === 'Home' ? 0 : e.key === 'End' ? n-1 : (index+n+(e.key === 'ArrowLeft' ? -1 : 1))%n;
      e.preventDefault();
      setSolveMode(modeBtns[next].dataset.solveMode);
      modeBtns[next].focus();
    });
  });

  const executeActiveSolve = () => {
    const p = store.state.project;
    if (solveMode === 'thermal') {
      if ((!Array.isArray(p.sources) || p.sources.length === 0)
          && !(p.independent_pitch_mm != null && p.independent_dc === true)) {
        setActiveRail('devices');
        flashTarget(el('tbodySources')?.closest('.sub-box') || el('tbodySources'));
        showToast('请先添加至少 1 个发热源（可从 Gerber 元件列表一键加入）', 4000);
        return;
      }
      runSimulation();
      return;
    }
    const elCfg = ensureElectrical();
    elCfg.enabled = true;
    elCfg.action = solveMode;
    const networks = [elCfg, ...(elCfg.additional_networks || [])];
    if (networks.length > 1 && solveMode === 'ampacity' && !elCfg.search?.fixed_ratio) {
      syncFormFromState();
      setActiveRail('electrical');
      flashTarget(el('elFixedRatioBox'));
      showToast('多网络反推请先勾选固定比例联合反推', 4200);
      return;
    }
    const invalid = networks.findIndex(n => n.ports.filter(p => p.role === 'in').length !== 1 ||
      !n.ports.some(p => p.role === 'out'));
    if (invalid !== -1) {
      el('elNetwork').value = String(invalid);
      el('elNetwork').dispatchEvent(new Event('change'));
      setActiveRail('electrical');
      flashTarget(el('tbodyElPorts')?.closest('.sub-box') || el('tbodyElPorts'));
      showToast(`${networks[invalid].name || '网络 1'} 需要 1 个入口 (IN) 与至少 1 个出口 (OUT)`, 4200);
      return;
    }
    syncFormFromState();
    runElectricalAction(solveMode);
  };

  if (runBtn) runBtn.onclick = executeActiveSolve;
  if (staleBtn) staleBtn.onclick = executeActiveSolve;
  updateRunButtonLabel();

  // Auto-enable electrical when clicking 2D electrical tools
  document.querySelectorAll('.tool2d-btn.el-tool-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const elCfg = ensureElectrical();
      if (!elCfg.enabled) {
        elCfg.enabled = true;
        const chk = el('chkElectrical');
        if (chk) chk.checked = true;
        showToast('已自动启用电热模块，可在 2D 画布上选网或框选端口', 2600);
      }
    });
  });

  // -----------------------------------------------------------------
  // 5. Resizable Horizontal Results Dock + 3-State Height Presets
  // -----------------------------------------------------------------
  const resultsDock = el('resultsDock');
  const hHandle = el('hSplitHandle');
  const btnDockCollapse = el('btnDockCollapse');
  const btnDockNormal = el('btnDockNormal');
  const btnDockExpand = el('btnDockExpand');

  let dockPreset = store.state.result?.data ? 'normal' : 'collapsed';
  let lastDockH = DOCK_DEFAULT_H;

  const syncDockButtons = () => {
    btnDockCollapse?.classList.toggle('active', dockPreset === 'collapsed');
    btnDockNormal?.classList.toggle('active', dockPreset === 'normal');
    btnDockExpand?.classList.toggle('active', dockPreset === 'expanded');
  };

  const setDockState = (preset, customHeight = null) => {
    if (!resultsDock) return;
    dockPreset = preset;
    if (preset === 'collapsed') {
      resultsDock.classList.add('is-collapsed');
    } else {
      resultsDock.classList.remove('is-collapsed');
      const maxH = Math.round(window.innerHeight * 0.68);
      if (customHeight != null) {
        const clamped = Math.max(120, Math.min(maxH, customHeight));
        resultsDock.style.height = `${clamped}px`;
        lastDockH = clamped;
      } else if (preset === 'expanded') {
        const h = Math.max(260, Math.round(window.innerHeight * DOCK_EXPAND_RATIO));
        resultsDock.style.height = `${Math.min(maxH, h)}px`;
        lastDockH = h;
      } else {
        resultsDock.style.height = `${DOCK_DEFAULT_H}px`;
        lastDockH = DOCK_DEFAULT_H;
      }
    }
    syncDockButtons();
    resizeViewports();
  };

  if (btnDockCollapse) btnDockCollapse.onclick = () => setDockState('collapsed');
  if (btnDockNormal) btnDockNormal.onclick = () => setDockState('normal');
  if (btnDockExpand) btnDockExpand.onclick = () => setDockState('expanded');
  setDockState(dockPreset);

  // Clickable 2D zoom pill resets zoom to 1.00×
  const zoomPill = el('btnZoomBadge2D');
  if (zoomPill) zoomPill.onclick = () => el('btnZoomReset')?.click();

  // Auto-expand if user clicks a result tab while collapsed
  document.querySelectorAll('.tab-btn[data-rtab]').forEach((tab) => {
    tab.addEventListener('click', () => {
      if (resultsDock?.classList.contains('is-collapsed')) {
        setDockState('normal', lastDockH);
      }
    });
  });
  document.querySelectorAll('[data-kpi-tab]').forEach(button => {
    button.onclick = () => document.querySelector(`[data-rtab="${button.dataset.kpiTab}"]`)?.click();
  });

  if (hHandle && resultsDock) {
    let dragging = false;
    let startY = 0;
    let startH = DOCK_DEFAULT_H;
    hHandle.onpointerdown = (e) => {
      dragging = true;
      startY = e.clientY;
      startH = resultsDock.getBoundingClientRect().height;
      hHandle.classList.add('dragging');
      hHandle.setPointerCapture(e.pointerId);
    };
    hHandle.onpointermove = (e) => {
      if (!dragging) return;
      const dy = startY - e.clientY;
      const nextH = startH + dy;
      if (nextH < 72) {
        setDockState('collapsed');
      } else {
        dockPreset = 'normal';
        resultsDock.classList.remove('is-collapsed');
        const maxH = Math.round(window.innerHeight * 0.68);
        const clamped = Math.max(120, Math.min(maxH, nextH));
        resultsDock.style.height = `${clamped}px`;
        lastDockH = clamped;
        syncDockButtons();
        resizeViewports();
      }
    };
    hHandle.onpointerup = () => {
      dragging = false;
      hHandle.classList.remove('dragging');
    };
  }

  // -----------------------------------------------------------------
  const syncContextBar = setupCanvasContext(ctx);

  // -----------------------------------------------------------------
  // 7. Gerber 3-Step Onboarding Mini-Checklist & Dynamic Rail Badges
  // -----------------------------------------------------------------
  const guideCard = el('gerberGuideCard');
  const guideClose = el('btnCloseGerberGuide');
  let guideDismissed = false;
  if (guideClose) {
    guideClose.onclick = () => {
      guideDismissed = true;
      if (guideCard) guideCard.hidden = true;
    };
  }

  const syncRailBadgesAndGuide = () => {
    const p = store.state.project;
    const bBoard = el('railBadgeBoard');
    const bDev = el('railBadgeDevices');
    const bBnd = el('railBadgeBoundary');
    const bEl = el('railBadgeElec');
    const bSlv = el('railBadgeSolve');

    if (bBoard) bBoard.textContent = `${p.layers}L`;
    if (bDev) bDev.textContent = String((p.sources || []).length);
    if (bBnd) bBnd.textContent = p.ecu?.enabled ? '壳' : p.environment?.mode && p.environment.mode !== 'bare' ? '壳' : '裸';
    if (bEl) {
      const enabled = Boolean(p.electrical?.enabled);
      const nPorts = [p.electrical, ...(p.electrical?.additional_networks || [])].reduce((n, net) => n + (net?.ports?.length || 0), 0);
      bEl.textContent = enabled ? (nPorts ? `${nPorts}` : 'ON') : '关';
      bEl.classList.toggle('is-on', enabled);
    }
    if (bSlv) bSlv.textContent = p.runMode === 'steady' ? '稳' : p.runMode === 'pulse' ? '脉' : '多';

    if (guideCard) {
      const hasGerber = Array.isArray(p.files) && p.files.length > 0;
      const step2Done = (p.sources || []).length > 0 || (p.electrical?.ports || []).length >= 2;
      const step3Done = Boolean(store.state.result?.data);
      guideCard.hidden = guideDismissed || !hasGerber || step3Done;
      el('ggStep1')?.classList.toggle('done', hasGerber);
      el('ggStep2')?.classList.toggle('done', step2Done);
      el('ggStep3')?.classList.toggle('done', step3Done);
    }
  };

  const TOOL_MODE_HINTS = {
    source: '框选热源中 · 拖拽绘制（Shift 连续绘制 · Esc 退出）',
    probe: '框选测点中 · 拖拽绘制（Shift 连续绘制 · Esc 退出）',
    pad: '框选导热垫中 · 拖拽绘制（Esc 退出）',
    heatsink: '拖动框选散热片接触区 · Esc 返回参数',
    hybrid_win: '拖动框选局部混合网格窗口 · 松开回填坐标，Esc 返回弹窗',
    inspect: '测温 · 吸附结果过孔，Shift 点击普通点，Esc 退出',
    el_pick: '选网预览中 · 点击铜皮或过孔高亮网络（Esc 退出）',
    el_in: '框选入口 IN 接触区（或点选过孔 · Esc 退出）',
    el_out: '框选出口 OUT 接触区（或点选过孔 · Esc 退出）',
    el_rect: '绘制手动铜皮条 · 拖拽矩形（Esc 退出）',
    el_region: '拖动框选加密区 · 松开应用，Esc 取消',
  };

  const syncToolModePill = () => {
    const pill = el('tool2dModePill');
    if (!pill) return;
    const tool = store.state.view?.tool2d || 'select';
    const msg = TOOL_MODE_HINTS[tool];
    if (msg) {
      pill.textContent = msg;
      pill.hidden = false;
    } else {
      pill.hidden = true;
    }
  };

  store.subscribe((_, channel) => {
    syncRailBadgesAndGuide();
    syncContextBar();
    syncToolModePill();
    updateRunButtonLabel();
    if (
      (channel === 'result' && store.state.result?.data) ||
      (channel === 'electrical' && store.state.electricalRuntime?.action && store.state.electricalRuntime.action !== 'pick')
    ) {
      if (resultsDock?.classList.contains('is-collapsed')) {
        setDockState('normal', lastDockH);
      }
    }
  });
  syncRailBadgesAndGuide();
  syncContextBar();
  syncToolModePill();

  // -----------------------------------------------------------------
  // 8. Engineering Workstation Keyboard Shortcuts
  // -----------------------------------------------------------------
  const clickTool = (tool) => {
    const btn = document.querySelector(`.tool2d-btn[data-tool="${tool}"]`);
    btn?.click();
  };

  document.addEventListener('keydown', (e) => {
    if (e.defaultPrevented || document.querySelector('dialog[open]')) return;
    const tag = (e.target?.tagName || '').toLowerCase();
    const isTyping = tag === 'input' || tag === 'textarea' || tag === 'select' || e.target?.isContentEditable;

    if (e.key === 'Escape') {
      closeAllPopovers();
      if (!isTyping) {
        if (getEditor2d()?.cancelDrag()) return;
        if (store.state.view.selectedItem) {
          store.updateView({ selectedItem: null });
          renderAllViews?.();
        }
        clickTool('select');
      }
      return;
    }

    if ((e.key === 'Delete' || e.key === 'Backspace') && !isTyping) {
      const sel = store.state.view.selectedItem;
      if (sel && store.state.view.viewportTab === '2d' && !el('ctxEditBar').hidden) {
        e.preventDefault();
        el('ctxEditDel')?.click();
        return;
      }
    }

    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      runBtn?.click();
      return;
    }
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
      e.preventDefault();
      // Numeric controls commit on change (blur), before the snapshot.
      if (isTyping) e.target.blur();
      if (e.shiftKey && window.__NATIVE_DESKTOP__) el('btnSaveAsProject')?.click();
      else saveProject();
      return;
    }
    if (isTyping) return;

    if (!e.altKey && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !e.shiftKey) {
      e.preventDefault();
      el('btnUndo')?.click();
      return;
    }
    if (!e.altKey && (e.ctrlKey || e.metaKey) && (e.key.toLowerCase() === 'y' || (e.shiftKey && e.key.toLowerCase() === 'z'))) {
      e.preventDefault();
      el('btnRedo')?.click();
      return;
    }
    if (e.altKey) {
      if (e.key === '1') { e.preventDefault(); el('tabView2D')?.click(); }
      else if (e.key === '2') { e.preventDefault(); el('tabView3D')?.click(); }
      else if (e.key === '3') { e.preventDefault(); el('tabViewMatrix')?.click(); }
      return;
    }
    if (e.ctrlKey || e.metaKey) return;

    const nudge = {ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowDown:[0,-1], ArrowUp:[0,1]}[e.key];
    if (nudge && store.state.view.viewportTab === '2d') {
      const step = e.shiftKey ? .1 : .5;
      if (getEditor2d()?.nudge(nudge[0]*step, nudge[1]*step)) e.preventDefault();
      return;
    }
    const k = e.key.toLowerCase();
    if (k === 'v') clickTool('select');
    else if (k === 'h') clickTool('source');
    else if (k === 'p') clickTool('probe');
    else if (k === 't') clickTool('pad');
    else if (k === 'i') clickTool('inspect');
    else if (k === 'n') clickTool('el_pick');
    else if (k === 'f') el('btnZoomReset')?.click();
    else if (k === '[') toggleLeftCollapsed();
    else if (k === ']') {
      const next = dockPreset === 'collapsed' ? 'normal' : dockPreset === 'normal' ? 'expanded' : 'collapsed';
      setDockState(next);
    } else if (k === ' ') {
      const bar = el('timelineBar');
      const in2D = store.state.view.viewportTab === '2d';
      if ((!in2D || e.shiftKey) && !e.repeat && bar && bar.style.display !== 'none') {
        e.preventDefault();
        el('btnFramePlay')?.click();
      }
    } else if (/^[0-9]$/.test(k)) {
      document.querySelector(`#layerStrip [data-layer="${Number(k) - 1}"]`)?.click();
    }
  });
}
