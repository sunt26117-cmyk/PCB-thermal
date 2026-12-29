import { fixedTreeCoefficients, schurBorderForProject, variableCopperCandidate } from './electrical-utils.js';

const adaptiveLabels = {
  cg: 'CG 迭代法',
  direct: '直接法',
  auto: '自动选择直接法或迭代法',
};

const meshLabels = { quadtree: '四叉树', board: '规则整板', full_fine: '整板精算' };

export function solverProbeAvailability(project, native) {
  if (!project.electrical?.enabled) return '启用电热计算并配置电端口后，即可初算当前工况。';
  if (!['coupled', 'ampacity'].includes(project.electrical.action)) return '冷态直流与选网沿用原电求解器。';
  if (!['steady', 'pulse'].includes(project.runMode)) return '电热耦合与载流反推仅支持稳态和单脉冲。';
  if (!native) return '初算推荐由 Windows 桌面版提供。';
  return '';
}

export function isSolverProbe(probe) {
  return Boolean(probe && Object.hasOwn(meshLabels, probe.mesh) && Object.hasOwn(adaptiveLabels, probe.solver)
    && Number.isInteger(probe.nodes) && probe.nodes > 0);
}

function nativeThreads(caps) {
  // Older launchers only supported an eight-thread team. New launchers
  // supply the worker's affinity and physical-core budget explicitly.
  if (!caps.cpu) return caps.cpus >= 8 ? 8 : 0;
  const n = caps.cpu.native_threads;
  return (n === 4 || n === 8) && n <= caps.cpu.threads && n <= caps.cpus ? n : 0;
}

export function desktopHardwareLabel(caps) {
  if (!caps?.cpu) return '';
  const team = caps.amgcl && nativeThreads(caps);
  const profile = caps.cpu;
  const classes = Object.keys(profile.efficiency_classes || {}).length;
  const count = profile.available_physical;
  const details = [
    count && `可用 ${count} 个物理核`,
    classes > 1 && `${classes} 类核心`,
    profile.cpu_set_restricted && 'CPU 集合受限',
    profile.reason === 'job_limit' && 'Windows 作业限额',
    profile.reason === 'unknown_topology' && '核心信息不完整',
  ].filter(Boolean);
  const cpu = `CPU 上限 ${profile.threads} 线程` + (details.length ? `（${details.join('，')}）` : '');
  const solver = team ? `AMGCL 可用 ${team} 线程` : '常规 CPU 求解';
  const gpu = caps.cudss ? '已找到 cuDSS，求解时检查显卡与显存' : '未启用 cuDSS';
  return [cpu, solver, gpu].join(' · ');
}

function cpuOptionsForProject(project, caps) {
  const el = project.electrical;
  if (!el.enabled || el.thermal_mode !== 'smart' || el.action !== 'coupled' || project.runMode !== 'pulse'
      || caps.amgcl !== true || !nativeThreads(caps) || !fixedTreeCoefficients(project)
      || el.cpu_opt_out?.includes('fast_pulse_cpu')) return {};
  const border = schurBorderForProject(project);
  if (!border && ((project.environment?.mode ?? 'bare') !== 'bare'
      || project.heatsinkBlocks?.some(block => block.dynamic && block.pads?.length))) return {};
  return {
    fast_pulse_cpu: true,
    ...(!el.cpu_opt_out?.includes('cpu_chebyshev') && { cpu_chebyshev: true }),
    ...(border && !el.cpu_opt_out?.includes('bordered_amg_cpu') && { bordered_amg_cpu: true }),
  };
}

// Only call on a user action. Loading a project or refreshing controls must
// never enable an experimental solver. A probe checks the actual matrix below.
export function selectTransientBackend(project, backend, caps = {}) {
  const el = project.electrical;
  el.transient_backend = backend;
  if (backend !== 'gpu') {
    el.quadtree_gpu = false;
    el.quadtree_gpu_extended = false;
  }
  if (backend === 'cpu') Object.assign(el, cpuOptionsForProject(project, caps));
}

export function recommendSolver(project, probe, caps = {}) {
  const el = project.electrical;
  const mode = el.thermal_mode ?? 'legacy';
  const pulse = project.runMode === 'pulse';
  const tree = probe.mesh === 'quadtree';
  const steady = !pulse;
  const smartPulse = mode === 'smart' && el.action === 'coupled' && pulse;
  if (smartPulse && el.transient_backend === 'gpu') {
    return { title: '保留优先 NVIDIA GPU', reason: '已保留手动选择的 GPU 后端和回退设置。若要使用多核 CPU 求解，请选择「仅 CPU」。',
      settings: {}, blocked: false, warning: '' };
  }
  const enclosure = project.ecu?.enabled ? 'ECU 外壳' :
    project.environment?.mode && project.environment.mode !== 'bare' ? '外壳' : '';
  const variableK = probe.copper_variable ?? Boolean(project.nonlinear?.copperK?.enabled);
  const variableBoundary = typeof probe.fixed_boundary === 'boolean' ? !probe.fixed_boundary :
    Boolean(project.nonlinear?.autoNaturalConv || (project.nonlinear?.radiation?.enabled
      && (!tree || project.nonlinear?.convectionInputMode === 'conv_only')));
  const fixed = !variableK && !variableBoundary;
  const bordered = probe.bordered === true || Boolean(enclosure);
  const manualOff = smartPulse && (el.cpu_opt_out?.includes('fast_pulse_cpu')
    || (bordered && el.cpu_opt_out?.includes('bordered_amg_cpu')));
  const blockReason = variableK ? '铜导热率随温度变化' : variableBoundary ? '热边界随温度变化' :
    bordered ? `${enclosure || '热接触'}引入边界扩展` : '';
  const settings = {};
  let title;
  let reason;
  let backend = 'cpu';

  if (tree) {
    const cpu = cpuOptionsForProject(project, caps);
    const canUseAmg = cpu.fast_pulse_cpu && fixed && probe.fixed_boundary === true && probe.copper_variable === false
      && probe.estimated_cg_bytes > 0 && probe.estimated_cg_bytes < probe.budget_bytes
      && probe.nodes >= 100_000 && probe.nodes <= 700_000 && probe.nnz > 0 && probe.nnz <= 6_000_000;
    const canUseSchur = canUseAmg && cpu.bordered_amg_cpu && probe.solver === 'cg' && probe.bordered === true
      && probe.schur_border === schurBorderForProject(project) && probe.nodes - probe.schur_border >= 100_000;
    const canUseBare = canUseAmg && !bordered && probe.bordered === false;
    settings.adaptive_solver = probe.solver;
    title = `CPU · ${adaptiveLabels[probe.solver]}`;
    reason = probe.solver === 'cg' ? '四叉树直接分解的内存需求较高，采用 CG 迭代。' :
      probe.solver === 'direct' ? '四叉树直接分解的估算内存符合当前预算。' :
        '由四叉树内存守卫选择直接法或 CG 迭代法。';
    if (steady) {
      reason += '此稳态工况使用 CPU。';
    } else if (manualOff) {
      reason += '保留手动关闭的多核选项。可在高级设置中重新勾选。';
    } else if ((canUseSchur || canUseBare) && probe.amgcl_budget_ok === true
        && (!canUseSchur || probe.schur_budget_ok === true)) {
      title = `仅 CPU · AMGCL ${nativeThreads(caps)} 线程 · ` + (canUseSchur ? 'Schur 补' : '初值复用');
      reason = canUseSchur
        ? `固定热矩阵适合将${probe.schur_border === 1 ? ' STEP 外壳的空气节点' : '外壳的 3 个边界节点'}单独求解。`
        : '固定热矩阵适合在连续相同步长复用温升初值。';
      reason += (cpu.cpu_chebyshev ? '推荐二阶切比雪夫平滑。' : '保留手动关闭的二阶平滑。')
        + '正式求解会复查内存和收敛，未通过时回退常规 CPU。';
      Object.assign(settings, { adaptive_solver: 'cg', ...cpu });
      if (el.fast_pulse_reference && !(el.fast_pulse_cpu && el.transient_backend === 'cpu')) {
        settings.fast_pulse_reference = false;
      }
    } else if ((canUseSchur && probe.schur_budget_ok === false) || (canUseBare && probe.amgcl_budget_ok === false)) {
      const bytes = canUseSchur ? probe.schur_required_bytes : probe.amgcl_required_bytes;
      title = '仅 CPU · 内存紧张';
      reason = `${canUseSchur ? '外壳多核加速' : '多核建层'}预计需要 ${formatBytes(bytes)}，超过预算 ${formatBytes(probe.budget_bytes)}。保留现有多核设置，内存不足时可能回退到 CG + Jacobi。`;
    } else if (smartPulse && fixed && (caps.amgcl !== true || !nativeThreads(caps))) {
      reason += caps.amgcl !== true ? '未检测到可用的 AMGCL 运行库。' :
        '当前线程预算不足以启用原生 AMGCL。';
    } else if (smartPulse && variableK) {
      if (variableCopperCandidate(project) && el.variable_copper_amg === true && !variableBoundary && !bordered) {
        title = '仅 CPU · 保留手动选择的温变铜多核';
        reason = '铜导热率随温度变化。正式计算按当前温度更新矩阵，并复查运行库、矩阵规模、内存及残差。'
          + (caps.amgcl && nativeThreads(caps)
            ? `脉冲瞬态中，AMGCL 内存不足时尝试 ${nativeThreads(caps)} 线程 Jacobi PCG，无法使用多核求解时回退常规 CPU。`
            : '当前原生多核条件不足，使用常规 CPU。');
      } else {
        reason += '铜导热率随温度变化。温变铜多核仅支持 L1 层均值、单网裸板、无器件热源及散热块、固定时间步和其他固定边界，需在高级设置中手动开启。';
      }
    } else if (blockReason) {
      reason += `${blockReason}，沿用常规 CPU 路径。`;
    } else if (probe.estimated_cg_bytes >= probe.budget_bytes) {
      reason += '迭代法所需内存超过当前预算，保留初算确定的求解路径。';
    } else if (el.action === 'ampacity' || mode === 'region') {
      reason += `${el.action === 'ampacity' ? '载流反推' : '指定矩形加密'}沿用常规 CPU 路径。`;
    } else if (smartPulse && probe.nodes >= 100_000 && probe.nodes <= 700_000) {
      reason += '多核 AMGCL 路径需要满足运行库、逻辑核数量及矩阵稀疏度要求。';
    }
  } else if (steady) {
    title = 'CPU · 整板稳态';
    reason = '按初算确定的整板网格计算稳态温度。';
  } else if (blockReason) {
    title = '仅 CPU · 整板瞬态';
    reason = `${blockReason}，采用常规 CPU 瞬态路径。`;
  } else if (caps.cudss !== true) {
    title = '仅 CPU · 整板瞬态';
    reason = '当前桌面环境未启用可用的 CUDA 驱动和 cuDSS 运行库。';
  } else if (probe.nodes < 100_000 || probe.nodes > 500_000 || probe.nnz > 6_000_000) {
    title = '仅 CPU · 整板瞬态';
    reason = '初算矩阵规模超出 cuDSS 当前支持范围。';
  } else {
    backend = 'auto';
    title = '自动选择 · 整板瞬态';
    reason = '检测到 cuDSS 运行库，整板固定矩阵的规模符合候选范围。正式求解按设备、显存及矩阵检查选择 CPU 或 GPU。';
  }

  if (pulse) {
    settings.transient_backend = backend;
    if (smartPulse) {
      if (el.transient_backend !== 'cpu') settings.fast_pulse_cpu ??= false;
      settings.quadtree_gpu = false;
    }
  }
  const invalidReject = smartPulse && el.auto_time_step === true && el.reject_over_target === true
    && (!tree || !fixed);
  const blocked = invalidReject && !manualOff && settings.transient_backend === 'cpu' && el.transient_backend !== 'cpu';
  const warning = invalidReject ? (blocked ? '当前网格或热矩阵不支持缩步重算。请在高级设置中切换为仅 CPU、关闭缩步重算，再重新初算。' :
    '当前网格或热矩阵不支持已配置的缩步重算，请在高级设置中关闭后再运行。') : '';
  return { title: manualOff ? '保留手动求解设置' : title, reason, settings: manualOff ? {} : settings, blocked, warning };
}

export function solverSettingsSnapshot(electrical, settings) {
  return Object.fromEntries(Object.keys(settings).map(key => [key,
    key === 'adaptive_solver' ? electrical.adaptive_mesh?.solver : electrical[key]]));
}

export function updateSolverSettings(electrical, settings) {
  for (const [key, value] of Object.entries(settings)) {
    const isAdaptive = key === 'adaptive_solver';
    const target = isAdaptive ? electrical.adaptive_mesh ??= { enabled: false } : electrical;
    const property = isAdaptive ? 'solver' : key;
    if (value === undefined) delete target[property];
    else target[property] = value;
  }
}

function formatBytes(value) {
  const gib = value / 2 ** 30;
  return gib >= 1 ? `${gib.toFixed(2)} GiB` : `${(value / 2 ** 20).toFixed(0)} MiB`;
}

export function formatSolverProbe(probe) {
  const details = [`${meshLabels[probe.mesh]} · 热矩阵 ${probe.nodes.toLocaleString('zh-CN')} 节点`];
  if (Number.isFinite(probe.estimated_bytes)) {
    const path = probe.mesh === 'quadtree' ? `（初算${adaptiveLabels[probe.solver]}）` : '';
    details.push(`估算内存 ${formatBytes(probe.estimated_bytes)}${path}`);
  }
  if (Number.isFinite(probe.free_bytes)) details.push(`初算时可用 ${formatBytes(probe.free_bytes)}`);
  if (Number.isFinite(probe.cold_loss_W)) details.push(`冷态铜损 ${probe.cold_loss_W.toPrecision(4)} W`);
  if (Number.isFinite(probe.probe_s)) details.push(`初算用时 ${probe.probe_s.toFixed(2)} 秒`);
  return details.join(' · ');
}

const fallbackLabels = {
  adaptive_or_variable_matrix: '四叉树或动态热矩阵',
  native_windows_x64_required: '仅支持 Windows 原生 64 位',
  disabled_by_environment: '已禁用 GPU',
  bordered_matrix: '带边界扩展矩阵',
  quadtree_host_budget: '四叉树主存预算不足',
  quadtree_ineligible: '当前四叉树热矩阵不支持 GPU',
  'RuntimeError: extended cuDSS residual rejected': '扩展求解残差未通过校验',
  'RuntimeError: extended GPU residual rejected': '扩展求解残差未通过校验',
  outside_validated_size_range: '矩阵规模不适用',
  'VRAM budget': '探测显存预算不足',
  'NoRoom: insufficient VRAM headroom': '显存预算不足',
  'RuntimeError: cuDSS runtime not installed': '未安装 cuDSS 运行库',
};

const ADAPTIVE_FALLBACK_LABELS = {
  budget: 'AMG 内存预算不足，回退 Jacobi',
  complexity: 'AMG 复杂度保护，回退 Jacobi',
  MemoryError: 'AMG 内存不足，回退 Jacobi',
  RuntimeError: 'AMG 初始化失败，回退 Jacobi',
  ValueError: 'AMG 初始化失败，回退 Jacobi',
  ImportError: '未安装 PyAMG，回退 Jacobi',
};

export function adaptiveFallbackLabel(prog) {
  const code = prog?.adaptive_fallback;
  if (prog?.adaptive_solver === 'cg+diagonal_omp' && code === 'budget') return 'AMGCL 内存不足';
  return code ? ADAPTIVE_FALLBACK_LABELS[code] || `回退：${code}` : '';
}

export function adaptiveSolverLabel(prog) {
  const solver = prog?.adaptive_solver;
  if (solver === 'gpu') return progressGpuSolverLabel(prog);
  if (!solver) return '';
  if (solver === 'direct') return '直接法（多核）';
  if (solver === 'cg+amg') return 'CG + AMG（单线程）';
  const threads = prog.native_threads ?? 8; // old desktop recordings
  if (solver === 'cg+amgcl') return `CG + AMGCL（${prog.variable_copper ? '温变铜多核，' : ''}${threads} 线程）`;
  if (solver === 'cg+amgcl+schur') return `CG + AMGCL + Schur 补（${threads} 线程）`;
  if (solver === 'cg+diagonal_omp') return `低内存 Jacobi PCG（${threads} 线程）`;
  if (solver === 'cg+jacobi') return 'CG + Jacobi（单线程）';
  return 'CG（预条件器准备中）';
}

export function progressGpuSolverLabel(prog) {
  const actual = prog?.actual_backend;
  if (actual === 'gpu' || actual === 'mixed' || (!actual && prog?.adaptive_solver === 'gpu')) {
    return prog.gpu_solver === 'amgx' ? 'NVIDIA AMGX FP64' : 'cuDSS FP64';
  }
  return '';
}

export function fmtResidualW(value) {
  return Number.isFinite(Number(value)) ? `${Number(value).toExponential(2)} W` : '—';
}

export function adaptiveResultSolver(el) {
  const native = (el.performance?.trials || []).map(trial => trial.native_amg).filter(Boolean);
  const route = actualAmgRoute(native);
  if (native.some(run => run.calls > 0 || run.diagonal_calls > 0)) return route;
  if (el?.adaptive_mesh?.solver === 'direct') return '直接法';
  const preconditioner = el?.cg_preconditioner;
  const prog = { adaptive_solver: `cg+${preconditioner?.method}`, adaptive_fallback: preconditioner?.fallback,
    native_threads: preconditioner?.threads };
  const method = ['diagonal_omp', 'amg', 'jacobi'].includes(preconditioner?.method)
    ? adaptiveSolverLabel(prog) : 'CG 迭代法';
  const it = el?.cg_iterations != null ? ` · CG ${el.cg_iterations} 次` : '';
  const residual = el?.cg_max_residual_W != null ? ` · 残差 ${fmtResidualW(el.cg_max_residual_W)}` : '';
  return [method, adaptiveFallbackLabel(prog), route].filter(Boolean).join(' · ') + it + residual;
}

export function actualAmgSmoother(runs) {
  const active = runs.filter(run => run.calls > 0);
  const built = active.some(run => run.chebyshev_setups > 0);
  const fallback = active.some(run => run.chebyshev_fallback);
  if (fallback) return built ? '二阶切比雪夫，部分建层回退默认平滑器' : '已回退默认平滑器';
  return built ? '二阶切比雪夫' : '';
}

export function actualAmgRoute(runs) {
  const accelerated = runs.find(run => run.calls > 0);
  const diagonal = runs.find(run => run.diagonal_calls > 0);
  // During a successful low-memory solve, fallback still describes AMGCL.
  const failed = runs.find(run => run.fallback && !(run.diagonal_active === true && run.diagonal_calls > 0));
  const parts = [];
  if (accelerated) {
    const calls = runs.reduce((sum, run) => sum + (run.calls || 0), 0);
    const schur = runs.reduce((sum, run) => sum + (run.schur_calls || 0), 0);
    parts.push(`AMGCL ${accelerated.threads} 线程`, schur === calls ? `Schur 补 ${calls} 次` : `${calls} 次`);
    if (runs.some(run => run.variable_copper === true && run.calls > 0)) parts.push('温变铜多核');
    if (schur > 0 && schur < calls) parts.push(`其中 Schur 补 ${schur} 次`);
    parts.push(actualAmgSmoother(runs));
  }
  if (diagonal) {
    const calls = runs.reduce((sum, run) => sum + (run.diagonal_calls || 0), 0);
    const threads = diagonal.diagonal_threads > 0 ? `（${diagonal.diagonal_threads} 线程）` : '';
    parts.push(`低内存 Jacobi PCG${threads} ${calls} 次`);
  }
  const pauses = runs.reduce((n, run) => n + (run.memory_pauses || 0), 0);
  const resumed = runs.reduce((n, run) => n + (run.memory_resumes || 0), 0);
  if (pauses) parts.push(diagonal
    ? `AMGCL 因内存不足暂停 ${pauses} 次，恢复 ${resumed} 次`
    : `内存紧张降级 ${pauses} 次，恢复多核 ${resumed} 次`);
  if (failed) {
    const method = failed.variable_copper === true ? '温变铜多核' : failed.schur_border > 0 ? 'Schur 补' : 'AMGCL ';
    const why = failed.fallback === 'cpu_thread_limit' ? '（可用线程不足 4 个）'
      : /budget/i.test(failed.fallback) ? '（内存预算不足）'
      : /residual or balance/i.test(failed.fallback) ? '（全矩阵残差或热平衡未通过）'
      : /operator size/i.test(failed.fallback) ? '（边界或矩阵规模不适用）' : '';
    parts.push(`${accelerated || diagonal ? '部分计算' : method}回退常规 CPU${why}`);
  }
  return parts.filter(Boolean).join(' · ');
}

export function actualTransientBackend(electrical) {
  const runs = (electrical?.performance?.trials || []).map(trial => trial.acceleration).filter(Boolean);
  const gpu = runs.filter(run => run.gpu_calls > 0);
  const cpu = runs.some(run => run.cpu_calls > 0);
  if (!gpu.length && !cpu) return '';
  const solvers = [...new Set(gpu.map(run => run.gpu_solver === 'amgx' ? 'NVIDIA AMGX FP64' : 'cuDSS'))].join('、');
  const devices = [...new Set(gpu.filter(r => r.device_name)
    .map(r => Number.isInteger(r.device_index) ? `${r.device_name} [CUDA ${r.device_index}]` : r.device_name))];
  const backend = gpu.length ? (cpu ? `GPU（${solvers}）+ CPU` : `GPU · ${solvers}`)
    + (devices.length ? ' · ' + devices.join('、') : '') : 'CPU';
  const extended = gpu.filter(r => r.experimental_extended);
  const parts = [backend];
  if (extended.length) {
    const refactors = extended.reduce((count, r) => count + (r.main?.refactors || 0), 0);
    parts.push(extended.some(r => r.variable_copper) ? '四叉树扩展（分层温变铜）' : '四叉树扩展');
    if (refactors) parts.push(`数值重分解 ${refactors} 次`);
  }
  const rejected = runs.find(run => run.fallback || run.probe_fallback);
  const fallback = rejected?.fallback || rejected?.probe_fallback;
  const snapshot = rejected?.host_rejection;
  if (fallback === 'quadtree_host_budget' && snapshot
      && Number.isFinite(snapshot.required_bytes) && Number.isFinite(snapshot.budget_bytes)
      && snapshot.required_bytes > snapshot.budget_bytes && snapshot.budget_bytes >= 0) {
    const mib = bytes => Math.round(bytes / 2 ** 20).toLocaleString('zh-CN');
    parts.push(`主存需求 ${mib(snapshot.required_bytes)} MiB，预算 ${mib(snapshot.budget_bytes)} MiB`);
  }
  const label = parts.join(' · ');
  return fallback ? `${label}（${fallbackLabels[fallback] || fallback}）` : label;
}
