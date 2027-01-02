import { fixedTreeCoefficients, netCoarsenResultLabel, schurBorderForProject, variableCopperCandidate } from './electrical-utils.js';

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

function largeBoardThreads(caps) {
  if (!caps?.amgcl || caps.large_board_cpu !== true) return 0;
  return nativeThreads(caps) ||
    (caps.cpus >= 2 && caps.cpu?.threads >= 2 && caps.cpu.raster_threads === 2 ? 2 : 0);
}

// Form eligibility only. Leave a manually cleared enclosure option editable.
// The probe checks the assembled matrix and the budget for each method.
function largeCpuPulse(project, caps) {
  const el = project.electrical;
  return el?.enabled && el.action === 'coupled' && el.thermal_mode === 'smart'
    && project.runMode === 'pulse' && el.transient_backend === 'cpu' && !el.quadtree_gpu
    && el.large_board_cpu !== false && !el.cpu_opt_out?.includes('fast_pulse_cpu')
    && largeBoardThreads(caps) > 0;
}

export function largeSchurBorder(project, caps) {
  return largeCpuPulse(project, caps) ? schurBorderForProject(project) : 0;
}

function variableEnclosureCandidate(project, caps) {
  if (!largeCpuPulse(project, caps) || fixedTreeCoefficients(project)
      || project.heatsinkBlocks?.some(block => block.dynamic && block.pads?.length)) return 0;
  if (project.ecu?.enabled === true) return 1;
  return ['metal', 'plastic'].includes(project.environment?.mode) ? 3 : 0;
}

export function variableEnclosureBorder(project, caps) {
  return caps?.block_border_cpu === true ? variableEnclosureCandidate(project, caps) : 0;
}

export function enclosureUpgradeHint(project, caps) {
  return caps?.block_border_cpu !== true && variableEnclosureCandidate(project, caps)
    ? '当前桌面版未报告外壳分块求解接口，请更换最新版桌面完整版。' : '';
}

// Reports can come from saved projects. Only display known CPU policy keys.
const threadVariables = ['PCB_THERMAL_CPU_THREADS', 'OMP_THREAD_LIMIT', 'OMP_NUM_THREADS',
  'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS'];

function cpuLimitLabel(code) {
  if (typeof code !== 'string') return '';
  if (threadVariables.includes(code)) return code;
  const limits = {
    logical: '逻辑核心数', physical: '物理核心数', affinity: '进程亲和性',
    affinity_cores: '亲和性范围内的物理核心数', cpu_sets: 'Windows CPU 集合',
    job_limit: 'Windows 作业限额', unknown_topology: '核心信息不完整', desktop_limit: '桌面版线程上限',
  };
  return Object.hasOwn(limits, code) ? limits[code] : '';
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
  const solver = team ? `AMGCL 可用 ${team} 线程` :
    largeBoardThreads(caps) ? '大板 AMGCL 可用 2 线程' : '常规 CPU 求解';
  const gpu = caps.cudss ? '已找到 cuDSS，求解时检查显卡与显存' : '未启用 cuDSS';
  return [cpu, solver, gpu, caps.amgx === true && 'AMGX FP64 自检通过'].filter(Boolean).join(' · ');
}

export function largeCpuHint(caps) {
  if (caps?.large_board_cpu) {
    return '智能网格使用 CG 时，按可用内存尝试多核求解。自动时间步可复用相邻步长的预条件器，GPU 失败时也可回退到多核。';
  }
  const reason = {
    legacy:'当前 AMGCL 版本只支持原有矩阵规模，请使用最新完整版。',
    missing:'未检测到桌面 AMGCL 库，请使用带原生多核求解器的完整版。',
    openmp_missing:'缺少 VCOMP140.DLL。请安装 Microsoft Visual C++ x64 可再发行组件并重启软件。',
    load_failed:'AMGCL 未能加载。请检查 x64 运行库并运行随附的 check_multicore.cmd。',
  }[caps?.amgcl_status];
  if (reason) return reason;
  const limits = caps?.cpu?.limits || {};
  const cap = threadVariables.find(name => limits[name] === 1);
  if (cap) return cap + ' 将可用线程限制为 1，当前使用常规 CPU 求解。';
  if (caps?.cpu?.reason === 'unknown_topology') return '无法确认可用物理核心数，当前使用常规 CPU 求解。';
  const limit = cpuLimitLabel(caps?.cpu?.reason);
  if (limit && caps?.cpu?.threads < 2) return `可用原生线程不足 2 个（${limit}），当前使用常规 CPU 求解。`;
  return '需要桌面版 AMGCL 和至少 2 个可用原生线程，当前使用常规 CPU 求解。';
}

function largeCpuSkip({auto_cpu_skip: code, auto_cpu_limit}) {
  if (typeof code !== 'string') return '';
  const limit = cpuLimitLabel(auto_cpu_limit);
  const reason = {
    cpu_thread_limit: '可用原生线程不足 2 个' + (limit ? `（${limit}）` : ''),
    memory_budget: '大板多核预估内存超过预算',
    old_library: '原生多核库版本较旧',
    load_failed: '原生多核库加载失败',
    manual_time_step: '自动切换大板 CG 需要自动时间步',
    gpu_requested: '工程仍启用四叉树 GPU',
    macro_nodes: '附加热节点需单独选择 CG',
    large_operator_size: '矩阵超出大板多核支持范围',
  }[code];
  return typeof reason === 'string' ? reason : '';
}

export function amgxHint(caps, selected) {
  if (caps?.amgx === true) return selected
    ? 'AMGX 使用双精度迭代法，更新矩阵时复用多重网格层级。残差或显存检查失败时，同一步由 CPU 重算。'
    : 'AMGX 自检通过，可手动选择。已有工程沿用原求解器。';
  const message = {
    pending: '正在独立进程中检测 AMGX 和显卡。',
    busy: '当前求解正在运行，结束后可重新检测 AMGX。',
    disabled: '已禁用 GPU，或没有可见的显卡。',
    unsupported: 'AMGX 需要 Windows x64 桌面版。',
    invalid_runtime: 'AMGX 运行库不完整或路径无效，请检查 PCB_THERMAL_AMGX_ROOT 后重启。',
    no_memory: 'AMGX 自检时显存不足。请释放显存后重新检测。',
    timeout: 'AMGX 自检超时，请检查显卡驱动和运行库后重启。',
    failed: 'AMGX 自检失败，请检查显卡、驱动及 CUDA 12.9 和 AMGX 2.5.0 版本。',
  }[caps?.amgx_status] || '如需 AMGX，请将 PCB_THERMAL_AMGX_ROOT 指向可信的本地运行库目录后重启。';
  return selected ? message + '当前使用 CPU，保留工程中的 AMGX 选择。' : message;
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
    el.quadtree_amgx = false;
    el.large_board_amgx = false;
  }
  if (backend === 'cpu') Object.assign(el, cpuOptionsForProject(project, caps));
}

export function supportsSolverPolicy(project) {
  return project.electrical?.action === 'coupled' && (project.runMode === 'pulse'
    || (project.runMode === 'steady' && project.electrical.thermal_mode === 'smart'));
}

export function solverRouteLabel(plan) {
  if (!Array.isArray(plan?.routes)) return '';
  const team = [2, 4, 8].includes(plan.threads) ? ` ${plan.threads} 线程` : '';
  const labels = { cudss:'GPU · cuDSS', amgcl:'多核 CPU' + team, schur:'外壳 Schur' + team,
    diagonal_omp:'前置稳态 Jacobi' + team,
    block_pcg:'外壳分块 PCG' + team, direct:'CPU 直接法', cpu_cg:'常规 CPU 迭代' };
  return plan.routes.filter(k => typeof k === 'string' && Object.hasOwn(labels, k))
    .map(k => labels[k]).join(' → ');
}

export function effectiveSolverProject(project, caps = {}) {
  const el = project.electrical;
  if (el?.solver_policy !== 'auto_fast' || !supportsSolverPolicy(project)) return project;
  const effective = { ...project, electrical: { ...el } };
  Object.assign(effective.electrical, {
    fast_pulse_cpu: false, cpu_chebyshev: false, bordered_amg_cpu: false, gpu_cpu_fallback: false,
    variable_copper_amg: false, reuse_thermal_pattern: false, krylov_history: false, fast_pulse_reference: false,
  });
  if (el.transient_backend !== 'cpu') {
    // Switching the effective backend must not activate precision options
    // that were disabled under the project's saved backend.
    Object.assign(effective.electrical, { reject_over_target: false, fast_auto_step: false, quick_estimate: false });
    const adaptive = effective.electrical.adaptive_mesh = { ...el.adaptive_mesh };
    delete adaptive.balanced_focus;
    delete adaptive.protect_high_loss;
    if (project.runMode === 'pulse' && el.transient_backend === 'gpu'
        && !(el.quadtree_gpu && el.quadtree_gpu_extended)) delete adaptive.load_focus;
  }
  selectTransientBackend(effective, el.thermal_mode === 'smart' ? 'cpu' : 'auto', caps);
  if (el.thermal_mode === 'smart') {
    // The manual solver stays in the saved project. Both the probe and the
    // real solve must let the same assembled-matrix policy make the choice.
    const runtime = effective.electrical;
    runtime.adaptive_mesh = { ...runtime.adaptive_mesh, solver: 'auto' };
    runtime.auto_cudss = caps?.cudss === true && el.transient_backend !== 'cpu'
      && project.runMode === 'pulse' && !el.auto_time_step && fixedTreeCoefficients(project)
      && (project.environment?.mode ?? 'bare') === 'bare' && !project.ecu?.enabled;
    if (caps?.amgcl && nativeThreads(caps) && !el.cpu_opt_out?.includes('fast_pulse_cpu')
        && variableCopperCandidate({ ...effective, electrical: { ...runtime, fast_pulse_cpu:true } })) {
      runtime.fast_pulse_cpu = runtime.variable_copper_amg = true;
    }
  }
  return effective;
}

export function gpuEnclosureHint(project, caps) {
  const el = project.electrical;
  const enclosure = project.ecu?.enabled === true || ['metal', 'plastic'].includes(project.environment?.mode);
  if (project.runMode !== 'pulse' || el?.action !== 'coupled' || el.thermal_mode !== 'smart'
      || el.transient_backend !== 'gpu' || !enclosure) return '';
  const reason = '当前 GPU 求解器不支持外壳热矩阵，瞬态使用 CPU。';
  if (!largeBoardThreads(caps) || !schurBorderForProject(project)
      || project.heatsinkBlocks?.some(block => block.dynamic && block.pads?.length)) return reason;
  return reason + '固定系数下，启用大板多核并允许外壳加速时，PCB 本体达到 65 万行的四叉树 CG 可尝试 Schur 补，需通过内存及残差检查。';
}

export function recommendSolver(project, probe, caps = {}) {
  const el = project.electrical;
  const mode = el.thermal_mode ?? 'legacy';
  const pulse = project.runMode === 'pulse';
  const tree = probe.mesh === 'quadtree';
  const steady = !pulse;
  const smartPulse = mode === 'smart' && el.action === 'coupled' && pulse;
  const routes = solverRouteLabel(probe.auto_plan);
  if (tree && routes && el.solver_policy === 'auto_fast') {
    const skip = largeCpuSkip({auto_cpu_skip:probe.auto_plan.cpu_skip});
    return { title:routes, settings:{}, blocked:false, warning:'',
      reason:(skip ? skip + '。' : '') + '按顺序尝试可用路径，求解时复核内存和数值结果。' };
  }
  if (smartPulse && el.transient_backend === 'gpu') {
    const reason = gpuEnclosureHint(project, caps)
      || '已保留手动选择的 GPU 后端和回退设置。若要使用多核 CPU 求解，请选择「仅 CPU」。';
    return { title: '保留优先 NVIDIA GPU', reason, settings: {}, blocked: false, warning: '' };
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
    const largeRows = mode === 'smart' && el.action === 'coupled' && !manualOff && probe.nodes >= 650_000;
    // large_requested() checks the board before thermal_ports.extend adds
    // Cauer junctions and STEP walls. The upper bounds apply to the full CSR.
    const boardRows = probe.board_nodes;
    const measuredBoard = Number.isSafeInteger(boardRows) && boardRows > 0 && boardRows <= probe.nodes;
    const large = largeRows && measuredBoard && boardRows >= 650_000
      && !el.cpu_opt_out?.includes('fast_pulse_cpu') && el.large_board_cpu !== false
      && largeBoardThreads(caps)
      && Number.isSafeInteger(probe.nodes) && probe.nodes <= 3_000_000
      && Number.isSafeInteger(probe.nnz) && probe.nnz >= probe.nodes && probe.nnz <= 24_000_000;
    const legacySize = probe.nodes >= 100_000 && probe.nodes <= 700_000 && probe.nnz > 0 && probe.nnz <= 6_000_000;
    const canUseAmg = cpu.fast_pulse_cpu && fixed && probe.fixed_boundary === true && probe.copper_variable === false
      && probe.estimated_cg_bytes > 0 && probe.estimated_cg_bytes < probe.budget_bytes && legacySize;
    const canUseSchur = canUseAmg && cpu.bordered_amg_cpu && probe.solver === 'cg' && probe.bordered === true
      && probe.schur_border === schurBorderForProject(project) && probe.nodes - probe.schur_border >= 100_000;
    const canUseBare = canUseAmg && !bordered && probe.bordered === false;
    const block = variableEnclosureBorder(project, caps);
    const upgrade = enclosureUpgradeHint(project, caps);
    // An automatic backend may adopt the CPU recommendation below. GPU
    // requests were preserved before entering this branch.
    const schur = smartPulse && el.enabled && schurBorderForProject(project);
    const largeSchur = large && schur && boardRows + schur <= probe.nodes
      && probe.fixed_boundary === true && probe.copper_variable === false
      && probe.bordered === true && probe.solver === 'cg'
      && probe.schur_border === schur && !probe.block_border;
    const canUseBlock = large && block && boardRows + block <= probe.nodes
      && !fixed && probe.bordered === true && probe.solver === 'cg'
      && probe.block_border === block && !probe.schur_border && probe.block_budget_ok === true
      && probe.block_required_bytes > 0 && probe.block_required_bytes <= probe.budget_bytes
      && probe.amgcl_budget_ok === true;
    settings.adaptive_solver = probe.solver;
    title = `CPU · ${adaptiveLabels[probe.solver]}`;
    reason = probe.solver === 'cg' ? '四叉树直接分解的内存需求较高，采用 CG 迭代。' :
      probe.solver === 'direct' ? '四叉树直接分解的估算内存符合当前预算。' :
        '由四叉树内存守卫选择直接法或 CG 迭代法。';
    if (canUseBlock) {
      title = `仅 CPU · 大板 AMGCL ${largeBoardThreads(caps)} 线程 · 分块预条件 PCG`;
      reason = `PCG 求解当前完整热矩阵。PCB 部分用 AMGCL，${block === 1 ? 'STEP 外壳的空气节点' : '外壳的 3 个边界节点'}单独分解作为预条件。`
        + '初算通过分块内存检查，求解时复核实际内存和全矩阵残差。';
      settings.bordered_amg_cpu = true;
    } else if (largeSchur && probe.schur_budget_ok === true && probe.amgcl_budget_ok === true
        && Number.isSafeInteger(probe.schur_required_bytes) && probe.schur_required_bytes > 0
        && Number.isSafeInteger(probe.budget_bytes) && probe.schur_required_bytes <= probe.budget_bytes) {
      title = `仅 CPU · 大板 AMGCL ${largeBoardThreads(caps)} 线程 · Schur 补`;
      reason = `热矩阵固定，${schur === 1 ? 'STEP 外壳的空气节点' : '外壳的 3 个边界节点'}可用 Schur 补单独求解。`
        + '初算通过外壳内存检查，求解时复查预算和全矩阵残差。';
      if (caps.block_border_cpu === true && largeCpuPulse(project, caps) && el.auto_time_step === true
          && !el.reject_over_target && !el.fast_pulse_reference) {
        reason += '稳态参考采用 Schur 补，固定外壳可在瞬态切到分块预条件 PCG。';
      }
      Object.assign(settings, cpu, { bordered_amg_cpu: true });
    } else if (large && !bordered && probe.bordered === false && !probe.schur_border && !probe.block_border
        && (smartPulse || (steady && fixed)) && probe.solver === 'cg'
        && probe.amgcl_budget_ok === true) {
      title = `CPU · 大板 AMGCL ${largeBoardThreads(caps)} 线程`;
      reason = `${probe.nodes.toLocaleString('zh-CN')} 个热节点，${probe.nnz.toLocaleString('zh-CN')} 个非零元，初算通过多核建层预算。`;
      if (smartPulse && fixed && el.auto_time_step) reason += '自动时间步按步长变化决定是否复用多重网格层级。';
      reason += '求解时复查实际内存与残差，结果中显示实际线程数和回退原因。';
      if (smartPulse) Object.assign(settings, cpu);
    } else if (largeRows && (!legacySize || (large && bordered)
        || (caps.large_board_cpu !== undefined && !canUseBare && !canUseSchur))) {
      // Between 650k and 700k, a valid legacy recommendation still takes
      // precedence over a rejection of the optional large-board path.
      if (el.large_board_cpu === false || el.cpu_opt_out?.includes('fast_pulse_cpu')) {
        reason += '已关闭大板多核。';
      } else if (probe.nodes > 3_000_000 || probe.nnz > 24_000_000 || probe.nnz < probe.nodes) {
        reason += '矩阵超出大板多核支持范围。';
      } else if (!largeBoardThreads(caps)) {
        reason += caps.large_board_cpu ? '当前运行库或线程预算不支持大板多核。' : largeCpuHint(caps);
      } else if (probe.solver !== 'cg') {
        reason += (largeCpuSkip(probe) || '大板 AMGCL 需要 CG 迭代法') + '。';
      } else if (!measuredBoard) {
        reason += '初算未提供有效的 PCB 本体行数，无法判定大板多核条件。';
      } else if (boardRows < 650_000) {
        reason += '大板多核要求 PCB 本体至少 65 万行，附加热节点不计入此门槛。';
      } else if (steady && (!fixed || bordered)) {
        reason += '大板稳态多核要求固定热矩阵且无附加边界节点。';
      } else if (upgrade) {
        reason += upgrade;
      } else if (largeSchur && probe.schur_budget_ok === false) {
        const size = probe.schur_required_bytes > 0 && probe.budget_bytes > 0
          ? `（预计 ${formatBytes(probe.schur_required_bytes)}，预算 ${formatBytes(probe.budget_bytes)}）` : '';
        reason = `外壳 Schur 补内存不足${size}。求解时复查预算，必要时回退常规 CPU。`;
      } else if (block && probe.block_border === block && probe.block_budget_ok === false) {
        const size = probe.block_required_bytes > 0 && probe.budget_bytes > 0
          ? `（预计 ${formatBytes(probe.block_required_bytes)}，预算 ${formatBytes(probe.budget_bytes)}）` : '';
        reason = `外壳分块预条件内存不足${size}。求解时复查预算，必要时回退常规 CPU。`;
      } else if (probe.amgcl_budget_ok === false) {
        const size = probe.amgcl_required_bytes > 0 && probe.budget_bytes > 0
          ? `（预计 ${formatBytes(probe.amgcl_required_bytes)}，预算 ${formatBytes(probe.budget_bytes)}）` : '';
        reason = `大板多核建层内存不足${size}。求解时复查预算，必要时回退常规 CPU。`;
      } else if (bordered && !fixed) {
        reason += block ? '分块预条件 PCG 为候选，需复核外壳节点和分块内存预算。'
          : '变系数外壳分块求解需选择「仅 CPU」及大板多核，且无动态散热块。';
      } else if (bordered) {
        reason += '存在附加边界节点，求解时复查 Schur 补条件。';
      }
    } else if (steady) {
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
  } else if (el.transient_backend === 'cpu') {
    title = '仅 CPU · 整板瞬态';
    reason = '保留「仅 CPU」设置，整板瞬态使用 CPU 求解。';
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
  if (probe.mesh === 'quadtree' && probe.retained_auto_time_step === true) {
    details.push('智能网格仍节省热节点，保留自动时间步');
  } else if (probe.mesh === 'full_fine' && probe.reason === 'dense_refinement') {
    details.push('加密过密，已回退到整板细网格，瞬态使用分段时间步');
  }
  if (Number.isFinite(probe.estimated_bytes)) {
    const path = probe.mesh === 'quadtree' ? `（初算${adaptiveLabels[probe.solver]}）` : '';
    details.push(`估算内存 ${formatBytes(probe.estimated_bytes)}${path}`);
  }
  if (Number.isFinite(probe.free_bytes)) details.push(`初算时可用 ${formatBytes(probe.free_bytes)}`);
  if (Number.isFinite(probe.cold_loss_W)) details.push(`冷态铜损 ${probe.cold_loss_W.toPrecision(4)} W`);
  if (Number.isFinite(probe.probe_s)) details.push(`初算用时 ${probe.probe_s.toFixed(2)} 秒`);
  const coarsen = netCoarsenResultLabel(probe.net_coarsen);
  if (coarsen) details.push(`远处铜边网格 ${coarsen}`);
  return details.join(' · ');
}

const fallbackLabels = {
  adaptive_or_variable_matrix: '四叉树或动态热矩阵',
  native_windows_x64_required: '仅支持 Windows 原生 64 位',
  disabled_by_environment: '已禁用 GPU',
  'no visible CUDA device (CUDA_VISIBLE_DEVICES)': '系统已隐藏 CUDA 设备',
  bordered_matrix: '带边界扩展矩阵',
  quadtree_host_budget: '四叉树主存预算不足',
  quadtree_ineligible: '当前四叉树热矩阵不支持 GPU',
  'RuntimeError: extended cuDSS residual rejected': '扩展求解残差未通过校验',
  'RuntimeError: extended GPU residual rejected': '扩展求解残差未通过校验',
  outside_validated_size_range: '矩阵规模不适用',
  invalid_experimental_gpu_route: 'GPU 扩展选项冲突',
  invalid_amgx_reuse: 'AMGX 层级复用配置无效',
  amgx_not_ready: 'AMGX 尚未通过桌面自检',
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
  if (code === 'hierarchy') return 'AMGCL 建层失败';
  return code ? ADAPTIVE_FALLBACK_LABELS[code] || `回退：${code}` : '';
}

function reportedThreads(count) {
  return Number.isInteger(count) && count > 0 ? `${count} 线程` : '未报告线程数';
}

const mixedMethods = {
  superlu: 'SuperLU', pardiso: 'MKL PARDISO', pyamg: 'CG + PyAMG', cg: 'CG + Jacobi',
  amgcl: 'CG + AMGCL', amgx: 'NVIDIA AMGX FP64', cudss: 'cuDSS FP64',
};

function mixedMethod(method) {
  return Object.hasOwn(mixedMethods, method) ? mixedMethods[method] : '';
}

export function smartMeshDiagnostics(result, action) {
  const el = result?.electrical;
  const mixed = result?.mixed_mesh ?? el?.mixed_mesh;
  const adaptive = result?.adaptive_mesh ?? el?.adaptive_mesh;
  const mode = adaptive?.mode ?? el?.thermal_mesh ?? result?.thermal_mesh;
  const dc = action === 'dc' || mixed?.physics === 'dc';
  const route = mixed?.active ? (dc ? '整板混合电网格' : '整板混合网格')
    : dc && Number.isSafeInteger((el ?? result)?.nodes) ? '栅格电网'
    : result?.submodel ? '局部热子模型（整板粗网格 + 局部细网格）'
    : ({quadtree: '整板四叉树', full_fine: '整板规则细网格', board: '整板基础网格', regular: '整板规则网格'})[mode] ?? '';
  const reason = mixed?.active === false && (mixed.reason || '求解器未提供具体原因');
  const decision = result?.window_decision?.reason ?? el?.window_decision?.reason ?? adaptive?.reason;
  const decisionText = decision === 'dense_refinement' ? '四叉树加密过密，采用整板规则细网格' : decision;
  const detail = [reason && `混合网格回退原因 ${reason}`, decisionText !== reason && decisionText].filter(Boolean);
  // A successful CPU fallback is not equivalent to never scheduling GPU.
  // Retain the GPU request, exact rejection(s), and measured allowance.
  const mixedStats = mixed?.backend;
  if (mixedStats?.request_reason === 'ampacity_amgx_not_ready')
    detail.push('载流反推请求 AMGX，运行库未就绪，使用 CPU');
  if (['amgx','cudss'].includes(mixedStats?.requested))
    detail.push('混合网格 GPU 请求 ' + mixedStats.requested);
  for (const [kind,label] of [['thermal','热'],['electric','电']]) {
    const run = mixedStats?.[kind];
    for (const message of run?.fallbacks || [])
      if (typeof message === 'string' && message) {
        const name = /^(cudss|amgx|amgcl|direct|pyamg|cg):/i.exec(message)?.[1] || '求解器';
        const cause = /residual|残差/i.test(message) ? 'FP64 残差检查未通过'
          : /vram|显存|headroom/i.test(message) ? '显存安全预算不足'
          : /内存|host.*budget/i.test(message) ? '主机内存预算不足'
          : /size|规模|上限/i.test(message) ? '矩阵规模超出已验证上限'
          : /runtime|dll|未安装|native Windows|disabled/i.test(message) ? 'GPU 运行库或设备不可用'
          : /converg|收敛/i.test(message) ? '迭代未收敛'
          : '其他求解器错误（查本地诊断记录）';
        detail.push(label + '求解回退 ' + name + '：' + cause);
      }
    const gpu = run?.gpu;
    if (Number.isFinite(gpu?.start_free_mib) && Number.isFinite(gpu?.budget_mib))
      detail.push(label + 'GPU 起始空闲 ' + gpu.start_free_mib + ' MiB，预算 ' + gpu.budget_mib + ' MiB');
  }
  const transient = result?.nonlinear_log?.transient;
  const regular = mode === 'full_fine' && !el && !result?.thermal_mesh;
  const stats = el ?? result;
  const device = actualTransientBackend(stats, transient);
  const adaptiveMethod = mode === 'quadtree' && !device.startsWith('GPU · ') ? adaptiveRoute(stats, transient) : '';
  const backend = mixedRoute(result) || mixedRoute(el) || (route === '栅格电网' ? 'CPU'
    : [device || (adaptiveMethod ? 'CPU' : ''), adaptiveMethod].filter(Boolean).join(' · ')
      || (regular ? 'CPU 稀疏直接法' : ''));
  return { route, backend, detail };
}

export function mixedRoute(result) {
  const stats = result?.mixed_mesh?.backend;
  if (result?.mixed_mesh?.active === false ||
      !(stats?.thermal?.actual || (result?.mixed_mesh?.physics === 'dc' && stats?.electric?.actual))) return '';
  const method = run => {
    const calls = Object.entries(run?.calls_by_backend || {}).filter(([, count]) => Number.isSafeInteger(count) && count > 0);
    if (calls.length > 1) return calls.map(([name, count]) => `${mixedMethod(name) || '未知后端'} ${count} 次`).join('、');
    return mixedMethod(run.actual) || '未知后端';
  };
  return [stats.thermal?.actual && `热 · ${method(stats.thermal)}`, stats.electric?.actual && `电 · ${method(stats.electric)}`]
    .filter(Boolean).join(' / ');
}

export function adaptiveSolverLabel(prog) {
  const solver = prog?.adaptive_solver;
  if (solver === 'gpu') return progressGpuSolverLabel(prog);
  if (!solver) return '';
  if (prog.thermal_mesh === 'mixed') return mixedMethod(solver);
  if (solver === 'direct') return '直接法';
  if (solver === 'cg+amg') return 'CG + AMG（单线程）';
  const threads = reportedThreads(prog.native_threads);
  if (solver === 'cg+amgcl') return `CG + AMGCL（${prog.variable_copper ? '温变铜，' : ''}${threads}）`;
  if (solver === 'cg+amgcl+schur') return `CG + AMGCL + Schur 补（${threads}）`;
  if (solver === 'cg+amgcl+block') return `AMGCL 分块预条件 PCG（${threads}）`;
  if (solver === 'cg+diagonal_omp') {
    return `${prog.adaptive_fallback === 'hierarchy' ? '' : '低内存 '}Jacobi PCG（${threads}）`;
  }
  if (solver === 'cg+short_omp') return `短步 Jacobi PCG（${threads}）`;
  if (solver === 'cg+jacobi') return 'CG + Jacobi（单线程）';
  // A bare mixed backend on a quadtree snapshot came from an older local
  // review. It is not evidence of the board's preconditioner.
  if (solver === 'cg') return !prog.status && prog.cg_iterations == null && prog.phase_id !== 'report'
    ? 'CG（预条件器准备中）' : 'CG 迭代法';
  if (prog.thermal_mesh === 'quadtree') return prog.cg_iterations > 0 ? 'CG（未记录预条件器）' : '';
  return mixedMethod(solver);
}

export function progressGpuSolverLabel(prog) {
  if (prog?.thermal_mesh === 'mixed') {
    return ['amgx', 'cudss'].includes(prog.adaptive_solver) ? mixedMethod(prog.adaptive_solver) : '';
  }
  const actual = prog?.actual_backend;
  if (actual === 'gpu' || actual === 'mixed' || (!actual && prog?.adaptive_solver === 'gpu')) {
    return prog.gpu_solver === 'amgx' ? 'NVIDIA AMGX FP64' : 'cuDSS FP64';
  }
  return '';
}

export function fmtResidualW(value) {
  return Number.isFinite(Number(value)) ? `${Number(value).toExponential(2)} W` : '—';
}

export function autoTimeStepLabel(transient) {
  const clock = transient?.auto_time_step;
  const skipped = transient?.auto_time_step_skipped;
  if (typeof skipped === 'string' && skipped.trim()) return `未启用 · ${skipped.trim()}`;
  if (!Number.isFinite(clock?.target_K) || clock.target_K <= 0 ||
      !Number.isInteger(clock.steps) || clock.steps < 0 ||
      !Number.isInteger(clock.over_target) || clock.over_target < 0) return '';
  return `曲率目标 ${clock.target_K} K · ${clock.steps} 步 · 超目标 ${clock.over_target} 步`;
}

function trialMetrics(el, transient, field) {
  const trials = el?.performance?.trials;
  const runs = Array.isArray(trials) ? trials.map(trial => trial?.[field]).filter(Boolean) : [];
  // The transient log and trial often reference the same counters.
  const saved = transient?.[field] || el?.[field];
  if (!runs.length && saved) runs.push(saved);
  return runs;
}

function adaptiveRoute(el, transient) {
  const native = trialMetrics(el, transient, 'native_amg');
  const route = actualAmgRoute(native);
  if (native.some(run => run.calls > 0 || run.diagonal_calls > 0 || run.short_calls > 0 || preSteadyDiagonalCalls(run))) return route;
  if (el?.adaptive_mesh?.solver === 'direct') {
    const reason = largeCpuSkip(el.adaptive_mesh);
    return reason ? `自动选择直接法 · ${reason}` : '直接法';
  }
  const preconditioner = el?.cg_preconditioner;
  if (!preconditioner?.method && !el.cg_iterations && el.adaptive_mesh?.solver !== 'cg') return route;
  const prog = { adaptive_solver: `cg+${preconditioner?.method}`, adaptive_fallback: preconditioner?.fallback,
    native_threads: preconditioner?.threads };
  const method = ['diagonal_omp', 'amg', 'jacobi', 'amgcl', 'amgcl+schur', 'amgcl+block'].includes(preconditioner?.method)
    ? adaptiveSolverLabel(prog) : 'CG 迭代法';
  // cg_preconditioner is captured before the steady factor is released.
  return [transient ? `稳态参考 ${method}` : method, adaptiveFallbackLabel(prog), route].filter(Boolean).join(' · ');
}

// A histogram of accepted steps only. Older results cannot reconstruct
// this distribution from a maximum and total (especially after retries).
export function picardStepLabel(log) {
  const entries = Object.entries(log?.picard_step_counts || {});
  if (!entries.length || entries.some(([n, count]) => !/^[1-9]\d*$/.test(n)
    || !Number.isSafeInteger(Number(n)) || !Number.isSafeInteger(count) || count < 1)) return '';
  if (entries.reduce((n, [,count]) => n + count, 0) !== log.steps) return '';
  const buckets = [0, 0, 0, 0];
  for (const [n, count] of entries) buckets[Math.min(4, Number(n))-1] += count;
  return buckets.map((count, i) => count ? `${i === 3 ? '4 轮及以上' : (i+1)+' 轮'} ${count} 步` : '').filter(Boolean).join(' · ');
}

function cgSummary(stage, stats) {
  const count = stats?.cg_iterations;
  if (!Number.isSafeInteger(count) || count < 0) return '';
  const residual = stats.cg_max_residual_W;
  return `${stage} CG 累计 ${count} 次` + (Number.isFinite(residual) && count > 0
    ? `，最大残差 ${fmtResidualW(residual)}` : '');
}

function adaptiveDetails(el, transient) {
  const route = adaptiveRoute(el, transient);
  if (el.adaptive_mesh?.solver === 'direct') return [route];
  const retry = transient?.auto_time_step?.rejected > 0;
  return [route, cgSummary(transient ? '稳态参考' : '稳态', el),
    cgSummary(retry ? '瞬态主步（含拒步重试）' : '瞬态主步', transient)].filter(Boolean);
}

export function adaptiveResultSolver(el, transient = null) {
  return adaptiveDetails(el, transient).join(' · ');
}

export function directBudgetLabel(prog) {
  if (prog?.thermal_mesh !== 'quadtree' || !Number.isFinite(prog.direct_est_mb)) return '';
  // The desktop converts bytes to MiB before publishing these fields.
  return `直接法估算 ${prog.direct_est_mb.toFixed(1)} MiB`
    + (Number.isFinite(prog.direct_budget_mb) ? ` / 预算 ${prog.direct_budget_mb.toFixed(1)} MiB` : '');
}

export function progressCgLabel(prog) {
  if (prog?.thermal_mesh !== 'quadtree' || typeof prog.adaptive_solver !== 'string' || !prog.adaptive_solver.startsWith('cg')
      || !Number.isSafeInteger(prog.cg_iterations)) return '';
  // FrozenFactor counters restart when the solver changes the time-step factor.
  const scope = prog.status ? '末次记录的求解器实例' : '当前求解器实例';
  return `${scope} CG ${prog.cg_iterations} 次` + (Number.isFinite(prog.cg_residual_W)
    ? ` · 最近残差 ${fmtResidualW(prog.cg_residual_W)}` : '');
}

// Snapshot text from this job's accepted result only. The last IPC event
// reports one factor, not cumulative work across a pulse or a local window.
export function completedSolverReport(result, action) {
  const p3 = result?.independent_thermal;
  if (p3?.active) return {backend: `P3 实验 · CPU 分块 CG · ${p3.backend.join('/')}`, detail: [
    `独立分层 ${p3.pitch_mm} mm，各层顶点数 ${p3.layer_vertices.join(' / ')}，云图逐层插值`,
    `最大残差 ${p3.max_residual.toExponential(2)}，瞬态能量误差 ${p3.peak_energy_error_J.toExponential(2)} J`]};
  const el = result?.electrical;
  const mixed = mixedRoute(result) || mixedRoute(el);
  if (mixed) {
    const mesh = mixedRoute(result) ? result.mixed_mesh : el.mixed_mesh;
    const detail = [];
    if (Number.isSafeInteger(mesh.thermal_xy_tri) && Number.isSafeInteger(mesh.thermal_xy_quad)) {
      const slots = mesh.geometry?.plated_slots;
      detail.push(`整板三角形 ${mesh.thermal_xy_tri} 个，四边形 ${mesh.thermal_xy_quad} 个`
        + (Number.isSafeInteger(slots) && slots > 0 ? `，金属化槽壁 ${slots} 个` : ''));
    }
    if (Number.isSafeInteger(mesh.electric_tri) && Number.isSafeInteger(mesh.electric_quad)) {
      detail.push(`电网格三角形 ${mesh.electric_tri} 个，四边形 ${mesh.electric_quad} 个`);
    }
    for (const [label, run] of [['热网格', mesh.backend.thermal], ['电网络', mesh.backend.electric]]) {
      if (!Number.isSafeInteger(run?.calls) || run.calls <= 0) continue;
      if (run.direct_budget_reason) {
        detail.push(`${label} · ${run.direct_budget_reason}`
          + (Number.isFinite(run.pardiso_peak_bytes)
            ? `。Pardiso 符号分析预计分解峰值 ${(run.pardiso_peak_bytes / 1e9).toFixed(3)} GB（不含进程和其他工作区）`
            : ''));
      }
      const team = run.amgcl;
      const threads = team?.team_source === 'preconditioner' && team.team_samples > 0 && team.min_observed_threads > 0
        ? `，AMGCL 实测最少 ${team.min_observed_threads} 线程（${team.team_samples} 次采样）` : '';
      detail.push(`${label}线性求解共 ${run.calls} 次` + (run.iterations > 0 ? `，CG 累计 ${run.iterations} 次` : '')
        + (['superlu','pardiso'].includes(run.actual) && Number.isSafeInteger(run.factors)
          && Number.isSafeInteger(run.reuses) && run.factors + run.reuses === run.calls
          && Object.keys(run.calls_by_backend || {}).length <= 1
          ? `，分解 ${run.factors} 次、复用 ${run.reuses} 次` : '')
        + (run.warm_starts > 0 ? `，热启动 ${run.warm_starts} 次` : '') + threads);
      if (run === mesh.backend.thermal && [run.frozen_reuses, run.frozen_corrections, run.frozen_rejections]
          .every(n => Number.isSafeInteger(n) && n >= 0) && (run.frozen_reuses || run.frozen_rejections)) {
        detail.push(`温变铜热导 · 冻结分解复用 ${run.frozen_reuses} 次，残差修正 ${run.frozen_corrections} 次，放弃复用 ${run.frozen_rejections} 次`);
      }
    }
    return { backend: `整板混合网格 · ${mixed}`, detail };
  }
  const mesh = smartMeshDiagnostics(result, action);
  if (el?.thermal_mesh !== 'quadtree') {
    if (!mesh.backend && !mesh.detail.length) return null;
    return { backend: [mesh.route, mesh.backend || '未记录求解器'].filter(Boolean).join(' · '), detail: mesh.detail };
  }
  const transient = result.nonlinear_log?.transient;
  const device = actualTransientBackend(el, transient);
  const detail = device.startsWith('GPU · ') ? [] : adaptiveDetails(el, transient);
  if (!device && !detail.length && !mesh.detail.length) return null;
  const trials = el.performance?.trials;
  const trial = trials?.length === 1 ? trials[0] : null;
  if (trial && Number.isFinite(trial.load_s)) {
    detail.push(`整板焦耳热计算 ${trial.load_s.toFixed(2)} s`
      + (Number.isSafeInteger(trial.load_calls) ? `（${trial.load_calls} 次调用，已计入求解时间）` : ''));
  }
  if (Number.isFinite(transient?.cpu_linear_s)) detail.push(`瞬态主步 CPU 线性求解 ${transient.cpu_linear_s.toFixed(2)} s`);
  detail.push(...mesh.detail);
  return { backend: `四叉树 · ${device || 'CPU'}`, detail };
}

export function actualAmgSmoother(runs) {
  const active = runs.filter(run => run.calls > 0);
  const built = active.some(run => run.chebyshev_setups > 0);
  const fallback = active.some(run => run.chebyshev_fallback);
  if (fallback) return built ? '二阶切比雪夫，部分建层回退默认平滑器' : '已回退默认平滑器';
  return built ? '二阶切比雪夫' : '';
}

function acceptedBlockCalls(run) {
  return [1, 3].includes(run.block_border) && !run.schur_border && Number.isInteger(run.block_calls)
    && run.block_calls > 0 && run.block_calls <= run.calls ? run.block_calls : 0;
}

function preSteadyDiagonalCalls(run) {
  const count = run?.pre_steady_diagonal_calls;
  return Number.isSafeInteger(count) && count > 0 ? count : 0;
}

export function actualAmgRoute(runs) {
  // A coupled pulse shares its native counters with the steady reference.
  // Per-method minima from the whole run cannot establish the main-step team.
  const run = runs.length === 1 ? runs[0] : null;
  const preCalls = preSteadyDiagonalCalls(run);
  if (!Number.isInteger(run?.steady_calls) || run.steady_calls < 0 || run.steady_calls > run.calls
      || !(run.calls || run.short_calls || run.diagonal_calls || preCalls)) return describeNativeRuns(runs);

  const sampled = run.main_team_samples > 0;
  // After a fixed enclosure switches methods, only calls is cumulative:
  // schur_calls belongs to the reference and block_calls to the pulse.
  const mainCalls = run.calls - run.steady_calls;
  const split = run.fixed_block === true || run.steady_schur_border != null;
  const fixedBlock = run.fixed_block === true && [1, 3].includes(run.block_border)
    && run.steady_schur_border === run.block_border && run.schur_border == null
    && (run.schur_calls ?? 0) === run.steady_calls && Number.isSafeInteger(run.block_calls)
    && run.block_calls >= 0 && run.block_calls <= mainCalls;
  // An inconsistent split in an archived result cannot establish either method.
  const blocks = split && !fixedBlock ? 0 : acceptedBlockCalls(run);
  const main = {
    ...run,
    calls: mainCalls,
    schur_calls: split ? 0 : Math.max(0, (run.schur_calls || 0) - run.steady_calls),
    block_calls: fixedBlock ? blocks : Math.max(0, blocks - run.steady_calls),
    team_samples: run.main_team_samples,
    min_observed_threads: sampled && run.main_min_observed_threads,
    actual_threads: undefined,
    amg_threads: sampled && run.main_amg_threads,
    diagonal_threads: sampled && run.main_diagonal_threads,
    short_threads: sampled && run.main_short_threads,
  };
  const sampleLabel = (count, minimum) => {
    if (!Number.isInteger(count)) return '未报告线程采样';
    if (count === 0) return '未测到线程样本';
    const valid = Number.isInteger(minimum) && minimum > 0;
    const request = valid && Number.isInteger(run.threads) && minimum < run.threads ? `，请求 ${run.threads} 线程` : '';
    return `线程采样 ${count} 次${request}` + (valid ? `，最低 ${minimum} 线程` : '');
  };
  const steadyMethod = fixedBlock ? ' Schur 补' : blocks >= run.steady_calls ? ' 分块预条件 PCG' : '';
  const steadyTeam = sampleLabel(run.steady_team_samples, run.steady_min_observed_threads);
  const amg = run.steady_calls > 0 ? `AMGCL${steadyMethod} ${run.steady_calls} 次` : '';
  let steady = amg ? `稳态参考 ${amg}（${steadyTeam}）` : '';
  if (preCalls) {
    // The phase totals include both methods after a memory recovery.
    // An exact initial guess counts as a solve without a thread sample.
    const samples = run.pre_steady_diagonal_samples;
    const count = Number.isInteger(samples) && samples >= 0 && samples <= preCalls ? samples : undefined;
    const minimum = run.pre_steady_diagonal_threads;
    const team = sampleLabel(count, minimum <= 64 ? minimum : undefined);
    const prefix = amg ? `稳态参考（${steadyTeam}） · ${amg} · ` : '稳态参考 ';
    steady = `${prefix}低内存 Jacobi PCG ${preCalls} 次（${team}）`;
  }
  return [steady, `主瞬态（${sampleLabel(main.team_samples, main.min_observed_threads)}）`,
    describeNativeRuns([main])].filter(Boolean).join(' · ');
}

// Older archives may include DLL paths in their errors. Display only known
// classifications and validated counts, never raw exception text.
function nativeFallbackReason(run) {
  const code = run.fallback_code;
  const raw = typeof run.fallback === 'string' ? run.fallback : '';
  if (code === 'thread_limit_changed') {
    const {requested, available, reason} = run.thread_limit || {};
    const changed = Number.isInteger(requested) && Number.isInteger(available)
      && requested <= 64 && requested > available && available >= 1;
    const limit = cpuLimitLabel(reason);
    return (changed ? `请求 ${requested} 线程，当前上限 ${available} 线程` : '线程上限已变化')
      + (limit ? '，' + limit : '') + '。检查线程限制后可重新计算';
  }
  if (raw === 'cpu_thread_limit') {
    const limit = cpuLimitLabel(run.cpu?.reason);
    return (run.large_board ? '可用原生线程不足 2 个' : '可用线程不足 4 个') + (limit ? '，' + limit : '');
  }
  const known = {
    true_residual: '当前矩阵的真实残差未通过校验，已重算当前步',
    convergence: '达到迭代上限或出现非有限数值，已重算当前步',
    hierarchy: '多重网格建层失败',
    operator_changed: '热矩阵结构或固定系数发生变化',
    solution_rejected: '求解结果未通过迭代次数或残差校验，已重算当前步',
    handle_busy: '原生求解器正在使用中',
    native_library: '原生库或其依赖不可用，请检查完整版和 VC++ 运行库',
    memory_budget: '内存预算不足',
    allocation: '内存分配失败',
    schur_residual: '全矩阵残差或热平衡未通过校验',
    schur_size: '边界或矩阵规模不适用',
    schur_variable_operator: '未满足外壳分块求解条件，Schur 补要求固定热边界和铜热导率',
    steady_border: '稳态附加边界节点',
    steady_variable_operator: '稳态热矩阵随温度变化',
    steady_size: '超出大板多核矩阵范围',
    large_operator_size: '超出大板多核矩阵范围',
  };
  if (typeof code === 'string' && Object.hasOwn(known, code)) return known[code];
  if (Object.hasOwn(known, raw)) return known[raw];
  if (raw === 'AMGCL solve rejected (-6)') return known.true_residual;
  if (raw === 'AMGCL solve rejected (-2)') return known.convergence;
  if (raw === 'AMGCL hierarchy rejected') return known.hierarchy;
  if (raw === 'enclosure block or operator size unsupported') return '热矩阵规模或外壳节点数不适用';
  if (raw.startsWith('AMGCL solution rejected')) return known.solution_rejected;
  if (/budget/i.test(raw)) return known.memory_budget;
  if (/residual or balance/i.test(raw)) return known.schur_residual;
  if (/operator size/i.test(raw)) return known.schur_size;
  if (code === 'native_error') return '原生求解器运行异常';
  return '';
}

function describeNativeRuns(runs) {
  const accelerated = runs.find(run => run.calls > 0);
  const diagonal = runs.find(run => run.diagonal_calls > 0);
  // During a successful diagonal solve, fallback still describes AMGCL.
  const failed = runs.find(run => run.fallback && !(run.diagonal_active === true && run.diagonal_calls > 0));
  const parts = [];
  if (accelerated) {
    const calls = runs.reduce((sum, run) => sum + (run.calls || 0), 0);
    const schur = runs.reduce((sum, run) => sum + (run.schur_calls || 0), 0);
    const blocks = runs.reduce((sum, run) => sum + acceptedBlockCalls(run), 0);
    const threads = accelerated.amg_threads ?? (accelerated.team_source ? undefined : accelerated.actual_threads);
    const method = blocks === calls ? '分块预条件 PCG ' : schur === calls ? 'Schur 补 ' : '';
    parts.push(`AMGCL ${reportedThreads(threads)}`, `${method}${calls} 次`);
    const copper = runs.find(run => run.variable_copper === true && run.calls > 0);
    if (copper) parts.push((copper.team_source ? copper.amg_threads : copper.actual_threads) > 1 ? '温变铜多核' : '温变铜');
    if (schur > 0 && schur < calls) parts.push(`其中 Schur 补 ${schur} 次`);
    if (blocks > 0 && blocks < calls) parts.push(`其中分块预条件 PCG ${blocks} 次`);
    parts.push(actualAmgSmoother(runs));
  }
  if (diagonal) {
    const calls = runs.reduce((sum, run) => sum + (run.diagonal_calls || 0), 0);
    const hierarchy = runs.some(run => run.diagonal_calls > 0 && (run.fallback_code === 'hierarchy'
      || run.fallback === 'AMGCL hierarchy rejected' || run.hierarchy_retries > 0));
    parts.push(`${hierarchy ? '' : '低内存 '}Jacobi PCG（${reportedThreads(diagonal.diagonal_threads)}） ${calls} 次`);
    if (hierarchy) parts.push('AMGCL 建层失败');
  }
  const short = runs.find(run => run.short_calls > 0);
  if (short) {
    const calls = runs.reduce((count, r) => count + (r.short_calls || 0), 0);
    parts.push(`短步 Jacobi PCG（${reportedThreads(short.short_threads)}）${calls} 次`);
  }
  const limited = runs.find(run => run.steady_calls == null && run.team_samples && run.min_observed_threads < run.threads);
  if (limited) parts.push(`请求 ${limited.threads} 线程，实际最低 ${limited.min_observed_threads} 线程`);
  const reused = runs.reduce((count, r) => count + (r.reused_time_steps || 0), 0);
  if (reused) parts.push(`变步长复用 ${reused} 次`);
  const pauses = runs.reduce((n, run) => n + (run.memory_pauses || 0), 0);
  const resumed = runs.reduce((n, run) => n + (run.memory_resumes || 0), 0);
  if (pauses) parts.push(diagonal
    ? `AMGCL 因内存不足暂停 ${pauses} 次，恢复 ${resumed} 次`
    : `内存紧张降级 ${pauses} 次，恢复多核 ${resumed} 次`);
  if (failed) {
    const method = [1, 3].includes(failed.block_border) ? '分块预条件 PCG '
      : failed.variable_copper === true ? '温变铜多核' : failed.schur_border > 0 ? 'Schur 补' : 'AMGCL ';
    const why = nativeFallbackReason(failed);
    const next = failed.gpu_recovery ? '切换到 GPU' : '回退常规 CPU';
    parts.push(`${accelerated || diagonal ? '部分计算' : method}${next}${why ? '（' + why + '）' : ''}`);
  }
  return parts.filter(Boolean).join(' · ');
}

function describeProbeTeams(runs) {
  // A cached event factor has its own counters. Never infer its team from
  // the main time step, the requested thread count, or the steady reference.
  const probes = runs.filter(run => Number.isSafeInteger(run.cpu_probe_native_calls)
    && run.cpu_probe_native_calls > 0);
  const calls = probes.reduce((n, run) => n + run.cpu_probe_native_calls, 0);
  const measured = probes.filter(run => Number.isInteger(run.cpu_probe_team_samples)
    && run.cpu_probe_team_samples > 0 && run.cpu_probe_team_samples <= run.cpu_probe_native_calls
    && Number.isInteger(run.cpu_probe_min_threads) && run.cpu_probe_min_threads >= 1
    && run.cpu_probe_min_threads <= 64);
  const samples = measured.reduce((n, run) => n + run.cpu_probe_team_samples, 0);
  const parts = [];
  if (calls) {
    const label = samples
      ? `采样 ${samples} 次，最低 ${Math.min(...measured.map(r => r.cpu_probe_min_threads))} 线程`
      : '未记录线程数';
    parts.push(`越限探测原生求解 ${calls} 次（${label}）`);
  }
  const failure = runs.find(run => run.cpu_probe_fallback)?.cpu_probe_fallback;
  if (failure) {
    const why = failure === 'budget' ? '内存预算不足' : nativeFallbackReason({ fallback_code: failure });
    parts.push(`越限探测触发 CPU 回退${why ? '（' + why + '）' : ''}`);
  } else if (runs.some(r => r.probe_cache_limited === true)) {
    parts.push('内存预算限制越限探测缓存');
  }
  return parts;
}

export function actualTransientBackend(electrical, transient = null) {
  const runs = trialMetrics(electrical, transient, 'acceleration');
  const gpu = runs.filter(run => run.gpu_calls > 0);
  const cpu = runs.some(run => run.cpu_calls > 0);
  if (!gpu.length && !cpu) return '';
  const solvers = [...new Set(gpu.map(run => run.gpu_solver === 'amgx' ? 'NVIDIA AMGX FP64' : 'cuDSS'))].join('、');
  const devices = [...new Set(gpu.filter(r => r.device_name)
    .map(r => Number.isInteger(r.device_index) ? `${r.device_name} [CUDA ${r.device_index}]` : r.device_name))];
  const backend = gpu.length ? (cpu ? `GPU（${solvers}）+ CPU` : `GPU · ${solvers}`)
    + (devices.length ? ' · ' + devices.join('、') : '') : 'CPU';
  const extended = gpu.filter(r => r.experimental_extended);
  const parts = [backend, ...describeProbeTeams(runs)];
  if (extended.length) {
    const refactors = extended.filter(r => r.gpu_solver !== 'amgx').reduce((count, r) => count + (r.main?.refactors || 0), 0);
    const resetups = extended.filter(r => r.gpu_solver === 'amgx').reduce((count, r) => count + (r.main?.resetups || 0), 0);
    parts.push(extended.some(r => r.variable_copper) ? '四叉树扩展（分层温变铜）' : '四叉树扩展');
    if (refactors) parts.push(`数值重分解 ${refactors} 次`);
    if (resetups) parts.push(`AMGX 层级复用 ${resetups} 次`);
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


