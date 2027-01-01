// Eligibility here controls the desktop form and request only. The solver
// checks the assembled operator and can still return a full-order fallback.
export function thermalRomEligible(project, native) {
  if (!native || project.electrical?.enabled || project.nonlinear?.enabled || project.ecu?.enabled
      || !project.sources?.length || project.sources.length > 24 || (project.probes?.length ?? 0) > 24
      || !['steady', 'pulse'].includes(project.runMode)
      || !['load', 'unit'].includes(project.mode)) return false;

  if (!project.submodel?.enabled) return !project.focus;

  // The whole-board mixed route has its own boundary and excitation limits.
  return project.submodel.smart_mesh === true && project.hybrid_primary !== false
    && project.mode === 'load' && (project.environment?.mode ?? 'bare') === 'bare'
    && !Object.keys(project.packagePaths || {}).length
    && !project.heatsinkBlocks?.some(block => block.dynamic);
}

export function thermalRomRequest(project, native) {
  return project.thermal_rom?.enabled === true && thermalRomEligible(project, native)
    ? { thermal_rom: { enabled: true } } : {};
}

export function thermalRomDiagnostics(rom) {
  if (!rom || typeof rom.active !== 'boolean') return [];
  const electrical = rom.kind === 'coupled' || rom.kind === 'ampacity';
  if (!electrical && !rom.active && !Number.isInteger(rom.operator_nodes)) {
    return ['已回退至全阶求解', rom.reason].filter(Boolean);
  }
  const status = { built: '已新建', hit: '已复用', extended: '已扩展' };
  const cache = { memory: '内存', disk: '磁盘', miss: '未命中' };
  const count = value => Number.isInteger(value) && value >= 0 ? value.toLocaleString() : '—';
  const time = value => Number.isFinite(value) ? Number(value.toPrecision(4)) + ' s' : '—';
  if (electrical) {
    const state = { built: '已用全阶结果训练', hit: '已复用', extended: '已扩展', fallback: '已回退至全阶求解' };
    return [
      state[rom.status] || (rom.active ? '已启用' : '已使用全阶求解'),
      rom.reason,
      ...(rom.kind === 'ampacity' ? [
        rom.verified_bounds === true ? '全阶复核完成 · 下界通过，上界越限' : '尚无全阶复核通过的双侧区间',
        `全阶试算 ${count(rom.full_trials)} 次 · 降阶试算 ${count(rom.reduced_trials)} 次`,
        `降阶预测未通过校验 ${count(rom.rejected)} 次`,
      ] : []),
      `降阶求解 ${count(rom.reduced_solves)} 次 · 全阶求解 ${count(rom.full_solves)} 次`,
      `原系统节点 ${count(rom.operator_nodes)} · 降阶维数 ${count(rom.rank)} · 缓存 ${cache[rom.cache] || '—'}`,
      typeof rom.setup_reused === 'boolean' ? (rom.setup_reused ? '已复用电网络拓扑和规则热网格' : '重新准备电网络拓扑和规则热网格') : '',
      `降阶建模 ${time(rom.build_s)} · 投影与校验 ${time(rom.solve_s)}`,
      rom.kind === 'coupled' && rom.rejected > 0 ? `预测未通过校验 ${count(rom.rejected)} 次，已全阶补算` : '',
      rom.review_overhead_s > 0 ? `以上计数为首次尝试，额外耗时 ${time(rom.review_overhead_s)}` : '',
      (rom.reduced_solves > 0 || (rom.kind === 'ampacity' && rom.rejected > 0)) && Number.isFinite(rom.max_relative_residual)
        ? `最大相对残差 ${Number(rom.max_relative_residual.toPrecision(4))}` : '最大相对残差未评估',
    ].filter(Boolean);
  }
  return [
    rom.active && rom.status !== 'fallback' ? (status[rom.status] || '已启用') : '已回退至全阶求解',
    rom.reason,
    `原系统节点 ${count(rom.operator_nodes)} · 降阶维数 ${count(rom.rank)} · 新增端口 ${count(rom.new_ports)}`,
    `缓存 ${cache[rom.cache] || '—'} · 建模 ${time(rom.build_s)} · 求解 ${time(rom.solve_s)}`,
    rom.active ? '降阶求解计时不含建网与云图输出' : '',
    typeof rom.mesh_reused === 'boolean' ? (rom.mesh_reused ? '复用规则热网格' : '重新准备规则热网格') : '',
    Number.isFinite(rom.validation_error_pct)
      ? `验证样本误差 ${Number(rom.validation_error_pct.toPrecision(4))}%（拉普拉斯域抽检）` : '验证样本误差未评估',
  ].filter(Boolean);
}
