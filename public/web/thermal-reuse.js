// The worker owns the physical keys. This window-only token just limits which
// project's last solve may be considered, even when two boards are identical.
const scopes = new WeakMap();

export function resetThermalScope(project) {
  scopes.delete(project);
}

export function thermalJobRequest(project, payload, native) {
  if (!native) return payload;
  let token = '';
  if (project.submodel?.reuse_cache === false) {
    resetThermalScope(project);
  } else {
    let scope = scopes.get(project);
    if (!scope || scope.files !== project.files) {
      scope = { files: project.files, token: crypto.randomUUID() };
      scopes.set(project, scope);
    }
    token = scope.token;
  }
  // Never annotate the original payload used for snapshots and verification.
  return { ...payload, _thermal_cache_scope: token };
}

function elapsed(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  return seconds < 1 ? `${Number((seconds * 1000).toPrecision(3))} ms` : `${Number(seconds.toPrecision(4))} s`;
}

export function thermalReuseReport(data) {
  const solver = data?.independent_thermal?.active === true ? data.independent_thermal : data?.mixed_mesh;
  const c = solver?.job_cache;
  if (solver?.active !== true || !c || ![c.mesh_reused, c.assembly_reused, c.factor_reused, c.retained]
    .every(v => typeof v === 'boolean')) return null;
  const mixed = solver === data.mixed_mesh;
  const partial = c.factor_reused && c.numeric_builds > 0;
  const summary = [c.mesh_reused ? '网格复用' : '网格重建',
    c.assembly_reused ? '矩阵复用' : mixed ? '热网络矩阵重新组装' : '矩阵重新组装',
    partial ? '分解部分复用' : c.factor_reused ? '分解复用 ≥1 组' : '分解未复用'].join(' · ');
  const times = [['网格', c.geometry_s], ['组装', c.assembly_s],
    ...(Number.isFinite(c.prepare_s) ? [['准备', c.prepare_s]] : []), ['分解', c.factor_s],
    ['求解', c.solve_s], ['合计', c.total_s]].map(([label, seconds]) => `${label} ${elapsed(seconds)}`).join(' · ');
  const board = mixed && typeof c.board_operator_reused === 'boolean'
    ? `板级热离散矩阵${c.board_operator_reused ? '复用' : '重建'}` : '';
  const stages = data.runMode !== 'steady' && typeof c.steady_factor_reused === 'boolean'
    && typeof c.transient_factor_reused === 'boolean' && c.factor_reused
    ? `稳态${c.steady_factor_reused ? '有' : '无'}复用，瞬态${c.transient_factor_reused ? '有' : '无'}复用` : '';
  const detail = [board, stages, c.factor_detail, c.reason].filter(v => typeof v === 'string' && v.trim()).join(' · ');
  const kept = c.retained ? '上次完成时保留了缓存，下次求解需重新校验。' : '上次完成时未留存缓存。';
  return { summary, times, detail, kept };
}
