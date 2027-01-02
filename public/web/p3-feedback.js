// Desktop P3 shares the ordinary electrical editor, never its solve route.
import { buildElectricalPayload } from './electrical-utils.js';

export function p3HasPowerLaw(project) {
  return project.nonlinear?.enabled && Object.values(project.nonlinear.powerModels ?? {})
    .some(model => model && model.enabled !== false);
}

export function p3DcRequest(p) {
  if (p.independent_dc !== true) return null;
  if (!p.nonlinear?.enabled) throw Error('P3 恒流铜损需启用电热非线性耦合，或取消叠加。');
  if (p.runMode === 'multistage') throw Error('P3 多段功耗暂不支持叠加恒流铜损，请取消叠加。');
  const el = p.electrical;
  if (!el || el.enabled || el.additional_networks?.length || el.current_profile?.length ||
      el.rects?.length || el.via_arrays?.length)
    throw Error('P3 限单个 Gerber 恒流网络，请清空额外网络、电流表和手绘铜，返回热分析。');
  if (!p.sources?.length && !p.probes?.length)
    throw Error('P3 只有铜损时请添加至少一个测点。');
  const { ports, current_A, alpha_per_K, rho_ohm_m, reference_C, pixel_mm, cell_mm, return_mode, name } =
    buildElectricalPayload(p, 'dc');
  return {ports, current_A, alpha_per_K, rho_ohm_m, reference_C, pixel_mm, cell_mm, return_mode, name};
}

export function p3FeedbackFrame(feedback, index) {
  if (!feedback) return null;
  const frame = feedback.frames?.[index];
  const values = frame?.source_W;
  if (!Number.isFinite(frame?.total_W) || frame.total_W < 0 || !Array.isArray(feedback.names)
      || !Array.isArray(values) || values.length !== feedback.names.length ||
      !values.every(w => Number.isFinite(w) && w >= 0)) return {label:'无功率帧', total:null};
  return {label: index === 0 ? '稳态功率' : '本步功率', step:index > 0, frame, values, total:frame.total_W};
}

export function p3FeedbackLines(snapshot, index) {
  const stats = snapshot.data?.independent_thermal;
  const feedback = stats?.feedback;
  const info = p3FeedbackFrame(feedback,index);
  if (!info) return [];
  if (!info.frame) return ['缺少当前帧的有效温度反馈数据。'];
  const f = info.frame;
  const inputs = snapshot.snapshotInputs;
  const fmt = n => Number.isFinite(n) ? Number(n.toPrecision(5)) : '—';
  const dc = inputs?.independent_thermal?.dc;
  const rows = [
    `${info.label} ${fmt(f.total_W)} W · Picard ${fmt(f.iterations)} 轮 · ΔT ${fmt(f.max_dT_K)} K · ΔP ${fmt(f.rel_dP_pct)}%`,
    `热方程残差 ${fmt(f.residual_W)} W · 热平衡差 ${fmt(f.balance_W)} W`,
  ];
  if (f.accepted_accelerations > 0) rows.push(`接受加速迭代 ${f.accepted_accelerations} 次`);
  if (dc) {
    rows.push(`${dc.name} · 恒流 ${fmt(dc.current_A)} A · 压降 ${fmt(f.drop_mV)} mV · KCL 误差 ${fmt(f.kcl_error_A)} A · 电功率差 ${fmt(f.power_error_W)} W`,
      `铜损 ${fmt(f.joule_W)} W（含孔壁 ${fmt(f.via_W)} W）· 器件功耗须扣除这部分铜损`);
  }
  const nl = inputs?.nonlinear;
  if (nl?.copperK?.enabled) rows.push('铜箔 k(T) · ' +
    (nl.copperK.level === 2 ? '逐单元' : '层均值') + ' · 孔壁与介质导热率固定');
  if (nl?.radiation?.enabled) rows.push('板面对' + (inputs.environment?.mode === 'bare' ? '环境' : '壳内壁') + '辐射');
  if (stats.schedule)
    rows.push('时序表给出各器件参考温度下的绝对功率。稳态先取各源的时间均值再求温度反馈，瞬态按步末温度更新。');
  feedback.names.forEach((name,j) => {
    const model = nl?.powerModels?.[name];
    const hasLaw = model && model.enabled !== false;
    const junction = hasLaw && model.tempNode !== 'Pad' && Object.hasOwn(inputs?.packages ?? {},name);
    const node = junction ? '结温' : '焊盘';
    rows.push(`${name} · ${fmt(f.source_W[j])} W` + (hasLaw
      ? ` · ${node}反馈 ${fmt(f.temperatures_C?.[j])} °C`
      : (stats.schedule ? ' · 给定时序' : ' · 恒定功率')));
  });
  return rows;
}
