// Desktop P3 shares the ordinary electrical editor, never its solve route.
import { buildElectricalPayload } from './electrical-utils.js';
import { readCurrentDrive, checkCurrentSteps } from './p3-current.js';

export function p3HasPowerLaw(project) {
  return project.nonlinear?.enabled && Object.values(project.nonlinear.powerModels ?? {})
    .some(model => model && model.enabled !== false);
}

export function p3DcRequest(p) {
  if (p.independent_dc !== true) return null;
  if (!p.nonlinear?.enabled) throw Error('P3 铜损需启用电热非线性耦合，或取消叠加。');
  const el = p.electrical;
  if (!el || el.enabled || el.rects?.length || el.via_arrays?.length)
    throw Error('P3 仅支持 Gerber 铜网，请清空手绘铜与过孔阵列，返回热分析。');
  const nets = [el, ...(el.additional_networks ?? [])];
  const varying = nets.some(n => n.p3_current !== undefined);
  if (!varying && p.runMode === 'multistage') throw Error('P3 多段功耗叠加铜损需至少一路 I(t)。');
  if (nets.some(n => n.current_profile?.length)) throw Error('请清空旧电流表，在 P3 各网络旁导入有符号 I(t)。');
  if (!p.sources?.length && !p.probes?.length)
    throw Error('P3 只有铜损时请添加至少一个测点。');
  const dc = buildElectricalPayload(p, 'p3');
  const {alpha_per_K, rho_ohm_m, reference_C, pixel_mm, cell_mm} = dc;
  const [first,...extra] = [dc, ...(dc.additional_networks ?? [])].map(({name,ports,current_A,return_mode},i) => {
    const mode = nets[i].p3_direction;
    if (ports.length > 64) throw Error(`${name} · P3 每路最多 63 个出口。`);
    if (nets[i].p3_current) {
      if (!['split','shared'].includes(nets[i].return_mode))
        throw Error(name+' · I(t) 请选等电位回流或固定份额。');
      const waveform = readCurrentDrive(p,{name,ports,return_mode},nets[i].p3_current);
      return {name,ports,return_mode,waveform};
    }
    return {name,ports,return_mode,current_A:mode === 'off' ? 0 : mode === 'reverse' ? -current_A : current_A};
  });
  if (varying) checkCurrentSteps(p,[first,...extra].map(n=>n.waveform).filter(Boolean));
  else if (![first,...extra].some(n => n.current_A)) throw Error('P3 至少需要一路非零恒流。');
  return {...first, alpha_per_K, rho_ohm_m, reference_C, pixel_mm, cell_mm,
    ...(extra.length && {additional_networks:extra})};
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
  if (dc && Array.isArray(f.networks)) {
    const nets = [dc,...(dc.additional_networks ?? [])];
    if (nets.length !== f.networks.length || f.networks.some((n,i) => {
      const net = nets[i];
      return !n || n.name !== net?.name || !Array.isArray(net.ports) ||
        (net.current_A != null && n.current_A !== net.current_A) ||
        (!!net.waveform !== !!n.waveform) ||
        (net.waveform && !(Number.isFinite(n.current_A) && Number.isFinite(n.rms_A) && n.rms_A >= 0 &&
          Array.isArray(n.port_rms_A) && n.port_rms_A.every(v => v >= 0) && Number.isFinite(n.joule_W))) ||
        [n.port_A,n.port_V,...(net.waveform ? [n.port_rms_A] : [])].some(a => !Array.isArray(a) || a.length !== net.ports.length ||
          !a.every(Number.isFinite));
    })) return [...rows,'本帧网络与端口记录不完整或与求解输入不符，无法显示分网读数。'];
    const clock = stats.current_schedule;
    if (nets.some(net=>net.waveform)) rows.push(
      index ? `步末 ${f.t_s} s · 步长 ${fmt(f.dt_s)} s · 本步区间均值` : '全记录平均损耗稳态参考，瞬态另从环境温度启动。',
      'I(t) 流入为正。电流与压降显示有符号均值，RMS 为有效值。铜损按同步端口电流与电压乘积积分，不能用均值相乘。',
    );
    if (clock) rows.push(`全程 ${clock.duration_s} s · ${clock.steps} 步 · 器件 ${fmt(clock.device_J)} J + 板铜 ${fmt(clock.copper_J)} J = ${fmt(clock.total_J)} J`);
    rows.push(`总铜损 ${fmt(f.joule_W)} W（含孔壁 ${fmt(f.via_W)} W）· 端口功率 ${fmt(f.terminal_W)} W · 支路损耗 ${fmt(f.branch_W)} W`,
      '各网电势独立。电流流入铜为正，压降按本路 IN 减各 OUT 计算。');
    for (const [index,n] of f.networks.entries()) {
      const net = nets[index];
      const energy = clock?.networks?.[index];
      rows.push(net.waveform
        ? `${n.name} · I(t) · IN 均值 ${fmt(n.current_A)} A · RMS ${fmt(n.rms_A)} A · 最大平均压降幅值 ${fmt(n.drop_mV)} mV`
        : `${n.name} · 恒流 ${fmt(n.current_A)} A · 最大压降幅值 ${fmt(n.drop_mV)} mV · ` +
          (n.current_A === 0 ? '已关断' : `等效电阻 ${fmt(n.resistance_ohm * 1e3)} mΩ`),
        `铜损 ${fmt(n.joule_W)} W（含孔壁 ${fmt(n.via_W)} W）· 端口功率 ${fmt(n.terminal_W)} W · 支路损耗 ${fmt(n.branch_W)} W`,
        `KCL 误差 ${fmt(n.kcl_error_A)} A · 电功率差 ${fmt(n.power_error_W)} W` +
          (energy?.name === n.name ? ` · 全程铜损 ${fmt(energy.energy_J)} J` : ''));
      net.ports.forEach((p,i) => {
        const role = i ? 'OUT'+i : 'IN';
        const port = p.name && p.name !== role ? role + ' · ' + p.name : role;
        const location = p.via_index != null ? ' · 孔索引 ' + p.via_index : p.layer ? ' · L' + p.layer : '';
        const endpoints = net.waveform && n.port_start_A && n.port_end_A
          ? ` · 步初→步末左限 ${fmt(n.port_start_A[i])}→${fmt(n.port_end_A[i])} A` : '';
        rows.push(`${port}${location} · ${net.waveform ? '均值 ' : ''}${fmt(n.port_A[i])} A` +
          (net.waveform ? ` · RMS ${fmt(n.port_rms_A[i])} A` + endpoints : '') +
          (i ? ` · 压降 ${fmt((n.port_V[0]-n.port_V[i])*1e3)} mV` : ''));
      });
    }
  } else if (dc && [dc,...(dc.additional_networks ?? [])].some(n=>n.waveform)) {
    rows.push('缺少本帧 I(t) 网络与端口记录。');
  } else if (dc) {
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
