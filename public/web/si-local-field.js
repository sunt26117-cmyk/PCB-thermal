const cases = [['grounded','其余邻网接交流地'], ['floating','其余邻网浮空']];

// Magnitudes for one ideal voltage ramp, starting at equilibrium. The
// reduced Maxwell diagonal already includes Cm. Only add external loads.
export function receiverSensitivity(value, slew, swing, resistance, cin, cf) {
  const cm = value?.cm_pF, cvv = value?.victim_pF;
  if (![cm, cvv, slew, swing, resistance, cin, cf].every(Number.isFinite) ||
      cm <= 0 || cvv < cm || slew <= 0 || slew > 1e6 || swing <= 0 || swing > 1e5 ||
      resistance < .0001 || resistance > 1e9 || cin < 0 || cin > 1e7 || cf < 0 || cf > 1e7) return null;
  const ramp_ns = swing / slew;
  const response = extra => {
    const tau_ns = .001 * resistance * (cvv + cin + extra);
    const peak_mV = resistance * cm * slew * -Math.expm1(-ramp_ns / tau_ns);
    return { tau_ns, peak_mV };
  };
  const before = response(0), after = response(cf);
  if (![ramp_ns, before.tau_ns, before.peak_mV, after.tau_ns, after.peak_mV]
    .every(n => Number.isFinite(n) && n > 0)) return null;
  return { ramp_ns, before, after };
}

function receiverPanel(out, data, inputs) {
  const panel = document.createElement('details');
  panel.className = 'si-chain';
  panel.innerHTML = '<summary>可选 · 一阶接收支路对比</summary>' +
    '<p class="si-help">从稳态开始施加一次理想电压斜坡。R 为受扰端对交流地的等效电阻。外部 Cin 不含本段铜的自容 Cvv，新增 Cf 与 Cin 并联。</p>' +
    '<div class="si-fields">' +
    '<label class="si-field"><span>跳变幅值 |ΔV|（V）</span><input type="number" step="any" min="0" max="100000" required></label>' +
    '<label class="si-field"><span>等效 R（Ω）</span><input type="number" step="any" min=".0001" max="1e9" required></label>' +
    '<label class="si-field"><span>外部 Cin（pF）</span><input type="number" step="any" min="0" max="1e7" required></label>' +
    '<label class="si-field"><span>新增 Cf（pF）</span><input type="number" step="any" min="0" max="1e7" required></label></div>' +
    '<button type="button" class="si-button">对比并联前后</button><div role="status"></div>' +
    '<p class="si-help">仅给本段电容注入的扰动峰值幅度。忽略三维端部、共地、互感、钳位与重复跳变。请另核对整网、正常信号建立时间和采样门限。</p>';
  out.append(panel);
  const fields = [...panel.querySelectorAll('input')];
  fields.forEach((field, i) => { field.value = inputs.receiver?.[i] ?? ''; });
  const results = panel.querySelector('[role="status"]');
  panel.oninput = () => {
    inputs.receiver = fields.map(field => field.value);
    results.replaceChildren();
  };
  panel.querySelector('button').onclick = () => {
    results.replaceChildren();
    if (!fields.every(field => field.reportValidity())) return;
    const args = fields.map(field => field.valueAsNumber);
    const rows = cases.map(([key]) => receiverSensitivity(data.cases[key], data.slew_V_ns, ...args));
    if (rows.some(row => !row)) {
      results.textContent = '请核对正的跳变幅值和斜率、等效电阻及电容。';
      return;
    }
    const fmt = n => n.toPrecision(4);
    results.textContent = '斜坡时长 ' + fmt(rows[0].ramp_ns) + ' ns，按并联前 → 并联后列出。';
    rows.forEach(({ before, after }, i) => {
      const line = document.createElement('p');
      line.textContent = cases[i][1] + '　峰值 ' + fmt(before.peak_mV) + ' → ' + fmt(after.peak_mV) +
        ' mV，τ ' + fmt(before.tau_ns) + ' → ' + fmt(after.tau_ns) + ' ns';
      results.append(line);
    });
  };
}

export function renderLocalField(detail, segment, extraction, cfg, index, getProject, controls) {
  if (!segment.restricted || !extraction.reference) return;
  const box = document.createElement('details');
  box.className = 'si-section-options';
  box.innerHTML = '<summary>复杂铜区 · 局部电场筛查</summary>' +
    '<p class="si-help">按本段实际铜边、邻网及孔壁切片。以指定参考网为交流地。仅估算局部电容注入，不能判断整网是否安全。</p>' +
    '<div class="si-fields"><label class="si-field"><span>板内统一 Dk 假设</span><input type="number" min="1" max="30" step="any" placeholder="按材料填写"></label>' +
    '<label class="si-field"><span>边沿幅值 |dV/dt|（V/ns）</span><input type="number" min="0" max="1e6" step="any" placeholder="可选，用于接收对比"></label></div>' +
    '<p class="si-help"></p><button type="button" class="si-button">计算此段电场</button><div aria-live="polite"></div>';
  detail.append(box);
  const [dk, slew] = box.querySelectorAll('input');
  const inputs = controls.inputs ?? {};
  dk.value = inputs.er ?? '';
  slew.value = inputs.slew ?? '';
  const out = box.lastElementChild;
  const p = getProject();
  box.querySelectorAll('p')[1].textContent = '当前介厚（mm） ' + (p?.gaps?.join(' / ') || '未填写') +
    '　铜厚（μm） ' + (p?.cu?.join(' / ') || '未填写') + '。请核对生产叠层。';
  let revision = 0;
  for (const input of [dk, slew]) input.oninput = () => {
    inputs.er = dk.value;
    inputs.slew = slew.value;
    revision++;
    controls.invalidate();
    out.replaceChildren();
  };
  function line(value) {
    const row = document.createElement('p');
    row.textContent = value;
    out.append(row);
  }
  box.querySelector('button').onclick = () => {
    out.replaceChildren();
    if (!Number.isFinite(dk.valueAsNumber) || !dk.checkValidity()) {
      line('请先填写相对介电常数 Dk（1 至 30）。');
      return;
    }
    if (!slew.checkValidity()) { line('请核对边沿幅值。'); return; }
    const ticket = ++revision;
    const input = {action:'field', aggressor:cfg.aggressor, victim:cfg.victim,
      reference:extraction.reference, distance_mm:extraction.distance_mm,
      section_index:index, er:dk.valueAsNumber, edge_mm:segment.a_edge_mm,
      slew_V_ns:slew.value === '' ? null : slew.valueAsNumber};
    controls.run(input, data => {
      if (!box.isConnected || ticket !== revision || data.action !== 'field' ||
          data.section_index !== index || data.slew_V_ns !== input.slew_V_ns ||
          data.aggressor !== input.aggressor || data.victim !== input.victim ||
          data.reference !== input.reference || data.er !== input.er || data.scope !== 'electrostatic_segment_only') return;
      out.replaceChildren();
      if (data.status === 'sensitivity') {
        line('局部互容 · 两种邻网假设，Dk = ' + data.er);
        for (const [k, name] of cases) {
          const value = data.cases[k];
          line(name + '　Cm ' + value.cm_pF.toPrecision(4) + ' pF，Cvv ' +
            value.victim_pF.toPrecision(4) + ' pF' +
            (value.injection_mA == null ? '' : '　注入约 ' + value.injection_mA.toPrecision(3) + ' mA'));
        }
        line('截面网格、沿线切片和窗口各自末两档，Cm 与 Cvv 最大相对变化 ' +
          (100 * data.worst_change).toFixed(2) + '%。这是数值敏感性，未包括三维端部误差。');
        if (data.slew_V_ns > 0) receiverPanel(out, data, inputs);
        else line('如需一阶接收支路对比，请填写正的边沿幅值并重新计算。');
      }
      for (const msg of data.warnings || []) line(msg);
    });
  };
}
