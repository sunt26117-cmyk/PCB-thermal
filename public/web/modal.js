// Native dialogs retain focus trapping, Escape and return-to-trigger behavior.
// Keep the caption outside the title: several editors rename the h2 on open.
const CAPTIONS = {
  sourcePadDialog: ['按散热路径选择焊盘，调整功率分配', 'M3 3h6v6H3z M15 3h6v6h-6z M3 15h6v6H3z M15 15h6v6h-6z'],
  dlgHeatsink: ['设置接触区域、界面材料与散热边界', 'M3 17h18v4H3z M5 17V4h2v13 M11 17V4h2v13 M17 17V4h2v13'],
  dlgPowerModel: ['设置器件功耗随温度的变化', 'M3 3v18h18 M6 16l5-6 4 3 6-9'],
  dlgCauer: ['配置结节点到 PCB 焊盘的等效热阻与热容', 'M2 6h5l2-3 4 6 2-3h7 M6 6v7 M2 13h8 M2 16h8 M6 16v5'],
  dlgShunt: ['用有效电流和阻值计算器件功耗', 'M2 12h4l2-6 4 12 4-12 2 6h4'],
  dlgGuide: ['常用操作与键盘快捷键', 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14'],
  dlgProfileImport: ['检查各热源的时序功率与总功率曲线', 'M3 3v18h18 M3 16h5V6h7v10h6'],
  ecuDialog: ['导入 STEP，检查板卡与外壳的装配位置', 'M12 2 2 7v10l10 5 10-5V7z M2 7l10 5 10-5 M12 12v10'],
  dlgProjectLibrary: ['管理本机工程、分类与回收站'],
  dlgProjectEdit: ['编辑本机工程信息', 'M4 16 17 3l4 4-13 13-5 1z M14 6l4 4'],
  dlgProjectConfirm: ['请确认以下操作', 'M12 3 2 21h20z M12 9v5 M12 17v.3'],
  si: ['', 'M2 12h5l3-9 4 18 3-9h5'],
};

function movable(dialog, head) {
  let drag;
  function reset() {
    drag = null;
    delete dialog.dataset.moved;
    dialog.style.removeProperty('--dialog-x');
    dialog.style.removeProperty('--dialog-y');
  }
  function position(x, y) {
    const clamp = (v, max) => Math.max(6, Math.min(v, max - 6));
    dialog.style.setProperty('--dialog-x', clamp(x, innerWidth - dialog.offsetWidth) + 'px');
    dialog.style.setProperty('--dialog-y', clamp(y, innerHeight - dialog.offsetHeight) + 'px');
    dialog.dataset.moved = '';
  }
  function fit() {
    if (!dialog.open || !dialog.hasAttribute('data-moved')) return;
    const rect = dialog.getBoundingClientRect();
    position(rect.left, rect.top);
  }
  head.title = '拖动标题栏移动窗口，双击居中';
  head.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0 || event.target.closest('button')) return;
    const rect = dialog.getBoundingClientRect();
    drag = { id: event.pointerId, x: event.clientX - rect.left, y: event.clientY - rect.top };
    head.setPointerCapture(event.pointerId);
  });
  head.addEventListener('pointermove', event => {
    if (event.pointerId === drag?.id) position(event.clientX - drag.x, event.clientY - drag.y);
  });
  head.addEventListener('lostpointercapture', () => { drag = null; });
  head.addEventListener('dblclick', event => { if (!event.target.closest('button')) reset(); });
  dialog.addEventListener('close', reset);
  // Only the six permanent editors are movable. Expanding a section can also
  // change the allowable position without a viewport resize.
  new ResizeObserver(fit).observe(dialog);
  window.addEventListener('resize', fit);
}

export function prepareDialog(dialog) {
  const head = dialog.querySelector('.modal-head, .si-header');
  if (!head || head.querySelector('.modal-caption')) return;
  head.classList.add('modal-head');
  const heading = head.querySelector('h2');
  heading.id ||= dialog.id + 'Title';
  dialog.setAttribute('aria-labelledby', heading.id);
  const [subtitle, path] = CAPTIONS[dialog.id || 'si'] || ['', 'M3 4h18v16H3z M3 9h18'];
  if (heading.parentElement === head) {
    const caption = document.createElement('div');
    const note = document.createElement('p');
    note.textContent = subtitle;
    heading.before(caption);
    caption.append(heading, note);
  }
  heading.parentElement.classList.add('modal-caption');
  const icon = heading.querySelector('svg') || document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  icon.classList.add('modal-icon');
  icon.setAttribute('aria-hidden', 'true');
  if (path) {
    icon.setAttribute('viewBox', '0 0 24 24');
    icon.innerHTML = '<path d="' + path + '"/>';
  }
  head.prepend(icon);
  let close = head.querySelector('.modal-close, #si-close, #plClose');
  if (!close) {
    close = document.createElement('button');
    close.type = 'button';
    close.className = 'modal-close';
    head.append(close);
  }
  close.classList.add('modal-dismiss');
  close.textContent = '×';
  close.title = '关闭 (Esc)';
  close.setAttribute('aria-label', '关闭');
  // SI and the manager own their close handlers (cancellation / dirty state).
  for (const button of dialog.querySelectorAll('.modal-close')) {
    button.addEventListener('click', () => dialog.close('cancel'));
  }
  if (dialog.hasAttribute('data-movable')) movable(dialog, head);
}

// Native method="dialog" distinguishes save, discard and cancel. Reset the
// return value before opening because Escape otherwise keeps the last result.
export function confirmChoice(title, message, label, { leave = false, destructive = true, saveCopy = false } = {}) {
  const box = document.getElementById('dlgProjectConfirm');
  if (box.open || box.onclose) return Promise.resolve('cancel');
  box.querySelector('h2').textContent = title;
  const content = document.getElementById('plConfirmMessage');
  const [subtitle, icon] = CAPTIONS.dlgProjectConfirm;
  box.toggleAttribute('data-save-choice', Boolean(saveCopy));
  box.querySelector('.modal-caption p').textContent = saveCopy ? '选择如何保存当前工况和结果' : subtitle;
  box.querySelector('.modal-icon path').setAttribute('d', saveCopy
    ? 'M4 3h12l5 5v13H3V3h1 M8 3v6h8V3 M7 21v-8h10v8' : icon);
  content.textContent = message;
  if (saveCopy) {
    const name = document.createElement('strong');
    const path = document.createElement('span');
    name.textContent = saveCopy.name;
    path.textContent = saveCopy.location;
    content.prepend(name, path);
  }
  document.getElementById('plDiscard').hidden = !leave;
  document.getElementById('plSaveCopy').hidden = !saveCopy;
  const submit = document.getElementById('plConfirm');
  submit.textContent = label;
  submit.className = 'btn ' + (leave || !destructive ? 'btn-primary' : 'btn-danger');
  box.returnValue = 'cancel';
  return new Promise(resolve => {
    box.onclose = () => {
      box.onclose = null;
      resolve(box.returnValue);
    };
    box.showModal();
  });
}

export async function confirmAction(title, message, label, destructive = true) {
  return await confirmChoice(title, message, label, { destructive }) === 'save';
}

export function selectPowerTab(mode) {
  const dialog = document.getElementById('dlgPowerModel');
  const csv = mode === 'csv';
  for (const tab of dialog.querySelectorAll('[role=tab]')) {
    const selected = tab.id === (csv ? 'pmCsvTab' : 'pmSingleTab');
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    tab.autofocus = selected;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !selected;
    if (selected && dialog.open) tab.focus();
  }
  document.getElementById('btnSaveSinglePm').hidden = csv;
  document.getElementById('btnApplyPowerCsv').hidden = !csv;
  document.getElementById('pmStatus').dataset.state = 'ok';
  document.getElementById('pmStatus').textContent = csv ? '应用后将更新同名热源的功耗模型' : '';
  dialog.querySelector('.modal-content').scrollTop = 0;
}

export function setupDialogs() {
  document.querySelectorAll('dialog.cae-modal').forEach(prepareDialog);
  document.getElementById('dlgProjectConfirm').addEventListener('keydown', event => {
    event.stopPropagation();
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') event.preventDefault();
  });
  const tabs = document.querySelector('#dlgPowerModel [role=tablist]');
  document.getElementById('pmSinglePanel').addEventListener('input', () => {
    document.getElementById('pmStatus').textContent = '';
  });
  for (const tab of tabs.children) {
    tab.onclick = () => selectPowerTab(tab.id === 'pmCsvTab' ? 'csv' : 'single');
    tab.onkeydown = event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      const single = event.key === 'Home' || (event.key !== 'End' && tab.id === 'pmCsvTab');
      selectPowerTab(single ? 'single' : 'csv');
    };
  }
}

export function renderCauerDiagram(stages) {
  const svg = document.getElementById('cauerDiagram');
  const n = stages.length;
  const valid = stages.every(([r]) => Number.isFinite(r) && r > 0);
  const total = valid ? stages.reduce((sum, [r]) => sum + r, 0).toFixed(4) + ' K/W' : '—';
  document.getElementById('cauerDiagramTotal').textContent = n + ' 阶 · ΣRth = ' + total;
  if (svg.dataset.order === String(n)) return;
  svg.dataset.order = n;
  const step = 480 / n;
  let content = '<text x="5" y="30">Tj</text><path d="M22 26H42 M522 26H536"/><text x="541" y="30">PCB Pad</text>';
  for (let index = 0; index < n; index++) {
    const k = index + 1, mid = step / 2;
    content += '<g transform="translate(' + (42 + step * index) + ',0)">' +
      '<path d="M0 26H' + (mid - 18) + 'l4-6 7 12 7-12 7 12 7-12 4 6H' + step + '"/>' +
      '<circle cy="26" r="3"/><path d="M0 26v18 M-9 44h18 M-9 49h18 M0 49v13 M-9 62h18 M-5 66h10 M-2 70h4"/>' +
      '<text x="' + mid + '" y="14" text-anchor="middle">R' + k + '</text><text x="14" y="51">C' + k + '</text></g>';
  }
  svg.innerHTML = content;
}
