// Desktop project library. Only compact metadata is passed to this view.
// Selecting a row must never load a board or replace the active workspace.
const TYPES = {
  thermal: '热分析', coupled: '电热耦合', ampacity: '载流评估', signal: '信号耦合', dc: '直流网络',
};
const STATES = { none: '仅配置', field: '含云图', summary: '结果摘要', stale: '结果已过期' };
const PATHS = {
  folder: 'M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z M3 10h18',
  all: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  star: 'm12 2 3 6.5 7 .9-5.2 5 .9 7L12 18l-5.7 3.4.9-7-5.2-5 7-.9z',
  trash: 'M3 6h18 M9 6V3h6v3 M5 6l1 15h12l1-15 M10 10v7 M14 10v7',
  add: 'M12 5v14 M5 12h14',
  close: 'M6 6l12 12 M18 6 6 18',
  refresh: 'M20 10a8.2 8.2 0 1 0-.6 6 M20 4v6h-6',
  search: 'M17 10.5a6.5 6.5 0 1 1-13 0 6.5 6.5 0 0 1 13 0z M15 15l6 6',
  import: 'M12 3v12 M7 10l5 5 5-5 M4 15v5h16v-5',
  copy: 'M9 9h12v12H9z M5 15H3V3h12v2',
  edit: 'M4 16 17 3l4 4-13 13-5 1z M14 6l4 4',
  export: 'M12 15V3 M7 8l5-5 5 5 M4 15v5h16v-5',
};
const icon = key => `<svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true" fill="none"
  stroke="currentColor" stroke-linejoin="round" stroke-linecap="round" stroke-width="1.7"><path d="${PATHS[key]}"/></svg>`;

function element(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}

// Only static markup enters this function. Project names, paths, notes and
// other data from imported projects are always assigned as text or values.
function makeDialog(id, markup) {
  const dialog = element('dialog', 'cae-modal pl-dialog');
  dialog.id = id;
  dialog.setAttribute('aria-labelledby', id + 'Title');
  dialog.innerHTML = markup;
  dialog.querySelector('h2').id = id + 'Title';
  dialog.addEventListener('keydown', event => {
    event.stopPropagation();
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') event.preventDefault();
  });
  document.body.append(dialog);
  return dialog;
}

function formDialog() {
  const box = makeDialog('dlgProjectEdit', `
    <form autocomplete="off">
      <header class="modal-head"><h2></h2></header>
      <div class="modal-content">
        <div class="field"><label id="plNameLabel" for="plName"></label>
          <input id="plName" type="text" required autofocus></div>
        <div id="plMeta">
          <div class="field"><label for="plCategory">分类</label>
            <input id="plCategory" type="text" list="plCategoryOptions" maxlength="60" placeholder="选择或输入分类，留空为未分类">
            <datalist id="plCategoryOptions"></datalist></div>
          <div class="field"><label for="plNotes">备注</label>
            <textarea id="plNotes" rows="4" maxlength="2000" placeholder="可记录工况、板卡版本或设计变更"></textarea></div>
          <label class="check-label"><input type="checkbox" id="plFavorite"> 加入收藏</label>
        </div>
      </div>
      <footer class="modal-foot">
        <button id="plCancel" type="button" class="btn">取消</button>
        <button id="plSubmit" type="submit" class="btn btn-primary"></button>
      </footer>
    </form>`);
  const $ = id => box.querySelector('#' + id);
  $('plCancel').onclick = () => box.close();
  $('plName').oninput = () => $('plName').setCustomValidity('');

  return function edit(meta = {}, { title = '保存工程', categories = [], submitLabel = '保存', mode } = {}) {
    if (box.open) return Promise.resolve(null);
    const categoryOnly = mode === 'category';
    box.querySelector('h2').textContent = title;
    $('plSubmit').textContent = submitLabel;
    $('plMeta').hidden = categoryOnly || mode === 'copy';
    $('plNameLabel').textContent = categoryOnly ? '分类名称' : '工程名称';
    $('plName').maxLength = categoryOnly ? 60 : 120;
    $('plName').value = meta?.name || '';
    $('plName').setCustomValidity('');
    $('plCategory').value = meta?.category || '';
    $('plCategoryOptions').replaceChildren(...categories.filter(Boolean).map(c => new Option(c, c)));
    $('plNotes').value = meta?.notes || '';
    $('plFavorite').checked = Boolean(meta?.favorite);
    return new Promise(resolve => {
      let value = null;
      box.querySelector('form').onsubmit = e => {
        e.preventDefault();
        const name = $('plName').value.trim();
        if (!name || (categoryOnly && categories.includes(name))) {
          $('plName').setCustomValidity(!name ? '请填写名称' : '已有同名分类');
          $('plName').reportValidity();
          return;
        }
        value = { name, category: $('plCategory').value.trim(), notes: $('plNotes').value.trim(),
          favorite: $('plFavorite').checked };
        box.close();
      };
      box.onclose = () => resolve(value);
      box.showModal();
      $('plName').select();
    });
  };
}

function confirmationDialog() {
  const box = makeDialog('dlgProjectConfirm', `
    <header class="modal-head"><h2></h2></header>
    <div class="modal-content"></div>
    <footer class="modal-foot">
      <button id="plDiscard" class="btn">放弃更改</button>
      <button id="plDismiss" class="btn" autofocus>取消</button>
      <button id="plConfirm" class="btn"></button>
    </footer>`);
  box.querySelector('#plDiscard').onclick = () => box.close('discard');
  box.querySelector('#plDismiss').onclick = () => box.close('cancel');
  box.querySelector('#plConfirm').onclick = () => box.close('save');
  return (title, message, submitLabel, leave = false) => {
    if (box.open) return Promise.resolve('cancel');
    box.querySelector('h2').textContent = title;
    box.querySelector('.modal-content').textContent = message;
    box.querySelector('#plDiscard').hidden = !leave;
    const submit = box.querySelector('#plConfirm');
    submit.textContent = submitLabel;
    submit.className = 'btn ' + (leave ? 'btn-primary' : 'btn-danger');
    return new Promise(resolve => {
      box.returnValue = 'cancel';
      box.onclose = () => resolve(box.returnValue);
      box.showModal();
    });
  };
}

function managerDialog() {
  return makeDialog('dlgProjectLibrary', `
    <header class="modal-head">
      <h2>${icon('folder')}工程管理中心</h2>
      <button class="btn" id="plNew">${icon('add')}新建工程</button>
      <button class="btn" id="plImport">${icon('import')}导入 JSON</button>
      <input id="plFile" type="file" accept=".json" hidden>
      <button class="btn btn-primary" id="plSaveAs">当前工程另存为…</button>
      <button id="plClose" class="pl-icon" title="关闭" aria-label="关闭">${icon('close')}</button>
    </header>
    <div class="pl-body">
      <nav class="pl-sidebar" aria-label="工程分类">
        <button id="plAll">${icon('all')}全部工程<span></span></button>
        <button id="plFavorites">${icon('star')}我的收藏<span></span></button>
        <button id="plTrash">${icon('trash')}回收站<span></span></button>
        <div class="pl-section">分类
          <button class="pl-icon" id="plRemoveCategory" title="删除所选分类" aria-label="删除所选分类">${icon('trash')}</button>
          <button class="pl-icon" id="plAddCategory" title="新建分类" aria-label="新建分类">${icon('add')}</button>
        </div>
        <div id="plCategories"></div>
      </nav>
      <section class="pl-center" aria-label="工程列表">
        <div class="pl-filters">
          <label class="pl-search">${icon('search')}<input type="search" class="cae-input" id="plSearch" placeholder="搜索工程、分类、备注" aria-label="搜索工程、分类、备注" autofocus></label>
          <select id="plType" class="cae-input" aria-label="仿真类型"><option value="">全部类型</option></select>
          <select id="plSort" class="cae-input" aria-label="排序">
            <option value="updated">最近修改</option><option value="opened">最近打开</option>
            <option value="created">最近创建</option>
            <option value="name">按名称</option><option value="size">大小降序</option>
          </select>
        </div>
        <div class="pl-list">
          <table aria-label="本地工程"><thead><tr>
            <th aria-label="收藏"></th><th>工程名称</th><th>仿真类型</th><th class="pl-metric">仿真结果</th><th id="plDateLabel">修改时间</th>
          </tr></thead><tbody id="plRows"></tbody></table>
          <div id="plEmpty" hidden>${icon('folder')}<strong></strong><span></span>
            <button class="btn" id="plClear">清除筛选</button></div>
        </div>
        <div class="pl-count"><span id="plCount"></span>单击预览，双击打开</div>
      </section>
      <aside class="pl-aside" aria-label="工程预览">
        <div id="plPreview"></div>
        <div id="plActions" hidden>
          <button class="btn btn-primary" id="plOpen">打开工程</button>
          <button class="btn" id="plEdit">${icon('edit')}编辑信息</button>
          <button class="btn" id="plCopy">${icon('copy')}复制</button>
          <button class="btn btn-primary" id="plRestore">恢复工程</button>
          <button class="btn" id="plExport">${icon('export')}导出 JSON</button>
          <button class="btn pl-danger" id="plDelete">${icon('trash')}移入回收站</button>
          <button class="btn pl-danger" id="plPurge">${icon('trash')}永久删除</button>
        </div>
      </aside>
    </div>
    <footer class="pl-footer">
      <span id="plLocation"></span>
      <span id="plStatus" role="status"></span>
      <button class="pl-icon" id="plRefresh" aria-label="刷新工程列表" title="刷新工程列表">${icon('refresh')}</button>
    </footer>`);
}

function bytes(value) {
  if (!Number.isFinite(value) || value < 0) return '—';
  if (value < 1024) return value + ' B';
  const n = Math.min(3, Math.floor(Math.log2(value) / 10));
  return (value / 1024 ** n).toFixed(1) + [' B', ' KB', ' MB', ' GB'][n];
}

function date(value) {
  if (!value || !Number.isFinite(Date.parse(value))) return '—';
  const dt = new Date(value);
  const pad = n => String(n).padStart(2, '0');
  return `${dt.getFullYear()}-${pad(dt.getMonth() + 1)}-${pad(dt.getDate())} ${pad(dt.getHours())}:${pad(dt.getMinutes())}`;
}

function types(item) {
  const tags = item.summary?.types;
  return Array.isArray(tags) ? tags.filter(tag => Object.hasOwn(TYPES, tag)) : [];
}

function metric(s) {
  if (s?.status === 'stale') return '已过期';
  if (!s || s.status === 'none') return '未计算';
  if (s.lastMode === 'signal' && s.signal) return '信号摘要';
  if (Number.isFinite(s.allowableA)) return s.allowableA.toFixed(2) + ' A';
  if (s.lastMode === 'dc' && Number.isFinite(s.dropMv)) return s.dropMv.toFixed(2) + ' mV';
  if (Number.isFinite(s.peakC)) return s.peakC.toFixed(1) + ' °C';
  return '查看摘要';
}

function renderPreview(host, item) {
  if (!item) {
    host.replaceChildren(element('span', 'pl-placeholder', '选择工程可查看详情'));
    return;
  }
  const s = item.summary ?? {};
  const status = Object.hasOwn(STATES, s.status) ? s.status : 'none';
  const top = element('div', 'pl-result');
  top.append(element('span', '', '工程预览'), element('span', 'pl-badge pl-' + status, STATES[status]));
  host.replaceChildren(top, element('h3', '', item.name));
  if (typeof s.thumbnail === 'string' && /^data:image\/(?:png|jpeg);base64,[a-zA-Z0-9+/]+=*$/.test(s.thumbnail)) {
    const img = element('img', 'pl-thumbnail');
    img.alt = '已保存的工程缩略图';
    img.onerror = () => img.remove();
    img.src = s.thumbnail;
    host.append(img);
  }
  const details = element('dl');
  const add = (label, value) => details.append(element('dt', '', label), element('dd', '', value));
  const number = x => x.toLocaleString('zh-CN', Math.abs(x) < 1
    ? { maximumSignificantDigits: 4 } : { maximumFractionDigits: 3 });
  add('分类', item.category || '未分类');
  add('仿真类型', types(item).map(key => TYPES[key]).join('、') || '—');
  if (s.w > 0 && s.h > 0) add('板尺寸', number(s.w) + ' × ' + number(s.h) + ' mm');
  if (s.layers > 0) add('叠层', s.layers + ' 层');
  if (Number.isFinite(s.vias)) add('过孔', s.vias + ' 个');
  if (Number.isFinite(s.sources)) add('热源', s.sources + ' 个');
  if (Number.isFinite(s.ambient)) add('环境温度', number(s.ambient) + ' °C');
  if (Number.isFinite(s.totalW)) add(status === 'stale' ? '上次功耗' : '总功耗', number(s.totalW) + ' W');
  if (Number.isFinite(s.currentA)) add('工况电流', number(s.currentA) + ' A');
  if (Number.isFinite(s.allowableA)) add(status === 'stale' ? '上次载流评估' : '允许电流', number(s.allowableA) + ' A');
  if (Number.isFinite(s.dropMv)) add('压降', number(s.dropMv) + ' mV');
  if (Number.isFinite(s.peakC)) add(status === 'stale' ? '上次峰温' : '峰值温度', number(s.peakC) + ' °C');
  if (s.signal) add('信号耦合', s.signal);
  add('工程大小', bytes(item.sizeBytes));
  add('创建时间', date(item.createdAt));
  add('修改时间', date(item.updatedAt));
  if (item.lastOpenedAt) add('最近打开', date(item.lastOpenedAt));
  if (item.deletedAt) add('删除时间', date(item.deletedAt));
  host.append(details);
  if (item.notes) host.append(element('p', 'pl-notes', item.notes));
}

export function createProjectLibraryUI(actions) {
  const box = managerDialog();
  const edit = formDialog();
  const confirm = confirmationDialog();
  const $ = id => box.querySelector('#' + id);
  for (const [key, label] of Object.entries(TYPES)) $('plType').add(new Option(label, key));

  let items = [], categories = [], visible = [];
  let scope = 'all', category = '', selected = null, busy = false;
  const collator = new Intl.Collator('zh-CN', { numeric: true, sensitivity: 'base' });
  const selectedItem = () => visible.find(item => item.id === selected);
  const dateKey = () => scope === 'trash' ? 'deletedAt' : 'updatedAt';

  function renderNav() {
    const live = items.filter(row => !row.deletedAt);
    const counts = new Map();
    for (const item of live) counts.set(item.category, (counts.get(item.category) || 0) + 1);
    const sections = [
      ['plAll', 'all', live.length],
      ['plFavorites', 'favorites', live.filter(row => row.favorite).length],
      ['plTrash', 'trash', items.length - live.length],
    ];
    for (const [id, key, count] of sections) {
      $(id).setAttribute('aria-pressed', String(scope === key));
      $(id).querySelector('span').textContent = count;
    }
    $('plRemoveCategory').hidden = scope !== 'category' || !category || !actions.removeCategory;
    $('plRemoveCategory').title = '删除分类「' + category + '」';
    $('plCategories').replaceChildren(...['', ...categories].map(name => {
      const button = element('button');
      button.dataset.category = name;
      button.title = name || '未分类';
      button.setAttribute('aria-pressed', String(scope === 'category' && category === name));
      button.innerHTML = icon('folder');
      button.append(element('span', 'pl-label', button.title), element('span', '', counts.get(name) ?? 0));
      return button;
    }));
  }

  function renderSelection() {
    const item = selectedItem();
    const deleted = Boolean(item?.deletedAt);
    $('plActions').hidden = !item;
    for (const id of ['plOpen', 'plEdit', 'plCopy', 'plDelete']) $(id).hidden = deleted;
    $('plRestore').hidden = $('plPurge').hidden = !deleted;
    renderPreview($('plPreview'), item);
    $('plPreview').scrollTop = 0;
  }

  // Keep the first click's DOM target in place so a native double-click
  // still reaches the same row, even when the preview thumbnail loads.
  function select(row, focus = false) {
    const old = $('plRows').querySelector('[aria-selected="true"]');
    if (old && old !== row) {
      old.setAttribute('aria-selected', 'false');
      old.tabIndex = -1;
    }
    row.setAttribute('aria-selected', 'true');
    row.tabIndex = 0;
    if (selected !== row.dataset.id) {
      selected = row.dataset.id;
      renderSelection();
    }
    if (focus) row.focus();
  }

  function renderRows() {
    const term = $('plSearch').value.trim().toLocaleLowerCase();
    const type = $('plType').value;
    const sort = $('plSort').value;
    const key = sort === 'opened' ? 'lastOpenedAt' : sort === 'created' ? 'createdAt' : dateKey();
    $('plSort').options[0].textContent = scope === 'trash' ? '最近删除' : '最近修改';
    $('plDateLabel').textContent = sort === 'size' ? '工程大小' : sort === 'opened' ? '最近打开' : sort === 'created' ? '创建时间'
      : scope === 'trash' ? '删除时间' : '修改时间';
    visible = items.filter(item => {
      if (Boolean(item.deletedAt) !== (scope === 'trash')) return false;
      if (scope === 'favorites' && !item.favorite) return false;
      if (scope === 'category' && item.category !== category) return false;
      if (type && !types(item).includes(type)) return false;
      return !term || [item.name, item.category, item.notes].some(text => text?.toLocaleLowerCase().includes(term));
    });
    visible.sort((a, b) => {
      if (sort === 'name') return collator.compare(a.name, b.name);
      if (sort === 'size') return b.sizeBytes - a.sizeBytes;
      return (Date.parse(b[key]) || 0) - (Date.parse(a[key]) || 0);
    });
    if (!selectedItem()) selected = visible[0]?.id ?? null;
    const current = actions.currentId();
    const rows = document.createDocumentFragment();
    for (const item of visible) {
      const row = element('tr');
      row.dataset.id = item.id;
      row.setAttribute('aria-selected', String(selected === item.id));
      row.tabIndex = selected === item.id ? 0 : -1;
      const starCell = row.insertCell();
      if (!item.deletedAt) {
        const star = element('button', 'pl-icon');
        star.dataset.favorite = item.id;
        star.title = item.favorite ? '取消收藏' : '收藏';
        star.setAttribute('aria-label', star.title + ' ' + item.name);
        star.setAttribute('aria-pressed', String(item.favorite));
        star.innerHTML = icon('star');
        starCell.append(star);
      }
      const label = row.insertCell();
      const name = element('div', 'pl-name', item.name);
      name.title = item.name;
      const sub = element('div', 'pl-sub');
      if (item.id === current) sub.append(element('strong', '', '当前'));
      sub.append(item.category || '未分类');
      label.append(name, sub);
      const tags = row.insertCell();
      for (const type of types(item)) tags.append(element('span', 'pl-tag pl-' + type, TYPES[type]));
      const value = row.insertCell();
      value.className = 'pl-metric';
      value.textContent = metric(item.summary);
      const when = row.insertCell();
      when.textContent = sort === 'size' ? bytes(item.sizeBytes) : date(item[key]);
      rows.append(row);
    }
    $('plRows').replaceChildren(rows);
    $('plCount').textContent = visible.length + ' 个工程';
    const empty = $('plEmpty');
    empty.hidden = visible.length > 0;
    if (!visible.length) {
      const filtered = Boolean(type || term);
      empty.querySelector('strong').textContent = filtered ? '没有匹配的工程'
        : ({ trash: '回收站为空', favorites: '还没有收藏', category: '此分类暂无工程', all: '还没有本地工程' })[scope];
      empty.querySelector('span').textContent = filtered ? '尝试其他关键词或仿真类型'
        : ({ trash: '删除的工程会出现在这里', favorites: '点击工程名前的星标即可收藏',
          category: '可在「编辑信息」中更改工程分类', all: '在上方另存当前工程，或导入已有的工程 JSON' })[scope];
      $('plClear').hidden = !filtered;
    }
    renderSelection();
  }

  function filter(next, name = '') {
    scope = next;
    category = name;
    $('plSearch').value = $('plType').value = '';
    renderNav();
    renderRows();
    box.querySelector('.pl-list').scrollTop = 0;
  }

  async function refresh() {
    const result = await actions.list();
    items = result.items;
    categories = result.categories.filter(Boolean);
    if (scope === 'category' && category && !categories.includes(category)) scope = 'all';
    $('plLocation').textContent = $('plLocation').title = result.location;
    renderNav();
    renderRows();
    $('plRows').querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' });
  }

  async function run(task) {
    if (busy) return;
    busy = true;
    box.setAttribute('aria-busy', 'true');
    $('plStatus').textContent = '';
    $('plStatus').classList.remove('pl-danger');
    try {
      await task();
    } catch (error) {
      $('plStatus').classList.add('pl-danger');
      $('plStatus').textContent = error.message || '操作失败，请刷新后重试';
    } finally {
      busy = false;
      box.removeAttribute('aria-busy');
    }
  }

  async function change(operation, message, reveal = false) {
    const result = await operation();
    if (result === false || !box.open) return;
    if (reveal) {
      selected = result?.item?.id ?? result?.id ?? actions.currentId();
      scope = 'all';
      $('plSearch').value = $('plType').value = '';
    }
    await refresh();
    $('plStatus').textContent = message;
  }

  const withItem = fn => () => {
    const item = selectedItem();
    if (item) return run(() => fn(item));
  };
  const open = withItem(item => !item.deletedAt && actions.open(item));
  const hide = () => box.close();
  $('plClose').onclick = hide;
  box.oncancel = event => { if (busy) event.preventDefault(); };
  box.addEventListener('click', event => {
    if (busy) {
      event.preventDefault();
      event.stopImmediatePropagation();
    }
  }, true);
  $('plRefresh').onclick = () => run(refresh);
  $('plNew').onclick = () => run(actions.create);
  $('plSaveAs').onclick = () => run(() => change(actions.saveAs, '已保存副本', true));
  $('plImport').onclick = () => $('plFile').click();
  $('plFile').onchange = () => {
    const file = $('plFile').files[0];
    $('plFile').value = '';
    if (file) run(() => actions.importFile(file));
  };
  $('plSearch').oninput = $('plType').onchange = $('plSort').onchange = renderRows;
  $('plClear').onclick = () => filter(scope, category);
  $('plAll').onclick = () => filter('all');
  $('plFavorites').onclick = () => filter('favorites');
  $('plTrash').onclick = () => filter('trash');
  $('plCategories').onclick = e => {
    const btn = e.target.closest('button');
    if (btn) filter('category', btn.dataset.category);
  };
  $('plAddCategory').onclick = () => run(async () => {
    const value = await edit({}, { mode: 'category', title: '新建分类', submitLabel: '创建', categories });
    if (!value) return;
    await change(() => actions.category(value.name), '已新建分类');
    filter('category', value.name);
  });
  $('plRemoveCategory').onclick = () => run(async () => {
    if (await confirm('删除分类', `删除「${category}」后，其中的工程将移回未分类。`, '删除分类') === 'save') {
      await change(() => actions.removeCategory(category), '已删除分类');
      filter('category');
    }
  });

  $('plRows').onclick = event => {
    const row = event.target.closest('tr');
    if (!row) return;
    select(row);
    if (event.target.closest('[data-favorite]')) {
      const item = selectedItem();
      run(() => change(() => actions.update(item, { favorite: !item.favorite }),
        item.favorite ? '已取消收藏' : '已收藏'));
    }
  };
  $('plRows').ondblclick = event => {
    if (!event.target.closest('button') && event.target.closest('tr')) open();
  };
  $('plRows').onkeydown = event => {
    if (event.target.tagName !== 'TR' || busy) return;
    const row = event.target;
    if (event.key === 'Enter') open();
    else if (event.key === 'ArrowUp') select(row.previousElementSibling || row, true);
    else if (event.key === 'ArrowDown') select(row.nextElementSibling || row, true);
    else return;
    event.preventDefault();
  };
  $('plOpen').onclick = open;
  $('plExport').onclick = withItem(async item => {
    if (await actions.exportFile(item) !== false) $('plStatus').textContent = '已导出工程 JSON';
  });
  $('plEdit').onclick = withItem(async item => {
    const changes = await edit(item, { title: '编辑工程信息', categories });
    if (changes) await change(() => actions.update(item, changes), '已更新工程信息');
  });
  $('plCopy').onclick = withItem(async item => {
    const name = item.name.slice(0, 115) + ' - 副本';
    const copy = await edit({ name }, { title: '复制工程', mode: 'copy', submitLabel: '创建副本' });
    if (copy) await change(() => actions.copy(item, copy.name), '已复制工程', true);
  });
  $('plDelete').onclick = withItem(async item => {
    if (await confirm('移入回收站', `将「${item.name}」移入回收站？可在回收站内恢复。`, '移入回收站') === 'save')
      await change(() => actions.trash(item), '已移入回收站');
  });
  $('plRestore').onclick = withItem(item => change(() => actions.restore(item), '已恢复工程', true));
  $('plPurge').onclick = withItem(async item => {
    if (await confirm('永久删除工程', `「${item.name}」的本地工程与保存的结果将被永久删除，无法恢复。`, '永久删除') === 'save')
      await change(() => actions.purge(item), '已永久删除');
  });

  return {
    show() {
      if (box.open || busy) return;
      selected = actions.currentId();
      scope = 'all';
      category = '';
      $('plSearch').value = $('plType').value = '';
      $('plSort').value = 'updated';
      box.showModal();
      return run(refresh);
    },
    hide,
    edit,
    confirmLeave: () => confirm('当前工程尚未保存', '要在离开前保存当前工程的更改吗？', '保存并继续', true),
  };
}
