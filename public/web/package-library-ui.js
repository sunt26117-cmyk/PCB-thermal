import { confirmAction } from './modal.js';
import {
  BUILTIN_PACKAGE_MODELS,
  PACKAGE_CONTACT_BOUNDARY,
  exportPackageLibrary,
  mergePackageLibrary,
  normalizePackageModel,
  parsePackageLibrary,
} from './package-library.js';
import { downloadResult } from './result-export.js';

const STORAGE_KEY = 'pcb-thermal:package-library';
const SOURCE_LABELS = { manufacturer: '原厂参数', fit: '曲线拟合', user: '用户自填' };

export function setupPackageLibrary({ getDraft, setDraft }) {
  const el = (id) => document.getElementById(id);
  const select = el('cauerLibraryModel');
  const fileInput = el('fileCauerLibrary');
  const importBtn = el('btnCauerLibraryImport');
  const exportBtn = el('btnCauerLibraryExport');
  const deleteBtn = el('btnCauerLibraryDelete');
  let userModels = [];
  let storageWarning = '';
  let memoryOnly = false;

  function status(message = '') {
    el('cauerLibraryStatus').textContent = [message, storageWarning].filter(Boolean).join(' · ');
  }

  function load() {
    if (memoryOnly) return;
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      userModels = saved == null ? [] : mergePackageLibrary([], parsePackageLibrary(saved, { format: 'json' }));
      storageWarning = '';
    } catch {
      storageWarning = '无法读取本站用户库。新增条目会保存在本次会话中，请及时导出。';
      memoryOnly = true;
    }
  }

  function save(next) {
    const json = exportPackageLibrary(next);
    if (!memoryOnly) {
      try {
        localStorage.setItem(STORAGE_KEY, json);
      } catch {
        storageWarning = '无法写入本站用户库。新增条目会保存在本次会话中，请及时导出。';
        memoryOnly = true;
      }
    }
    userModels = next;
  }

  const allModels = () => [...BUILTIN_PACKAGE_MODELS, ...userModels];
  const selectedModel = () => allModels().find((model) => model.id === select.value);

  function renderInfo() {
    const model = selectedModel();
    const conversion = model.conversion;
    const rawRef = model.source.reference || '';
    const refLabel = /^https?:\/\//i.test(rawRef)
      ? (() => {
          try {
            const u = new URL(rawRef);
            const file = u.pathname.split('/').pop() || u.hostname;
            return `${u.hostname.replace(/^assets\./, '')} · ${decodeURIComponent(file)}`;
          } catch { return rawRef; }
        })()
      : rawRef;
    const infoEl = el('cauerLibraryInfo');
    infoEl.textContent = [
      SOURCE_LABELS[model.source.kind],
      conversion
        ? `Foster ${conversion.inputStages} 阶 → Cauer ${conversion.outputStages} 阶，采样误差 ${(conversion.maxRelativeError * 100).toExponential(1)}%`
        : `Cauer ${model.stages.length} 阶`,
      model.contactLabel,
      refLabel,
      model.source.note,
    ].filter(Boolean).join(' · ');
    infoEl.title = rawRef ? `资料出处：${rawRef}` : '';
    deleteBtn.disabled = !userModels.some(({ id }) => id === model.id);
    exportBtn.disabled = userModels.length === 0;
  }

  function render(preferred = select.value) {
    const models = allModels();
    select.replaceChildren(...models.map((model) => new Option(model.name, model.id)));
    if (models.some((model) => model.id === preferred)) select.value = preferred;
    renderInfo();
  }

  function formMetadata(fallbackName = '') {
    const name = el('cauerLibraryName').value.trim() || fallbackName;
    return {
      id: name,
      name,
      contactLabel: el('cauerLibraryContact').value.trim(),
      source: {
        kind: el('cauerLibrarySource').value,
        reference: el('cauerLibraryReference').value.trim(),
      },
    };
  }

  function merge(incoming) {
    load();
    const countBefore = userModels.length;
    const next = mergePackageLibrary(userModels, incoming);
    save(next);
    render(incoming[0]?.id);
    return next.length - countBefore;
  }

  select.onchange = renderInfo;
  el('btnCauerLibraryApply').onclick = () => {
    const model = selectedModel();
    setDraft(model.stages.map((row) => [...row]));
    el('cauerLibraryName').value = '';
    el('cauerLibraryContact').value = model.contactLabel || '';
    el('cauerLibrarySource').value = 'user';
    el('cauerLibraryReference').value = '';
    status(`已载入 ${model.name}。可编辑参数，点击「保存封装模型」后绑定到当前热源。`);
  };
  importBtn.onclick = () => fileInput.click();
  fileInput.onchange = async () => {
    const file = fileInput.files?.[0];
    fileInput.value = '';
    if (!file) return;
    importBtn.disabled = true;
    try {
      if (file.size > 1024 * 1024) throw new Error('热模型文件过大');
      const name = file.name.replace(/\.(csv|json)$/i, '').trim().slice(0, 100);
      const incoming = parsePackageLibrary(await file.text(), formMetadata(name));
      const added = merge(incoming);
      status(added ? `已导入 ${added} 个模型` : '用户库已包含这些模型');
    } catch (error) {
      status(`导入失败 · ${error.message}`);
    } finally {
      importBtn.disabled = false;
    }
  };
  el('btnCauerLibrarySave').onclick = () => {
    try {
      const metadata = formMetadata();
      if (!metadata.name) throw new Error('请输入模型名称');
      const model = normalizePackageModel({
        ...metadata,
        kind: 'cauer',
        boundary: PACKAGE_CONTACT_BOUNDARY,
        units: { r: 'K/W', c: 'J/K' },
        rows: getDraft(),
      });
      const added = merge([model]);
      status(added ? `已保存 ${model.name} 到用户库` : '用户库已包含该模型');
    } catch (error) {
      status(`保存失败 · ${error.message}`);
    }
  };
  exportBtn.onclick = () => {
    try {
      load();
      render();
      if (userModels.length === 0) return status('用户库暂无条目');
      downloadResult(exportPackageLibrary(userModels), 'application/json;charset=utf-8', 'PCB-Thermal-器件模型库.json');
      status(`已导出 ${userModels.length} 个用户模型`);
    } catch (error) {
      status(`导出失败 · ${error.message}`);
    }
  };
  deleteBtn.onclick = async () => {
    const model = userModels.find(({ id }) => id === select.value);
    if (!model || !(await confirmAction('删除用户模型', `从用户库删除「${model.name}」？已保存到工程的热源绑定会保留。`, '删除模型'))) return;
    try {
      load();
      save(userModels.filter(({ id }) => id !== model.id));
      render();
      status(`已删除 ${model.name}`);
    } catch (error) {
      status(`删除失败 · ${error.message}`);
    }
  };

  return {
    refresh() {
      load();
      render();
      status();
    },
  };
}
