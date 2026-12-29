let w, seq = 0, fail = '', waiting = new Map();
let nativeMode = false;
let nativeToken = '';
let nativeBackend = '';
let activeAbort = null;
let activeSolveJobId = null;

function setEngineLabel(text, stateClass = '') {
  const el = document.getElementById('offline');
  if (el) {
    el.textContent = text;
    el.dataset.state = stateClass;
  }
}

function hideServerOnlyElements() {
  document.querySelectorAll('[data-server-only="true"]').forEach((el) => {
    el.style.display = 'none';
  });
}

function engineFail(reason) {
  fail = reason;
  setEngineLabel('引擎已停止', 'error');
  for (let { reject } of waiting.values()) reject(Error(reason));
  waiting.clear();
}

function bootOffline() {
  fail = '';
  setEngineLabel('引擎加载中…', 'loading');
  const localRuntime = new URLSearchParams(location.search).get('runtime') === 'local';
  w = new Worker(localRuntime ? '/worker.js?runtime=local' : '/worker.js');
  w.onerror = (e) =>
    engineFail(e.message || '浏览器无法加载计算引擎，请刷新重试');
  w.onmessage = ({ data }) => {
    if (data.fatal) return engineFail(data.fatal);
    if (data.status) {
      setEngineLabel(data.status, 'loading');
      return;
    }
    if (data.ready) {
      setEngineLabel('FVM 引擎就绪', 'ready');
      return;
    }
    const task = waiting.get(data.id);
    if (!task) return;
    waiting.delete(data.id);
    if (data.error) {
      task.reject(Error(data.error.split('\n').filter(Boolean).at(-1)));
    } else {
      task.resolve({
        ok: true,
        json: async () => {
          const parsed = JSON.parse(data.result);
          if (data.fieldBuffer) {
            let fields = data.fieldBuffer;
            if (data.compressed) {
              const stream = new Blob([fields]).stream().pipeThrough(new DecompressionStream('gzip'));
              fields = await new Response(stream).arrayBuffer();
            }
            parsed.fieldData = new Float32Array(fields);
          }
          return parsed;
        },
      });
    }
  };
}

async function detectNativeBackend() {
  try {
    const ctrl = new AbortController();
    // The first native request may need to start Python and load SciPy.
    const timer = setTimeout(() => ctrl.abort(), 15000);
    const res = await fetch('/api/native-info', {
      cache: 'no-store',
      signal: ctrl.signal,
    });
    clearTimeout(timer);
    if (!res.ok) return false;
    const info = await res.json();
    if (!info || !info.native || !info.token) return false;
    nativeMode = true;
    nativeToken = String(info.token);
    nativeBackend = String(info.backend || 'SciPy 64-bit');
    window.__NATIVE_DESKTOP__ = true;
    window.__SOLVER_CAPS__ = info.capabilities || { cpus: info.cpus };
    window.dispatchEvent?.(new Event('pcb-desktop-ready'));
    setEngineLabel(`原生 64-bit 就绪 · ${nativeBackend}`, 'ready');
    hideServerOnlyElements();
    return true;
  } catch (_) {
    return false;
  }
}

async function nativeRequest(path, o) {
  const endpoint = '/api/solve' + path;
  const isBinary = path === '/archive' || path === '/ecu-step';
  const body = isBinary
    ? o.body instanceof Uint8Array
      ? o.body
      : new Uint8Array(await o.body.arrayBuffer())
    : o.body;

  const ctrl = new AbortController();
  const jobId =
    o && typeof o.jobId === 'string' && o.jobId
      ? o.jobId
      : crypto.randomUUID();
  ctrl.job = jobId;
  activeAbort = ctrl;
  const isSolveAction = ['/run', '/submodel', '/ecu-step', '/recommend'].includes(path);
  if (isSolveAction) activeSolveJobId = jobId;
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': isBinary ? 'application/octet-stream' : 'application/json',
        'X-Requested-With': 'BLDC-Thermal-Desktop',
        'X-Desktop-Token': nativeToken,
        'X-Solver-Job': ctrl.job,
      },
      body,
      signal: ctrl.signal,
    });

    if (!res.ok) {
      let msg = `原生求解器错误 (${res.status})`;
      try {
        const errData = await res.json();
        if (errData && errData.error) msg = String(errData.error);
      } catch (_) {}
      throw Error(msg);
    }

    const ct = res.headers.get('content-type') || '';
    if (ct.includes('application/octet-stream')) {
      const ab = await res.arrayBuffer();
      if (ab.byteLength < 4) throw Error('原生引擎返回数据不完整');
      const view = new DataView(ab);
      const jsonLen = view.getUint32(0, true);
      if (4 + jsonLen > ab.byteLength) throw Error('原生引擎帧头长度异常');
      const jsonStr = new TextDecoder('utf-8').decode(new Uint8Array(ab, 4, jsonLen));
      const fieldByteLen = ab.byteLength - 4 - jsonLen;
      // Copy into fresh aligned buffer so Float32Array never throws offset alignment error
      const fieldAligned =
        fieldByteLen >= 4 ? new Uint8Array(ab, 4 + jsonLen, fieldByteLen).slice().buffer : null;
      return {
        ok: true,
        json: async () => {
          const parsed = JSON.parse(jsonStr);
          if (fieldAligned) {
            parsed.fieldData = new Float32Array(fieldAligned);
          }
          return parsed;
        },
      };
    }

    const text = await res.text();
    return {
      ok: true,
      json: async () => JSON.parse(text),
    };
  } catch (err) {
    if (err && err.name === 'AbortError') {
      throw Error('计算已停止，当前工程输入已保留。');
    }
    throw err;
  } finally {
    if (activeAbort === ctrl) activeAbort = null;
    if (isSolveAction && activeSolveJobId === jobId) activeSolveJobId = null;
  }
}

async function localRequest(path, o) {
  if (nativeMode) return nativeRequest(path, o);
  if (fail) throw Error(fail);
  if (!w) throw Error('计算引擎尚未初始化，请稍后重试或点击「停止」重启引擎。');
  const raw =
    path === '/archive'
      ? o.body instanceof Uint8Array
        ? o.body
        : new Uint8Array(await o.body.arrayBuffer())
      : o.body;
  return new Promise((resolve, reject) => {
    const id = ++seq;
    waiting.set(id, { resolve, reject });
    try {
      w.postMessage({ id, path: path.slice(1), raw, gzip: typeof DecompressionStream !== 'undefined' });
    } catch (err) {
      waiting.delete(id);
      reject(Error('向计算引擎发送任务失败: ' + (err?.message || String(err))));
    }
  });
}

function restartEngine() {
  if (nativeMode) {
    if (activeAbort) {
      fetch('/api/solve/cancel', {
        method: 'POST',
        headers: {
          'X-Requested-With': 'BLDC-Thermal-Desktop',
          'X-Desktop-Token': nativeToken,
          'X-Solver-Job': activeAbort.job,
        },
      }).catch(() => {});
      activeAbort.abort();
      activeAbort = null;
      activeSolveJobId = null;
    }
    setEngineLabel(`原生 64-bit 就绪 · ${nativeBackend}`, 'ready');
    return;
  }
  if (w) {
    try {
      w.terminate();
    } catch (_) {}
    w = null;
  }
  engineFail('计算已停止，当前工程输入已保留。');
  fail = '';
  setEngineLabel('重启中…', 'loading');
  bootOffline();
}

window.getActiveSolverJobId = () => (nativeMode ? activeSolveJobId : null);

// Project I/O belongs to the desktop host. It must not replace the solver's
// active abort controller, progress state or mesh review job.
window.desktopProjectRequest = async (operation, data = {}) => {
  if (!nativeMode) throw Error('本地工程库需要桌面版');
  const response = await fetch('/api/projects/' + encodeURIComponent(operation), {
    method: 'POST', cache: 'no-store',
    headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'BLDC-Thermal-Desktop',
      'X-Desktop-Token': nativeToken },
    body: JSON.stringify(data),
  });
  const body = await response.json();
  if (!response.ok) throw Object.assign(Error(body.error || '本地工程操作失败'), { status: response.status });
  return body;
};

window.readDesktopStatus = async (signal, jobId = '') => {
  if (!nativeMode) return null;
  const qs = jobId ? `?job=${encodeURIComponent(jobId)}` : '';
  const response = await fetch('/api/runtime-status' + qs, {
    headers: { 'X-Desktop-Token': nativeToken },
    cache: 'no-store',
    signal,
  });
  if (!response.ok) throw Error('无法读取原生进程状态');
  return response.json();
};

// Mesh requests must leave the original solve and its cancel handle intact.
async function desktopMeshRequest(jobId, meshId, signal, resume) {
  if (!nativeMode || !jobId || !meshId || (activeSolveJobId && activeSolveJobId !== jobId)) {
    throw Object.assign(Error('网格作业已过期'), { status: 409 });
  }
  const headers = { 'X-Desktop-Token': nativeToken };
  let path;
  if (resume) {
    path = '/api/solve/resume';
    headers['X-Requested-With'] = 'BLDC-Thermal-Desktop';
    headers['X-Solver-Job'] = jobId;
    headers['X-Mesh-Id'] = meshId;
  } else {
    path = '/api/mesh-preview?' + new URLSearchParams({ job: jobId, mesh: meshId });
  }
  const response = await fetch(path, { method: resume ? 'POST' : 'GET', headers, signal, cache: 'no-store' });
  if (!response.ok) {
    const message = response.status === 409 ? '网格已过期或已处理' : (resume ? '继续热仿真失败' : '读取热网格失败');
    throw Object.assign(Error(message), { status: response.status });
  }
  const result = await response.json();
  if (resume ? result.resumed !== true : result.job_id !== jobId || result.mesh_id !== meshId) {
    throw Object.assign(Error('网格响应与当前作业不匹配'), { status: 409 });
  }
  return result;
}

window.readDesktopMesh = (jobId, meshId, signal) => desktopMeshRequest(jobId, meshId, signal, false);
window.resumeDesktopMesh = (jobId, meshId, signal) => desktopMeshRequest(jobId, meshId, signal, true);

window.localRequest = localRequest;
window.restartThermalEngine = restartEngine;
window.recoverThermalEngine = restartEngine;

document.addEventListener('DOMContentLoaded', () => {
  const cancelBtn = document.getElementById('cancelWork');
  if (cancelBtn) cancelBtn.onclick = restartEngine;
  if (nativeMode) hideServerOnlyElements();
});

(async () => {
  const isNative = await detectNativeBackend();
  if (!isNative) bootOffline();
})();
