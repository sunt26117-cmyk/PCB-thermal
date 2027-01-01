let w, seq = 0, fail = '', waiting = new Map();
let nativeMode = false;
let nativeToken = '';
let nativeBackend = '';
let activeAbort = null;
let activeSolveJobId = null;
let startingEngine = null;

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

// The optional AMGX check runs only when the expanded GPU settings are used.
// Never block startup, send a DLL path or compete with the main solver pipe.
let amgxCheck;
async function checkAmgx(caps) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 40000);
  try {
    const response = await fetch('/api/amgx-status', {
      headers: { 'X-Desktop-Token': nativeToken }, cache: 'no-store', signal: ctrl.signal,
    });
    if (!response.ok) throw Error('probe failed');
    const status = await response.json();
    caps.amgx = status.amgx === true && status.amgx_status === 'ready';
    caps.amgx_status = caps.amgx ? 'ready' : status.amgx_status || 'failed';
  } catch (_) {
    caps.amgx = false;
    caps.amgx_status = ctrl.signal.aborted ? 'timeout' : 'failed';
  } finally {
    clearTimeout(timer);
    amgxCheck = null;
    window.dispatchEvent(new Event('pcb-amgx-ready'));
  }
}

async function startupInfo(path, timeout) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeout);
  try {
    const res = await fetch(path, { cache:'no-store', signal:ctrl.signal });
    return res.ok ? await res.json() : null;
  } finally {
    clearTimeout(timer);
  }
}

async function detectNativeBackend() {
  // /health is served by the launcher and does not wait for the solver
  // subprocess. Desktop bundles have no Pyodide worker to fall back to.
  if (!window.__DESKTOP_HOST__) {
    const health = await startupInfo('/health', 3000).catch(() => null);
    window.__DESKTOP_HOST__ = health?.service === 'bldc-pcb-thermal-desktop' && health.mode === 'native-64bit';
  }
  if (window.__DESKTOP_HOST__) setEngineLabel('正在加载桌面求解器…', 'loading');
  try {
    const info = await startupInfo('/api/native-info', window.__DESKTOP_HOST__ ? 120000 : 15000);
    if (!info || !info.native || !info.token) return false;
    nativeMode = true;
    nativeToken = String(info.token);
    nativeBackend = String(info.backend || 'SciPy 64-bit');
    window.__NATIVE_DESKTOP__ = true;
    window.__DESKTOP_HOST__ = true;
    window.__SOLVER_CAPS__ = info.capabilities || { cpus: info.cpus };
    const versionTag = document.querySelector?.('.header-brand .ver-tag');
    if (versionTag && typeof info.build_label === 'string') versionTag.textContent = info.build_label;
    if (['pending','busy','no_memory','timeout'].includes(window.__SOLVER_CAPS__.amgx_status)) {
      window.requestAmgxCheck = () => (amgxCheck ??= checkAmgx(window.__SOLVER_CAPS__));
    }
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
  const isBinary = path === '/archive' || path === '/ecu-step' || path === '/pcba-step';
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
  const isSolveAction = ['/run', '/submodel', '/ecu-step', '/pcba-step', '/recommend'].includes(path);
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
  if (startingEngine || window.__DESKTOP_HOST__) return startEngine();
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

function startEngine() {
  if (startingEngine) return startingEngine;
  const retry = document.getElementById('retryDesktopEngine');
  if (retry) retry.hidden = true;
  const recovering = Boolean(fail) && window.__DESKTOP_HOST__;
  fail = '';
  startingEngine = detectNativeBackend().then(ready => {
    if (ready) {
      if (recovering) window.dispatchEvent?.(new Event('pcb-desktop-recovered'));
    } else if (window.__DESKTOP_HOST__) {
      fail = '桌面求解器启动失败，请点击「重新连接」后重试。';
      setEngineLabel('桌面求解器未连接', 'error');
      if (retry) {
        retry.hidden = false;
        retry.onclick = startEngine;
      }
    } else {
      bootOffline();
    }
  }).finally(() => { startingEngine = null; });
  return startingEngine;
}

startEngine();
