let w, seq = 0, fail = '', waiting = new Map();

function setEngineLabel(text, stateClass = '') {
  const el = document.getElementById('offline');
  if (el) {
    el.textContent = text;
    el.dataset.state = stateClass;
  }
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
  w = new Worker('/worker.js');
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
            parsed.fieldData = new Float32Array(data.fieldBuffer);
          }
          return parsed;
        },
      });
    }
  };
}

async function localRequest(path, o) {
  if (fail) throw Error(fail);
  const raw =
    path === '/archive'
      ? o.body instanceof Uint8Array
        ? o.body
        : new Uint8Array(await o.body.arrayBuffer())
      : o.body;
  return new Promise((resolve, reject) => {
    const id = ++seq;
    waiting.set(id, { resolve, reject });
    w.postMessage({ id, path: path.slice(1), raw });
  });
}

function restartEngine() {
  if (w) w.terminate();
  engineFail('计算已停止，当前工程输入已保留。');
  fail = '';
  setEngineLabel('重启中…', 'loading');
  bootOffline();
}

window.localRequest = localRequest;
window.restartThermalEngine = restartEngine;

document.addEventListener('DOMContentLoaded', () => {
  const cancelBtn = document.getElementById('cancelWork');
  if (cancelBtn) cancelBtn.onclick = restartEngine;
});

bootOffline();
