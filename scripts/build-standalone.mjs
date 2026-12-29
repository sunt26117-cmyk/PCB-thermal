#!/usr/bin/env node
/**
 * Build a self-contained single-file runnable HTML bundle:
 *   - Inlines styles.css and modal.css
 *   - Bundles Three.js + OrbitControls + RoomEnvironment + all /public/web/*.js into a single IIFE
 *   - Embeds /public/thermal.zip (complete MIT FVM Python solver) & /public/sample/BLDC.zip as Base64
 *   - Uses inline Blob Web Worker with automatic Main-Thread Pyodide fallback for strict file:// browsers
 *   - Writes public/BLDC_PCB_Thermal_v1.0.html from the current solver source
 */

import { buildSync } from 'esbuild';
import { runPython } from './build-python.mjs';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const PUBLIC_DIR = path.join(ROOT, 'public');

function escapeScriptContent(code) {
  return code.replace(/<\/script/gi, '<\\/script');
}

function bundleAppJs() {
  return buildSync({
    entryPoints: [path.join(PUBLIC_DIR, 'web', 'app.js')],
    platform: 'browser',
    bundle: true,
    format: 'iife',
    minify: true,
    write: false,
  }).outputFiles[0].text;
}

function buildStandaloneBridge(thermalZipB64, sampleBldcB64) {
  return `
(function () {
  const params = new URLSearchParams(location.search);
  const PYODIDE_BASE = params.get('runtime') === 'local' && location.protocol !== 'file:'
    ? new URL('/runtime/pyodide/', location.origin).href
    : 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
  const THERMAL_ZIP_B64 = ${JSON.stringify(thermalZipB64)};
  window.__SAMPLE_BLDC_ZIP_B64__ = ${JSON.stringify(sampleBldcB64)};
  window.__STANDALONE_HTML__ = true;

  function decodeBase64ToBytes(b64) {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  const PYTHON_DISPATCH = \`
import json
import engine
import submodel
import wasm_support
from intake import archive, parts

def dispatch(path, raw):
    engine.LAST_FIELD_BYTES = None
    if path == 'archive':
        value = archive(bytes(raw.to_py()))
    else:
        d = json.loads(raw)
        if path == 'parts':
            value = parts(d)
        elif path == 'submodel':
            value = submodel.run_submodel_ui(d)
        else:
            value = engine.run(d, path == 'preview')
    return json.dumps(value, ensure_ascii=False, allow_nan=False)

def take_fields():
    buf = engine.LAST_FIELD_BYTES
    engine.LAST_FIELD_BYTES = None
    return buf
\`;

  let w = null;
  let workerUrl = null;
  let useMainThread = false;
  let mainPy = null;
  let mainBootPromise = null;
  let mainQueue = Promise.resolve();
  let isReady = false;
  let seq = 0;
  let fail = '';
  const waiting = new Map();

  function setEngineLabel(text, stateClass) {
    const el = document.getElementById('offline');
    if (el) {
      el.textContent = text;
      el.dataset.state = stateClass || '';
    }
  }

  function engineFail(reason) {
    fail = reason;
    setEngineLabel('引擎已停止', 'error');
    for (const { reject } of waiting.values()) reject(Error(reason));
    waiting.clear();
  }

  function loadExternalScript(src) {
    return new Promise((resolve, reject) => {
      if (typeof window.loadPyodide === 'function') return resolve();
      const s = document.createElement('script');
      s.src = src;
      s.async = true;
      s.onload = () => resolve();
      s.onerror = () => reject(new Error('无法加载 Pyodide 运行时，请确认网络连接正常'));
      document.head.appendChild(s);
    });
  }

  async function bootMainThreadFallback() {
    useMainThread = true;
    fail = '';
    setEngineLabel('正在加载 Python WebAssembly 运行时…', 'loading');
    mainBootPromise = (async () => {
      await loadExternalScript(PYODIDE_BASE + 'pyodide.js');
      setEngineLabel('正在加载 NumPy / SciPy 求解库…', 'loading');
      mainPy = await window.loadPyodide({
        indexURL: PYODIDE_BASE,
        packages: ['numpy', 'scipy'],
      });
      setEngineLabel('正在载入内置 BLDC PCB 热求解内核…', 'loading');
      const buf = decodeBase64ToBytes(THERMAL_ZIP_B64);
      mainPy.unpackArchive(buf, 'zip');
      mainPy.runPython(PYTHON_DISPATCH);
      isReady = true;
      setEngineLabel('FVM 引擎就绪', 'ready');
    })();
    try {
      await mainBootPromise;
    } catch (err) {
      engineFail(String(err && err.message ? err.message : err));
    }
  }

  function buildWorkerSource() {
    return \`
const PYODIDE_BASE = \${JSON.stringify(PYODIDE_BASE)};
const THERMAL_ZIP_B64 = \${JSON.stringify(THERMAL_ZIP_B64)};
let py;

function decodeB64(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function init() {
  postMessage({ status: '正在加载 Python WebAssembly 运行时…' });
  importScripts(PYODIDE_BASE + 'pyodide.js');
  postMessage({ status: '正在加载 NumPy / SciPy 求解库…' });
  py = await loadPyodide({
    indexURL: PYODIDE_BASE,
    packages: ['numpy', 'scipy'],
  });
  postMessage({ status: '正在载入内置 BLDC PCB 热求解内核…' });
  py.unpackArchive(decodeB64(THERMAL_ZIP_B64), 'zip');
  py.runPython(\${JSON.stringify(PYTHON_DISPATCH)});
}

const boot = init();
boot.then(
  () => postMessage({ ready: true }),
  (e) => postMessage({ fatal: String(e) })
);

let queue = Promise.resolve();
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    const { id, path, raw } = data;
    try {
      await boot;
      py.globals.set('_arg', raw);
      py.globals.set('_path', path);
      const result = py.runPython('dispatch(_path, _arg)');
      const fieldPy = py.runPython('take_fields()');
      if (fieldPy) {
        const u8 = fieldPy.toJs({ create_proxies: false });
        fieldPy.destroy();
        const copy = u8.slice();
        const ab = copy.buffer;
        postMessage({ id, result, fieldBuffer: ab }, [ab]);
      } else {
        postMessage({ id, result });
      }
    } catch (e) {
      postMessage({ id, error: String(e) });
    } finally {
      if (py && py.globals.has('_arg')) py.globals.delete('_arg');
    }
  });
};
\`;
  }

  function bootOffline() {
    fail = '';
    isReady = false;
    useMainThread = false;
    setEngineLabel('引擎加载中…', 'loading');

    try {
      if (workerUrl) URL.revokeObjectURL(workerUrl);
      const blob = new Blob([buildWorkerSource()], { type: 'application/javascript' });
      workerUrl = URL.createObjectURL(blob);
      w = new Worker(workerUrl);
    } catch (_securityErr) {
      bootMainThreadFallback();
      return;
    }

    w.onerror = () => {
      if (!isReady) {
        try { w.terminate(); } catch (_) {}
        w = null;
        bootMainThreadFallback();
      } else {
        engineFail('计算引擎运行异常，请刷新重试');
      }
    };

    w.onmessage = ({ data }) => {
      if (data.fatal) {
        if (!isReady) {
          try { w.terminate(); } catch (_) {}
          w = null;
          bootMainThreadFallback();
          return;
        }
        return engineFail(data.fatal);
      }
      if (data.status) {
        setEngineLabel(data.status, 'loading');
        return;
      }
      if (data.ready) {
        isReady = true;
        setEngineLabel('FVM 引擎就绪', 'ready');
        return;
      }
      const task = waiting.get(data.id);
      if (!task) return;
      waiting.delete(data.id);
      if (data.error) {
        task.reject(Error(data.error.split('\\n').filter(Boolean).at(-1)));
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

    if (useMainThread) {
      const p = path.slice(1);
      return new Promise((resolve, reject) => {
        mainQueue = mainQueue.then(async () => {
          try {
            await mainBootPromise;
            await new Promise((r) => setTimeout(r, 16));
            mainPy.globals.set('_arg', raw);
            mainPy.globals.set('_path', p);
            const resultStr = mainPy.runPython('dispatch(_path, _arg)');
            const fieldPy = mainPy.runPython('take_fields()');
            let fieldBuffer = null;
            if (fieldPy) {
              const u8 = fieldPy.toJs({ create_proxies: false });
              fieldPy.destroy();
              fieldBuffer = u8.slice().buffer;
            }
            resolve({
              ok: true,
              json: async () => {
                const parsed = JSON.parse(resultStr);
                if (fieldBuffer) parsed.fieldData = new Float32Array(fieldBuffer);
                return parsed;
              },
            });
          } catch (err) {
            const msg = String(err && err.message ? err.message : err);
            reject(Error(msg.split('\\n').filter(Boolean).at(-1)));
          } finally {
            if (mainPy && mainPy.globals.has('_arg')) mainPy.globals.delete('_arg');
          }
        });
      });
    }

    return new Promise((resolve, reject) => {
      const id = ++seq;
      waiting.set(id, { resolve, reject });
      w.postMessage({ id, path: path.slice(1), raw });
    });
  }

  function restartEngine() {
    if (w) {
      w.terminate();
      w = null;
    }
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
    document.querySelectorAll('[data-server-only="true"]').forEach((el) => {
      el.style.display = 'none';
    });
  });

  bootOffline();
})();
`;
}

function main() {
  runPython(['scripts/pack-thermal.py'], { cwd: ROOT });
  const indexHtml = fs.readFileSync(path.join(PUBLIC_DIR, 'index.html'), 'utf8');
  const stylesCss = ['styles.css', 'modal.css']
    .map(name => fs.readFileSync(path.join(PUBLIC_DIR, 'web', name), 'utf8')).join('\n');
  const thermalZipB64 = fs.readFileSync(path.join(PUBLIC_DIR, 'thermal.zip')).toString('base64');
  const sampleBldcB64 = fs
    .readFileSync(path.join(PUBLIC_DIR, 'sample', 'BLDC.zip'))
    .toString('base64');
  const appBundleJs = bundleAppJs();
  const bridgeJs = buildStandaloneBridge(thermalZipB64, sampleBldcB64);

  let html = indexHtml;
  // The SI dialog requires the native Windows engine. Keep offline HTML self-contained.
  html = html.replace(/<link\s+rel="stylesheet"\s+href="\/web\/signal-integrity\.css"\s*\/?>/i, '');
  html = html.replace(/<link\s+rel="stylesheet"\s+href="\/web\/modal\.css"\s*\/?>/i, '');

  // Replace external stylesheet link with inline <style>
  html = html.replace(
    /<link\s+rel="stylesheet"\s+href="\/web\/styles\.css"\s*\/?>/i,
    () => `<style>\n${stylesCss}\n</style>`
  );

  // Remove importmap (Three.js + OrbitControls are bundled directly into IIFE)
  html = html.replace(/<script\s+type="importmap">[\s\S]*?<\/script>/i, '');

  // Replace bridge.js + app.js external module tags with inline self-contained scripts
  html = html.replace(
    /<script\s+src="\/bridge\.js"><\/script>\s*<script\s+type="module"\s+src="\/web\/app\.js"><\/script>/i,
    () =>
      `<script>\n${escapeScriptContent(bridgeJs)}\n</script>\n<script>\n${escapeScriptContent(
        appBundleJs
      )}\n</script>`
  );

  // Sanity assertions: no lingering relative /web/, /vendor/, /bridge.js links
  for (const forbidden of ['/web/styles.css', '/web/modal.css', '/web/app.js', '/vendor/three', '/bridge.js']) {
    if (html.includes(forbidden)) {
      throw new Error(`Standalone HTML still contains external reference: ${forbidden}`);
    }
  }

  const outPublic = path.join(PUBLIC_DIR, 'BLDC_PCB_Thermal_v1.0.html');
  fs.writeFileSync(outPublic, html, 'utf8');

  const sizeKb = (Buffer.byteLength(html, 'utf8') / 1024).toFixed(1);
  console.log(`Built standalone single-file HTML (${sizeKb} KB):`);
  console.log(`  - ${outPublic}`);
}

main();
