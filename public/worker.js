const localRuntime = new URL(location.href).searchParams.get('runtime') === 'local';
const PYODIDE_BASE = localRuntime ? new URL('/runtime/pyodide/', location.origin).href
  : 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
let py;

async function init() {
  postMessage({ status: '正在加载 Python WebAssembly 运行时…' });
  importScripts(PYODIDE_BASE + 'pyodide.js');
  postMessage({ status: '正在加载 NumPy / SciPy 求解库…' });
  py = await loadPyodide({
    indexURL: PYODIDE_BASE,
    packages: ['numpy', 'scipy'],
  });
  postMessage({ status: '正在载入 BLDC PCB 热求解内核…' });
  const res = await fetch('/thermal.zip');
  if (!res.ok) {
    throw new Error('无法加载求解器压缩包 (' + res.status + ')');
  }
  const buf = new Uint8Array(await res.arrayBuffer());
  py.unpackArchive(buf, 'zip');
  py.runPython(`
import json
import engine
import submodel
import wasm_support
from intake import archive, parts

def dispatch(path, raw):
    engine.LAST_FIELD_BYTES = None
    try:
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
    except Exception:
        engine.LAST_FIELD_BYTES = None
        raise

def take_fields():
    buf = engine.LAST_FIELD_BYTES
    engine.LAST_FIELD_BYTES = None
    return buf
`);
}

let boot = init();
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
        let u8;
        try {
          u8 = fieldPy.toJs({ create_proxies: false });
        } finally {
          fieldPy.destroy();
        }
        let ab = u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength
          ? u8.buffer : u8.slice().buffer;
        let compressed = false;
        if (data.gzip && typeof CompressionStream !== 'undefined' && ab.byteLength >= 262144) {
          try {
            const stream = new Blob([ab]).stream().pipeThrough(new CompressionStream('gzip'));
            const packed = await new Response(stream).arrayBuffer();
            if (packed.byteLength < ab.byteLength) {
              ab = packed;
              compressed = true;
            }
          } catch (_) {
            compressed = false;
          }
        }
        postMessage({ id, result, fieldBuffer: ab, compressed }, [ab]);
      } else {
        postMessage({ id, result });
      }
    } catch (e) {
      try {
        if (py) py.runPython('engine.LAST_FIELD_BYTES = None');
      } catch (_) {}
      postMessage({ id, error: String(e) });
    } finally {
      if (py) {
        if (py.globals.has('_arg')) py.globals.delete('_arg');
        if (py.globals.has('_path')) py.globals.delete('_path');
      }
    }
  });
};
