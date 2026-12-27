// Run solver verification against the same local Pyodide used by the Web worker.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const root = fileURLToPath(new URL('..', import.meta.url));
const runtime = process.env.PCB_THERMAL_PYODIDE_DIR;
const cases = process.argv.slice(2);
if (!runtime || !cases.length) {
  throw Error('Set PCB_THERMAL_PYODIDE_DIR and supply verify_*.py filenames or a V15 mesh mode.');
}
const indexURL = path.resolve(runtime) + path.sep;
const { loadPyodide } = createRequire(import.meta.url)(path.join(indexURL, 'pyodide.js'));
const py = await loadPyodide({ indexURL, packages: ['numpy', 'scipy'] });
if (py.version !== '0.27.7') throw Error(`Unexpected Pyodide version ${py.version}`);
py.unpackArchive(new Uint8Array(fs.readFileSync(path.join(root, 'public/thermal.zip'))), 'zip');
for (const name of fs.readdirSync(path.join(root, 'solver')).filter(p => /^verify_.*\.py$/.test(p))) {
  py.FS.writeFile(name, fs.readFileSync(path.join(root, 'solver', name)));
}
py.runPython('import engine, wasm_support, scipy, numpy, runpy, sys');
for (const item of cases) {
  const mesh = ['quadtree', 'full_fine'].includes(item);
  if (!mesh && !/^verify_[a-z_]+\.py$/.test(item)) throw Error(`Invalid case ${item}`);
  const name = mesh ? 'verify_adaptive.py' : item;
  const argv = mesh ? [name, item] : [name];
  const before = py._module.HEAPU8.buffer.byteLength;
  const started = performance.now();
  py.runPython(`
sys.argv = ${JSON.stringify(argv)}
try:
    runpy.run_path(${JSON.stringify(name)}, run_name='__main__')
except SystemExit as status:
    if status.code not in (None, 0):
        raise
`);
  console.log(JSON.stringify({
    case: item,
    pyodide: py.version,
    seconds: (performance.now() - started) / 1000,
    wasmBeforeMiB: before / 2 ** 20,
    wasmHighWaterMiB: py._module.HEAPU8.buffer.byteLength / 2 ** 20,
  }));
}
