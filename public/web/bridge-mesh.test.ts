import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('../bridge.js', import.meta.url), 'utf8');

test('a slow desktop startup cannot switch to the absent web worker and reconnects in place', async () => {
  const api: Record<string, any> = {};
  const status = {dataset:{} as Record<string, string>, textContent:''};
  const badge = {textContent:'v1.0'};
  const retry = {hidden:true, onclick:() => Promise.resolve()};
  const timers: number[] = [];
  let attempts = 0, workers = 0;
  const document = {
    getElementById: (id:string) => id === 'offline' ? status : id === 'retryDesktopEngine' ? retry : null,
    querySelector: (selector:string) => selector === '.header-brand .ver-tag' ? badge : null,
    querySelectorAll: () => [], addEventListener() {}
  };
  const fetch = async (path: string) => {
    if (path === '/health') return Response.json({service:'bldc-pcb-thermal-desktop', mode:'native-64bit'});
    assert.equal(path, '/api/native-info');
    if (++attempts === 1) throw new Error('slow startup');
    return Response.json({native:true, token:'private', cpus:2, build_label:'v1.0 L3 · 完整版'});
  };
  await runInNewContext(source, {
    window:api, document, fetch, AbortController, URLSearchParams,
    setTimeout(_fn:unknown,ms:number) {timers.push(ms);}, clearTimeout() {},
    Worker:class { constructor() { workers++; } }, location:{search:''}
  });
  assert.equal(workers, 0);
  assert.equal(status.dataset.state, 'error');
  assert.equal(badge.textContent, 'v1.0');
  assert.equal(retry.hidden, false);
  await assert.rejects(api.localRequest('/run', {}), /重新连接/);
  await Promise.all([retry.onclick(), api.restartThermalEngine()]);
  assert.equal(attempts, 2);
  assert.equal(api.__NATIVE_DESKTOP__, true);
  assert.equal(badge.textContent, 'v1.0 L3 · 完整版');
  assert.equal(status.dataset.state, 'ready');
  assert.equal(retry.hidden, true);
  assert.deepEqual(timers, [3000,120000,120000]);
  assert.equal(workers, 0);
});

test('the web server still selects the offline worker exactly once', async () => {
  const paths: string[] = [];
  const document = {getElementById:()=>null, querySelectorAll:()=>[], addEventListener(){}};
  const fetch = async (path:string) => Response.json(path === '/health' ?
    {service:'bldc-pcb-thermal'} : {native:false});
  await runInNewContext(source, {
    window:{}, document, fetch, AbortController, URLSearchParams, setTimeout, clearTimeout,
    Worker:class { constructor(path:string) { paths.push(path); } }, location:{search:''}
  });
  assert.deepEqual(paths, ['/worker.js']);
});

test('native thermal frames carry automatic window meshes and the unchanged packed board field', async () => {
  const api: Record<string, any> = {};
  const document = { getElementById: () => null, querySelectorAll: () => [], addEventListener() {} };
  const thermal = { xy: [[0, 0], [1, 0], [1, 1]], quad: [], tri: [[0, 1, 2]], temperature_C: [[42, 44, 42]] };
  const electric = { xy: thermal.xy, quad: [], tri: thermal.tri, voltage_V: [.02, 0, .01] };
  const auto_hybrid = { active: true, windows: [{ bounds_mm: [0, 0, 1, 1], thermal, electric, peak_C: 44 }] };
  const payload = new TextEncoder().encode(JSON.stringify({ auto_hybrid }));
  const field = new Float32Array([10, 12, 11]);
  const frame = new Uint8Array(4 + payload.length + field.byteLength);
  new DataView(frame.buffer).setUint32(0, payload.length, true);
  frame.set(payload, 4);
  frame.set(new Uint8Array(field.buffer), 4 + payload.length);
  const fetch = async (path: string, opts: any) => {
    if (path === '/health') return Response.json({ service: 'bldc-pcb-thermal-desktop', mode: 'native-64bit' });
    if (path === '/api/native-info') return Response.json({ native: true, token: 'test-session' });
    assert.match(path, /^\/api\/solve\/(run|submodel)$/);
    assert.deepEqual(JSON.parse(opts.body), { auto_hybrid: true });
    return new Response(frame, { headers: { 'Content-Type': 'application/octet-stream' } });
  };
  await runInNewContext(source, { window: api, fetch, document, AbortController, URLSearchParams, TextDecoder,
    setTimeout, clearTimeout });
  for (const path of ['/run', '/submodel']) {
    const response = await api.localRequest(path, { jobId: 'automatic', body: '{"auto_hybrid":true}' });
    const result = await response.json();
    assert.deepEqual(JSON.parse(JSON.stringify(result.auto_hybrid)), auto_hybrid);
    assert.deepEqual([...result.fieldData], [...field]);
  }
});

test('mesh preview and resume use their own authenticated requests while cancellation targets the run', async () => {
  const api: Record<string, any> = {};
  const requests: Array<{ path: string, opts: any }> = [];
  let generation = 'one';
  const fetch = async (path: string, opts: any) => {
    if (path === '/health') return Response.json({service:'bldc-pcb-thermal-desktop', mode:'native-64bit'});
    requests.push({ path, opts });
    if (path === '/api/native-info') return Response.json({ native: true, token: 'test-session' });
    if (path === '/api/projects/list') return Response.json({ items: [] });
    if (path === '/api/solve/run') {
      return new Promise<Response>((_, reject) => {
        opts.signal.addEventListener('abort', () => reject(opts.signal.reason), { once: true });
      });
    }
    if (path.startsWith('/api/mesh-preview?')) {
      return Response.json({ job_id: 'current', mesh_id: generation, paused: true, payload: { nodes: 25 } });
    }
    if (path === '/api/solve/resume') {
      if (opts.headers['X-Mesh-Id'] !== generation) return new Response('', { status: 409 });
      generation = 'two';
      return Response.json({ resumed: true });
    }
    assert.equal(path, '/api/solve/cancel');
    return Response.json({ cancelled: true });
  };
  const document = { getElementById: () => null, querySelectorAll: () => [], addEventListener() {} };
  await runInNewContext(source, { window: api, fetch, document, AbortController, URLSearchParams, setTimeout, clearTimeout });
  const original = api.localRequest('/run', { jobId: 'current', body: '{}' });
  assert.equal(api.getActiveSolverJobId(), 'current');
  await assert.rejects(api.readDesktopMesh('other', 'one'), { status: 409 });
  const signal = new AbortController().signal;
  const mesh = await api.readDesktopMesh('current', 'one', signal);
  assert.equal(mesh.payload.nodes, 25);
  assert.equal(requests[2].path, '/api/mesh-preview?job=current&mesh=one');
  assert.equal(requests[2].opts.signal, signal);
  assert.equal(requests[2].opts.headers['X-Desktop-Token'], 'test-session');
  assert.equal((await api.resumeDesktopMesh('current', 'one')).resumed, true);
  const opts = requests[3].opts;
  assert.equal(opts.method, 'POST');
  assert.deepEqual({ ...opts.headers }, {
    'X-Desktop-Token': 'test-session', 'X-Requested-With': 'BLDC-Thermal-Desktop',
    'X-Solver-Job': 'current', 'X-Mesh-Id': 'one',
  });
  await assert.rejects(api.resumeDesktopMesh('current', 'one'), { status: 409 });
  await assert.rejects(api.readDesktopMesh('current', 'one'), { status: 409 });
  await api.desktopProjectRequest('list');
  assert.equal(requests.at(-1)?.opts.headers['X-Desktop-Token'], 'test-session');
  assert.equal(requests.at(-1)?.opts.headers['X-Requested-With'], 'BLDC-Thermal-Desktop');
  assert.equal(requests.at(-1)?.opts.headers['X-Solver-Job'], undefined);
  assert.equal(api.getActiveSolverJobId(), 'current');
  api.restartThermalEngine();
  await assert.rejects(original, /计算已停止/);
  assert.equal(requests.at(-1)?.path, '/api/solve/cancel');
  assert.equal(requests.at(-1)?.opts.headers['X-Solver-Job'], 'current');
  assert.equal(api.getActiveSolverJobId(), null);
});
