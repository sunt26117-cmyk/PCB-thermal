import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

const source = readFileSync(new URL('../bridge.js', import.meta.url), 'utf8');

test('mesh preview and resume use their own authenticated requests while cancellation targets the run', async () => {
  const api: Record<string, any> = {};
  const requests: Array<{ path: string, opts: any }> = [];
  let generation = 'one';
  const fetch = async (path: string, opts: any) => {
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
