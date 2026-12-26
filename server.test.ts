import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import type { AddressInfo } from 'node:net';
import { createApp } from './server';

test('Express server serves HTML, worker assets, health check, and thermal bundle', async () => {
  const app = createApp();
  const server = await new Promise<ReturnType<typeof app.listen>>((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
  });

  try {
    const { port } = server.address() as AddressInfo;
    const baseUrl = `http://127.0.0.1:${port}`;

    // Health endpoint
    const healthRes = await fetch(`${baseUrl}/health`);
    assert.equal(healthRes.status, 200);
    const healthJson = await healthRes.json();
    assert.deepEqual(healthJson, { ok: true, service: 'bldc-pcb-thermal', version: '1.0.0' });

    // Root HTML matches metadata.json and wires /bridge.js
    const metadata = JSON.parse(
      fs.readFileSync(path.resolve('metadata.json'), 'utf-8')
    );
    const htmlRes = await fetch(`${baseUrl}/`);
    assert.equal(htmlRes.status, 200);
    const html = await htmlRes.text();
    assert.ok(html.includes(`<title>${metadata.name}</title>`));
    assert.ok(html.includes(metadata.description));
    assert.ok(html.includes('<script src="/bridge.js"></script>'));

    // Local Three.js ESM bundle & addons (zero CDN)
    const threeRes = await fetch(`${baseUrl}/vendor/three/three.module.js`);
    assert.equal(threeRes.status, 200);
    await threeRes.arrayBuffer();
    const orbitRes = await fetch(`${baseUrl}/vendor/three/addons/controls/OrbitControls.js`);
    assert.equal(orbitRes.status, 200);
    await orbitRes.arrayBuffer();
    const roomEnvRes = await fetch(`${baseUrl}/vendor/three/addons/environments/RoomEnvironment.js`);
    assert.equal(roomEnvRes.status, 200);
    await roomEnvRes.arrayBuffer();

    // Worker and bridge JS files
    const bridgeRes = await fetch(`${baseUrl}/bridge.js`);
    assert.equal(bridgeRes.status, 200);
    const bridgeJs = await bridgeRes.text();
    assert.ok(bridgeJs.includes("'/worker.js'"));
    assert.ok(bridgeJs.includes("'/worker.js?runtime=local'"));

    const workerRes = await fetch(`${baseUrl}/worker.js`);
    assert.equal(workerRes.status, 200);
    const workerJs = await workerRes.text();
    assert.ok(workerJs.includes('loadPyodide'));
    assert.ok(workerJs.includes("fetch('/thermal.zip')"));

    // Thermal ZIP bundle has valid ZIP magic header (PK\x03\x04) and non-trivial size
    const zipRes = await fetch(`${baseUrl}/thermal.zip`);
    assert.equal(zipRes.status, 200);
    const zipBuf = Buffer.from(await zipRes.arrayBuffer());
    assert.ok(zipBuf.length > 50_000);
    assert.equal(zipBuf[0], 0x50);
    assert.equal(zipBuf[1], 0x4b);
    assert.equal(zipBuf[2], 0x03);
    assert.equal(zipBuf[3], 0x04);

    // Sample BLDC.zip is downloadable
    const sampleRes = await fetch(`${baseUrl}/sample/BLDC.zip`);
    assert.equal(sampleRes.status, 200);
    const sampleBuf = Buffer.from(await sampleRes.arrayBuffer());
    assert.equal(sampleBuf[0], 0x50);
    assert.equal(sampleBuf[1], 0x4b);

    // Self-contained standalone single-file HTML download
    const dlRes = await fetch(`${baseUrl}/download/BLDC_PCB_Thermal_v1.0.html`);
    assert.equal(dlRes.status, 200);
    assert.ok((dlRes.headers.get('content-disposition') || '').includes('BLDC_PCB_Thermal_v1.0.html'));
    const dlHtml = await dlRes.text();
    assert.ok(dlHtml.length > 500_000, 'Standalone HTML should include bundled Three.js + thermal.zip');
    assert.ok(dlHtml.includes('__STANDALONE_HTML__'));
    assert.ok(dlHtml.includes('__SAMPLE_BLDC_ZIP_B64__'));
    assert.ok(!dlHtml.includes('/web/styles.css'));
    assert.ok(!dlHtml.includes('/vendor/three'));

    // Native 64-bit Windows Desktop & EXE Kit download
    const kitRes = await fetch(`${baseUrl}/download/BLDC_PCB_Thermal_Windows_EXE_Kit.zip`);
    assert.equal(kitRes.status, 200);
    assert.ok(
      (kitRes.headers.get('content-disposition') || '').includes(
        'BLDC_PCB_Thermal_Windows_EXE_Kit.zip'
      )
    );
    const kitBuf = Buffer.from(await kitRes.arrayBuffer());
    assert.ok(kitBuf.length > 200_000, 'Windows EXE Kit ZIP should include solver, UI, and offline Three.js');
    assert.equal(kitBuf[0], 0x50);
    assert.equal(kitBuf[1], 0x4b);

    // Unknown route returns 404
    const notFound = await fetch(`${baseUrl}/does-not-exist`);
    assert.equal(notFound.status, 404);
    await notFound.arrayBuffer();
  } finally {
    server.closeAllConnections();
    await new Promise<void>((resolve, reject) =>
      server.close((err) => (err ? reject(err) : resolve()))
    );
  }
});
