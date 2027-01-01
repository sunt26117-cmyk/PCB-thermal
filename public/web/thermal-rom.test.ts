import assert from 'node:assert/strict';
import test from 'node:test';
import { StateStore } from './state.js';
import { thermalRomDiagnostics, thermalRomEligible, thermalRomRequest } from './thermal-rom.js';

test('new and older projects keep reduction off; desktop opt-in survives reload', () => {
  const store = new StateStore();
  assert.deepEqual(thermalRomRequest(store.state.project, true), {});
  for (const thermal_rom of [undefined, { enabled: 'true' }, { enabled: false }]) {
    store.loadProject({ thermal_rom });
    assert.equal(store.state.project.thermal_rom.enabled, false);
  }
  store.loadProject({ thermal_rom: { enabled: true } });
  const p = store.state.project;
  for (const runMode of ['steady', 'pulse']) {
    for (const mode of ['unit', 'load']) {
      assert.deepEqual(thermalRomRequest({ ...p, runMode, mode }, true), { thermal_rom: { enabled: true } });
    }
  }
  assert.deepEqual(thermalRomRequest(p, false), {});
});

test('request gating follows the active physics and whole-board mixed mesh', () => {
  const store = new StateStore();
  store.loadProject({ thermal_rom: { enabled: true } });
  const p = store.state.project;
  const mixed = { ...p, submodel: { enabled: true, smart_mesh: true } };
  assert.equal(thermalRomEligible(mixed, true), true);
  for (const project of [
    { ...p, runMode: 'multistage' }, { ...p, runMode: 'periodic' },
    { ...p, electrical: { enabled: true, action: 'ampacity' } },
    { ...p, electrical: { enabled: true, action: 'coupled' } },
    { ...p, electrical: { enabled: true, action: 'dc' } },
    { ...p, nonlinear: { enabled: true, copperK: { enabled: true } } },
    { ...p, nonlinear: { enabled: true, powerModels: { Q1: { kind: 'power_table' } } } },
    { ...p, focus: 5 }, { ...p, ecu: { enabled: true } },
    { ...mixed, submodel: { enabled: true, smart_mesh: false } }, { ...mixed, hybrid_primary: false },
    { ...mixed, environment: { mode: 'metal' } }, { ...mixed, heatsinkBlocks: [{ dynamic: true }] },
    { ...mixed, mode: 'unit' }, { ...mixed, packagePaths: { Q1: {} } },
  ]) {
    assert.deepEqual(thermalRomRequest(project, true), {});
    assert.equal(project.thermal_rom.enabled, true);
  }
});

test('diagnostics display model reuse and the full-order fallback including its reason', () => {
  const report = { active: true, status: 'hit', reason: '', rank: 9, new_ports: 0,
    operator_nodes: 330, build_s: 0, solve_s: .01, cache: 'disk', validation_error_pct: 0 };
  assert.deepEqual(thermalRomDiagnostics(), []);
  assert.deepEqual(thermalRomDiagnostics({ active: false, status: 'fallback', reason: '局部窗口' }),
    ['已回退至全阶求解', '局部窗口']);
  const summary = thermalRomDiagnostics(report).join(' ');
  for (const term of ['已复用', '降阶维数 9', '原系统节点 330', '新增端口 0', '缓存 磁盘', '建模 0 s',
    '求解 0.01 s', '验证样本误差 0%']) assert.ok(summary.includes(term));
  const fallback = thermalRomDiagnostics({ ...report, active: false, status: 'fallback',
    reason: '超出内存预算', validation_error_pct: null });
  assert.equal(fallback[0], '已回退至全阶求解');
  assert.ok(fallback.includes('超出内存预算'));
  assert.ok(fallback.includes('验证样本误差未评估'));
});
