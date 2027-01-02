import test from 'node:test';
import assert from 'node:assert/strict';
import { StateStore } from './state.js';
import { resetThermalScope, thermalJobRequest, thermalReuseReport } from './thermal-reuse.js';

test('desktop scope survives a preview or condition edit, and never enters project data', () => {
  const store = new StateStore();
  const project = store.state.project;
  const input = Object.freeze({heat: 2});
  const submit = (p = store.state.project) => thermalJobRequest(p, input, true)._thermal_cache_scope;
  assert.equal(thermalJobRequest(project, input, false), input);
  const initial = submit();
  assert.ok(initial);
  project.sources[0][6] *= 2;
  project.heat = 4;
  store.markProjectDirty();
  store.setBoardPreview({layers:4});
  assert.equal(submit(), initial);
  assert.notEqual(submit(structuredClone(project)), initial);
  store.setResult({t:[0]}, null, {}, input);
  const saved = store.serializeProject({includeSimulation:true});
  assert.ok(!saved.includes(initial) && !saved.includes('_thermal_cache_scope'));
  project.files = [...project.files];
  const imported = submit();
  assert.notEqual(imported, initial);
  project.submodel.reuse_cache = false;
  assert.equal(submit(), '');
  project.submodel.reuse_cache = true;
  const enabled = submit();
  assert.notEqual(enabled, imported);
  resetThermalScope(project);
  const retry = submit();
  assert.notEqual(retry, enabled);
  store.loadProject(JSON.parse(saved));
  assert.notEqual(submit(), retry);
});

test('accepted job diagnostics distinguish cross-job reuse from remaining factors and historical drawings', () => {
  const stats = {mesh_reused:true, assembly_reused:true, factor_reused:true, retained:false,
    reason:'同一工程', factor_detail:'稳态复用，瞬态重建', geometry_s:.002346, assembly_s:0, factor_s:.000001,
    solve_s:1.23456, total_s:1.25};
  const result = thermalReuseReport({independent_thermal:{active:true, job_cache:stats}})!;
  assert.equal(result.summary,'网格复用 · 矩阵复用 · 分解复用 ≥1 组');
  assert.match(result.detail,/稳态复用，瞬态重建 · 同一工程/);
  assert.match(result.kept,/未留存/);
  const partial = thermalReuseReport({runMode:'pulse', independent_thermal:{active:true,job_cache:{
    ...stats, numeric_builds:4, steady_factor_reused:true, transient_factor_reused:false}}})!;
  assert.match(partial.summary,/分解部分复用/);
  assert.match(partial.detail,/稳态有复用，瞬态无复用/);
  assert.equal(result.times,'网格 2.35 ms · 组装 0 ms · 分解 0.001 ms · 求解 1.235 s · 合计 1.25 s');
  const mixed = thermalReuseReport({mixed_mesh:{active:true, job_cache:{
    ...stats, board_operator_reused:true, assembly_reused:false, factor_reused:false, factor_s:null, geometry_s:-1, retained:true}}})!;
  assert.equal(mixed.summary,'网格复用 · 热网络矩阵重新组装 · 分解未复用');
  assert.match(mixed.detail,/板级热离散矩阵复用/);
  assert.match(mixed.kept,/需重新校验/);
  assert.match(mixed.times,/网格 — .*分解 —/);
  for (const mixed_mesh of [null, {active:true,mesh_reused:true}, {active:false,job_cache:stats},
    {active:true,job_cache:{...stats, factor_reused:'false'}}]) {
    assert.equal(thermalReuseReport({mixed_mesh}), null);
  }
});
