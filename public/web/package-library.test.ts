import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BUILTIN_PACKAGE_MODELS,
  FOSTER_CONVERSION_TOLERANCE,
  PACKAGE_CONTACT_BOUNDARY,
  PACKAGE_LIBRARY_SCHEMA,
  PACKAGE_LIBRARY_VERSION,
  exportPackageLibrary,
  exportPackageModelCsv,
  mergePackageLibrary,
  normalizePackageModel,
  parsePackageLibrary,
} from './package-library.js';
import { BUK7Q6R0_CAUER } from './physics-utils.js';

const example = {
  id: 'example-cauer',
  name: '演示一阶器件',
  kind: 'cauer',
  boundary: PACKAGE_CONTACT_BOUNDARY,
  units: { r: 'K/W', c: 'J/K' },
  source: { kind: 'user', note: '教学参数' },
  rows: [[1.2, .04]],
};

test('the true built-in source is a frozen single drain-contact fit', () => {
  const [buk] = BUILTIN_PACKAGE_MODELS;
  assert.equal(buk.id, 'buk7q6r0-40h-fig5-fit');
  assert.equal(buk.boundary, PACKAGE_CONTACT_BOUNDARY);
  assert.equal(buk.source.kind, 'fit');
  assert.match(buk.source.reference, /assets\.nexperia\.com/);
  assert.deepEqual(buk.stages, BUK7Q6R0_CAUER);
  assert.equal(buk.stages.reduce((total, [r]) => total + r, 0), 2.3);
  assert.throws(() => { buk.stages[0][0] = 2; }, TypeError);
});

test('validate type, declared SI units, single contact, provenance and every row', () => {
  const make = (patch: object) => normalizePackageModel({ ...example, ...patch });
  const model = make({});
  assert.deepEqual(model.stages, [[1.2, .04]]);
  model.stages[0][0] = 7;
  assert.equal(model.rows[0][0], 1.2);
  assert.equal(example.rows[0][0], 1.2);
  assert.throws(() => make({ units: undefined }), /标准单位/);
  assert.throws(() => make({ units: { r: 'mK/W', c: 'J/K' } }), /标准单位/);
  assert.throws(() => make({ units: { r: 'K/W', c: 'J/K', tau: 's' } }), /标准单位/);
  assert.throws(() => make({ units: { r: 'K/W', tau: 's' } }), /标准单位/);
  assert.throws(() => make({ kind: 'foster', units: { r: 'K/W', tau: 'ms' } }), /标准单位/);
  assert.throws(() => make({ kind: 'other' }), /类型/);
  assert.throws(() => make({ boundary: 'junction_to_ambient' }), /仅支持单路/);
  assert.throws(() => make({ boundary: 'junction_to_multiple_contacts' }), /仅支持单路/);
  assert.throws(() => make({ source: { kind: 'manufacturer' } }), /资料出处/);
  assert.throws(() => make({ source: { kind: 'unknown' } }), /来源须标记/);
  assert.throws(() => make({ name: 'line\nbreak' }), /控制字符/);
  assert.throws(() => make({ rows: [] }), /1–6/);
  assert.throws(() => make({ rows: Array.from({ length: 7 }, () => [1, 1]) }), /1–6/);
  assert.equal(make({ rows: Array.from({ length: 6 }, () => [1, 1]) }).stages.length, 6);
  for (const value of ['0.1', true, null, NaN, Infinity, 0, -1]) {
    assert.throws(() => make({ rows: [[1, .1], [1, value]] }), /第 2 阶/);
  }
  assert.throws(() => make({ rows: [[1, .1], [1, 1, 1]] }), /第 2 阶/);
  assert.throws(() => make({ rows: [[1e200, 1e200]] }), /数值范围/);
});

test('CSV handles SI headers, BOM, CRLF and science notation', () => {
  const csv = '\ufeff"R_K_W","C_J_K"\r\n\r\n "1.2", 4E-2\r\n';
  const [cauer] = parsePackageLibrary(csv, { id: 'demo', name: '演示' });
  assert.equal(cauer.kind, 'cauer');
  assert.equal(cauer.source.kind, 'user');
  assert.deepEqual(cauer.rows, [[1.2, .04]]);
  assert.throws(() => parsePackageLibrary('0.7,0.04\n'), /CSV 首行/);
  assert.throws(() => parsePackageLibrary('R_K_W,tau_ms\n0.7,10\n'), /CSV 首行/);
  assert.throws(() => parsePackageLibrary('R_K_W,C_J_K\n0x12,0.4\n'), /十进制/);
  assert.throws(() => parsePackageLibrary('R_K_W,C_J_K\n0.7,0.4,1\n'), /十进制/);
  assert.throws(() => parsePackageLibrary('R_K_W,tau_s\n0.7,0.4\n', { kind: 'cauer' }), /标题/);
  assert.throws(() => parsePackageLibrary('R_K_W,tau_s\n0.7,0.4\n1.1,-1\n'), /第 2 阶/);
});

test('Foster tau and explicit capacitance convert the same data with bounded error', () => {
  const tau = parsePackageLibrary('R_K_W,tau_s\n0.125,.000125\n0.5,.01\n1,.25\n')[0];
  const c = parsePackageLibrary('R_K_W,Foster_C_J_K\n0.125,.001\n0.5,.02\n1,.25\n')[0];
  assert.deepEqual(tau.stages, c.stages);
  assert.deepEqual(c.conversion, { inputStages: 3, outputStages: 3, maxRelativeError: tau.conversion?.maxRelativeError });
  assert.ok(tau.conversion!.maxRelativeError < FOSTER_CONVERSION_TOLERANCE);
  assert.deepEqual(parsePackageLibrary(exportPackageModelCsv(c))[0], c);
  assert.deepEqual(parsePackageLibrary(exportPackageModelCsv(tau))[0], tau);
  const implicitKind = parsePackageLibrary('R_K_W,C_J_K\n.125,.001\n.5,.02\n1,.25\n', { kind: 'foster' })[0];
  assert.deepEqual(implicitKind, c);
  const duplicate = parsePackageLibrary('R_K_W,tau_s\n.125,.01\n.5,.01\n')[0];
  assert.equal(duplicate.conversion?.inputStages, 2);
  assert.equal(duplicate.conversion?.outputStages, 1);
  assert.ok(Math.abs(duplicate.stages[0][0] - .625) < 1e-12);
  assert.throws(() => parsePackageLibrary('R_K_W,tau_s\n1,1e-12\n1,1\n1,1e12\n'), /误差超限|数值病态/);
});

test('a versioned library round-trips coefficients without trusting imported derived stages', () => {
  const [foster] = parsePackageLibrary('R_K_W,tau_s\n.7,.01\n1.2,.1\n', {
    id: 'foster',
    source: { kind: 'fit', reference: '用户提交的曲线拟合报告，图 2' },
  });
  const models = mergePackageLibrary([], [example, foster]);
  const exported = exportPackageLibrary(models);
  const raw = JSON.parse(exported);
  assert.equal(raw.schema, PACKAGE_LIBRARY_SCHEMA);
  assert.equal(raw.version, PACKAGE_LIBRARY_VERSION);
  assert.ok(!Object.hasOwn(raw.models[1], 'stages'));
  assert.ok(!Object.hasOwn(raw.models[1], 'conversion'));
  raw.models[1].stages = [[99, 99]];
  raw.models[1].conversion = { maxRelativeError: 0 };
  assert.deepEqual(parsePackageLibrary(JSON.stringify(raw)), models);
  assert.deepEqual(parsePackageLibrary(JSON.stringify(example)), [models[0]]);
  assert.deepEqual(parsePackageLibrary(JSON.stringify([example])), [models[0]]);
  assert.deepEqual(parsePackageLibrary(exportPackageLibrary([])), []);
  assert.throws(() => parsePackageLibrary(JSON.stringify({ ...raw, schema: 'other' })), /类型不匹配/);
  assert.throws(() => parsePackageLibrary(JSON.stringify({ ...raw, version: 2 })), /不支持.*版本/);
  assert.throws(() => parsePackageLibrary(JSON.stringify({ ...raw, version: '1' })), /不支持.*版本/);
  assert.throws(() => parsePackageLibrary('{"models":[]}'), /不支持.*版本/);
  assert.throws(() => parsePackageLibrary('{"models":['), /JSON 格式/);
});

test('user library merge is atomic, idempotent and protects the built-in identity', () => {
  const installed = mergePackageLibrary([], [example]);
  const duplicate = mergePackageLibrary(installed, [example]);
  assert.deepEqual(duplicate, installed);
  assert.notEqual(duplicate[0], installed[0]);
  assert.throws(() => mergePackageLibrary(installed, [{ ...example, rows: [[4, .04]] }]), /ID 已存在/);
  assert.throws(() => parsePackageLibrary(JSON.stringify([example, example])), /ID 重复/);
  assert.throws(() => mergePackageLibrary(installed, BUILTIN_PACKAGE_MODELS), /内置模型 ID/);
  assert.equal(installed[0].stages[0][0], 1.2);
});
