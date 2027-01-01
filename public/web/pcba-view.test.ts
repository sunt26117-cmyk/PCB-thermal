import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import { connectPreviewPicking } from './pcba-preview.js';
import { PcbaAssembly } from './pcba-view.js';
import { PCBViewer3D } from './viewer3d.js';

const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];

function triangle(id: string, ref: string, x: number, y: number, z: number, color = '#235689') {
  return {
    id, ref, name: id, color,
    vertices: [x, y, z, x + 1, y, z, x, y + 1, z], indices: [0, 1, 2],
    bounds: [x, y, z, x + 1, y + 1, z],
  };
}

function fixture() {
  return {
    parts: [triangle('board', '', 0, 0, 0), triangle('body', 'U1', 10, 5, 3), triangle('pin', 'u1', 10, 5, -0.5),
      triangle('connector', 'J1', 10, 5, -2), triangle('conflict', 'U1', 8, 5, 2),
      triangle('unnamed', '', 12, 5, 2), triangle('unnamed-2', '', 14, 5, 2),
      triangle('unmatched', 'U9', 16, 5, 2), triangle('unmatched-pin', 'U9', 16, 5, 1)],
    board_id: 'board', matrix: [...identity], visible: true, selected_id: 'body',
    matches: { body: { method: 'reference', ref: 'U1' }, pin: { method: 'step', ref: 'u1' },
      conflict: { method: 'conflict', ref: 'U1' }, unnamed: { method: 'step', ref: 'SOIC-8' },
      'unnamed-2': { method: 'step', ref: 'SOIC-8' }, unmatched: { method: 'unmatched', ref: 'U9' },
      'unmatched-pin': { method: 'unmatched', ref: 'U9' } },
  };
}

test('sets a rotated and translated STEP instance in PCB viewer coordinates at 1×', () => {
  const view = new PcbaAssembly();
  const shift = 10_000_000;
  const board = triangle('board', '', shift + 10, shift + 5, shift);
  const part = triangle('top', 'U1', shift + 10, shift + 5, shift + 0.25);
  const matrix = [0, 1, 0, 4 - shift, -1, 0, 0, 14 + shift, 0, 0, 1, -shift];
  view.setModel({ parts: [board, part], board_id: board.id, matrix }, 20, 12);
  view.layout(true, -1, 2, 0, 0);
  assert.deepEqual([...view.parts.keys()], ['top']);
  const mesh = view.parts.get('top');
  const origin = new THREE.Vector3().fromBufferAttribute(mesh.geometry.attributes.position, 0);
  const next = new THREE.Vector3().fromBufferAttribute(mesh.geometry.attributes.position, 1);
  assert.deepEqual(mesh.localToWorld(origin).toArray(), [-1, 0.25, 2]);
  assert.deepEqual(mesh.localToWorld(next).toArray(), [-1, 0.25, 3]);
  view.dispose();
});

test('overlays every PCB section once and supports detached models in the complete preview', () => {
  const view = new PcbaAssembly();
  const pcba = fixture();
  pcba.parts.push(triangle('board-extension', '', 1, 2, 0));
  const boardIds = ['board', 'board-extension'];
  view.setModel({ ...pcba, board_ids: boardIds }, 20, 12);
  assert.ok(!view.parts.has('board'));
  assert.ok(!view.parts.has('board-extension'));
  const body = view.parts.get('body');
  view.setModel({ ...pcba, board_ids: [...boardIds].reverse() }, 20, 12);
  assert.equal(view.parts.get('body'), body);
  boardIds.pop();
  view.setModel({ ...pcba, board_ids: boardIds }, 20, 12);
  assert.ok(view.parts.has('board-extension'));

  view.setModel({ ...pcba, board_ids: boardIds, detached: true }, 20, 12);
  view.layout(true, -1, 2, 0, 0);
  assert.equal(view.parts.size, 0);
  assert.equal(view.group.visible, false);
  view.setModel({ ...pcba, board_ids: [], detached: false }, 20, 12);
  assert.ok(view.parts.has('board'));
  assert.ok(view.parts.has('board-extension'));
  view.dispose();
});

test('holds same-reference bodies together during explode, respects solo and highlights only linked parts', () => {
  const view = new PcbaAssembly();
  const pcba = fixture();
  view.setModel(pcba, 20, 12);
  view.layout(true, -1, 4, 7, -7);
  const body = view.parts.get('body');
  const pin = view.parts.get('pin');
  const connector = view.parts.get('connector');
  const conflict = view.parts.get('conflict');
  assert.equal(body.position.y, 10);
  assert.equal(pin.position.y, 6.5);
  assert.equal(connector.position.y, -9);
  assert.equal(body.material.color.getHexString(), '54edda');
  assert.equal(pin.material.color.getHexString(), '54edda');
  assert.equal(conflict.material.color.getHexString(), '235689');
  assert.ok(view.coversSource(' U1 ', 0));
  assert.ok(!view.coversSource('J1', 3));
  assert.equal(view.bounds('body').max.y, 10);
  assert.equal(view.bounds('body').min.y, 6.5);

  view.setSelection('unnamed');
  assert.equal(body.material.color.getHexString(), '235689');
  assert.equal(view.parts.get('unnamed').material.color.getHexString(), '54edda');
  assert.equal(view.parts.get('unnamed-2').material.color.getHexString(), '235689');
  view.setSelection('unmatched');
  assert.equal(view.parts.get('unmatched-pin').material.color.getHexString(), '54edda');
  assert.ok(!view.coversSource('U9', 0));
  view.setSelection(null);
  assert.equal(view.parts.get('unmatched-pin').material.color.getHexString(), '235689');

  view.layout(true, 3, 4, 7, -7);
  assert.equal(body.visible, false);
  assert.equal(pin.visible, false);
  assert.equal(connector.visible, true);
  assert.equal(view.bounds('body'), null);
  assert.ok(!view.coversSource('U1', 0));
  view.visible = false;
  view.layout(true, -1, 4, 7, -7);
  assert.equal(view.group.visible, false);
  view.dispose();
});

test('translates flex-mounted parts together onto the overlay while keeping the complete STEP preview native', () => {
  const parts = [triangle('board', '', 0, 0, 0.75), triangle('flex', '', 0, 0, -0.75),
    triangle('package', 'U2', 10, 5, -0.5), triangle('pad', 'u2', 10, 5, -0.75),
    triangle('other-side', 'U3', 12, 5, -1.25)];
  const pcba = {
    parts, board_id: 'board', board_ids: ['board', 'flex'], matrix: identity, selected_id: 'pad',
    matches: {
      package: { method: 'step', ref: 'U2', side: 'top', mount_shift_mm: 1.5 },
      pad: { method: 'step', ref: 'u2', side: 'bottom', mount_shift_mm: 0 },
      'other-side': { method: 'step', ref: 'U3', side: 'bottom', mount_shift_mm: -0.25 },
    },
  };
  const main = new PcbaAssembly();
  main.setModel(pcba, 20, 12);
  main.layout(true, -1, 4, 3, -3);
  assert.deepEqual([...main.parts.values()].map(mesh => [mesh.position.y, mesh.userData.layer]),
    [[4, 0], [3.75, 0], [-4.5, 3]]);
  assert.equal(main.parts.get('package').material.color.getHexString(), '54edda');
  assert.equal(main.parts.get('pad').material.color.getHexString(), '54edda');
  main.layout(true, 0, 4, 0, 0);
  assert.deepEqual([...main.parts.values()].map(mesh => [mesh.position.y, mesh.visible]),
    [[1, true], [0.75, true], [-1.5, false]]);

  const preview = new PcbaAssembly();
  preview.setModel({ ...pcba, board_id: null, board_ids: [], detached: false, visible: true }, 20, 12);
  preview.layout(true, -1, 2, 0, 0);
  assert.deepEqual([...preview.parts.values()].map(mesh => mesh.position.y), [0.75, -0.75, -0.5, -0.75, -1.25]);
  assert.equal(preview.parts.get('package').material.color.getHexString(), '54edda');
  assert.equal(preview.parts.get('pad').material.color.getHexString(), '54edda');
  main.dispose();
  preview.dispose();
});

test('STEP preview reports a hit on click and ignores orbit gestures and cancelled pointers', () => {
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(0.2, 10, 0.8);
  camera.lookAt(0.2, 0, 0.8);
  const assembly = new PcbaAssembly();
  assembly.setModel({ ...fixture(), board_ids: [] }, 20, 12);
  assembly.layout(true, -1, 2, 0, 0);
  const canvas = Object.assign(new EventTarget(), {
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }),
  });
  const ids: string[] = [];
  const disconnect = connectPreviewPicking(canvas, camera, assembly, (id: string) => ids.push(id));
  function pointer(type: string, x = 50, button = 0) {
    canvas.dispatchEvent(Object.assign(new Event(type), { pointerId: 1, button, clientX: x, clientY: 50 }));
  }
  pointer('pointerdown');
  pointer('pointerup');
  assert.deepEqual(ids, ['body']);
  pointer('pointerdown');
  pointer('pointermove', 65);
  pointer('pointerup');
  pointer('pointerdown');
  pointer('pointercancel');
  pointer('pointerup');
  pointer('pointerdown', 50, 2);
  pointer('pointerup', 50, 2);
  assert.deepEqual(ids, ['body']);
  disconnect();
  pointer('pointerdown');
  pointer('pointerup');
  assert.deepEqual(ids, ['body']);
  assembly.dispose();
});

test('selects the nearest unoccluded visible CAD part and releases geometry when it is replaced', () => {
  const view = new PcbaAssembly();
  const pcba = fixture();
  view.setModel(pcba, 20, 12);
  view.layout(true, -1, 2, 0, 0);
  const ray = new THREE.Raycaster(new THREE.Vector3(0.2, 10, 0.8), new THREE.Vector3(0, -1, 0));
  assert.equal(view.pick(ray), 'body');
  assert.equal(view.pick(ray, 6), null);
  view.layout(true, 1, 2, 0, 0);
  assert.equal(view.pick(ray), 'connector');
  view.layout(false, -1, 2, 0, 0);
  assert.equal(view.pick(ray), null);

  const mesh = view.parts.get('body');
  let disposals = 0;
  mesh.geometry.addEventListener('dispose', () => disposals++);
  mesh.material.addEventListener('dispose', () => disposals++);
  view.setModel({ ...pcba, selected_id: 'connector' }, 20, 12);
  assert.equal(view.parts.get('body'), mesh);
  assert.equal(disposals, 0);
  pcba.matrix[3] = 5;
  view.setModel(pcba, 20, 12);
  assert.notEqual(view.parts.get('body'), mesh);
  assert.equal(disposals, 2);
  view.setModel(null, 20, 12);
  assert.equal(view.group.children.length, 0);
  assert.equal(view.parts.size, 0);
});

test('viewer dispatches PCBA picks and preserves board picking for exposed PCB', () => {
  const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
  camera.position.set(0.2, 10, 0.8);
  camera.lookAt(0.2, 0, 0.8);
  camera.updateMatrixWorld();
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(20, 12).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
  mesh.userData.layerIdx = 0;
  const assembly = new PcbaAssembly();
  assembly.setModel(fixture(), 20, 12);
  assembly.layout(true, -1, 2, 0, 0);

  const viewer = Object.assign(Object.create(PCBViewer3D.prototype), {
    camera, pcbaAssembly: assembly, raycaster: new THREE.Raycaster(),
    stackInfo: { w: 20, h: 12 }, layerEntries: [{ mesh }],
    renderer: { domElement: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 100, height: 100 }) } },
    pickMarker: new THREE.Object3D(), pickRing: new THREE.Object3D(), pickGroup: new THREE.Group(),
    controls: { target: new THREE.Vector3(0.2, 0, 0.8), minDistance: 2, update: () => {} },
    requestRender: () => {},
  });
  const picks: unknown[] = [];
  viewer.onPick = (value: unknown) => picks.push(value);
  const target = new EventTarget();
  target.addEventListener('pcba-pick', event => picks.push((event as CustomEvent).detail));
  const before = Object.getOwnPropertyDescriptor(globalThis, 'window');
  Object.defineProperty(globalThis, 'window', { value: target, configurable: true });
  try {
    viewer._handlePick({ clientX: 50, clientY: 50 });
    assert.deepEqual(picks, [{ id: 'body' }]);
    const initialCameraPosition = camera.position.clone();
    assert.ok(viewer.focusPcbaPart('body'));
    assert.deepEqual(viewer.controls.target.toArray(), [0.5, 1.25, 0.5]);
    camera.position.copy(initialCameraPosition);
    camera.updateMatrixWorld();
    assembly.layout(false, -1, 2, 0, 0);
    viewer._handlePick({ clientX: 50, clientY: 50 });
    assert.equal(picks.length, 2);
    assert.equal((picks[1] as { layer: number }).layer, 1);
    assert.equal((picks[1] as { tempC: number | null }).tempC, null);
  } finally {
    if (before) Object.defineProperty(globalThis, 'window', before);
    else Reflect.deleteProperty(globalThis, 'window');
    assembly.dispose();
    mesh.geometry.dispose();
    mesh.material.dispose();
  }
});
