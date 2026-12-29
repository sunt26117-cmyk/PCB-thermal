import assert from 'node:assert/strict';
import test from 'node:test';
import { handles, hitMarker, labelBox, markerRect, moveRect, resizeRect } from './canvas-geometry.js';
import { PCBEditor2D } from './canvas2d.js';

function state() {
  const port = { layer: 1, x_mm: 50, y_mm: 10, w_mm: 6, h_mm: 6 };
  return {
    view: { activeLayer: 0, networkIndex: 0, tool2d: 'select', selectedItem: null, snap2d: .5 },
    project: {
      w: 100, h: 50, layers: 2, vias: [[90, 40, .2]], files: [], sourcePads: {},
      sources: [['Q', 1, 10, 10, 6, 4, 1]], probes: [['P', 1, 20, 10, 1, 1]],
      pads: [[1, 30, 10, 4, 4, 800]], heatsinkBlocks: [{ pads: [[1, 40, 10, 4, 4, 800]] }],
      electrical: {
        enabled: true, thermal_mode: 'region', region_mm: [70, 10, 6, 6],
        ports: [port, {via_index: 0}], rects: [{...port, x_mm: 60}],
        additional_networks: [{ ports: [{...port, x_mm: 80}] }],
      },
    },
  };
}

test('all seven marker types use active layer, electrical network and manual copper visibility', () => {
  const st = state();
  const pick = (x: number) => hitMarker(st, x, 10, 4);
  const kinds = ['source','probe','pad','heatsink','el_port','el_rect','el_region'];
  kinds.forEach((kind, index) => assert.deepEqual(pick(10+10*index), { kind, index: 0 }));
  st.view.networkIndex = 1;
  assert.equal(pick(50), null);
  assert.equal(pick(80)?.kind, 'el_port');
  st.project.files.push({name:'top.gtl'});
  assert.equal(pick(60), null);
  st.view.activeLayer = 1;
  assert.equal(pick(10), null);
  assert.equal(pick(70)?.kind, 'el_region');
  st.project.electrical.thermal_mode = 'smart';
  assert.equal(pick(70), null);
});

test('small targets remain selectable over copper, bound sources, via ports and multi-pad blocks stay locked', () => {
  const st = state();
  st.project.electrical.rects[0].x_mm = 10;
  st.project.electrical.rects[0].w_mm = 19;
  st.project.sourcePads.Q = [{ w: 1, h: 1, dx: 0, dy: 0 }];
  st.project.heatsinkBlocks[0].pads.push([1, 41, 10, 1, 1, 800]);
  for (const [x, y, kind] of [[10,10,'source'], [90,40,'el_port'], [40,10,'heatsink']]) {
    const hit = hitMarker(st,x,y,5);
    assert.equal(hit.kind, kind);
    const r = markerRect(st, hit);
    assert.equal(r.locked, true);
    assert.deepEqual(handles(r, 4), []);
  }
});

test('resize holds opposite edges fixed in Y-up coordinates, clamps to board and cannot invert', () => {
  const rect = { x: 10, y: 9, a: 4, c: 6 };
  const positions = handles(rect, 10);
  assert.equal(positions.length, 8);
  for (const {dir} of positions) {
    const r = resizeRect(rect,dir,1,-2,100,50);
    assert.equal(r.x-r.a/2, dir.includes('w') ? 9 : 8);
    assert.equal(r.x+r.a/2, dir.includes('e') ? 13 : 12);
    assert.equal(r.y-r.c/2, dir.includes('s') ? 4 : 6);
    assert.equal(r.y+r.c/2, dir.includes('n') ? 10 : 12);
  }
  assert.deepEqual(resizeRect(rect,'nw',-90,90,100,50),{x:6,y:28,a:12,c:44});
  assert.deepEqual(resizeRect(rect,'se',-90,90,100,50),{x:8.05,y:11.95,a:.1,c:.1});
  assert.deepEqual(resizeRect(rect,'ne',.31,.26,100,50,.5),{x:10.25,y:9.25,a:4.5,c:6.5});
  assert.deepEqual(moveRect(rect,100,-5,100,50,.5),{x:98,y:3,a:4,c:6});
  assert.deepEqual(moveRect(rect,4.86,3.27,100,50,.1),{x:4.9,y:3.3,a:4,c:6});
});

test('labels avoid neighbours near the viewport corners and stay inside the canvas', () => {
  const used = [];
  const boxes = [labelBox(used,118,-5,50,14,120,90), labelBox(used,113,-5,50,14,120,90),
    labelBox(used,-8,95,150,14,120,90)];
  for (const b of boxes) {
    assert.ok(b && b.x >= 0 && b.y >= 0 && b.x+b.width <= 120 && b.y+b.height <= 90);
  }
  assert.ok(Math.abs(boxes[0].y-boxes[1].y) >= 14);
});

// Exercise real pointer handlers with CSS pixel offsets and inverted Y.
function harness() {
  const listeners = new Map();
  const commits = [], menus = [], created = [];
  const editor = Object.create(PCBEditor2D.prototype);
  const st = state();
  Object.assign(editor, {
    stateRef: st, lastTransform: { w: 100, h: 50, scale: 10, ox: 0, oy: 0 },
    canvas: {
      style: {}, getBoundingClientRect: () => ({left:25, top:13}),
      addEventListener: (type, fn) => listeners.set(type,fn), hasPointerCapture: () => false,
      setPointerCapture() {},
    },
    onSelect: hit => { st.view.selectedItem = hit; },
    onTransformRect: (...args) => commits.push(args),
    onContextMenu: (...args) => menus.push(args),
    onAddRect: (...args) => created.push(args),
    render() {},
  });
  const previous = globalThis.window;
  try {
    globalThis.window = new EventTarget();
    editor._bindEvents();
  } finally {
    if (previous == null) delete globalThis.window;
    else globalThis.window = previous;
  }
  const fire = (type, x, y, extra={}) => listeners.get(type)({
    clientX:25+x*10, clientY:13+(50-y)*10, button:0, pointerId:1, preventDefault() {}, ...extra,
  });
  return { editor, st, fire, commits, menus, created };
}

test('drag previews are reversible, commit once, support Alt bypass and keyboard fine motion', () => {
  const { editor, st, fire, commits } = harness();
  fire('pointerdown',10,10);
  fire('pointermove',11.2,11.7);
  assert.deepEqual(editor.dragState.preview,{x:11,y:11.5,a:6,c:4});
  fire('pointermove',11.2,11.7,{altKey:true});
  assert.equal(commits.length,0);
  fire('pointerup',11.2,11.7,{altKey:true});
  assert.deepEqual(commits, [[{kind:'source',index:0},{x:11.2,y:11.7,a:6,c:4},true,true]]);
  fire('pointermove',13,12);
  assert.equal(editor.canvas.style.cursor,'nesw-resize');
  fire('pointerdown',13,12);
  fire('pointermove',15,14);
  assert.deepEqual(editor.dragState.preview,{x:11,y:11,a:8,c:6});
  fire('pointercancel',15,14);
  fire('pointerup',15,14);
  assert.equal(commits.length,1);
  assert.equal(editor.nudge(-.1,.1),true);
  assert.deepEqual(commits[1][1],{x:9.9,y:10.1,a:6,c:4});
  st.meshInspecting = true;
  assert.equal(editor.nudge(.5,0),false);
});

test('right click opens the marker menu, dragging pans, Space pans in draw mode and new boxes snap', () => {
  const { editor, st, fire, menus, commits, created } = harness();
  fire('pointerdown',10,10,{button:2});
  fire('pointerup',10,10,{button:2});
  assert.deepEqual(menus,[[{kind:'source',index:0},{clientX:125,clientY:413}]]);
  fire('pointerdown',10,10,{button:2});
  fire('pointermove',11,11);
  fire('pointerup',11,11,{button:2});
  assert.equal(menus.length,1);
  assert.deepEqual(st.view.pan2d,[10,-10]);
  st.view.tool2d='heatsink';
  editor.spaceHeld=true;
  fire('pointerdown',10,10);
  fire('pointermove',11,11);
  fire('pointerup',11,11);
  assert.equal(commits.length+created.length,0);
  editor.spaceHeld=false;
  fire('pointerdown',4.12,6.09);
  fire('pointerup',-2,2.1);
  assert.deepEqual(created,[['heatsink',{layer:1,x:2,y:4,a:4,c:4,shiftKey:false}]]);
});

test('release never writes a stale selection or network and returning to the origin cancels snap', () => {
  for (const change of [
    st => st.view.networkIndex++, st => st.view.activeLayer++, st => st.projectRevision = 1,
    st => st.view.viewportTab = '3d', st => st.view.selectedItem = null, st => st.view.tool2d = 'inspect',
  ]) {
    const { st, fire, commits } = harness();
    fire('pointerdown',50,10);
    fire('pointermove',52,13);
    change(st);
    fire('pointerup',52,13);
    assert.equal(commits.length,0);
  }
  const { st, fire, commits, created } = harness();
  st.project.sources[0][2] = 10.21;
  fire('pointerdown',10,10);
  fire('pointermove',12,13);
  fire('pointerup',10,10);
  assert.equal(commits.length,0);
  st.view.tool2d='probe';
  st.view.snap2d=0;
  fire('pointerdown',98.99,48.99);
  fire('pointerup',101,51);
  assert.deepEqual(created,[['probe',{layer:1,x:99.495,y:49.495,a:1.01,c:1.01,shiftKey:false}]]);
});
