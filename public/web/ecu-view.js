import * as THREE from 'three';
import { midpoint, rotationMatrix } from './ecu-model.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const colors = { top: 0x61b7ff, bottom: 0xf7ac52, side: 0xa585ee, reference: 0x9da5af };

export function placeAssembly(group, ecu, w, h, selected = -1) {
  const [x, y, z] = ecu.offset_mm;
  // Map PCB (x,y,z) to viewer (x,z,-y) after applying the solver rotation.
  const [a,b,c] = rotationMatrix(ecu);
  group.quaternion.setFromRotationMatrix(new THREE.Matrix4().set(...a,0, ...c,0, ...b.map(v => -v),0, 0,0,0,1));
  group.position.set(x - w / 2, z, h / 2 - y);
  group.children.forEach((mesh, i) => {
    const { role, shift_mm } = ecu.parts[i];
    mesh.position.fromArray(mesh.userData.anchor);
    if (shift_mm) mesh.position.add(new THREE.Vector3(...shift_mm));
    mesh.material.color.setHex(selected===i ? 0x42e9de : colors[role]);
    mesh.material.opacity = selected===i ? 0.78 : role === 'reference' ? 0.12 : 0.38;
  });
}

export function assemblyMesh(ecu, w, h) {
  const group = new THREE.Group();
  for (const part of ecu.parts) {
    const geo = new THREE.BufferGeometry();
    // Subtract distant CAD origins in double precision before packing GPU vertices.
    const anchor = midpoint(part.bounds);
    const vertices = Float32Array.from(part.vertices, (v,i) => v-anchor[i%3]);
    geo.setAttribute('position', new THREE.BufferAttribute(vertices,3));
    geo.setIndex(part.indices);
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      side: THREE.DoubleSide, flatShading: true, transparent: true, depthWrite: false, roughness: 0.58,
    }));
    mesh.name = part.id;
    mesh.userData.anchor = anchor;
    group.add(mesh);
  }
  placeAssembly(group, ecu, w, h);
  return group;
}

// XYZ are board axes. Move the housing only, independently of the orbit camera.
function translationHandles(host, camera, controls, pivot, onMove) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:hidden';
  host.append(svg);
  const axes = [new THREE.Vector3(1,0,0), new THREE.Vector3(0,0,-1), new THREE.Vector3(0,1,0)];
  const ray = new THREE.Raycaster();
  let drag;
  function along(e, plane, axis) {
    const b = svg.getBoundingClientRect();
    ray.setFromCamera({ x: 2*(e.clientX-b.left)/b.width-1, y: 1-2*(e.clientY-b.top)/b.height }, camera);
    return ray.ray.intersectPlane(plane, new THREE.Vector3())?.dot(axis);
  }
  function finish(e) {
    if (!drag || drag.id !== e.pointerId) return;
    drag = null;
    controls.enabled = true;
  }
  const handles = axes.map((axis, i) => {
    const g = document.createElementNS(svg.namespaceURI, 'g');
    const name = 'XYZ'[i];
    g.dataset.moveAxis = name;
    g.style.cssText = 'cursor:grab;touch-action:none;pointer-events:all';
    g.setAttribute('color', ['#ff8376','#5be2a1','#76c8ff'][i]);
    g.innerHTML = `<title>沿 ${name} 轴移动外壳</title>
      <line stroke="transparent" stroke-width="14" />
      <line stroke="#132439" stroke-width="5" />
      <line stroke="currentColor" stroke-width="3" />
      <circle r="11" fill="currentColor" stroke="#132439" stroke-width="1.5"/>
      <text fill="#0a2031" font-size="13" font-weight="700" dy="4.5" text-anchor="middle">${name}</text>`;
    svg.append(g);
    g.addEventListener('pointerdown', e => {
      if (drag || e.button !== 0) return;
      const origin = pivot();
      const normal = camera.position.clone().sub(origin);
      // Intersect the mouse ray with a plane through the axis facing the camera.
      normal.addScaledVector(axis, -normal.dot(axis)).normalize();
      const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, origin);
      const last = along(e, plane, axis);
      if (!Number.isFinite(last)) return;
      e.preventDefault();
      g.setPointerCapture(e.pointerId);
      controls.enabled = false;
      drag = { id: e.pointerId, plane, last };
    });
    g.addEventListener('pointermove', e => {
      if (drag?.id !== e.pointerId) return;
      const x = along(e, drag.plane, axis);
      if (!Number.isFinite(x)) return;
      const delta = Math.round((x - drag.last) * 100) / 100;
      if (delta) {
        drag.last += delta;
        onMove(i, delta);
      }
    });
    for (const ev of ['pointerup','pointercancel','lostpointercapture']) g.addEventListener(ev, finish);
    return g;
  });
  function draw() {
    const origin = pivot();
    const p = origin.clone().project(camera);
    const w = host.clientWidth / 2, h = host.clientHeight / 2;
    const view = origin.clone().sub(camera.position).normalize();
    handles.forEach((g, i) => {
      const a = axes[i];
      // Hide an end-on axis where a pixel of motion would move the case by many mm.
      const visible = Math.abs(a.dot(view)) < 0.98 && Math.abs(p.z) < 1;
      g.style.display = visible ? '' : 'none';
      if (!visible) return;
      const q = origin.clone().add(a).project(camera);
      const end = new THREE.Vector2((q.x-p.x)*w, (p.y-q.y)*h).setLength(48);
      g.setAttribute('transform', `translate(${(p.x+1)*w} ${(1-p.y)*h})`);
      for (const line of g.querySelectorAll('line')) {
        line.setAttribute('x2', String(end.x));
        line.setAttribute('y2', String(end.y));
      }
      for (const node of g.querySelectorAll('circle,text')) node.setAttribute('transform', `translate(${end.x} ${end.y})`);
    });
  }
  return { draw, remove: () => svg.remove() };
}

export function assemblyPreview(host, project, board, ecu, onMove) {
  const { w, h, thick } = project;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 5000);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  host.replaceChildren(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  const group = assemblyMesh(ecu, w, h);
  scene.add(group, new THREE.HemisphereLight(0xffffff, 0xbbd4ff, 1.9));
  const light = new THREE.DirectionalLight(0xffffff, 2);
  light.position.set(1, 2, 0.5);
  scene.add(light);
  let geo;
  if (board?.outline?.length >= 3) {
    const shape = new THREE.Shape(board.outline.map(([x, y]) => new THREE.Vector2(x-w/2, y-h/2)));
    geo = new THREE.ExtrudeGeometry(shape, { depth: thick, bevelEnabled: false });
    geo.rotateX(-Math.PI/2).translate(0, -thick/2, 0);
  } else geo = new THREE.BoxGeometry(w, thick, h);
  scene.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x169c76 })));
  let selected = -1;
  function pivot() {
    if (selected>=0) return group.children[selected].getWorldPosition(new THREE.Vector3());
    return group.localToWorld(new THREE.Vector3(...midpoint(ecu.bounds)));
  }
  const handles = onMove && translationHandles(host, camera, controls, pivot, onMove);
  // Project both sets of hole centres onto the PCB mid-plane so that a
  // perfect XY match is visible even with the perspective camera tilted.
  const guides = new THREE.Group();
  scene.add(guides);
  function markHoles(pcb=[],step=[]) {
    while (guides.children.length) {
      const old = guides.children[0];
      guides.remove(old);
      old.material.dispose();
      old.geometry.dispose();
    }
    for (const [points, color, cross] of [[pcb,0xffdb52,false],[step,0x62e8ff,true]]) {
      if (!points.length) continue;
      const vertices = [];
      for (const {x,y,d} of points) {
        const u = x-w/2, v = h/2-y, r = Math.max(d/2,Math.min(w,h)*0.009);
        if (cross) vertices.push(u-r,0,v,u+r,0,v,u,0,v-r,u,0,v+r);
        else for (let i=0;i<24;i++) for (const j of [i,i+1]) {
          const t = Math.PI*j/12;
          vertices.push(u+r*Math.cos(t),0,v+r*Math.sin(t));
        }
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
      const marker = new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({
        color, depthTest:false, depthWrite:false, transparent:true,
      }));
      marker.renderOrder = 2;
      guides.add(marker);
    }
    render();
  }
  const render = () => { renderer.render(scene, camera); handles?.draw(); };
  function reset(view='iso') {
    const bounds = new THREE.Box3().setFromObject(group);
    bounds.expandByPoint(new THREE.Vector3(w/2,thick/2,h/2));
    bounds.expandByPoint(new THREE.Vector3(-w/2,-thick/2,-h/2));
    bounds.getCenter(controls.target);
    const size = bounds.getSize(new THREE.Vector3());
    const d = Math.max(size.x,size.y,size.z) * 2.16 / Math.min(1,camera.aspect);
    camera.far = Math.max(5000,d*5);
    camera.updateProjectionMatrix();
    const dir = view==='top' ? [0,1,0.00001] : view==='front' ? [0,0,1] : [0.55,0.48,0.65];
    camera.position.set(...dir).multiplyScalar(d).add(controls.target);
    controls.update();
    render();
  }
  const observer = new ResizeObserver(() => {
    if (!host.clientHeight) return;
    camera.aspect = host.clientWidth / host.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(host.clientWidth, host.clientHeight);
    render();
  });
  observer.observe(host);
  controls.addEventListener('change', render);
  reset();
  return {
    reset, markHoles,
    update(index = -1) { selected = index; placeAssembly(group, ecu, w, h, index); render(); },
    dispose() {
      observer.disconnect();
      handles?.remove();
      controls.dispose();
      scene.traverse(o => { o.material?.dispose(); o.geometry?.dispose(); });
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    },
  };
}
