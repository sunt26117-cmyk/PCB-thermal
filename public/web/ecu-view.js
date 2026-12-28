import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const colors = { top: 0x61b7ff, bottom: 0xf7ac52, side: 0xa585ee, reference: 0x9da5af };

export function placeAssembly(group, ecu, w, h) {
  const [x, y, z] = ecu.offset_mm;
  // CAD XYZ -> viewer X, Z, -Y. Z rotation is performed around the CAD origin first.
  group.rotation.set(-Math.PI / 2, 0, ecu.rotation_deg * Math.PI / 180, 'XYZ');
  group.position.set(x - w / 2, z, h / 2 - y);
  group.children.forEach((mesh, i) => {
    const role = ecu.parts[i].role;
    mesh.material.color.setHex(colors[role]);
    mesh.material.opacity = role === 'reference' ? 0.12 : 0.38;
  });
}

export function assemblyMesh(ecu, w, h) {
  const group = new THREE.Group();
  for (const part of ecu.parts) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(part.vertices, 3));
    geo.setIndex(part.indices);
    const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      side: THREE.DoubleSide, flatShading: true, transparent: true, depthWrite: false, roughness: 0.58,
    }));
    mesh.name = part.id;
    group.add(mesh);
  }
  placeAssembly(group, ecu, w, h);
  return group;
}

// XYZ are board axes. Move the housing only, independently of the orbit camera.
function translationHandles(host, camera, controls, group, bounds, onMove) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;overflow:hidden';
  host.append(svg);
  const axes = [new THREE.Vector3(1,0,0), new THREE.Vector3(0,0,-1), new THREE.Vector3(0,1,0)];
  const center = new THREE.Vector3(...bounds.slice(0,3).map((x,i) => (x + bounds[i+3]) / 2));
  const pivot = () => group.localToWorld(center.clone());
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
  const handles = onMove && translationHandles(host, camera, controls, group, ecu.bounds, onMove);
  const render = () => { renderer.render(scene, camera); handles?.draw(); };
  const size = new THREE.Box3().setFromObject(group).getSize(new THREE.Vector3());
  function reset() {
    const d = Math.max(w, h, size.x, size.y, size.z) * 2.65;
    camera.position.set(d * 0.55, d * 0.48, d * 0.65);
    controls.target.set(0, 0, 0);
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
    reset,
    update() { placeAssembly(group, ecu, w, h); render(); },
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
