import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PcbaAssembly } from './pcba-view.js';

export function connectPreviewPicking(canvas, camera, assembly, onPick) {
  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  let start = null;
  const handlers = {
    pointerdown(event) {
      if (event.isPrimary === false || event.button !== 0) {
        start = null;
        return;
      }
      start = { id: event.pointerId, x: event.clientX, y: event.clientY };
    },
    pointermove(event) {
      if (start && event.pointerId === start.id && Math.hypot(event.clientX - start.x, event.clientY - start.y) >= 5) {
        start = null;
      }
    },
    pointercancel() { start = null; },
    pointerup(event) {
      if (!start || event.pointerId !== start.id) return;
      const moved = Math.hypot(event.clientX - start.x, event.clientY - start.y) >= 5;
      start = null;
      if (moved) return;
      const rect = canvas.getBoundingClientRect();
      const x = (event.clientX - rect.left) / rect.width;
      const y = (event.clientY - rect.top) / rect.height;
      if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) return;
      ndc.set(2 * x - 1, 1 - 2 * y);
      camera.updateWorldMatrix(true, false);
      raycaster.setFromCamera(ndc, camera);
      const id = assembly.pick(raycaster);
      if (id) onPick(id);
    },
  };
  for (const [type, handler] of Object.entries(handlers)) canvas.addEventListener(type, handler);
  return () => {
    for (const [type, handler] of Object.entries(handlers)) canvas.removeEventListener(type, handler);
  };
}

export function previewPcba(host, model, w, h, onPick) {
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  const assembly = new PcbaAssembly();
  const canvas = renderer.domElement;
  let controls;
  let observer;
  let removePicking;
  let pending = 0;
  let disposed = false;

  function dispose() {
    if (disposed) return;
    disposed = true;
    if (pending) cancelAnimationFrame(pending);
    observer?.disconnect();
    removePicking?.();
    controls?.dispose();
    assembly.dispose();
    renderer.dispose();
    renderer.forceContextLoss();
    canvas.remove();
  }

  try {
    // The alignment preview uses the STEP substrate and its actual openings.
    assembly.setModel({ ...model, board_id: null, board_ids: [], detached: false, visible: true }, w, h);
    assembly.layout(true, -1, 2, 0, 0);
    const box = new THREE.Box3().setFromObject(assembly.group);
    if (box.isEmpty()) throw new Error('STEP 装配没有可预览的实体');

    canvas.style.cssText = 'display:block;width:100%;height:100%';
    canvas.setAttribute('aria-label', '可旋转的 STEP 装配预览');
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    const scene = new THREE.Scene();
    const key = new THREE.DirectionalLight(0xfff3e2, 2.2);
    key.position.set(1, 2, 1.5);
    const fill = new THREE.DirectionalLight(0x91b6ff, 1);
    fill.position.set(-1, 0.7, -1);
    scene.add(assembly.group, key, fill, new THREE.HemisphereLight(0xe7f0ff, 0x7991aa, 1.4));

    const center = box.getCenter(new THREE.Vector3());
    const radius = Math.max(0.01, box.getSize(new THREE.Vector3()).length() / 2);
    const camera = new THREE.PerspectiveCamera(32, 1, Math.max(0.001, radius / 1000), Math.max(100, radius * 100));
    const direction = new THREE.Vector3(0.55, 0.5, 0.65).normalize();
    controls = new OrbitControls(camera, canvas);
    controls.target.copy(center);
    controls.minDistance = Math.max(0.02, radius / 10);
    controls.maxDistance = Math.max(30, radius * 80);

    let width = 0;
    let height = 0;
    function render() {
      pending = 0;
      const nextWidth = host.clientWidth;
      const nextHeight = host.clientHeight;
      if (disposed || nextWidth < 1 || nextHeight < 1) return;
      if (width !== nextWidth || height !== nextHeight) {
        camera.aspect = nextWidth / nextHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(nextWidth, nextHeight, false);
        if (!width) {
          // Fit the actual projected solids. A sphere around a long, thin
          // assembly would leave much of a landscape preview unused.
          const right = new THREE.Vector3().crossVectors(camera.up, direction).normalize();
          const up = new THREE.Vector3().crossVectors(direction, right);
          const tanY = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
          const vertex = new THREE.Vector3();
          let distance = controls.minDistance;
          for (const mesh of assembly.parts.values()) {
            const position = mesh.geometry.attributes.position;
            for (let i=0; i<position.count; i++) {
              vertex.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld).sub(center);
              const half = Math.max(Math.abs(vertex.dot(right))/camera.aspect, Math.abs(vertex.dot(up)));
              distance = Math.max(distance, vertex.dot(direction) + camera.near + 1.18 * half/tanY);
            }
          }
          camera.position.copy(center).addScaledVector(direction, distance);
          controls.update();
        }
        width = nextWidth;
        height = nextHeight;
      }
      renderer.render(scene, camera);
    }

    function requestRender() {
      if (!disposed && !pending) pending = requestAnimationFrame(render);
    }

    function setSelection(id) {
      assembly.setSelection(id);
      requestRender();
    }

    host.replaceChildren(canvas);
    render();
    controls.addEventListener('change', requestRender);
    if (typeof onPick === 'function') {
      removePicking = connectPreviewPicking(canvas, camera, assembly, id => {
        setSelection(id);
        onPick(id);
      });
    }
    observer = new ResizeObserver(requestRender);
    observer.observe(host);
    return { dispose, setSelection };
  } catch (error) {
    dispose();
    throw error;
  }
}
