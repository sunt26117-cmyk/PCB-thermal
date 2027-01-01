// Three.js 3D PCB Thermal & ANSYS Boundary Visualization Engine (100% local vendor bundle)
// Features:
// - Software-WebGL (SwiftShader) detection + coalesced on-demand rendering + fenceSync guard
// - High-res Gerber copper textures, FR-4 outline extrusion, InstancedMesh plated vias
// - Per-layer Float32 DataTexture GPU thermal shader (Solid / Thermal / Hybrid)
// - Z-axis exaggeration (1x-15x), exploded layer view, solo layer, visibility toggles
// - ANSYS-style boundary wireframes & heat-flux arrows (reversible when Ts < Tamb)
// - Raycaster exact Float32Array temperature picking (never RGB reverse-mapped)

import * as THREE from 'three';
import { copperPath, copperTextureSize, paintCopper } from './copper-artwork.js';
const hasCad = p => p?.ecu?.enabled || p?.ecu?.show_model;
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { assemblyMesh } from './ecu-view.js';
import { PcbaAssembly } from './pcba-view.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  buildColormapLUT,
  computeFieldColorRange,
  localFieldMetadata,
  extractFieldSlice,
} from './physics-utils.js';
import { sampleBoardTemperature, thermalGeometry } from './thermal-geometry.js';

function detectSoftwareGl(renderer) {
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (ext) {
      const info = String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '');
      if (/swiftshader|llvmpipe|software|mesa offscreen|subzero/i.test(info)) return true;
    }
    const base = String(gl.getParameter(gl.RENDERER) || '');
    if (/swiftshader|llvmpipe|software/i.test(base)) return true;
  } catch {
    return false;
  }
  return false;
}

function decodeBase64Bytes(b64) {
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return arr;
}

/**
 * Build a crisp PBR copper + solder-mask CanvasTexture from either high-res Gerber raster
 * (`hi_fill`) or fallback FVM fill grid (`fill`). Uses flipY=false so row 0 maps to yMm=0.
 */
function buildCopperTexture(hiEntry, fillGrid, isOuter, maxAnisotropy, path, substrate, size, w, h) {
  const canvas = document.createElement('canvas');
  let rw = 128;
  let rh = 128;

  if (path) {
    [canvas.width, canvas.height] = size;
    const ctx = canvas.getContext('2d');
    const base = isOuter ? '#10302a' : '#1a2430';
    if (substrate) paintCopper(ctx, substrate, 0, 0, canvas.width / w, canvas.height / h, base);
    else {
      ctx.fillStyle = base;
      ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
    // flipY=false maps canvas row zero to the physical bottom of the board.
    paintCopper(ctx, path, 0, 0, canvas.width / w, canvas.height / h, isOuter ? '#d69e48' : '#c48644');
  } else if (hiEntry && hiEntry.w > 0 && hiEntry.h > 0 && hiEntry.data) {
    rw = hiEntry.w;
    rh = hiEntry.h;
    canvas.width = rw;
    canvas.height = rh;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(rw, rh);
    const bytes = decodeBase64Bytes(hiEntry.data);
    const d = img.data;
    // Outer layers: deep green-slate solder mask with bright brushed gold-copper traces
    // Inner layers: dark FR-4 slate with warm electrolytic copper
    const bg = isOuter ? [16, 48, 42] : [26, 36, 48];
    const cu = isOuter ? [214, 158, 72] : [196, 134, 68];
    for (let i = 0; i < rw * rh; i++) {
      const f = (bytes[i] || 0) / 255;
      const o = i * 4;
      d[o] = Math.round(bg[0] + f * (cu[0] - bg[0]));
      d[o + 1] = Math.round(bg[1] + f * (cu[1] - bg[1]));
      d[o + 2] = Math.round(bg[2] + f * (cu[2] - bg[2]));
      d[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  } else if (Array.isArray(fillGrid) && fillGrid.length > 0) {
    rh = fillGrid.length;
    rw = fillGrid[0].length;
    canvas.width = rw;
    canvas.height = rh;
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(rw, rh);
    const d = img.data;
    const bg = isOuter ? [16, 48, 42] : [26, 36, 48];
    const cu = isOuter ? [204, 150, 68] : [186, 128, 64];
    for (let y = 0; y < rh; y++) {
      const row = fillGrid[y];
      for (let x = 0; x < rw; x++) {
        const val = row[x];
        const o = (y * rw + x) * 4;
        if (val < 0) {
          d[o] = 0;
          d[o + 1] = 0;
          d[o + 2] = 0;
          d[o + 3] = 0;
        } else {
          const f = Math.min(1, Math.max(0, val / 255));
          d[o] = Math.round(bg[0] + f * (cu[0] - bg[0]));
          d[o + 1] = Math.round(bg[1] + f * (cu[1] - bg[1]));
          d[o + 2] = Math.round(bg[2] + f * (cu[2] - bg[2]));
          d[o + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  } else {
    canvas.width = 4;
    canvas.height = 4;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = isOuter ? '#19473c' : '#233244';
    ctx.fillRect(0, 0, 4, 4);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.flipY = false;
  tex.anisotropy = Math.max(1, maxAnisotropy || 1);
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

const THERMAL_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const THERMAL_FRAG = /* glsl */ `
  uniform sampler2D uTempTex;
  uniform sampler2D uLocalTex;
  uniform int uLocalCount;
  uniform vec4 uRegion[24];
  uniform vec4 uTile[24];
  uniform vec2 uLocalTexel;
  uniform sampler2D uLutTex;
  uniform sampler2D uCopperTex;
  uniform float uMinRise;
  uniform float uMaxRise;
  uniform float uOpacity;
  uniform int uMode; // 0 = solid, 1 = thermal, 2 = hybrid
  uniform float uHasField;
  uniform float uAlphaScale;
  varying vec2 vUv;

  void main() {
    vec4 cuCol = texture2D(uCopperTex, vUv);
    if (cuCol.a < 0.05) discard;
    if (uHasField < 0.5 || uMode == 0) {
      gl_FragColor = vec4(cuCol.rgb, cuCol.a * uAlphaScale);
      return;
    }
    float rise = texture2D(uTempTex, vUv).r;
    for (int i = 0; i < 24; i++) {
      if (i >= uLocalCount) break;
      vec4 region = uRegion[i];
      if (vUv.x >= region.x && vUv.y >= region.y && vUv.x <= region.z && vUv.y <= region.w) {
        vec2 p = (vUv - region.xy) / (region.zw - region.xy);
        vec4 tile = uTile[i];
        rise = texture2D(uLocalTex, clamp(mix(tile.xy - uLocalTexel * .5, tile.zw + uLocalTexel * .5, p), tile.xy, tile.zw)).r;
        break;
      }
    }
    if (isnan(rise) || isinf(rise)) {
      gl_FragColor = vec4(cuCol.rgb, cuCol.a * uAlphaScale);
      return;
    }
    float norm = clamp((rise - uMinRise) / max(uMaxRise - uMinRise, 0.0001), 0.0, 1.0);
    vec3 heatCol = texture2D(uLutTex, vec2(norm, 0.5)).rgb;

    if (uMode == 1) {
      gl_FragColor = vec4(heatCol, uOpacity * uAlphaScale);
    } else {
      // Hybrid: modulate thermal LUT with copper luminance detail so Gerber traces stay legible
      float lum = dot(cuCol.rgb, vec3(0.299, 0.587, 0.114));
      float detail = mix(0.76, 1.18, clamp(lum * 1.45, 0.0, 1.0));
      vec3 blended = mix(cuCol.rgb, heatCol * detail, clamp(uOpacity, 0.25, 0.92));
      gl_FragColor = vec4(blended, uAlphaScale);
    }
  }
`;

export class PCBViewer3D {
  constructor(container, { onPick = null, triadCanvas = null, onPresetChange = null } = {}) {
    this.container = container;
    this.onPick = onPick;
    this.triadCanvas = triadCanvas;
    this.onPresetChange = onPresetChange;
    this.triadHitTargets = [];
    this.disposed = false;
    this.pendingRaf = 0;
    this.syncPending = false;

    // Renderer (try hardware AA first only if not software GL — detect after creation)
    const probeCanvas = document.createElement('canvas');
    let useSoftwarePath = false;
    try {
      const gl = probeCanvas.getContext('webgl2') || probeCanvas.getContext('webgl');
      if (gl) {
        const ext = gl.getExtension('WEBGL_debug_renderer_info');
        const info = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '') : '';
        if (/swiftshader|llvmpipe|software|mesa/i.test(info)) useSoftwarePath = true;
      }
    } catch {
      useSoftwarePath = true;
    }

    this.renderer = new THREE.WebGLRenderer({
      antialias: !useSoftwarePath,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    this.isSoftwareGl = useSoftwarePath || detectSoftwareGl(this.renderer);
    this.renderer.setPixelRatio(this.isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = false;
    this.renderer.domElement.style.width = '100%';
    this.renderer.domElement.style.height = '100%';
    this.renderer.domElement.style.display = 'block';
    this.renderer.domElement.dataset.testid = 'pcb-3d-canvas';

    container.innerHTML = '';
    container.appendChild(this.renderer.domElement);

    // Scene & subtle studio engineering lighting with vertical gradient backdrop
    this.scene = new THREE.Scene();
    const { stageKey, isLight } = this._getStageBgStyle();
    this.bgTex = this._makeBackgroundGradientTexture(stageKey);
    this.scene.background = this.bgTex;

    // Environment map via RoomEnvironment for realistic metallic copper & aluminum speculars
    try {
      const pmrem = new THREE.PMREMGenerator(this.renderer);
      this.envRT = pmrem.fromScene(new RoomEnvironment(), 0.04);
      this.scene.environment = this.envRT.texture;
      pmrem.dispose();
    } catch {
      this.envRT = null;
    }

    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 0.95);
    this.scene.add(hemi);
    const keyLight = new THREE.DirectionalLight(0xfff4e6, 1.35);
    keyLight.position.set(110, 160, 120);
    this.scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.75);
    rimLight.position.set(-120, 90, -110);
    this.scene.add(rimLight);

    // Subtle engineering reference floor grid
    this._gridIsLight = isLight;
    this.gridHelper = this._makeGridHelper(isLight);
    this.scene.add(this.gridHelper);

    // Camera & OrbitControls (28° engineering FOV, classic ANSYS ISO orientation)
    const w = Math.max(1, container.clientWidth);
    const h = Math.max(1, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(28, w / h, 0.2, 3000);
    this.camera.position.set(115, 108, 98);
    this._hasAutoFramed = false;

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = !this.isSoftwareGl;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 12;
    this.controls.maxDistance = 1200;
    this.controls.addEventListener('change', () => this.requestRender());
    this.controls.addEventListener('start', () => this.onPresetChange?.(null));

    if (this.triadCanvas) {
      this._onTriadClick = (e) => this._handleTriadClick(e);
      this.triadCanvas.addEventListener('click', this._onTriadClick);
    }

    // Scene hierarchy groups
    this.rootGroup = new THREE.Group();
    this.dielectricGroup = new THREE.Group();
    this.copperGroup = new THREE.Group();
    this.viaGroup = new THREE.Group();
    this.componentGroup = new THREE.Group();
    this.pcbaAssembly = new PcbaAssembly();
    this.hardwareGroup = new THREE.Group();
    this.enclosureGroup = new THREE.Group();
    this.boundaryGroup = new THREE.Group();
    this.pickGroup = new THREE.Group();

    this.rootGroup.add(
      this.dielectricGroup,
      this.copperGroup,
      this.viaGroup,
      this.componentGroup,
      this.pcbaAssembly.group,
      this.hardwareGroup,
      this.enclosureGroup,
      this.boundaryGroup,
      this.pickGroup
    );
    this.scene.add(this.rootGroup);

    // Cached references for fast view/thermal updates without rebuilding geometry
    this.layerEntries = []; // [{ layerIdx, mesh, shaderMat, tempTex, copperTex, baseY }]
    this.dielectricEntries = []; // [{ mesh, baseY, thickness }]
    this.lutTex = this._makeLutTexture('turbo');
    this.currentColormap = 'turbo';
    this.boardMeta = null;
    this.projectRef = null;
    this.resultRef = null;
    this.viewRef = null;

    // Pick marker
    const pinGeo = new THREE.SphereGeometry(0.95, 16, 12);
    const pinMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    this.pickMarker = new THREE.Mesh(pinGeo, pinMat);
    const ringGeo = new THREE.RingGeometry(1.3, 2.0, 24);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      side: THREE.DoubleSide,
    });
    this.pickRing = new THREE.Mesh(ringGeo, ringMat);
    this.pickGroup.add(this.pickMarker, this.pickRing);
    this.pickGroup.visible = false;

    // Pointer click vs orbit drag detection
    this.raycaster = new THREE.Raycaster();
    this._downPos = null;
    this._onPointerDown = (e) => {
      this._downPos = [e.clientX, e.clientY];
    };
    this._onPointerUp = (e) => {
      if (!this._downPos) return;
      const dx = e.clientX - this._downPos[0];
      const dy = e.clientY - this._downPos[1];
      this._downPos = null;
      if (dx * dx + dy * dy < 25) {
        this._handlePick(e);
      }
    };
    this._onDblClick = () => {
      this.setCameraPreset('iso');
    };
    this.renderer.domElement.addEventListener('pointerdown', this._onPointerDown);
    this.renderer.domElement.addEventListener('pointerup', this._onPointerUp);
    this.renderer.domElement.addEventListener('dblclick', this._onDblClick);

    // ResizeObserver for crisp layout transitions
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();
  }

  _makeLutTexture(name) {
    const lut = buildColormapLUT(name);
    const tex = new THREE.DataTexture(lut, 256, 1, THREE.RGBAFormat, THREE.UnsignedByteType);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.needsUpdate = true;
    return tex;
  }

  resize() {
    if (this.disposed) return;
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    this.requestRender();
  }

  _getStageBgStyle() {
    const cs = getComputedStyle(document.documentElement);
    const bgColor =
      cs.getPropertyValue('--stage-bg').trim() ||
      cs.getPropertyValue('--bg-stage').trim() ||
      '#14171c';
    const stageKey = document.documentElement.dataset.stageBg || 'slate';
    const isLight = stageKey === 'midgray' || stageKey === 'light' ||
      (stageKey === 'slate' && document.documentElement.dataset.theme === 'light');
    return { bgColor, stageKey, isLight };
  }

  _makeBackgroundGradientTexture(stageKey) {
    const palette = {
      slate: ['#252b36', '#14171c'],
      midgray: ['#ced4dd', '#eef1f5'],
      light: ['#e6ebf1', '#f8f9fb'],
      black: ['#16171a', '#0a0b0d'],
    };
    const [topCol, botCol] = palette[stageKey] || palette.slate;
    const c = document.createElement('canvas');
    c.width = 2;
    c.height = 256;
    const ctx = c.getContext('2d');
    const g = ctx.createLinearGradient(0, 0, 0, 256);
    g.addColorStop(0, topCol);
    g.addColorStop(1, botCol);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 2, 256);
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    return tex;
  }

  _makeGridHelper(isLight) {
    const major = isLight ? 0xa0a8b4 : 0x3e4148;
    const minor = isLight ? 0xcfd5de : 0x2b2d32;
    const grid = new THREE.GridHelper(240, 24, major, minor);
    grid.position.y = -24;
    return grid;
  }

  updateTheme() {
    if (this.disposed || !this.scene) return;
    const { stageKey, isLight } = this._getStageBgStyle();
    const oldBg = this.bgTex;
    this.bgTex = this._makeBackgroundGradientTexture(stageKey === 'slate' && isLight ? 'midgray' : stageKey);
    this.scene.background = this.bgTex;
    if (oldBg) oldBg.dispose();
    if (this._gridIsLight !== isLight || !this.gridHelper) {
      const oldY = this.gridHelper ? this.gridHelper.position.y : -24;
      if (this.gridHelper) {
        this.scene.remove(this.gridHelper);
        this.gridHelper.geometry?.dispose?.();
        const mats = Array.isArray(this.gridHelper.material)
          ? this.gridHelper.material
          : [this.gridHelper.material];
        mats.forEach((m) => m?.dispose?.());
      }
      this.gridHelper = this._makeGridHelper(isLight);
      this.gridHelper.position.y = oldY;
      this.scene.add(this.gridHelper);
      this._gridIsLight = isLight;
    }
    this.requestRender();
  }

  _renderTriad() {
    const canvas = this.triadCanvas;
    if (!canvas || !this.camera) return;
    const css = 88;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(css * dpr) || canvas.height !== Math.round(css * dpr)) {
      canvas.width = Math.round(css * dpr);
      canvas.height = Math.round(css * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, css, css);

    const cx = css / 2;
    const cy = css / 2;
    const arm = 29;
    const invQ = this.camera.quaternion.clone().invert();
    const { isLight } = this._getStageBgStyle();

    const axes = [
      { key: 'X', preset: 'side', color: isLight ? '#dc2626' : '#f87171', vec: new THREE.Vector3(1, 0, 0) },
      { key: 'Y', preset: 'front', color: isLight ? '#16a34a' : '#4ade80', vec: new THREE.Vector3(0, 0, -1) },
      { key: 'Z', preset: 'top', color: isLight ? '#2563eb' : '#60a5fa', vec: new THREE.Vector3(0, 1, 0) },
    ].map((a) => {
      const p = a.vec.clone().applyQuaternion(invQ);
      return { ...a, px: cx + p.x * arm, py: cy - p.y * arm, pz: p.z };
    });
    axes.sort((a, b) => a.pz - b.pz);

    // Subtle circular ring backdrop
    ctx.beginPath();
    ctx.arc(cx, cy, arm + 10, 0, Math.PI * 2);
    ctx.fillStyle = isLight ? 'rgba(255, 255, 255, 0.55)' : 'rgba(28, 29, 31, 0.55)';
    ctx.fill();
    ctx.strokeStyle = isLight ? 'rgba(100, 116, 139, 0.25)' : 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = 1;
    ctx.stroke();

    const targets = [];
    for (const a of axes) {
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(a.px, a.py);
      ctx.strokeStyle = a.color;
      ctx.lineWidth = 2.2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(a.px, a.py, 9, 0, Math.PI * 2);
      ctx.fillStyle = a.color;
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '700 10.5px "Segoe UI", Consolas, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(a.key, a.px, a.py + 0.5);
      targets.push({ x: a.px, y: a.py, r: 12, preset: a.preset });
    }
    ctx.beginPath();
    ctx.arc(cx, cy, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = isLight ? '#334155' : '#e5e7eb';
    ctx.fill();
    targets.push({ x: cx, y: cy, r: 9, preset: 'iso' });
    this.triadHitTargets = targets;
  }

  _handleTriadClick(e) {
    const canvas = this.triadCanvas;
    if (!canvas || !this.triadHitTargets.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    // Check in reverse draw order so front-most axis wins
    for (let i = this.triadHitTargets.length - 1; i >= 0; i--) {
      const t = this.triadHitTargets[i];
      if (Math.hypot(x - t.x, y - t.y) <= t.r) {
        this.setCameraPreset(t.preset);
        return;
      }
    }
    this.setCameraPreset('iso');
  }

  requestRender() {
    if (this.disposed || this.pendingRaf) return;
    this.pendingRaf = requestAnimationFrame(() => {
      this.pendingRaf = 0;
      if (this.disposed) return;
      if (!this.isSoftwareGl && this.controls.enableDamping) {
        this.controls.update();
      }
      this.renderer.render(this.scene, this.camera);
      this._renderTriad();
      if (this.isSoftwareGl) {
        const gl = this.renderer.getContext();
        if (gl && typeof gl.flush === 'function') gl.flush();
      }
    });
  }

  _fitCameraToDirection(dirVec, presetName) {
    const w = this.boardMeta?.w || this.projectRef?.w || 100;
    const h = this.boardMeta?.h || this.projectRef?.h || 72;
    const total = this.stackInfo?.total || this.projectRef?.thick || 1.6;
    const cad = hasCad(this.projectRef);
    const zScale = cad ? 1 : this.viewRef?.view3d?.zScale ?? 3.0;
    const explode = cad ? 0 : this.viewRef?.view3d?.explode ?? 0.0;
    const L = this.stackInfo?.L || this.projectRef?.layers || 2;
    const stackHalfH = (total * zScale + Math.max(0, L - 1) * explode) * 0.5;

    // Scene half-extents including small margin for components and convection arrows
    const extents = new THREE.Vector3(w * 0.55, Math.max(stackHalfH + 5, Math.min(w, h) * 0.12), h * 0.55);
    if (cad) {
      const box = new THREE.Box3().setFromObject(this.enclosureGroup);
      extents.max(box.max).max(box.min.negate());
    }
    if (this.pcbaAssembly.group.visible) {
      const box = new THREE.Box3().setFromObject(this.pcbaAssembly.group);
      extents.max(box.max).max(box.min.negate());
    }
    const { x: extX, y: extY, z: extZ } = extents;

    const dir = dirVec.clone().normalize();
    const worldUp =
      presetName === 'top'
        ? new THREE.Vector3(0, 0, -1)
        : presetName === 'bottom'
          ? new THREE.Vector3(0, 0, 1)
          : new THREE.Vector3(0, 1, 0);
    const right = new THREE.Vector3().crossVectors(worldUp, dir).normalize();
    const up = new THREE.Vector3().crossVectors(dir, right).normalize();

    let halfW = 0;
    let halfH = 0;
    let halfD = 0;
    const corner = new THREE.Vector3();
    for (const sx of [-extX, extX]) {
      for (const sy of [-extY, extY]) {
        for (const sz of [-extZ, extZ]) {
          corner.set(sx, sy, sz);
          halfW = Math.max(halfW, Math.abs(corner.dot(right)));
          halfH = Math.max(halfH, Math.abs(corner.dot(up)));
          halfD = Math.max(halfD, Math.abs(corner.dot(dir)));
        }
      }
    }

    const fovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const tanHalf = Math.tan(fovRad / 2);
    const aspect = Math.max(0.5, this.camera.aspect || 1.6);
    const dist = Math.max(halfH / tanHalf, halfW / (tanHalf * aspect)) * 1.32 + halfD;

    const target = new THREE.Vector3(0, 0, 0);
    // Lift board slightly above the bottom floating 3D capsule on angled views
    if (presetName !== 'top' && presetName !== 'bottom') {
      target.addScaledVector(up, -halfH * 0.11);
    }
    this.controls.target.copy(target);
    this.camera.up.copy(worldUp);
    this.camera.position.copy(target).addScaledVector(dir, dist);
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.onPresetChange?.(presetName);
    this.requestRender();
  }

  setCameraPreset(preset) {
    if (preset === 'top') {
      this._fitCameraToDirection(new THREE.Vector3(0, 1, 0.001), 'top');
    } else if (preset === 'bottom') {
      this._fitCameraToDirection(new THREE.Vector3(0, -1, 0.001), 'bottom');
    } else if (preset === 'front') {
      this._fitCameraToDirection(new THREE.Vector3(0, 0.12, 1), 'front');
    } else if (preset === 'side') {
      this._fitCameraToDirection(new THREE.Vector3(1, 0.12, 0), 'side');
    } else {
      // Classic ANSYS Mechanical isometric view: +X down-right, +Y up-right, +Z up
      this._fitCameraToDirection(new THREE.Vector3(0.62, 0.58, 0.53), 'iso');
    }
  }

  _clearGroup(group) {
    while (group.children.length > 0) {
      const child = group.children.pop();
      child.traverse((obj) => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          for (const m of mats) {
            if (m.map) m.map.dispose();
            m.dispose();
          }
        }
      });
    }
  }

  /**
   * Compute physical vertical Z center (mm, where 0 is PCB mid-plane, +Y is top L1)
   * for each copper layer 0..L-1 and each dielectric gap 0..L-2.
   */
  _computeStackHeights(project, board) {
    const L = board?.layers || project.layers || 2;
    const cad = hasCad(project);
    const cuMm = (project.cu || Array(L).fill(35)).map((u) => Math.max(cad ? 0 : 0.012, Number(u || 35) / 1000));
    const gaps =
      board?.stackup_gaps && board.stackup_gaps.length === Math.max(0, L - 1)
        ? board.stackup_gaps
        : project.gaps && project.gaps.length === Math.max(0, L - 1)
          ? project.gaps
          : Array(Math.max(0, L - 1)).fill(Math.max(0.1, (project.thick || 1.6) / Math.max(1, L - 1)));

    const total =
      cuMm.reduce((a, b) => a + b, 0) + gaps.reduce((a, b) => a + Number(b || 0), 0);
    let cursor = total / 2; // Start at Top face (+total/2) going down to -total/2
    const layerY = [];
    const gapSpecs = [];
    for (let k = 0; k < L; k++) {
      layerY.push(cursor - cuMm[k] / 2);
      cursor -= cuMm[k];
      if (k < L - 1) {
        const g = cad ? Number(gaps[k]) : Math.max(0.03, Number(gaps[k] || 0.2));
        gapSpecs.push({ yCenter: cursor - g / 2, thick: g });
        cursor -= g;
      }
    }
    return { total, layerY, gapSpecs };
  }

  /**
   * Rebuild the 3D PCB geometry (FR-4, copper planes, vias, MOS/Rs components, TIM/heatsinks, enclosure).
   */
  setBoard(board, project, view) {
    const reuseCopper = board && board === this.boardMeta && board.layers === this.layerEntries.length
      ? this.layerEntries.map(e => e.copperTex) : null;
    this.boardMeta = board;
    this.projectRef = project;
    if (view) this.viewRef = view;

    // Dispose old layer textures
    for (const e of this.layerEntries) {
      if (!reuseCopper && e.copperTex) e.copperTex.dispose();
      if (e.tempTex) e.tempTex.dispose();
      if (e.localTex) e.localTex.dispose();
    }
    this.layerEntries = [];
    this.dielectricEntries = [];

    this._clearGroup(this.dielectricGroup);
    this._clearGroup(this.copperGroup);
    this._clearGroup(this.viaGroup);
    this._clearGroup(this.componentGroup);
    this._clearGroup(this.hardwareGroup);
    this._clearGroup(this.enclosureGroup);
    this.pickGroup.visible = false;
    this.pickLayer = null;
    this.uploadedMoment = this.uploadedCase = null;

    const w = board?.w || project.w || 100;
    const h = board?.h || project.h || 72;
    const L = board?.layers || project.layers || 2;
    const { total, layerY, gapSpecs } = this._computeStackHeights(project, board);
    this.stackInfo = { total, layerY, gapSpecs, w, h, L };
    this.pcbaAssembly.setModel(project.pcba, w, h);

    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    const textureSize = copperTextureSize(w, h, L, this.renderer.capabilities.maxTextureSize);

    // 1. FR-4 dielectric slabs between copper layers
    const fr4Mat = new THREE.MeshStandardMaterial({
      color: 0x1c3a32,
      roughness: 0.72,
      metalness: 0.08,
      transparent: true,
      opacity: 0.84,
    });
    const edgeMat = new THREE.LineBasicMaterial({ color: 0x3b6e5f, transparent: true, opacity: 0.55 });

    let outlineShape = null;
    if (board?.outline && Array.isArray(board.outline) && board.outline.length >= 3) {
      outlineShape = new THREE.Shape();
      board.outline.forEach((pt, idx) => {
        const sx = pt[0] - w / 2;
        const sy = pt[1] - h / 2;
        if (idx === 0) outlineShape.moveTo(sx, sy);
        else outlineShape.lineTo(sx, sy);
      });
      outlineShape.closePath();
    }

    for (let gIdx = 0; gIdx < gapSpecs.length; gIdx++) {
      const spec = gapSpecs[gIdx];
      let geo;
      if (outlineShape) {
        geo = new THREE.ExtrudeGeometry(outlineShape, {
          depth: spec.thick,
          bevelEnabled: false,
          curveSegments: 1,
        });
        geo.rotateX(-Math.PI / 2);
        geo.translate(0, -spec.thick / 2, 0);
      } else {
        geo = new THREE.BoxGeometry(w, spec.thick, h);
      }
      const mesh = new THREE.Mesh(geo, fr4Mat.clone());
      mesh.position.y = spec.yCenter;
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), edgeMat.clone());
      mesh.add(edges);
      this.dielectricGroup.add(mesh);
      this.dielectricEntries.push({ mesh, baseY: spec.yCenter, thick: spec.thick });
    }

    // 2. Per-layer copper planes + GPU thermal ShaderMaterial
    const dummyTemp = new Float32Array([0, 0, 0, 0]);
    for (let k = 0; k < L; k++) {
      const hiEntry = board?.hi_fill?.[k] || null;
      const fillGrid = board?.fill?.[k] || null;
      const copperTex = reuseCopper?.[k] || buildCopperTexture(hiEntry, fillGrid, k === 0 || k === L - 1,
        maxAniso, copperPath(board?.copper_vectors?.[k]), copperPath(board?.copper_domain), textureSize, w, h);

      const tempTex = new THREE.DataTexture(dummyTemp, 2, 2, THREE.RedFormat, THREE.FloatType);
      tempTex.minFilter = THREE.LinearFilter;
      tempTex.magFilter = THREE.LinearFilter;
      tempTex.flipY = false;
      tempTex.needsUpdate = true;

      const shaderMat = new THREE.ShaderMaterial({
        uniforms: {
          uTempTex: { value: tempTex },
          uLocalTex: { value: tempTex },
          uLocalCount: { value: 0 },
          uRegion: { value: Array.from({ length: 24 }, () => new THREE.Vector4()) },
          uLocalTexel: { value: new THREE.Vector2() },
          uTile: { value: Array.from({ length: 24 }, () => new THREE.Vector4()) },
          uLutTex: { value: this.lutTex },
          uCopperTex: { value: copperTex },
          uMinRise: { value: 0.0 },
          uMaxRise: { value: 50.0 },
          uOpacity: { value: 0.88 },
          uMode: { value: 2 },
          uHasField: { value: 0.0 },
          uAlphaScale: { value: 1.0 },
        },
        vertexShader: THERMAL_VERT,
        fragmentShader: THERMAL_FRAG,
        transparent: true,
        side: THREE.DoubleSide,
        depthWrite: true,
      });

      const planeGeo = new THREE.PlaneGeometry(w, h);
      planeGeo.rotateX(-Math.PI / 2);
      const mesh = new THREE.Mesh(planeGeo, shaderMat);
      mesh.position.y = layerY[k];
      mesh.userData = { layerIdx: k };
      this.copperGroup.add(mesh);

      this.layerEntries.push({
        layerIdx: k,
        mesh,
        shaderMat,
        tempTex,
        copperTex,
        baseY: layerY[k],
      });
    }

    // 3. Plated Through-Hole Vias via InstancedMesh
    const vias = board?.vias || project.vias || [];
    if (vias.length > 0) {
      const cap = Math.min(vias.length, 3500);
      const stride = Math.max(1, Math.floor(vias.length / cap));
      const count = Math.ceil(vias.length / stride);
      const viaGeo = new THREE.CylinderGeometry(0.5, 0.5, 1.0, 24, 1, true);
      const viaMat = new THREE.MeshStandardMaterial({
        color: 0xd99b43,
        side: THREE.DoubleSide,
        metalness: 0.82,
        roughness: 0.28,
      });
      const inst = new THREE.InstancedMesh(viaGeo, viaMat, count);
      const dummy = new THREE.Object3D();
      let idx = 0;
      for (let i = 0; i < vias.length && idx < count; i += stride) {
        const [vx, vy, vd] = vias[i];
        const diam = Number(vd || project.viaD || 0.35);
        dummy.position.set(vx - w / 2, 0, -(vy - h / 2));
        dummy.scale.set(diam, total + 0.08, diam);
        dummy.updateMatrix();
        inst.setMatrixAt(idx++, dummy.matrix);
      }
      inst.instanceMatrix.needsUpdate = true;
      inst.userData = { baseHeight: total + 0.08 };
      this.viaGroup.add(inst);
    }

    // 4. Parametric 3D MOSFET / Shunt Resistor / Probe meshes
    this._buildComponentsAndHardware(project, w, h, L, layerY);

    // 5. Enclosure wireframe & ghosted housing when sealed
    this._buildEnclosure(project, w, h, total);

    // 6. ANSYS boundary wireframes & arrows
    this._buildBoundaries(project, w, h, total, null);

    // Apply current Z-scale & explode transform
    this.applyViewOptions(this.viewRef);
    this.gridHelper.position.y = -Math.max(18, total * 4 + 10);
    if (!this._hasAutoFramed) {
      this._hasAutoFramed = true;
      this.setCameraPreset('iso');
    } else {
      this.requestRender();
    }
  }

  _buildComponentsAndHardware(project, w, h, L, layerY) {
    const mosBodyMat = new THREE.MeshStandardMaterial({
      color: 0x1e2530,
      roughness: 0.55,
      metalness: 0.15,
    });
    const metalTabMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      roughness: 0.25,
      metalness: 0.85,
    });
    const shuntMat = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      roughness: 0.3,
      metalness: 0.8,
    });
    const srcEdgeMat = new THREE.LineBasicMaterial({ color: 0xf43f5e });

    // Sources (MOSFETs & Shunts)
    for (const row of project.sources || []) {
      const [name, layer, x, y, a, c] = row;
      const lIdx = Math.max(0, Math.min(L - 1, Number(layer) - 1));
      const isTop = lIdx === 0;
      const isShunt = /^r/i.test(String(name));
      const compH = isShunt ? 1.1 : 2.3;
      const dir = isTop ? 1 : -1;

      const grp = new THREE.Group();
      const bodyGeo = new THREE.BoxGeometry(a, compH, c);
      const body = new THREE.Mesh(bodyGeo, isShunt ? shuntMat : mosBodyMat);
      body.position.y = dir * (compH / 2 + 0.08);
      grp.add(body);

      if (!isShunt) {
        // Metallic drain tab along back edge
        const tabGeo = new THREE.BoxGeometry(a * 0.82, 0.35, c * 0.22);
        const tab = new THREE.Mesh(tabGeo, metalTabMat);
        tab.position.set(0, dir * 0.24, -c * 0.42);
        grp.add(tab);
      }

      const outline = new THREE.LineSegments(new THREE.EdgesGeometry(bodyGeo), srcEdgeMat);
      outline.position.copy(body.position);
      grp.add(outline);

      grp.position.set(x - w / 2, layerY[lIdx], -(y - h / 2));
      grp.userData = { attachLayer: lIdx, sourceRef: name };
      this.componentGroup.add(grp);
    }

    // Probes (white 3D crosshairs)
    const probeMat = new THREE.LineBasicMaterial({ color: 0xf8fafc });
    for (const row of project.probes || []) {
      const [, layer, x, y, a, c] = row;
      const lIdx = Math.max(0, Math.min(L - 1, Number(layer) - 1));
      const dir = lIdx === L - 1 && L > 1 ? -1 : 1;
      const r = Math.max(1.2, Math.min(a, c) * 0.6);
      const pts = [
        new THREE.Vector3(-r, 0, 0),
        new THREE.Vector3(r, 0, 0),
        new THREE.Vector3(0, 0, -r),
        new THREE.Vector3(0, 0, r),
        new THREE.Vector3(0, 0, 0),
        new THREE.Vector3(0, dir * 2.2, 0),
      ];
      const geo = new THREE.BufferGeometry().setFromPoints(pts);
      const cross = new THREE.LineSegments(geo, probeMat);
      cross.position.set(x - w / 2, layerY[lIdx] + dir * 0.16, -(y - h / 2));
      cross.userData = { attachLayer: lIdx };
      this.componentGroup.add(cross);
    }

    // TIM pads (magenta translucent blocks)
    const timMat = new THREE.MeshStandardMaterial({
      color: 0xec4899,
      roughness: 0.4,
      metalness: 0.05,
      transparent: true,
      opacity: 0.62,
    });
    const timEdgeMat = new THREE.LineBasicMaterial({ color: 0xf472b6 });

    for (const pad of project.pads || []) {
      const [layer, x, y, a, c] = pad;
      const lIdx = Math.max(0, Math.min(L - 1, Number(layer) - 1));
      const dir = lIdx === 0 ? 1 : -1;
      // An equivalent coefficient does not fix a physical thickness. Show the contact footprint only.
      const tPad = hasCad(project) ? 0.015 : 1.0;
      const geo = new THREE.BoxGeometry(a, tPad, c);
      const mesh = new THREE.Mesh(geo, timMat);
      mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), timEdgeMat));
      mesh.position.set(x - w / 2, layerY[lIdx] + dir * (tPad / 2 + 0.05), -(y - h / 2));
      const lift = hasCad(project) ? Number(project.cu[lIdx]) / 2000 : 0.05;
      mesh.userData = { attachLayer: lIdx, offsetY: dir * (tPad / 2 + lift) };
      this.hardwareGroup.add(mesh);
    }

    // Heatsink blocks (TIM + Aluminum block with cooling fins)
    const alMat = new THREE.MeshStandardMaterial({
      color: 0xcbd5e1,
      roughness: 0.28,
      metalness: 0.82,
    });
    const alEdgeMat = new THREE.LineBasicMaterial({ color: 0x94a3b8 });

    for (const blk of project.heatsinkBlocks || []) {
      const pads = blk.pads || [];
      if (!pads.length) continue;
      const lIdx = Math.max(0, Math.min(L - 1, Number(pads[0][0]) - 1));
      const dir = lIdx === 0 ? 1 : -1;
      const timH = Math.max(0.4, Number(blk.tim_thick_mm || 1.0));
      const blkH = Math.max(2.0, Number(blk.block_height_mm || 5.0));

      let minX = Infinity,
        maxX = -Infinity,
        minY = Infinity,
        maxY = -Infinity;
      for (const pad of pads) {
        const [, px, py, pa, pc] = pad;
        minX = Math.min(minX, px - pa / 2);
        maxX = Math.max(maxX, px + pa / 2);
        minY = Math.min(minY, py - pc / 2);
        maxY = Math.max(maxY, py + pc / 2);

        const pGeo = new THREE.BoxGeometry(pa, timH, pc);
        const pMesh = new THREE.Mesh(pGeo, timMat);
        pMesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(pGeo), timEdgeMat));
        pMesh.position.set(px - w / 2, layerY[lIdx] + dir * (timH / 2 + 0.05), -(py - h / 2));
        pMesh.userData = { attachLayer: lIdx, offsetY: dir * (timH / 2 + 0.05) };
        this.hardwareGroup.add(pMesh);
      }

      const bx = (minX + maxX) / 2;
      const by = (minY + maxY) / 2;
      const bw = Math.max(4, maxX - minX + 2);
      const bh = Math.max(4, maxY - minY + 2);

      const hsGroup = new THREE.Group();
      const baseH = Math.min(blkH * 0.45, 2.5);
      const baseGeo = new THREE.BoxGeometry(bw, baseH, bh);
      const baseMesh = new THREE.Mesh(baseGeo, alMat);
      baseMesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(baseGeo), alEdgeMat));
      baseMesh.position.y = dir * (baseH / 2);
      hsGroup.add(baseMesh);

      // Add extruded cooling fins
      const finH = Math.max(1.2, blkH - baseH);
      const nFins = Math.max(3, Math.min(10, Math.floor(bw / 4.5)));
      const finW = Math.max(0.6, bw / (nFins * 2.4));
      const finGeo = new THREE.BoxGeometry(finW, finH, bh * 0.96);
      for (let f = 0; f < nFins; f++) {
        const fx = -bw / 2 + (bw / (nFins + 1)) * (f + 1);
        const fin = new THREE.Mesh(finGeo, alMat);
        fin.position.set(fx, dir * (baseH + finH / 2), 0);
        hsGroup.add(fin);
      }

      const offY = dir * (timH + 0.08);
      hsGroup.position.set(bx - w / 2, layerY[lIdx] + offY, -(by - h / 2));
      hsGroup.userData = { attachLayer: lIdx, offsetY: offY };
      this.hardwareGroup.add(hsGroup);
    }
  }

  _buildEnclosure(project, w, h, total) {
    if (hasCad(project)) {
      this.enclosureGroup.add(assemblyMesh(project.ecu, w, h));
      return;
    }
    const env = project.environment || {};
    if (!['sealed', 'metal', 'plastic'].includes(env.mode)) return;
    const isPlastic = env.mode === 'plastic';
    const len = Number(env.length || w + 20);
    const wid = Number(env.width || h + 18);
    const ht = Number(env.height || 26);
    const botGap = Number(env.botGap ?? 6);
    const topGap = Number(env.topGap ?? 12);
    const centerY = (topGap - botGap) / 2;

    const boxGeo = new THREE.BoxGeometry(len, ht, wid);
    const wire = new THREE.LineSegments(
      new THREE.EdgesGeometry(boxGeo),
      new THREE.LineBasicMaterial({ color: isPlastic ? 0x38bdf8 : 0x64748b, transparent: true, opacity: 0.72 })
    );
    wire.position.y = centerY;
    const shell = new THREE.Mesh(
      boxGeo,
      new THREE.MeshStandardMaterial({
        color: isPlastic ? 0x0f172a : 0x475569,
        transparent: true,
        opacity: isPlastic ? 0.1 : 0.08,
        roughness: isPlastic ? 0.75 : 0.45,
        metalness: isPlastic ? 0.05 : 0.55,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );
    shell.position.y = centerY;
    this.enclosureGroup.add(wire, shell);
  }

  /**
   * Build ANSYS-style color-coded boundary wireframes and convective/heat-flux vector arrows.
   * Pre-solve: uniform length proportional to h. Post-solve: scales & reverses with actual heat flux Q (W).
   */
  _buildBoundaries(project, w, h, total, fluxInfo) {
    this._clearGroup(this.boundaryGroup);

    const cad = hasCad(this.projectRef);
    const zScale = cad ? 1 : this.viewRef?.view3d?.zScale ?? 3.0;
    const explode = cad ? 0 : this.viewRef?.view3d?.explode ?? 0.0;
    const L = this.stackInfo?.L || project.layers || 2;
    const halfH = (total / 2) * zScale + ((L - 1) * explode) / 2;

    const topColor = 0x38bdf8; // Cyan — Top convection
    const botColor = 0x34d399; // Emerald — Bottom convection
    const sideColor = 0xfbbf24; // Amber — Side walls

    const makeRectWire = (rw, rh, yPos, color) => {
      const hw = rw / 2;
      const hh = rh / 2;
      const pts = [
        new THREE.Vector3(-hw, yPos, -hh),
        new THREE.Vector3(hw, yPos, -hh),
        new THREE.Vector3(hw, yPos, hh),
        new THREE.Vector3(-hw, yPos, hh),
        new THREE.Vector3(-hw, yPos, -hh),
      ];
      return new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 })
      );
    };

    const topY = halfH + 1.8;
    const botY = -halfH - 1.8;

    // Top face boundary wireframe & 3x3 arrows
    if (Number(project.topH || 0) > 0 || (fluxInfo && Math.abs(fluxInfo.top_W || 0) > 1e-4)) {
      this.boundaryGroup.add(makeRectWire(w + 1.5, h + 1.5, topY, topColor));
      const qTop = fluxInfo ? Number(fluxInfo.top_W || 0) : Number(project.topH || 8);
      const dirY = qTop >= 0 ? 1 : -1;
      const len = fluxInfo
        ? Math.max(3.5, Math.min(14, 3.5 + Math.abs(qTop) * 1.4))
        : Math.max(4, Math.min(12, 3 + Number(project.topH || 8) * 0.25));
      for (const fx of [-0.32, 0, 0.32]) {
        for (const fz of [-0.3, 0, 0.3]) {
          const origin = new THREE.Vector3(fx * w, dirY > 0 ? topY + 0.5 : topY + len + 0.5, fz * h);
          const arrow = new THREE.ArrowHelper(
            new THREE.Vector3(0, dirY, 0),
            origin,
            len,
            topColor,
            Math.min(2.6, len * 0.32),
            1.3
          );
          this.boundaryGroup.add(arrow);
        }
      }
    }

    // Bottom face boundary wireframe & 3x3 arrows
    if (Number(project.botH || 0) > 0 || (fluxInfo && Math.abs(fluxInfo.bottom_W || 0) > 1e-4)) {
      this.boundaryGroup.add(makeRectWire(w + 1.5, h + 1.5, botY, botColor));
      const qBot = fluxInfo ? Number(fluxInfo.bottom_W || 0) : Number(project.botH || 5);
      const dirY = qBot >= 0 ? -1 : 1;
      const len = fluxInfo
        ? Math.max(3.5, Math.min(14, 3.5 + Math.abs(qBot) * 1.4))
        : Math.max(4, Math.min(12, 3 + Number(project.botH || 5) * 0.25));
      for (const fx of [-0.32, 0, 0.32]) {
        for (const fz of [-0.3, 0, 0.3]) {
          const origin = new THREE.Vector3(fx * w, dirY < 0 ? botY - 0.5 : botY - len - 0.5, fz * h);
          const arrow = new THREE.ArrowHelper(
            new THREE.Vector3(0, dirY, 0),
            origin,
            len,
            botColor,
            Math.min(2.6, len * 0.32),
            1.3
          );
          this.boundaryGroup.add(arrow);
        }
      }
    }

    // Side faces boundary wireframe & outward arrows on 4 edges
    if (Number(project.sideH || 0) > 0 || (fluxInfo && Math.abs(fluxInfo.side_W || 0) > 1e-4)) {
      this.boundaryGroup.add(makeRectWire(w + 3.0, h + 3.0, 0, sideColor));
      const qSide = fluxInfo ? Number(fluxInfo.side_W || 0) : Number(project.sideH || 6);
      const sign = qSide >= 0 ? 1 : -1;
      const len = fluxInfo
        ? Math.max(3.2, Math.min(11, 3.2 + Math.abs(qSide) * 2.5))
        : Math.max(3.5, Math.min(10, 3 + Number(project.sideH || 6) * 0.22));
      const sides = [
        { pos: [w / 2 + 2.0, 0, -h * 0.22], dir: [sign, 0, 0] },
        { pos: [w / 2 + 2.0, 0, h * 0.22], dir: [sign, 0, 0] },
        { pos: [-w / 2 - 2.0, 0, -h * 0.22], dir: [-sign, 0, 0] },
        { pos: [-w / 2 - 2.0, 0, h * 0.22], dir: [-sign, 0, 0] },
        { pos: [-w * 0.22, 0, h / 2 + 2.0], dir: [0, 0, sign] },
        { pos: [w * 0.22, 0, h / 2 + 2.0], dir: [0, 0, sign] },
        { pos: [-w * 0.22, 0, -h / 2 - 2.0], dir: [0, 0, -sign] },
        { pos: [w * 0.22, 0, -h / 2 - 2.0], dir: [0, 0, -sign] },
      ];
      for (const s of sides) {
        const origin = new THREE.Vector3(...s.pos);
        if (sign < 0) origin.addScaledVector(new THREE.Vector3(...s.dir), -len);
        const arrow = new THREE.ArrowHelper(
          new THREE.Vector3(...s.dir),
          origin,
          len,
          sideColor,
          Math.min(2.2, len * 0.35),
          1.1
        );
        this.boundaryGroup.add(arrow);
      }
    }
  }

  /**
   * Upload Float32Array thermal field for ALL copper layers to GPU DataTextures
   * and update ANSYS boundary arrows with post-solve heat flux.
   */
  setThermalField(resultState, view, layerOnly = false) {
    if (view) this.viewRef = view;

    const cmap = view?.colormap || 'turbo';
    if (cmap !== this.currentColormap) {
      this.currentColormap = cmap;
      const old = this.lutTex;
      this.lutTex = this._makeLutTexture(cmap);
      for (const e of this.layerEntries) {
        e.shaderMat.uniforms.uLutTex.value = this.lutTex;
      }
      if (old) old.dispose();
    }

    const geometry = thermalGeometry({ result: resultState, project: this.projectRef, board: this.boardMeta, view });
    const resData = geometry ? resultState.data : null;
    const fieldData = geometry ? resultState.fieldData : null;
    const meta = resData?.fields_meta;
    const hasField = Boolean(resData && fieldData && meta && meta.layers > 0);
    const sameFrame = layerOnly && this.resultRef === resultState &&
      this.uploadedMoment === view?.momentIdx && this.uploadedCase === view?.caseIdx;
    this.resultRef = hasField ? resultState : null;
    if (!hasField && resultState?.fieldData) {
      this.pickLayer = null;
      this.pickGroup.visible = false;
    }

    const amb = resultState?.snapshotAmbient ?? this.projectRef?.ambient ?? 25;
    const mIdx = view?.momentIdx ?? 0;
    const cIdx = view?.caseIdx ?? 0;

    let minRise = 0;
    let maxRise = 1;
    if (hasField) {
      if (view?.scaleMode === 'locked') {
        minRise = (view.lockMinC ?? amb) - amb;
        maxRise = Math.max(minRise + 0.1, (view.lockMaxC ?? amb + 100) - amb);
      } else {
        const scope =
          view?.scaleMode === 'layer' && (view?.view3d?.soloLayer ?? -1) >= 0
            ? view.view3d.soloLayer
            : view?.scaleMode === 'layer'
              ? view.activeLayer ?? 0
              : 'all';
        const momentArg = view?.scaleMode === 'timeline' ? 'timeline' : mIdx;
        const b = computeFieldColorRange(
          fieldData,
          meta,
          momentArg,
          cIdx,
          scope,
          amb,
          geometry.fill,
          localFieldMetadata(resData)
        );
        minRise = b.minRise;
        maxRise = b.maxRise;
      }
    }

    // Every layer of this frame is already resident. Changing visibility
    // only updates the scale and mesh flags, even for fine submodel tiles.
    for (const entry of this.layerEntries) {
      const u = entry.shaderMat.uniforms;
      u.uMinRise.value = minRise ?? 0;
      u.uMaxRise.value = maxRise ?? 1;
      u.uHasField.value = hasField && minRise !== null && entry.layerIdx < meta.layers &&
        extractFieldSlice(fieldData, meta, mIdx, cIdx, entry.layerIdx) ? 1.0 : 0.0;
    }
    if (sameFrame) {
      this.applyViewOptions(view);
      return;
    }
    const local = hasField ? localFieldMetadata(resData).slice(0, 24) : [];
    // Each tile occupies its own rows. A half-texel clamp avoids bleeding at seams.
    const limit = this.renderer.capabilities.maxTextureSize;
    const tiles = [];
    let width = 1;
    let height = 0;
    for (const sub of local) {
      if (sub.nx > limit || height + sub.ny > limit) break;
      tiles.push({ sub, y: height });
      width = Math.max(width, sub.nx);
      height += sub.ny;
    }
    for (const entry of this.layerEntries) {
      const u = entry.shaderMat.uniforms;
      u.uLocalCount.value = 0;
      if (entry.localTex) {
        entry.localTex.dispose();
        entry.localTex = null;
        u.uLocalTex.value = entry.tempTex;
      }
      if (tiles.length) {
        const values = new Float32Array(width * height);
        for (const { sub, y } of tiles) {
          const slice = extractFieldSlice(fieldData, sub, mIdx, cIdx, entry.layerIdx);
          if (!slice) continue;
          const k = u.uLocalCount.value++;
          u.uRegion.value[k].set(sub.x0_mm / geometry.w, sub.y0_mm / geometry.h,
            (sub.x0_mm + sub.w_mm) / geometry.w, (sub.y0_mm + sub.h_mm) / geometry.h);
          u.uTile.value[k].set(.5 / width, (y + .5) / height,
            (sub.nx - .5) / width, (y + sub.ny - .5) / height);
          for (let i = 0; i < sub.ny; i++) {
            values.set(slice.subarray(i * sub.nx, (i + 1) * sub.nx), (y + i) * width);
          }
        }
        const texture = new THREE.DataTexture(values, width, height, THREE.RedFormat, THREE.FloatType);
        texture.minFilter = texture.magFilter = THREE.LinearFilter;
        texture.needsUpdate = true;
        entry.localTex = texture;
        u.uLocalTex.value = texture;
        u.uLocalTexel.value.set(1 / width, 1 / height);
      }

      if (hasField && entry.layerIdx < meta.layers) {
        const slice = extractFieldSlice(fieldData, meta, mIdx, cIdx, entry.layerIdx);
        if (slice) {
          // Copy slice into a fresh Float32Array owned by DataTexture
          const copy = new Float32Array(slice);
          if (entry.tempTex) entry.tempTex.dispose();
          const tex = new THREE.DataTexture(copy, meta.nx, meta.ny, THREE.RedFormat, THREE.FloatType);
          tex.minFilter = THREE.LinearFilter;
          tex.magFilter = THREE.LinearFilter;
          tex.flipY = false;
          tex.needsUpdate = true;
          entry.tempTex = tex;
          u.uTempTex.value = tex;
        }
      }
    }

    this.uploadedMoment = mIdx;
    this.uploadedCase = cIdx;
    // Update ANSYS boundary arrows with actual solved heat flux if available
    if (this.projectRef && this.stackInfo) {
      const fluxInfo = resData?.boundary_flux?.[mIdx]?.[cIdx] || null;
      this._buildBoundaries(
        this.projectRef,
        this.stackInfo.w,
        this.stackInfo.h,
        this.stackInfo.total,
        fluxInfo
      );
    }

    this.applyViewOptions(view);
    this.requestRender();
  }

  /**
   * Apply Z-axis scale, exploded layer spacing, solo layer, display mode, and visibility toggles.
   */
  applyViewOptions(view) {
    if (!view) return;
    this.viewRef = view;
    const v3 = view.view3d || {};
    const cad = hasCad(this.projectRef);
    const zScale = cad ? 1 : Math.max(1, Math.min(15, Number(v3.zScale || 3.0)));
    const explode = cad ? 0 : Math.max(0, Math.min(18, Number(v3.explode || 0)));
    const solo = typeof v3.soloLayer === 'number' ? v3.soloLayer : -1;
    const modeMap = { solid: 0, thermal: 1, hybrid: 2 };
    const modeInt = modeMap[v3.displayMode] ?? 2;
    const opacity = Math.max(0.2, Math.min(1.0, Number(v3.thermalOpacity ?? 0.88)));

    const L = this.layerEntries.length;
    const layerYMap = new Map();

    for (let k = 0; k < L; k++) {
      const entry = this.layerEntries[k];
      // Layer 0 is Top (+Y), Layer L-1 is Bottom (-Y)
      const explodeOff = ((L - 1) / 2 - k) * explode;
      const yPos = entry.baseY * zScale + explodeOff;
      entry.mesh.position.y = yPos;
      layerYMap.set(k, yPos);

      const isSoloHidden = solo >= 0 && k !== solo;
      entry.mesh.visible = !isSoloHidden;
      entry.shaderMat.uniforms.uMode.value = modeInt;
      entry.shaderMat.uniforms.uOpacity.value = opacity;
      entry.shaderMat.uniforms.uAlphaScale.value = isSoloHidden ? 0.0 : 1.0;
    }

    // A temperature marker belongs to its original layer, even in exploded view.
    if (layerYMap.has(this.pickLayer)) {
      this.pickGroup.visible = solo < 0 || solo === this.pickLayer;
      this.pickMarker.position.y = layerYMap.get(this.pickLayer) + 0.6;
      this.pickRing.position.y = layerYMap.get(this.pickLayer) + 0.12;
    }

    // Dielectric slabs follow Z-scale + explode midpoint and hide automatically when soloing a layer
    this.dielectricGroup.visible = Boolean(v3.showDielectric) && solo < 0 && explode < 0.5;
    for (let g = 0; g < this.dielectricEntries.length; g++) {
      const d = this.dielectricEntries[g];
      d.mesh.position.y = d.baseY * zScale;
      d.mesh.scale.y = zScale;
    }

    // Stretch via barrels smoothly to span outer layers
    this.viaGroup.visible = Boolean(v3.showVias) && solo < 0;
    const totalSpan = cad ? this.stackInfo.total :
      L >= 2
        ? Math.abs((layerYMap.get(0) ?? 0) - (layerYMap.get(L - 1) ?? 0)) + 0.2
        : (this.stackInfo?.total || 1.6) * zScale;
    for (const child of this.viaGroup.children) {
      const baseH = child.userData?.baseHeight || 1.6;
      child.scale.y = totalSpan / Math.max(0.05, baseH);
    }

    // Move each package as a rigid body to the corresponding display surface.
    // The STEP-only preview retains its own thickness and original placements.
    const stack = this.stackInfo?.total || 1.6;
    const outerShift = (stack*zScale - (this.projectRef?.pcba?.thickness_mm || stack)) / 2
      + Math.max(0, L - 1) * explode / 2;
    this.pcbaAssembly.layout(v3.showComponents, solo, L, outerShift, -outerShift);

    // Keep components & hardware snapped onto their host copper layers.
    this.componentGroup.visible = Boolean(v3.showComponents);
    for (const child of this.componentGroup.children) {
      const lIdx = child.userData?.attachLayer ?? 0;
      child.visible = (solo < 0 || solo === lIdx) &&
        !this.pcbaAssembly.coversSource(child.userData.sourceRef, lIdx);
      const hostY = layerYMap.get(lIdx) ?? 0;
      child.position.y = hostY;
    }

    this.hardwareGroup.visible = Boolean(v3.showComponents);
    for (const child of this.hardwareGroup.children) {
      const lIdx = child.userData?.attachLayer ?? 0;
      child.visible = solo < 0 || solo === lIdx;
      const hostY = layerYMap.get(lIdx) ?? 0;
      child.position.y = hostY + (child.userData?.offsetY || 0);
    }

    this.boundaryGroup.visible = Boolean(v3.showBoundaries);
    this.enclosureGroup.visible = Boolean(v3.showEnclosure);
    this.requestRender();
  }

  setPcba(pcba) {
    if (!this.stackInfo) return;
    const { w, h } = this.stackInfo;
    this.pcbaAssembly.setModel(pcba, w, h);
    this.applyViewOptions(this.viewRef);
  }

  setPcbaSelection(id) {
    this.pcbaAssembly.setSelection(id);
    this.requestRender();
  }

  setPcbaVisible(visible) {
    this.pcbaAssembly.visible = Boolean(visible);
    this.applyViewOptions(this.viewRef);
  }

  focusPcbaPart(id) {
    const box = this.pcbaAssembly.bounds(id);
    if (!box) return false;
    const center = box.getCenter(new THREE.Vector3());
    const radius = box.getSize(new THREE.Vector3()).length() / 2;
    const fit = Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)) * Math.min(1, this.camera.aspect);
    const distance = Math.max(this.controls.minDistance, radius * (1 + 1.25 / fit));
    const direction = this.camera.position.clone().sub(this.controls.target).normalize();
    this.controls.target.copy(center);
    this.camera.position.copy(center).addScaledVector(direction, distance);
    this.controls.update();
    this.onPresetChange?.(null);
    this.requestRender();
    return true;
  }

  _boardOccludesPick(hit) {
    const grid = this.boardMeta?.fill?.[hit.object.userData.layerIdx];
    if (grid?.length && grid[0]?.length && hit.uv) {
      const i = Math.min(grid[0].length - 1, Math.floor(hit.uv.x * grid[0].length));
      const j = Math.min(grid.length - 1, Math.floor(hit.uv.y * grid.length));
      return !(grid[j]?.[i] < 0);
    }
    const outline = this.boardMeta?.outline;
    if (!outline || outline.length < 3) return true;
    const x = this.stackInfo.w / 2 + hit.point.x;
    const y = this.stackInfo.h / 2 - hit.point.z;
    let inside = false;
    for (let i = 0, j = outline.length - 1; i < outline.length; j = i++) {
      const [ax, ay] = outline[j];
      const [bx, by] = outline[i];
      if ((ay > y) !== (by > y) && x < ax + (bx - ax) * (y - ay) / (by - ay)) inside = !inside;
    }
    return inside;
  }

  _handlePick(event) {
    if (!this.stackInfo || !this.layerEntries.length) return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1
    );
    this.raycaster.setFromCamera(ndc, this.camera);
    const meshes = this.layerEntries.filter((e) => e.mesh.visible).map((e) => e.mesh);
    const hasPcba = this.pcbaAssembly?.group.visible;
    if (hasPcba) {
      for (const mesh of meshes) mesh.updateWorldMatrix(true, false);
    }
    const hits = this.raycaster.intersectObjects(meshes, false);
    if (hasPcba) {
      const boardHit = hits.find(hit => this._boardOccludesPick(hit));
      const id = this.pcbaAssembly.pick(this.raycaster, boardHit?.distance);
      if (id) {
        window.dispatchEvent(new CustomEvent('pcba-pick', { detail: { id } }));
        return;
      }
    }
    if (!hits.length) return;

    const hit = hits[0];
    const layerIdx = hit.object.userData.layerIdx ?? 0;
    const { w, h } = this.stackInfo;
    const xMm = hit.point.x + w / 2;
    const yMm = -hit.point.z + h / 2;
    if (!Number.isFinite(xMm) || !Number.isFinite(yMm) || xMm < 0 || xMm > w || yMm < 0 || yMm > h) return;

    this.pickMarker.position.set(hit.point.x, hit.point.y + 0.6, hit.point.z);
    this.pickRing.position.set(hit.point.x, hit.point.y + 0.12, hit.point.z);
    this.pickLayer = layerIdx;
    this.pickGroup.visible = true;
    this.requestRender();

    const resData = this.resultRef?.data;
    const mIdx = this.viewRef?.momentIdx ?? 0;
    const sample = sampleBoardTemperature({
      result: this.resultRef, project: this.projectRef, board: this.boardMeta, view: this.viewRef,
    }, { layer: layerIdx + 1, xMm, yMm });

    if (this.onPick) {
      this.onPick({
        layer: layerIdx + 1,
        xMm,
        yMm,
        tempC: sample ? sample.bilinearTempC : null,
        riseK: sample ? sample.bilinearRiseK : null,
        cellTempC: sample ? sample.tempC : null,
        bilinearTempC: sample ? sample.bilinearTempC : null,
        cellMm: sample ? sample.cellMm : null,
        source: sample ? sample.source : null,
        momentLabel: (sample && resData.moment_labels?.[mIdx]) || '仿真前预览',
      });
    }
  }

  focusPoint(layerIdx, xMm, yMm) {
    if (!this.stackInfo) return;
    const { w, h } = this.stackInfo;
    const entry = this.layerEntries[Math.max(0, Math.min(this.layerEntries.length - 1, layerIdx))];
    const wx = xMm - w / 2;
    const wz = -(yMm - h / 2);
    const wy = entry ? entry.mesh.position.y : 0;
    this.pickMarker.position.set(wx, wy + 0.6, wz);
    this.pickRing.position.set(wx, wy + 0.12, wz);
    this.pickLayer = layerIdx;
    this.pickGroup.visible = true;
    this.controls.target.set(wx, wy, wz);
    this.controls.update();
    this.requestRender();
  }

  dispose() {
    this.disposed = true;
    if (this.pendingRaf) cancelAnimationFrame(this.pendingRaf);
    this.resizeObserver.disconnect();
    this.renderer.domElement.removeEventListener('pointerdown', this._onPointerDown);
    this.renderer.domElement.removeEventListener('pointerup', this._onPointerUp);
    this.renderer.domElement.removeEventListener('dblclick', this._onDblClick);
    if (this.triadCanvas && this._onTriadClick) {
      this.triadCanvas.removeEventListener('click', this._onTriadClick);
    }
    this.controls.dispose();
    this.pcbaAssembly.dispose();
    for (const e of this.layerEntries) {
      if (e.copperTex) e.copperTex.dispose();
      if (e.tempTex) e.tempTex.dispose();
      if (e.localTex) e.localTex.dispose();
    }
    if (this.lutTex) this.lutTex.dispose();
    if (this.bgTex) this.bgTex.dispose();
    if (this.envRT) this.envRT.dispose();
    this.renderer.dispose();
  }
}
