import * as THREE from 'three';

const colorDefault = 0x8798a8;
const colorSelected = 0x54edda;
const normalizeRef = value => String(value ?? '').trim().toUpperCase();

function partMesh(part, matrix, w, h) {
  const { vertices, indices } = part;
  if (!vertices || vertices.length < 9 || vertices.length % 3 ||
      !Array.isArray(indices) || indices.length < 3 || indices.length % 3 ||
      !indices.every(index => Number.isInteger(index) && index >= 0 && index < vertices.length / 3)) return null;

  const [a, b, c, tx, d, e, f, ty, g, j, k, tz] = matrix;
  const [ox, oy, oz] = vertices;
  const positions = new Float32Array(vertices.length);
  // Remove the CAD origin in double precision before packing local GPU vertices.
  for (let i = 0; i < vertices.length; i += 3) {
    const x = vertices[i] - ox;
    const y = vertices[i + 1] - oy;
    const z = vertices[i + 2] - oz;
    positions[i] = a * x + b * y + c * z;
    positions[i + 1] = g * x + j * y + k * z;
    positions[i + 2] = -(d * x + e * y + f * z);
    if (!Number.isFinite(positions[i]) || !Number.isFinite(positions[i + 1]) || !Number.isFinite(positions[i + 2])) return null;
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeBoundingBox();
  const color = /^#[0-9a-f]{6}$/i.test(part.color) ? Number.parseInt(part.color.slice(1), 16) : colorDefault;
  const material = new THREE.MeshStandardMaterial({
    color, side: THREE.DoubleSide, flatShading: true, roughness: 0.57, metalness: 0.16,
  });
  const mesh = new THREE.Mesh(geometry, material);
  // Board (x, y, z) is Three.js (x, z, -y) around the PCB centre.
  mesh.position.set(a * ox + b * oy + c * oz + tx - w / 2,
    g * ox + j * oy + k * oz + tz, h / 2 - (d * ox + e * oy + f * oz + ty));
  mesh.name = part.name || part.id;
  mesh.userData = { id: part.id, ref: part.ref, color, baseY: mesh.position.y };
  return mesh;
}

export class PcbaAssembly {
  constructor() {
    this.group = new THREE.Group();
    this.group.visible = false;
    this.parts = new Map();
    this.groupsByRef = new Map();
    this.sourceParts = new Map();
    this.excluded = new Set();
  }

  setModel(pcba, w, h) {
    const { parts, board_id: boardId, board_ids: boardIds, detached, matrix } = pcba || {};
    const valid = detached !== true && Array.isArray(parts) && Array.isArray(matrix) &&
      matrix.length === 12 && matrix.every(Number.isFinite);
    if (!valid) {
      this.dispose();
      return;
    }

    const excluded = new Set(Array.isArray(boardIds) ? boardIds : boardId ? [boardId] : []);
    if (parts !== this.source || excluded.size !== this.excluded.size ||
        [...excluded].some(id => !this.excluded.has(id)) || w !== this.w || h !== this.h ||
        !matrix.every((value, i) => value === this.matrix[i])) {
      this.dispose();
      this.source = parts;
      this.excluded = excluded;
      this.matrix = [...matrix];
      this.w = w;
      this.h = h;
      for (const part of parts) {
        if (!part?.id || excluded.has(part.id) || this.parts.has(part.id)) continue;
        const mesh = partMesh(part, matrix, w, h);
        if (!mesh) continue;
        this.parts.set(part.id, mesh);
        this.group.add(mesh);
      }
    }

    this.groupsByRef.clear();
    this.sourceParts.clear();
    const mountingRanges = new Map();
    for (const [id, mesh] of this.parts) {
      const match = pcba.matches?.[id];
      const confirmed = match?.method === 'reference' || match?.method === 'position';
      const ref = match?.method === 'conflict' ? '' : normalizeRef(confirmed ? match.ref : mesh.userData.ref);
      mesh.userData.refKey = ref;
      if (confirmed && ref) {
        if (!this.sourceParts.has(ref)) this.sourceParts.set(ref, []);
        this.sourceParts.get(ref).push(mesh);
      }
      if (ref) {
        if (!this.groupsByRef.has(ref)) this.groupsByRef.set(ref, []);
        this.groupsByRef.get(ref).push(mesh);
      }
      const { min, max } = mesh.geometry.boundingBox;
      const baseY = mesh.userData.baseY;
      const key = ref || mesh;
      const range = mountingRanges.get(key) || { min: Infinity, max: -Infinity };
      range.min = Math.min(range.min, min.y + baseY);
      range.max = Math.max(range.max, max.y + baseY);
      if (match?.side === 'top' || match?.side === 'bottom') {
        const onTop = match.side === 'top';
        if (confirmed || (match.method === 'step' && range.onTop === undefined)) range.onTop = onTop;
        const shift = match.mount_shift_mm;
        // An overlay replaces the STEP board bodies. The complete preview shows the original mounts.
        if (excluded.size && Number.isFinite(shift) && (!range.mount || Math.abs(shift) > Math.abs(range.mount.shift))) {
          range.mount = { onTop, shift };
        }
      }
      mountingRanges.set(key, range);
    }
    for (const mesh of this.parts.values()) {
      const { min, max, onTop, mount } = mountingRanges.get(mesh.userData.refKey || mesh);
      mesh.userData.onTop = mount?.onTop ?? onTop ?? (min + max >= 0);
      mesh.userData.mountShift = mount?.shift ?? 0;
    }
    this.visible = pcba.visible !== false;
    this.setSelection(pcba.selected_id);
  }

  selection(id) {
    const mesh = this.parts.get(id);
    if (!mesh) return [];
    return this.groupsByRef.get(mesh.userData.refKey) || [mesh];
  }

  setSelection(id) {
    const selected = new Set(this.selection(id));
    for (const mesh of this.parts.values()) {
      const highlighted = selected.has(mesh);
      mesh.material.color.setHex(highlighted ? colorSelected : mesh.userData.color);
      mesh.material.emissive.setHex(highlighted ? 0x163d37 : 0x000000);
    }
  }

  layout(showComponents, solo, layerCount, topShift, bottomShift) {
    this.group.visible = Boolean(showComponents && this.visible && this.parts.size);
    for (const mesh of this.parts.values()) {
      const { onTop, baseY, mountShift } = mesh.userData;
      const layer = onTop ? 0 : Math.max(0, layerCount - 1);
      mesh.userData.layer = layer;
      mesh.visible = solo < 0 || solo === layer;
      // Translate the whole package with its mounting surface.
      mesh.position.y = baseY + mountShift + (onTop ? topShift : bottomShift);
    }
  }

  coversSource(ref, layer) {
    return this.group.visible && this.sourceParts.get(normalizeRef(ref))?.some(mesh =>
      mesh.visible && mesh.userData.layer === layer);
  }

  pick(raycaster, boardDistance = Infinity) {
    if (!this.group.visible) return null;
    this.group.updateWorldMatrix(true, true);
    const [hit] = raycaster.intersectObjects(this.group.children.filter(mesh => mesh.visible), false);
    return hit && hit.distance <= boardDistance ? hit.object.userData.id : null;
  }

  bounds(id) {
    if (!this.group.visible) return null;
    this.group.updateWorldMatrix(true, true);
    const box = new THREE.Box3();
    for (const mesh of this.selection(id)) {
      if (mesh.visible) box.expandByObject(mesh);
    }
    return box.isEmpty() ? null : box;
  }

  dispose() {
    for (const mesh of this.parts.values()) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    this.group.clear();
    this.group.visible = false;
    this.parts.clear();
    this.groupsByRef.clear();
    this.sourceParts.clear();
    this.excluded.clear();
    this.source = null;
  }
}
