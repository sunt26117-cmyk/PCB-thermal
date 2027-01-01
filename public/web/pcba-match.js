// Gerber may report inferred copper clusters when it has no component references.
const syntheticSources = new Set(['ic_cluster', 'pad']);
const designatorPattern = /^[A-Z]+[0-9]+[A-Z]?$/;
const sideTolerance = 0.05;
const maximumSurfaceGap = 0.8;

function label(value) {
  return typeof value === 'string' ? value.trim() : '';
}

function lookupKey(value) {
  return label(value).toUpperCase();
}

function gerberComponents(board, project) {
  const layerCount = board?.layers ?? project?.layers;
  return (board?.components ?? []).filter(component =>
    label(component.ref) && !syntheticSources.has(component.source)
  ).map(component => ({
    ...component,
    ref: label(component.ref),
    side: component.layer === 1 ? 'top' :
      layerCount > 1 && component.layer === layerCount ? 'bottom' : 'unknown',
  }));
}

export function transformBounds(part, matrix) {
  if (!matrix || matrix.length !== 12 || !matrix.every(Number.isFinite)) return null;
  const minimum = [Infinity, Infinity, Infinity];
  const maximum = [-Infinity, -Infinity, -Infinity];
  function include(x, y, z) {
    for (let axis = 0; axis < 3; axis++) {
      const i = axis * 4;
      const value = matrix[i] * x + matrix[i + 1] * y + matrix[i + 2] * z + matrix[i + 3];
      minimum[axis] = Math.min(minimum[axis], value);
      maximum[axis] = Math.max(maximum[axis], value);
    }
  }

  const vertices = part.vertices;
  if (vertices?.length >= 3 && vertices.length % 3 === 0 && vertices.every(Number.isFinite)) {
    // Recompute extrema in the board axes. Rotating the STEP bounds alone can inflate them.
    for (let i = 0; i < vertices.length; i += 3) include(vertices[i], vertices[i + 1], vertices[i + 2]);
  } else {
    const bounds = part.bounds;
    if (!bounds || bounds.length !== 6 || !bounds.every(Number.isFinite) ||
        bounds[0] > bounds[3] || bounds[1] > bounds[4] || bounds[2] > bounds[5]) return null;
    for (const x of [bounds[0], bounds[3]]) {
      for (const y of [bounds[1], bounds[4]]) {
        for (const z of [bounds[2], bounds[5]]) include(x, y, z);
      }
    }
  }
  const bounds = [...minimum, ...maximum];
  return bounds.every(Number.isFinite) ? bounds : null;
}

// A flexible tail can sit near the bottom of a rigid stack while carrying
// components on its own top face. Query the actual sheet under the part.
export function sheetLookup(assembly, matrix) {
  const sheets = assembly?.board_ids && assembly.board_group?.sheets;
  if (!sheets?.length || !matrix) return () => null;
  const projected = sheets.map(sheet => {
    const xy = [];
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity, mid = 0;
    for (const [a,b,c] of sheet.rim) {
      const x = matrix[0]*a + matrix[1]*b + matrix[2]*c + matrix[3];
      const y = matrix[4]*a + matrix[5]*b + matrix[6]*c + matrix[7];
      mid += matrix[8]*a + matrix[9]*b + matrix[10]*c + matrix[11];
      xy.push([x,y]);
      x0 = Math.min(x0,x); x1 = Math.max(x1,x);
      y0 = Math.min(y0,y); y1 = Math.max(y1,y);
    }
    return {xy,x0,x1,y0,y1,mid:mid/xy.length,half:sheet.thickness_mm/2};
  });
  return (x,y) => {
    for (const sheet of projected) {
      const {xy,x0,x1,y0,y1} = sheet;
      if (x<x0 || x>x1 || y<y0 || y>y1) continue;
      let inside = false;
      for (let i=0,j=xy.length-1; i<xy.length; j=i++) {
        const [a,b]=xy[i], [c,d]=xy[j];
        if ((b>y)!==(d>y) && x < a+(c-a)*(y-b)/(d-b)) inside=!inside;
      }
      if (inside) return sheet;
    }
    return null;
  };
}

function placedGeometry(part, matrix, halfThickness, lookup) {
  const bounds = transformBounds(part, matrix);
  if (!bounds) return null;
  const [x0, y0, low, x1, y1, high] = bounds;
  const sheet = lookup((x0+x1)/2, (y0+y1)/2);
  const mid = sheet?.mid ?? 0, half = sheet?.half ?? halfThickness;
  const z0 = low-mid, z1 = high-mid;
  const above = z1 - half;
  const below = -half - z0;
  const centerZ = (z0 + z1) / 2;
  let side = 'unknown';
  if (above > sideTolerance && (z0 >= -sideTolerance ||
      (centerZ > sideTolerance && above > Math.max(0, below) * 2))) side = 'top';
  if (below > sideTolerance && (z1 <= sideTolerance ||
      (centerZ < -sideTolerance && below > Math.max(0, above) * 2))) side = 'bottom';
  return {
    x: (x0 + x1) / 2, y: (y0 + y1) / 2,
    w: x1 - x0, h: y1 - y0,
    side,
    surfaceGap: side === 'top' ? z0 - half : -half - z1,
    shift: side === 'unknown' ? 0 : (side === 'top' ? 1 : -1)*(halfThickness-half)-mid,
  };
}

function nameReferences(name, byRef) {
  const key = lookupKey(name);
  if (byRef.has(key)) return [key];
  // XDE formats occurrence names as "definition (instance)".
  const instance = key.match(/\(([^()]+)\)$/)?.[1].trim();
  if (byRef.has(instance)) return [instance];
  return [...new Set(key.split(/[^\p{L}\p{N}]+/u).filter(token =>
    designatorPattern.test(token) && byRef.has(token)
  ))];
}

function distance(geometry, component) {
  if (!geometry || !Number.isFinite(component.x) || !Number.isFinite(component.y)) return undefined;
  return Math.hypot(geometry.x - component.x, geometry.y - component.y);
}

function extent(value) {
  return Number.isFinite(value) && value > 0 ? value : 1;
}

function positionTolerance(component) {
  return Math.max(0.45, Math.min(1.5, 0.35 * Math.min(extent(component.w), extent(component.h))));
}

function neighbors(geometry, components) {
  if (!geometry || geometry.side === 'unknown') return [];
  return components.filter(component => component.side === geometry.side)
    .map(component => ({component, offset: distance(geometry, component)}))
    .filter(candidate => Number.isFinite(candidate.offset))
    .sort((a, b) => a.offset - b.offset);
}

function referenceConflict(geometry, component, offset, nearby) {
  if (!geometry) return false;
  if (component.side !== 'unknown' && geometry.side !== 'unknown' && component.side !== geometry.side) return true;
  if (offset === undefined) return false;
  const dx = Math.abs(geometry.x - component.x);
  const dy = Math.abs(geometry.y - component.y);
  const margin = Math.hypot(Math.max(0, dx - extent(component.w) / 2),
    Math.max(0, dy - extent(component.h) / 2));
  if (margin > 1.5) return true;
  const nearest = nearby[0];
  // Keep the reference for pins or other sub-solids in their own footprint.
  return margin > 0.25 && nearest && nearest.component !== component &&
    nearest.offset <= positionTolerance(nearest.component) && offset > nearest.offset * 2 + 0.35;
}

function positionMatch(geometry, nearby) {
  const [nearest, alternate] = nearby;
  if (!nearest || geometry.surfaceGap > maximumSurfaceGap) return null;
  const {component, offset} = nearest;
  if (offset > positionTolerance(component) ||
      (alternate && alternate.offset < Math.max(offset + 0.35, offset * 1.6))) return null;
  // A large mechanical solid can have its center coincident with a small component.
  const w = extent(component.w);
  const h = extent(component.h);
  if (geometry.w > Math.max(w + 0.75, w * 1.6) || geometry.h > Math.max(h + 0.75, h * 1.6)) return null;
  return nearest;
}

/** Match STEP entities to Gerber references in board-local millimeters. */
export function matchPcbaParts(assembly, board, project) {
  const components = gerberComponents(board, project);
  const byRef = new Map();
  for (const component of components) {
    const key = lookupKey(component.ref);
    if (!byRef.has(key)) byRef.set(key, []);
    byRef.get(key).push(component);
  }
  const thickness = Number(assembly?.thickness_mm ?? project?.thick);
  const halfThickness = Number.isFinite(thickness) && thickness > 0 ? thickness / 2 : 0;
  const lookup = sheetLookup(assembly, assembly.matrix);
  const matches = [];
  for (const part of assembly?.parts ?? []) {
    if (part.id === assembly.board_id || assembly.board_ids?.includes(part.id)) continue;
    const geometry = placedGeometry(part, assembly.matrix, halfThickness, lookup);
    const name = label(part.name);
    const explicit = label(part.ref);
    const fallback = explicit || name || String(part.id);
    const side = geometry?.side ?? 'unknown';
    function record(ref, method, resolvedSide = side, offset) {
      const match = {ref: ref.slice(0, 128), method, side: resolvedSide};
      if (Math.abs(geometry?.shift) > 1e-6) match.mount_shift_mm = geometry.shift;
      if (Number.isFinite(offset)) match.distance_mm = Math.round(offset * 1000) / 1000;
      matches.push([part.id, match]);
    }

    if (!byRef.size) {
      const trustedName = designatorPattern.test(lookupKey(name));
      record(fallback, explicit || trustedName || geometry ? 'step' : 'unmatched');
      continue;
    }
    const keys = explicit ? [lookupKey(explicit)] : nameReferences(name, byRef);
    if (keys.length > 1) {
      record(fallback, 'conflict');
      continue;
    }
    const candidates = byRef.get(keys[0]);
    const nearby = neighbors(geometry, components);
    if (candidates) {
      const [component] = candidates;
      const offset = distance(geometry, component);
      if (candidates.length > 1 || referenceConflict(geometry, component, offset, nearby)) {
        record(component.ref, 'conflict', side, offset);
      } else {
        record(component.ref, 'reference', component.side === 'unknown' ? side : component.side, offset);
      }
      continue;
    }
    // A supplied Gerber designator that isn't on the board must not be reassigned by proximity.
    const closest = explicit ? null : positionMatch(geometry, nearby);
    if (closest && byRef.get(lookupKey(closest.component.ref)).length === 1) {
      record(closest.component.ref, 'position', side, closest.offset);
    }
    else record(fallback, 'unmatched');
  }
  return Object.fromEntries(matches);
}
