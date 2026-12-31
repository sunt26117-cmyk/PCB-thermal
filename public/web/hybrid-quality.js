import { networkCurrent } from './electrical-utils.js';

export const HYBRID_QUALITY_LABELS = Object.freeze({ fast: '快速', balanced: '均衡', fine: '精细' });

export function normalizeHybridQuality(value) {
  return typeof value === 'string' && Object.hasOwn(HYBRID_QUALITY_LABELS, value) ? value : 'balanced';
}

export function hybridPeakCurrent(electrical) {
  if (!electrical?.enabled || (electrical.action ?? 'coupled') !== 'coupled') return 0;
  let peak = 0;
  for (const network of [electrical, ...(electrical.additional_networks || [])]) {
    const current = Math.abs(networkCurrent(network));
    const profile = network.current_profile;
    const scale = profile?.length ? Math.max(...profile.map(point => Math.abs(point.scale))) : 1;
    if (Number.isFinite(current * scale)) peak = Math.max(peak, current * scale);
  }
  return peak;
}

export function estimateHybridSizes(project, board) {
  let density = 0, sources = 0;
  for (const [, , , , width, height, watts] of project.sources || []) {
    if (width > 0 && height > 0 && Number.isFinite(watts) && watts > 0) {
      density = Math.max(density, watts / (width * height));
      sources++;
    }
  }
  const holes = Math.max(project.vias?.length ?? 0, project.drill ? 1 : 0,
    (board?.vias?.length ?? 0) + (board?.non_plated?.length ?? 0));
  const amps = hybridPeakCurrent(project.electrical);
  const cell = Number(project.cell) > 0 ? Number(project.cell) : 1.5;
  let pitches = [.32, .2, .125];
  if (density >= .25 || holes >= 20 || amps >= 15 || cell <= .25) pitches = [.16, .1, .0625];
  else if (density >= .05 || holes > 0 || amps >= 2 || sources >= 3 || cell <= .5) pitches = [.2, .125, .08];
  return { recommended: 'balanced', profiles: Object.fromEntries(Object.keys(HYBRID_QUALITY_LABELS).map((preset, i) =>
    [preset, { pitch_mm: pitches[i], triangle_mm: pitches[i] * .16 }])) };
}

export function validHybridSizes(value) {
  return Object.keys(HYBRID_QUALITY_LABELS).every(preset => {
    const profile = value?.profiles?.[preset];
    return [profile?.pitch_mm, profile?.triangle_mm].every(size => Number.isFinite(size) && size > 0);
  });
}

export function hybridSizeText(value) {
  return Number(value.toPrecision(5));
}
