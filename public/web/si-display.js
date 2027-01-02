// Display only. Never parse these strings to select a bin or serialize a model.
export function reading(value, digits = 4) {
  if (!Number.isFinite(value)) return '—';
  if (!value) return '0';
  const rounded = Number(value.toPrecision(digits));
  if (!Number.isFinite(rounded)) return String(value);
  return Math.abs(rounded) < .001 || Math.abs(rounded) >= 1e6
    ? rounded.toExponential().replace('e+', 'e') : String(rounded);
}

export function frequency(hz, digits = 6) {
  if (!Number.isFinite(hz)) return '—';
  const units = ['Hz', 'kHz', 'MHz', 'GHz'];
  let i = 0;
  while (i < 3 && Math.abs(hz) >= 1000 ** (i + 1)) i++;
  const scaled = hz / 1000 ** i;
  // Keep a value just below a unit boundary on the correct side.
  if (i < 3 && Math.abs(Number(scaled.toPrecision(digits))) >= 1000)
    return String(scaled) + ' ' + units[i];
  return reading(scaled, digits) + ' ' + units[i];
}

export function frequencyLabels(values) {
  const labels = new Map();
  for (const hz of new Set(values)) {
    const label = frequency(hz);
    const group = labels.get(label) ?? [];
    group.push(hz);
    labels.set(label, group);
  }
  const result = new Map();
  for (const group of labels.values()) {
    let digits = 6, names = group.map(hz => frequency(hz));
    while (new Set(names).size < group.length && digits < 16) {
      digits++;
      names = group.map(hz => frequency(hz, digits));
    }
    const exact = new Set(names).size < group.length;
    group.forEach((hz, i) => result.set(hz, exact ? hz + ' Hz' : names[i]));
  }
  return values.map(hz => result.get(hz));
}

export function measurement(value, unit = '') {
  if (!Number.isFinite(value)) return '—';
  if (unit === 'Hz') return frequency(value);
  if (unit === 'kHz') return frequency(value * 1000);
  return reading(value) + (unit && ' ' + unit);
}
