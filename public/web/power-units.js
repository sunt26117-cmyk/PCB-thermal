const wattScales = new Map([
  ['W', 1], ['mW', 1e-3], ['uW', 1e-6], ['µW', 1e-6], ['μW', 1e-6], ['kW', 1e3],
]);

/** SI prefixes are case-sensitive. Callers must specify their default for unitless columns. */
export function powerUnitScale(unit) {
  const scale = wattScales.get(unit);
  if (scale === undefined) throw Error(`不支持的功耗单位“${unit}”，请使用 W、mW、uW、µW、μW 或 kW`);
  return scale;
}
