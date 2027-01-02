import assert from 'node:assert/strict';
import test from 'node:test';
import { renderTransientChart } from './charts.js';
import { resultCsv } from './result-export.js';

function thermalSnapshot(probes: string[]) {
  const rises = probes.map((_, i) => 10 + i);
  return {
    snapshotAmbient: 25,
    snapshotProbes: probes,
    snapshotCases: ['Q1'],
    data: {
      t: [0, 1],
      z: [[probes.map(() => 0)], [rises]],
      aux_names: ['Tj_Q1'],
      aux: [[[0]], [[100]]],
      steady: [rises],
      aux_steady: [[100]],
    },
  };
}

function chartFixture() {
  type Button = { dataset: { seriesKey: string }; label: string; pressed: boolean; onclick?: () => void };
  const buttons: Button[] = [];
  const host = {
    innerHTML: '',
    querySelector: () => null,
    querySelectorAll(selector: string) {
      if (selector !== '.legend-item-btn') return [];
      buttons.splice(0, buttons.length, ...Array.from(this.innerHTML.matchAll(
        /data-series-key="([^"]+)" aria-pressed="(true|false)"[^>]*>.*?<span class="mono">([^<]+)<\/span>/g,
      ), ([, key, pressed, label]) => ({ dataset: { seriesKey: key }, label, pressed: pressed === 'true' })));
      return buttons;
    },
  };
  return { host, buttons, paths: () => [...host.innerHTML.matchAll(/<path /g)].length };
}

test('all 24 probes and junction curves are available as SVG paths and legend buttons', () => {
  const snapshot = thermalSnapshot(Array.from({ length: 24 }, (_, i) => 'P' + (i + 1)));
  const { host, buttons, paths } = chartFixture();
  renderTransientChart(host, snapshot, { caseIdx: 0 });
  assert.equal(buttons.length, 25);
  assert.equal(paths(), 25);
  assert.ok(buttons.some(button => button.label === 'P24: 峰 58.0°C'));
  assert.ok(buttons.some(button => button.label === 'Tj_Q1: 峰 125.0°C'));
});

test('same-named probes and junctions toggle distinct paths, including legacy saved visibility', () => {
  const snapshot = thermalSnapshot(['Tj_Q1']);
  const { host, buttons, paths } = chartFixture();
  const view = { caseIdx: 0, hiddenSeriesKeys: [] as string[] };
  const render = () => renderTransientChart(host, snapshot, view, null, {
    onToggleSeries(key: string) {
      view.hiddenSeriesKeys = view.hiddenSeriesKeys.includes(key)
        ? view.hiddenSeriesKeys.filter(value => value !== key) : [...view.hiddenSeriesKeys, key];
      render();
    },
  });
  render();
  assert.equal(new Set(buttons.map(button => button.dataset.seriesKey)).size, 2);
  assert.match(buttons[0].label, /测点.*35\.0°C/);
  assert.match(buttons[1].label, /结温.*125\.0°C/);
  assert.equal(paths(), 2);
  buttons[0].onclick?.();
  assert.equal(paths(), 1);
  assert.deepEqual(buttons.map(button => button.pressed), [false, true]);
  buttons[1].onclick?.();
  assert.equal(paths(), 0);
  buttons[0].onclick?.();
  assert.deepEqual(buttons.map(button => button.pressed), [true, false]);

  view.hiddenSeriesKeys = ['Tj_Q1'];
  render();
  assert.equal(paths(), 0);
  buttons[1].onclick?.();
  assert.equal(paths(), 1);
  assert.deepEqual(buttons.map(button => button.pressed), [false, true]);
});

test('CSV distinguishes same-named columns and preserves their temperature values', () => {
  // A legitimate third name already occupies one natural disambiguated label.
  const snapshot = thermalSnapshot(['Tj_Q1', 'Tj_Q1 (测点 1)', 'P3']);
  for (const steady of [true, false]) {
    const data = { ...snapshot.data, time_kind: steady ? 'steady' : 'transient' };
    const [header, ...rows] = resultCsv({ ...snapshot, data }).trim().replace(/^\uFEFF/, '').split('\r\n');
    const columns = header.split(',').map((label: string) => label.slice(1, -1));
    assert.equal(new Set(columns).size, 6);
    assert.match(columns[2], /Tj_Q1.*测点/);
    assert.equal(columns[3], 'Tj_Q1 (测点 1)_C');
    assert.equal(columns[4], 'P3_C');
    assert.match(columns[5], /Tj_Q1.*结温/);
    assert.deepEqual(rows.at(-1)?.split(',').slice(2), ['35', '36', '37', '125']);
  }
});

test('short records keep their exact extent and do not project a steady reference onto t=0', () => {
  const {host} = chartFixture();
  const snapshot = thermalSnapshot(['P1']);
  Object.assign(snapshot.data, {t:[0, 1e-6], moment_times_s:[null, 1e-6]});
  renderTransientChart(host,snapshot,{caseIdx:0, timelineSyncBound:true, momentIdx:0});
  assert.match(host.innerHTML, />1 µs<\/text>/);
  assert.doesNotMatch(host.innerHTML, /chart-cursor-readout/);
  renderTransientChart(host,snapshot,{caseIdx:0,chartCursorT:50e-6});
  assert.doesNotMatch(host.innerHTML, /chart-cursor-readout/);
  snapshot.data.t = [0,1e-12];
  renderTransientChart(host,snapshot,{caseIdx:0,chartCursorT:5e-13});
  assert.match(host.innerHTML, /P1 30.0°C/);
});
