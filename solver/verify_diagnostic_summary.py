"""Regression for ranked detail truncation and mixed-diameter via groups."""
from math import pi
from types import SimpleNamespace

import numpy as np

from electrical.diagnostics import diagnose_circuit


def diagnose(layers, cols=25):
    pitch_mm = 0.25
    mask = np.ones((layers, 1, cols), dtype=bool)
    pixel_count = mask.size
    diameters_mm = [0.9, 0.25]
    plating_mm = 0.035
    board = SimpleNamespace(via_plating=plating_mm / 1000)
    vias = [SimpleNamespace(diameter=d / 1000) for d in diameters_mm]
    problem = SimpleNamespace(board=board, vias=vias)
    topology = SimpleNamespace(problem=problem, pitch=pitch_mm,
                               x=np.arange(cols) * pitch_mm, y=np.zeros(1))
    circuit = SimpleNamespace(topology=topology, mask=mask, pixel_node=np.arange(pixel_count),
                              size=pixel_count, owners=np.full(pixel_count, -1),
                              thickness=[0.035] * layers)
    via_rows = [dict(via_index=i, x_mm=20.0 + i, y_mm=0.0, peak_A=amps,
                     peak_A_mm2=amps / (pi * d * plating_mm), copper_W=0.005)
                for i, (amps, d) in enumerate(zip([2.5, 1.9], diameters_mm))]
    density = np.full(mask.shape, 4.0)
    density[:, :, 2::4] = 120.0
    density = density.ravel()
    sol = dict(power_W=1.0, heat=np.full(pixel_count, 0.99 / pixel_count))
    return diagnose_circuit(circuit, sol, density, np.zeros(pixel_count), density, via_rows, 4.4, 25)


def main():
    short = diagnose(1)
    via_group = short['via_groups'][0]
    assert via_group['peak_via_current_index'] == 0 and via_group['peak_via_A'] == 2.5
    assert via_group['peak_via_density_index'] == 1 and via_group['peak_via_J_A_mm2'] == 69.12
    finding = next(f for f in short['findings'] if f['category'] == 'via_bottleneck')
    assert finding['metrics']['peak_via_density_index'] == 1 and finding['metrics']['drill_mm'] == 0.25
    assert '#0=2.50 A' in finding['title'] and '#1=69 A/mm²' in finding['title']
    assert '#1' in finding['reason']

    wide = diagnose(1, 33)['summary']
    assert wide['counts_by_category']['copper_necking'] == 8 and wide['total'] == 9
    crowded = diagnose(3)
    summary = crowded['summary']
    assert len(crowded['findings']) == summary['displayed'] == 12
    assert all(f['category'] == 'copper_necking' for f in crowded['findings'])
    assert summary['total'] == 19
    assert summary['counts_by_category']['via_bottleneck'] == 1
    assert summary['counts_by_category']['copper_necking'] == 18
    assert (summary['critical'], summary['warning'], summary['info']) == (18, 1, 0)
    print('PASS: 19 findings / 12 details, hidden via warning retained, mixed diameters ranked separately')


if __name__ == '__main__':
    main()
