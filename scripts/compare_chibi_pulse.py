"""Replay the public Gerbonara Chibi artwork in independent CPU processes.

Pass the four unmodified chibi_2024 files in --artwork. See docs/net-coarsen.md
for source and assumptions. This experiment does not download third-party data.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'solver'))
from mesh_history import trace_solve
from verify_submodel import _base_payload


DIGESTS = {
    '-B.Cu.gbr': '4b2ad4d56f7755c7cdf2b069aab1b77a4b3d73e4710c951788e60124407e1339',
    '-F.Cu.gbr': '1429d66d92cb3b5d8cbaca8bbc3ec2251d239f2d7b5db044de70e393d777cd89',
    '-Edge.Cuts.gbr': 'c031d2e712a396fe4f53dd327e7f7dc933965111c56ca812d21e3617b8c7443f',
    '.drl': '0fdcad1c4140d4894840927e74e841c76348264e44afad2360b0267750cc342f',
}


def payload(folder, merged):
    def read(suffix):
        path = folder / ('chibi_2024'+suffix)
        data = path.read_bytes()
        if sha256(data).hexdigest() != DIGESTS[suffix]:
            raise ValueError(f'Unexpected artwork revision for {path.name}')
        return dict(name=path.name, text=data.decode('ascii'))

    ports = [dict(layer=1, x_mm=x, y_mm=y, w_mm=.48, h_mm=.48)
             for x, y in ((83.55, 7.25), (98.85, 40.15))]
    d = _base_payload(width=100., height=78., cu=[35, 35], cell=3.2, heat=1., cool=0., steps=8)
    d.update(rasterMM=.1, layers=2, fields=False, gaps=[1.53], edge=read('-Edge.Cuts.gbr'),
             files=[read('-F.Cu.gbr'), read('-B.Cu.gbr')], drill=read('.drl'), pth=True,
             sources=[['Q', 1, 83.55, 7.25, 1.2, 1.2, .65]],
             probes=[[f'P{i}', 1, p['x_mm'], p['y_mm'], .6, .6] for i, p in enumerate(ports, 1)])
    d['electrical'] = dict(enabled=True, action='coupled', thermal_mode='smart',
        transient_backend='cpu', fast_pulse_cpu=True, large_board_cpu=True, cpu_chebyshev=True,
        current_A=4., pixel_mm=.1, cell_mm=.3, alpha_per_K=.00393, ports=ports, maps=False,
        adaptive_mesh=dict(enabled=True, solver='cg', max_level=2, max_extra_level=2, halo=2,
                           source_edge_detail=True, net_coarsen=merged))
    return d


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artwork', type=Path, required=True)
    parser.add_argument('--trace-dir', type=Path, required=True)
    parser.add_argument('--net-coarsen', action='store_true')
    args = parser.parse_args()
    d = payload(args.artwork, args.net_coarsen)
    started = perf_counter()
    result = trace_solve(d, args.trace_dir)
    e = result['electrical']
    perf = e['performance']
    native = perf['trials'][0].get('native_amg') or {}
    report = dict(thermal_nodes=perf['thermal_nodes'], electrical_nodes=e['nodes'],
                  merged=e['adaptive_mesh'].get('net_coarsen'), time_s=perf_counter()-started,
                  threads=native.get('main_min_observed_threads'), peak_C=e['peak_C'],
                  copper_W=e['copper_W'], max_drop_mV=e['max_drop_mV'],
                  power_error_W=e['power_error_W'], kcl_error_A=e['kcl_error_A'],
                  accepted_steps=e['substeps_accepted'], first_exceeded=e['first_exceeded'])
    text = json.dumps(report, indent=2, allow_nan=False, default=lambda v: v.item())
    (args.trace_dir/'run.json').write_text(text+'\n', encoding='utf-8')
    print(text)
    if bool((report['merged'] or {}).get('active')) != args.net_coarsen:
        raise SystemExit('requested mesh did not run')
