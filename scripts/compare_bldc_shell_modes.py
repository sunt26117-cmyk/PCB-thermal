"""Compare one reconstructed 8 A, 2 s BLDC metal-shell case per process.

The shell, stackup and contacts are assumptions for reproduction, not measured
hardware parameters. Run each route in a fresh process with the same environment.
Use --probe for production mesh admission only. A full solve can be expensive.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'solver'))


def parameters(route, auto_time_step):
    from verify_enclosure import METAL
    from verify_submodel import _base_payload

    data = _base_payload(width=100., height=100., cu=[70, 35, 35, 70], cell=1.25,
                         heat=2., cool=0., steps=12, h_top=8., h_bottom=5., h_side=6.)
    data.update(rasterMM=.1, fields=True, layers=4, plate=20., gaps=[.1968, .9964, .1968],
                kcu=385., copperOnly=True,
                environment=dict(METAL, length=110., width=110., height=20.),
                nonlinear=dict(enabled=True, tolT=.02, tolP=.001, maxIter=50, relax=.5,
                               tLimitC=175, deductTimOcclusion=True))
    ports = [dict(name='IN', layer=1, x_mm=60.45, y_mm=68.515, w_mm=1.6, h_mm=.69),
             dict(name='OUT1', layer=1, x_mm=19.705, y_mm=56.825, w_mm=1.35, h_mm=.47)]
    cfg = data['electrical'] = dict(enabled=True, action='coupled', thermal_mode='board',
                                    current_A=8., pixel_mm=.1, cell_mm=.2, ports=ports,
                                    alpha_per_K=.00393, rho_ohm_m=1.724e-8, reference_C=20.,
                                    return_mode='shared', maps=True, event_locator='fast',
                                    transient_backend='cpu')
    if route != 'board':
        # Match the desktop choices for this shell while pinning CG for comparison.
        # Native admission, memory checks and thread limits remain in the solver.
        cfg.update(thermal_mode='smart', large_board_cpu=True, fast_pulse_cpu=True,
                   adaptive_mesh=dict(enabled=True, solver='cg', max_level=2,
                                      max_extra_level=2, halo=2, source_edge_detail=True))
        if auto_time_step:
            cfg['auto_time_step'] = True
        if route == 'gpu-fallback':
            cfg.update(transient_backend='gpu', quadtree_gpu=True, quadtree_gpu_extended=True)
        else:
            cfg.update(bordered_amg_cpu=True, cpu_chebyshev=True)
    return data


def label_probes(data):
    """Check the existing flying-probe/X2 + copper/via resolver independently of the thermal mesh."""
    from shapely import Point
    from signal_integrity.geometry import build

    board = build(data)
    sites = {}
    for name, layer, x, y, *_ in data['probes']:
        matches = [net for net, shapes in board['nets'].items() if shapes[layer-1].covers(Point(x, y))]
        sites[name] = matches[0] if len(matches) == 1 else None
    return dict(resolved_nets=len(board['nets']), probe_centres=sites, warnings=board['warnings'])


def summarize(result, request):
    electrical = result['electrical']
    perf = electrical['performance']
    trial = perf['trials'][0]
    log = result['nonlinear_log'].get('transient') or {}
    native = trial.get('native_amg') or {}
    accel = log.get('acceleration') or {}
    nodes = perf['thermal_nodes']
    aux = result['aux_names']
    probes = request['probes']
    readings = {row[0]: request['ambient'] + result['z'][-1][0][i] for i, row in enumerate(probes)}
    return dict(mesh=perf['thermal_mesh'], board_nodes=nodes, nodes=nodes + len(aux), aux_names=aux,
                thermal_cell_mm=perf['thermal_cell_mm'], electrical_nodes=electrical.get('nodes'),
                transient_board_peak_C=result.get('transient_board_peak_C'),
                thermal_hotspot=electrical.get('thermal_hotspot'), endpoint_probes_C=readings,
                load_focus=(electrical.get('adaptive_mesh') or {}).get('load_focus'),
                net_coarsen=(electrical.get('adaptive_mesh') or {}).get('net_coarsen'),
                auto_plan=(electrical.get('adaptive_mesh') or {}).get('auto_plan'),
                peak_C=electrical.get('peak_C'), max_drop_mV=electrical.get('max_drop_mV'),
                endpoint={key: electrical.get(key) for key in (
                    'sample_s', 'copper_W', 'drop_mV', 'projected_W', 'effective_mOhm',
                    'kcl_error_A', 'power_error_W')},
                max_balance_W=log.get('max_balance_W'), accepted_steps=trial['accepted_steps'],
                auto_time_step=log.get('auto_time_step'), steady_iterations=trial.get('steady_iterations'),
                verdict=result.get('verdict'), resolved=electrical.get('resolved'),
                exceeded=electrical.get('exceeded'), first_exceeded=electrical.get('first_exceeded'),
                measured_min_threads=dict(steady=native.get('steady_min_observed_threads'),
                                          main=native.get('main_min_observed_threads'),
                                          probe=accel.get('cpu_probe_min_threads')),
                thermal_setup_s=perf['thermal_setup_s'], pre_transient_s=trial.get('pre_transient_s'),
                transient_and_pack_s=trial.get('transient_and_pack_s'), acceleration=accel,
                native_amg={k: v for k, v in native.items() if k not in ('cpu', 'history')})


def solve_with_field(data, path):
    """CLI-only native snapshot of the committed powered endpoint, before display resampling."""
    import numpy as np
    import engine
    from electrical.dc import Circuit
    from unittest.mock import patch

    original = Circuit.report
    snapshot = {}

    def observe(circuit, current, temperatures, maps, thermal_ctx=None):
        result = original(circuit, current, temperatures, maps, thermal_ctx)
        if thermal_ctx is not None:
            # A near-limit rerun replaces the trial field, never the reverse.
            snapshot.clear()
            net = thermal_ctx['net']
            if hasattr(net, 'mesh'):
                mesh = net.mesh
                u = thermal_ctx['state'].ravel()[:net.board_size] + thermal_ctx['ambient']
                snapshot.update(centers=mesh.centers*1e3, pitch=mesh.pitch*1e3,
                                size=mesh.size.copy(), T=u.reshape(data['layers'], -1))
        return result

    with patch.object(Circuit, 'report', observe):
        result = engine.run(data)
    if not snapshot:
        raise ValueError('No quadtree field available for the final result')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        np.savez(f, **snapshot)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--route', choices=('board', 'smart', 'gpu-fallback'), required=True,
                        help='Board grid, smart CPU grid, or extended GPU request on the smart grid')
    parser.add_argument('--auto-time-step', action='store_true',
                        help='Enable automatic stepping on smart or gpu-fallback (default 12 input steps)')
    parser.add_argument('--probe', action='store_true',
                        help='Build the circuit and mesh with the production auto solver probe, then stop')
    parser.add_argument('--sample-l4', action='store_true',
                        help='Resolve three L4 net names and report native 0.1 mm square probe means at 2 s')
    parser.add_argument('--load-focus', action='store_true',
                        help='Request existing load-aware allocation on the smart CPU grid')
    parser.add_argument('--net-coarsen', action='store_true',
                        help='Try merging remote copper-edge siblings on the smart CPU grid')
    parser.add_argument('--auto-fast', action='store_true',
                        help='Use the desktop automatic solver policy instead of pinning CG')
    parser.add_argument('--out', type=Path, help='Also write the JSON summary to this file')
    parser.add_argument('--native-out', type=Path, help='Optional raw quadtree endpoint NPZ for spatial comparison')
    parser.add_argument('--trace-dir', type=Path, help='New directory for FP64 copper fields at every accepted step')
    args = parser.parse_args()
    if args.trace_dir and (args.probe or args.route != 'smart' or args.native_out):
        parser.error('--trace-dir needs a smart solve without --native-out')
    if args.native_out and (args.probe or args.route != 'smart' or args.native_out == args.out):
        parser.error('--native-out needs a smart solve and a separate output file')
    if args.route == 'board' and args.auto_time_step:
        parser.error('--auto-time-step requires --route smart or gpu-fallback')
    if args.load_focus and args.route != 'smart':
        parser.error('--load-focus requires --route smart')
    if args.auto_fast and args.route != 'smart':
        parser.error('--auto-fast requires --route smart')
    if args.net_coarsen and (args.route != 'smart' or args.load_focus):
        parser.error('--net-coarsen requires --route smart without --load-focus')

    import engine
    import intake
    from electrical.coupling import probe_solver
    from verify_stage4_v24 import BOARD

    raw = BOARD.read_bytes()
    request = parameters(args.route, args.auto_time_step)
    if args.auto_fast:
        request['electrical'].update(solver_policy='auto_fast', auto_cudss=True)
        request['electrical']['adaptive_mesh']['solver'] = 'auto'
    if args.sample_l4:
        request['probes'] = [[name, 4, 46.855, y, .1, .1] for name, y in
                             [('trace', 72.60), ('strip', 73.33179), ('upper', 74.)]]
    if args.load_focus:
        request['electrical']['adaptive_mesh']['load_focus'] = True
    if args.net_coarsen:
        request['electrical']['adaptive_mesh']['net_coarsen'] = True
    # Snapshot inputs separately so no archive, field, or raster enters the JSON.
    report = dict(route=args.route, probe=args.probe, auto_time_step=args.auto_time_step,
                  fixture=BOARD.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
                  assumptions='Reconstructed contacts, stackup and metal enclosure. No measured calibration.',
                  units='Lengths in mm except cu and plate in um. Times in s, temperatures in C. '
                        'Conductivity in W/(m K), film coefficients in W/(m2 K), density in kg/m3, '
                        'specific heat in J/(kg K).',
                  parameters={k: v for k, v in request.items() if k not in ('files', 'edge', 'drill')})
    data = deepcopy(request)
    data.update(intake.archive(raw))
    del raw
    if args.sample_l4:
        report['geometry'] = label_probes(data)
    start = perf_counter()
    if args.probe:
        probe = probe_solver(data)
        report['probe_solver_policy'] = 'auto'
        report['result'] = {k: v for k, v in probe.items() if k != 'overlay'}
    else:
        if args.trace_dir:
            from mesh_history import trace_solve
            result = trace_solve(data, args.trace_dir)
        else:
            result = solve_with_field(data, args.native_out) if args.native_out else engine.run(data)
        report['result'] = summarize(result, request)
    report['elapsed_s'] = perf_counter() - start
    text = json.dumps(report, indent=2, allow_nan=False, default=lambda value: value.item())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
