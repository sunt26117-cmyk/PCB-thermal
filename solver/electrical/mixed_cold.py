"""Standalone, prescribed-temperature DC on a conforming P1/Q1 copper mesh."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np

import progress
from adaptive.auto_window import recommended_sizes
from adaptive.hybrid_fem import operators
from adaptive.hybrid_heat import copper_fill
from adaptive.hybrid_mesh import PLAN_NODE_BYTES, build_mesh
from adaptive.hybrid_quality import compact_rims
from adaptive.mixed_backend import Backend
from adaptive.mixed_board import _outline, _plan, compact_foil
from adaptive.mixed_slots import slot_edges
from . import mixed_dc
from .topology import Topology, number, require
from .via_history import requested_indices


def _conflicts(problem, artwork, cfg, networks):
    """Independent artwork conflict guard for cold DC and ampacity.

    Only the conforming edge graph below determines electrical connectivity.
    Check just the selected nets. For a search, the rated current is not a
    bound on trial currents, so even a weak nominal drive is a power task.
    """
    action = cfg['action']
    if action == 'ampacity':
        cfg = dict(cfg, net_class='power')
    topology = Topology(problem, artwork, cfg)
    warnings = {}
    if topology.conflicts:
        for net in networks:
            try:
                mask, contacts, _ = topology.select(net['ports'])
                _, _, messages = topology.check_net_conflicts(
                    mask, contacts, cfg, action=action, current_A=net['current_A'])
            except ValueError as exc:
                raise mixed_dc.ConnectivityError(f"{net['name']} · {exc}") from exc
            warnings[net['name']] = messages
    return warnings


def _geometry(project, problem, networks, backend):
    """Only geometric operators are shared with the thermal mesh builder."""
    cfg = project['electrical']
    preset = project.get('hybrid_quality', 'balanced')
    sizes = recommended_sizes(dict(project, sources=[], vias=problem.vias,
                                    hybrid_peak_A=max(n['current_A'] for n in networks)))['profiles']
    require(isinstance(preset, str) and preset in sizes, '混合网格档位应为快速、均衡或精细')
    target = min(cfg['cell_mm'], sizes[preset]['pitch_mm'])
    case, _, indices, reused = _outline(project, problem)
    pads = [pad for _, pad in mixed_dc.contact_regions(cfg, problem.board.layers, *case.bounds[2:])]
    driven_vias, driven, original = case.driven_vias, case.driven, case.copper
    # Recognize the unknown-connectivity sentinel before replacing any rims.
    known = not (len(driven) == 1 and driven[0] is case.domain)
    case.sources = [(0, pad, 0.) for pad in pads]
    adaptive = preset != 'fine'
    curved_mode = adaptive and project.get('mixed_curved_vias', True)
    fit = adaptive and known and project.get('mixed_loaded_contours', True)
    case.via_indices = indices
    reservations = {} if curved_mode else None
    case, walls, geometry = compact_rims(case, target, adaptive=curved_mode or fit, reservations=reservations)
    if fit:
        # Keep every network's contact footprints fixed through both passes.
        case, arcs = compact_foil(case, target, project, driven, original, known, (), adaptive)
        geometry.update(arcs)
    case.sources = []
    case.via_indices, case.driven_vias, case.driven = indices, driven_vias, driven
    curved = {}
    if curved_mode and walls:
        from adaptive.bore_plan import plan_bores
        case, walls, curved = plan_bores(case, walls, pads, preset, cfg, target, geometry, reservations)
    case.walls, case.curved_rims = walls, curved
    pitch, levels, detail, plan = _plan(case, target, preset, pads, pads, cfg, backend, None)
    mesh = build_mesh(case.domain, pitch, interfaces=(*case.copper, *pads),
                      origin=case.bounds[:2], levels=levels, detail=detail,
                      fan_node_bytes=problem.board.layers*PLAN_NODE_BYTES, curved_rims=curved,
                      grade_junctions=bool(geometry.get('loaded_fits')),
                      material_patch=getattr(case,'material_patch',None))
    backend.check_assembly(problem.board.layers*len(mesh.xy), layered=True)
    if curved:
        from adaptive.hybrid_bores import attach_bores
        mesh = attach_bores(mesh, curved)
    if getattr(case, 'foil_arcs', None) is not None:
        from adaptive.foil_arcs import attach
        mesh = attach(mesh, case.foil_arcs)
    c = mesh.curves
    geometry['foil_arc_edges'] = int(c.foil.sum()//2) if c and c.foil is not None else 0
    if getattr(case,'material_patch',None) is not None:
        from adaptive.shared_material import _pairs
        geometry['shared_integrated'] = len(_pairs(mesh,case.material_patch)[0])
    op = operators(mesh)
    fill = copper_fill(mesh, op, case.copper, case.domain)
    rims = slot_edges(mesh, case.slot_rims, problem.board.via_plating)
    geometry.update(integration_xy=len(mesh.xy), plated_slots=len(rims),
                    slot_segments=sum(len(w.cell) for w in rims))
    layout = SimpleNamespace(board=problem.board, integration_mesh=mesh, op=op,
                             fill=fill, slot_edges=rims, isothermal=True)
    stats = dict(active=True, mode='mixed', physics='dc', preset=preset, pitch_mm=pitch,
                 nominal_pitch_mm=target, geometry=geometry, geometry_reused=reused,
                 vias=len(indices), budget_limited=plan['budget_limited'], backend=backend.stats)
    return case, layout, stats


def _fields(dc, report, project, problem, temperature):
    """Recover signed foil current on the diagnostic raster, per network."""
    cfg = project['electrical']
    maps = bool(cfg.get('maps', True)) and project.get('fields') is not False

    def diagnose(index, fields, origin):
        from .diagnostics import diagnose_grid
        weight, magnitude, _, loss, x, y, terminal = fields
        mask = weight > 0.
        _, ny, nx = mask.shape
        topo = SimpleNamespace(problem=problem, pitch=dc.pixel,
                               x=origin[0]+(np.arange(nx)+.5)*dc.pixel,
                               y=origin[1]+(np.arange(ny)+.5)*dc.pixel)
        def average(values):
            return np.divide(values, weight, out=np.zeros(mask.shape, np.float32), where=mask)
        net = report['networks'][index]
        vias = [v for v in report['vias'] if v['network_name'] == net['name']]
        thickness = np.asarray(problem.board.copper_thickness)*1000
        net['diagnostics'] = diagnose_grid(
            topo, thickness, mask, average(x), average(y), average(magnitude), loss,
            np.broadcast_to(temperature, mask.shape), terminal > 0, vias, net['current_A'], net['copper_W'])

    diagnostics = cfg.get('diagnostics', True)
    if diagnostics or maps:
        dc.add_fields(report, maps=maps, diagnose=diagnose if diagnostics else None)


def _report(dc, report, warnings, temperature):
    # No thermal state or coupled projection was requested in this mode.
    for row in [report, *report['networks']]:
        for key in ('projected_W', 'projection_error_W', 'transfer_error_W_C', 'transfer'):
            row.pop(key, None)
    for net in report['networks']:
        net['topology_warnings'] = warnings.get(net['name'], [])
    report['temperature_C'] = temperature
    report['topology_warnings'] = [msg for messages in warnings.values() for msg in messages]
    if len(dc.members) == 1:
        single, = report.pop('networks')
        if 'diagnostics' in single:
            report['diagnostics'] = single['diagnostics']
    else:
        for key in ('ports', 'current_A', 'resistance_ohm'):
            report.pop(key, None)


def run(project):
    """Return the standard cold DC report plus the actual solved electric mesh."""
    import engine
    engine.LAST_FIELD_BYTES = None
    started = perf_counter()
    cfg = dict(project.get('electrical') or {})
    require(cfg.get('enabled') and cfg.get('action') == 'dc', '混合冷态直流需要启用直流求解')
    requested_indices(cfg, project.get('runMode', 'pulse'), 'dc')
    require(cfg.get('transient_backend', 'cpu') in ('auto', 'cpu', 'gpu'), '未知瞬态求解后端')
    require(not (project.get('files') and (cfg.get('rects') or cfg.get('via_arrays'))),
            '手动画铜与阵列仅适用于无 Gerber 模式')
    temperature = number(cfg.get('temperature_C', project['ambient']), -100, 2000, '铜温')
    pixel = cfg['pixel_mm'] = number(cfg.get('pixel_mm', min(.05, project['cell']/10)), .005, .2, '铜图像素')
    cfg['cell_mm'] = number(cfg.get('cell_mm', max(.2, pixel)), pixel, 2., '电单元尺寸')
    networks = list(mixed_dc._configs(cfg))
    require(all(n.get('current_profile', []) == [] for n in networks), '冷态直流不支持电流曲线')
    data = dict(project, electrical=cfg, rasterMM=min(pixel, project['cell']/10, project.get('rasterMM') or .2))
    progress.enter_phase('circuit', message='核对铜岛、钻孔与电极，生成整板混合电网')
    artwork = {}
    problem, notes = engine.board(data, artwork=artwork)
    warnings = _conflicts(problem, artwork, cfg, networks)
    backend = Backend.from_project(data)
    try:
        case, layout, mesh = _geometry(data, problem, networks, backend)
        dc = mixed_dc.build(case, layout, cfg, mesh['pitch_mm'], backend=backend)
        if progress.mesh_active():
            shape = dc.mesh_geometry()
            nodes = len(shape['xy'])
            overlay = dict(encoding='mixed_xy', pitch=mesh['pitch_mm'], geometry=shape,
                           count=len(shape['tri'])+len(shape['quad']))
            progress.publish_mesh(dict(mesh='mixed', physics='dc', overlay=overlay, nodes=nodes,
                                       board_nodes=nodes, fine_cell_mm=mesh['pitch_mm']))
            del shape, overlay
        ready = perf_counter()
        _, report = dc.solve(temperature)
        solved = perf_counter()
    finally:
        backend.close()
    progress.enter_phase('report', message='整理冷态压降、电流密度与铜耗')
    _fields(dc, report, data, problem, temperature)
    _report(dc, report, warnings, temperature)
    notes.extend(report['topology_warnings'])
    if mesh['budget_limited']:
        notes.append(f"整板混合电网按可用网格档位与预算将目标步长调整为 {mesh['pitch_mm']:g} mm")
    mesh.update({k: report[k] for k in ('electric_nodes', 'electric_tri', 'electric_quad')})
    mesh.update(build_s=ready-started, solve_s=solved-ready)
    report['mixed_mesh'] = mesh
    result = dict(electrical=report, notes=notes, mixed_mesh=mesh, refinement_status='mixed')
    if data.get('fields') is not False:
        pitch = mesh['pitch_mm']
        quality = dict(preset=mesh['preset'], pitch_mm=pitch, electric_pitch_mm=pitch, triangle_mm=.16*pitch)
        window = dict(scope='board', label='整板', bounds_mm=list(case.bounds), quality=quality,
                      networks=len(networks), electric=dc.view(), backend=backend.stats,
                      geometry=mesh['geometry'], vias=mesh['vias'], warnings=notes)
        result['auto_hybrid'] = dict(scope='board', active=True, preset=mesh['preset'], windows=[window],
                                     total_s=perf_counter()-started)
    mesh.update(total_s=perf_counter()-started)
    return result
