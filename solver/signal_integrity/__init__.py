"""Desktop signal-integrity analyses with a single board-local cache."""
import copy
import json

# The desktop process runs jobs serially. Retain at most one immutable geometry
# and its exact JSON input. Only board_transient may retain one validated
# extraction alongside this entry. Never retain waveforms or field arrays.
_recent = None
_MAX_KEY_BYTES = 6 * 1024**2
_MAX_GEOMETRY_BYTES = 96 * 1024**2


def _geometry_key(d):
    payload = {k:v for k,v in d.items() if k != "signal_integrity"}
    writer = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",",":"))
    buf = bytearray()
    try:
        for chunk in writer.iterencode(payload):
            remaining = _MAX_KEY_BYTES - len(buf)
            if len(chunk) > remaining:
                return None
            encoded = chunk.encode("utf-8")
            if len(encoded) > remaining:
                return None
            buf.extend(encoded)
    except (TypeError, ValueError, OverflowError):
        return None
    return bytes(buf)


def _fits_cache(key, board):
    import shapely as s
    from pcbthermal import memory

    # Include both the original island index and the translated named copper.
    # Budget generously for GEOS objects, Python pin dictionaries and indexes.
    shapes = [g for stack in board["nets"].values() for g in stack]
    vertices = sum(int(s.get_num_coordinates(g)) for g in shapes)
    vertices += int(s.get_num_coordinates(board["_domain"]))
    vertices += int(s.get_num_coordinates(board["_drill_cut"]))
    if '_drill_index' in board:
        vertices += int(s.get_num_coordinates(board['_drill_index'].geometries).sum())
    vertices += sum(int(s.get_num_coordinates(rim)) for _,rim,_ in board.get('_slot_rims', ()))
    for slots in board.get('slots', {}).values():
        for slot in slots:
            vertices += len(slot.liner.ring)*2 + len(slot.liner.path)
            vertices += sum(int(s.get_num_coordinates(arcs)) for arcs in slot.contacts.values())
    islands = 0
    for tree,_ in board["_indexes"]:
        vertices += int(s.get_num_coordinates(tree.geometries).sum())
        islands += len(tree.geometries)
    pins = sum(len(v) for v in board["pins"].values())
    pins += sum(map(len, board.get('_declared_part_pins', {}).values()))
    holes = len(board['_drill_owners'])
    estimate = len(key) + vertices*96 + (pins+holes+islands+len(shapes))*2048
    # PCB2's indexed copper and drills budget about 72 MiB. Keep at most one
    # board and at most 1/32 of the current desktop RAM/commit budget.
    return estimate <= min(_MAX_GEOMETRY_BYTES, memory.desktop_budget_bytes()//32)


def _cross_sections(d, board, cfg):
    """Measure the original copper. Never trust client-supplied widths or segments."""
    import progress
    from si_geometry_extract import extract
    from si_parasitics import extract_segment

    progress.emit_now(message="识别平行铜边、支路和回流参考面")
    measured = extract(d, board, cfg)
    sections = measured["segments"]
    # Dk and the signed loop convention apply to one specific cross section.
    eligible = [i for i, s in enumerate(sections) if s["grade"] == "uniform" and not s["restricted"]]
    index = cfg.get("section_index")
    if index is None:
        index = next(iter(eligible), None)
    elif type(index) is not int or index not in eligible:
        measured["warnings"].append("所选截面无效或受限，未采用其他线段的参数。请重新选段。")
        index = None
    measured["section_index"] = index
    if index is not None:
        progress.emit_now(message=f"核对第 {index+1} 段局部截面")
        section = sections[index]
        section["parasitics"] = extract_segment(
            d, section, er=cfg.get("er"), direction=cfg.get("direction"),
            stack_confirmed=cfg.get("stack_confirmed") is True)
    measured["scope"] = "individual_segments"
    measured["estimated_count"] = sum(
        s.get("parasitics", {}).get("status") == "estimated" for s in sections)
    return measured


def patch_geometry(d):
    """Share the desktop's single board cache with local electrothermal reviews.

    The local window and load are not part of immutable board geometry.
    """
    from . import geometry
    global _recent
    payload = {k: v for k, v in d.items() if k != 'local_hybrid'}
    key = _geometry_key(payload)
    if key is not None and _recent is not None and _recent[0] == key:
        return _recent[1], True
    board = geometry.build(payload)
    if key is not None and _fits_cache(key, board):
        _recent = key, board, {}
    return board, False


def run(d):
    global _recent
    cfg = d.get("signal_integrity")
    if not isinstance(cfg, dict):
        raise ValueError("信号耦合参数格式无效")
    action = cfg.get("action")
    if action == "impedance_fit":
        from .impedance_fit import fit
        return fit(cfg)
    if action == "waveform":
        from .waveform import solve_waveform
        return solve_waveform(cfg)
    if action not in ("inspect", "pair", "ground", "screen", "returns", "field", "board_caps", "loop",
                      "board_pick", "board_transient", "board_candidates", "peec_convergence"):
        raise ValueError("未知信号耦合分析类型")

    import progress
    from . import geometry
    key = _geometry_key(d)
    cached = _recent
    reuse = key is not None and cached is not None and cached[0] == key
    progress.emit_now(message="复用当前板图的铜网" if reuse else "解析铜图、引脚与镀孔")
    board = cached[1] if reuse else geometry.build(d)
    extraction = cached[2] if reuse else {}
    if action == "board_candidates":
        from .screen import candidates
        result = candidates(d, board, cfg)
    elif action == "board_pick":
        from .board_contacts import pick
        result = pick(board, cfg)
    elif action == "peec_convergence":
        from .peec_convergence import solve
        result = solve(d, board, cfg)
    elif action == "board_transient":
        from .board_transient import solve
        result = solve(d, board, cfg, extraction)
    elif action == "ground":
        from .ground import solve_ground
        result = solve_ground(d, board, cfg)
    elif action == "board_caps":
        from .board_caps import extract
        result = extract(d, board, cfg)
    elif action == "loop":
        from .loop_inductance import estimate
        result = estimate(d, board, cfg)
    elif action == "screen":
        from .screen import screen
        result = screen(d, board, cfg)
    elif action == "returns":
        from .return_matrix import solve_returns
        result = solve_returns(d, board, cfg)
    elif action == "field":
        from .sliced_field import analyze
        result = analyze(d, board, cfg)
    elif action == "pair":
        progress.emit_now(message="核对铜边与相邻层")
        result = geometry.pair(board, cfg)
        if cfg.get("extract_parasitics") is True:
            from shapely.errors import GEOSException
            try:
                result["extraction"] = _cross_sections(d, board, cfg)
            except (ValueError, GEOSException) as exc:
                # A limit specific to cross-section extraction does not
                # invalidate the ordinary spacing and overlap measurements.
                result["warnings"].append(f"未能提取平行截面。{exc}")
    else:
        from .screen import suggestions
        result = geometry.inspect(board, cfg)
        result['suggestions'] = suggestions(board)
        # Never hand a reference into the cached pin table to an API consumer.
        for name in ("nets","layers","origin_mm","conflicts","split"):
            result[name] = copy.deepcopy(result[name])
    result["action"] = action
    result["geometry_reused"] = reuse
    # A failed parse, invalid selection or failed solve cannot poison the entry.
    if not reuse:
        _recent = (key, board, extraction) if key is not None and _fits_cache(key, board) else None
    return result
