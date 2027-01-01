"""Offline PCBA STEP import. Meshes are in the assembly frame in millimetres."""
from collections import Counter
import re

import ecu_step

MAX_PARTS = 8192
# A board export can contain independent annotation faces and wires. Bound
# their expanded occurrence count as well as the number of meshed solids.
MAX_ANNOTATIONS = 32768

# Only accept a complete designator token. Footprint names, dimensions and
# OCCT's generated labels are not component identifiers.
_REF = re.compile(
    r'(?<![A-Z0-9])(?:[RCLDUQJKTXFYSPZW]|IC|CN|FB|FL|LED|SW|TP|RV|VR|JP|BT|BZ|'
    r'JMP|NTC|PTC|MOV|TVS|XTAL)[0-9]{1,5}(?![A-Z0-9]|[.,][0-9])', re.I | re.ASCII)
_PACKAGE = re.compile(r'(?:R|C|L|LED)(?:01005|0201|0402|0603|0805|1005|1206|1210|'
                      r'1608|1812|2010|2012|2512|3216|3225|4532|5025|6332)')
_BOARD = re.compile(r'(?<![a-z])(?:pcb|pwb|board|substrate|fr[-_ ]?4)(?![a-z])|基板|板体|电路板', re.I)


def read_step(raw: bytes) -> dict:
    return ecu_step._read_step(raw, _assembly_parts, colors=True)


def _reference(name):
    refs = {m.group().upper() for m in _REF.finditer(name)}
    refs = {ref for ref in refs if not _PACKAGE.fullmatch(ref)}
    return refs.pop() if len(refs) == 1 else ''


def _entry(label):
    from OCP.TCollection import TCollection_AsciiString
    from OCP.TDF import TDF_Tool

    entry = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, entry)
    return entry.ToCString()


def _designators(reader, shape_tool):
    """A STEP occurrence may have a reference designator distinct from its name."""
    from OCP.STEPConstruct import STEPConstruct_Tool
    from OCP.StepRepr import StepRepr_NextAssemblyUsageOccurrence

    step = reader.ChangeReader()
    model = step.StepModel()
    tool = STEPConstruct_Tool(step.WS())
    labels = reader.GetShapeLabelMap()
    refs = {}
    for index in range(1, model.NbEntities()+1):
        entity = model.Value(index)
        if not isinstance(entity, StepRepr_NextAssemblyUsageOccurrence):
            continue
        if not entity.HasReferenceDesignator():
            continue
        ref = entity.ReferenceDesignator().ToCString().strip().upper()
        if not re.fullmatch(r'[A-Z]{1,6}[0-9]{1,5}[A-Z]?', ref):
            continue
        occurrence = reader.FindInstance_s(entity, shape_tool, tool, labels)
        if not occurrence.IsNull():
            refs[_entry(occurrence)] = ref
    return refs


def _identity(path, designators):
    # A repeated component usually has its designator on an assembly
    # occurrence, while the individual leads share a library definition.
    # A project title like "Controller R2" often ends with a revision.
    if len(path) > 1 and path[0][0] is None:
        path = path[1:]
    instances, definitions = zip(*reversed(path))
    occurrences = [ecu_step._label_name(o) for o in instances if o is not None]
    products = [ecu_step._label_name(d) for d in definitions]
    instance = occurrences[0] if instances[0] is not None else ''
    name = products[0]
    if instance and instance != name:
        name = f'{name} ({instance})' if name else instance
    ref = ''
    if designators:
        ref = next((r for o in instances if o is not None and (r := designators.get(_entry(o)))), '')
    if not ref:
        ref = next((r for label in occurrences + products if (r := _reference(label))), '')
    if ref and ref != _reference(name):
        name = f'{ref} / {name}' if name else ref
    return name, ref


def _color(label):
    from OCP.Quantity import Quantity_Color, Quantity_TOC_sRGB
    from OCP.XCAFDoc import XCAFDoc_ColorGen, XCAFDoc_ColorSurf, XCAFDoc_ColorTool

    rgb = Quantity_Color()
    for kind in (XCAFDoc_ColorSurf, XCAFDoc_ColorGen):
        if XCAFDoc_ColorTool.GetColor_s(label, kind, rgb):
            return '#' + ''.join(f'{max(0, min(255, round(c*255))):02x}'
                                 for c in rgb.Values(Quantity_TOC_sRGB))
    return ''


def _solid_colors(path):
    """Resolve XDE styles before placing solids. One display color per solid."""
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TDF import TDF_LabelSequence
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.XCAFDoc import XCAFDoc_ShapeTool as Tool

    default = next((color for pair in reversed(path) for label in pair
                    if label is not None and (color := _color(label))), '')
    labels = TDF_LabelSequence()
    Tool.GetSubShapes_s(path[-1][1], labels)
    shapes = TopTools_IndexedMapOfShape()
    colors = {}
    for label in labels:
        color = _color(label)
        if color:
            colors[shapes.Add(Tool.GetShape_s(label))] = color

    def lookup(solid):
        if not colors:
            return default
        base = colors.get(shapes.FindIndex(solid), default)
        # A DIP's metal leads may outnumber its body faces many times over.
        # Use the dominant surface area rather than counting faces.
        areas = Counter()
        for face in ecu_step._subshapes(solid, TopAbs_FACE):
            color = colors.get(shapes.FindIndex(face), base)
            if color:
                props = GProp_GProps()
                BRepGProp.SurfaceProperties_s(face, props)
                areas[color] += props.Mass()
        return areas.most_common(1)[0][0] if areas else base

    return lookup


def _board_candidate(solid, part):
    """Use oriented dimensions so tilting the assembly cannot hide a thin PCB."""
    from OCP.Bnd import Bnd_OBB
    from OCP.BRepBndLib import BRepBndLib

    if part['ref'] or part['area_mm2'] < 80:
        return None
    box = Bnd_OBB()
    BRepBndLib.AddOBB_s(solid, box, True, False, False)
    if box.IsVoid():
        return None
    dims = (box.XHSize(), box.YHSize(), box.ZHSize())
    thickness, width, length = sorted(2*d for d in dims)
    # Reject foil, bulky packages and sparse frames. Volume / thickness
    # discounts cavities and through holes without assuming an XY plane.
    if not (.1 <= thickness <= 6.5 and width >= max(5, 3*thickness)):
        return None
    area = part['volume_mm3'] / thickness
    if area < .25 * width * length:
        return None
    if _BOARD.search(part['name']):
        score = 3 * area
    elif area >= 160 and width >= max(8, 4*thickness):
        score = area
    else:
        return None
    axis = (box.XDirection(), box.YDirection(), box.ZDirection())[dims.index(min(dims))]
    return score, part['id'], axis.Coord(), thickness


def _plate_polygon(vertices, indices):
    """Project an extrusion's end cap, preserving concavities and holes."""
    import numpy as np
    import shapely

    triangles = vertices[np.asarray(indices).reshape(-1, 3)]
    z = triangles[:, :, 2]
    top = triangles[np.all(z >= z.max()-1e-5, axis=1), :, :2]
    bottom = triangles[np.all(z <= z.min()+1e-5, axis=1), :, :2]
    if not len(top) or not len(bottom):
        return None
    # Both major faces must span the same footprint. This rejects fins,
    # trays and stepped packages that happen to have a flat base.
    caps = [shapely.union_all(shapely.polygons(side), grid_size=1e-6) for side in (top, bottom)]
    if any(p.geom_type != 'Polygon' or not p.is_valid or p.area < 1 for p in caps):
        return None
    if caps[0].symmetric_difference(caps[1]).area > .001*caps[0].area:
        return None
    return caps[0]


def _board_group(parts, candidates):
    """Suggest one flat rigid-flex outline only when thinner sheets join panels."""
    import numpy as np
    import shapely

    # Keep optional polygon operations bounded independently of import limits.
    if not 2 <= len(candidates) <= 16:
        return None
    sheets = [p for p in parts if not p['ref'] and p['area_mm2'] >= 8]
    if len(sheets) > 64 or sum(len(p['indices']) for p in sheets) > 3*60_000:
        return None
    candidate_ids = {c[1] for c in candidates}
    # Thickest rigid panel sets the common axes. Flex may sit near either
    # skin of the rigid stack rather than being centred in the stack.
    _, anchor, axis, _ = max(candidates, key=lambda c: c[3])
    normal = np.asarray(axis)
    if normal[np.abs(normal).argmax()] < 0:
        normal = -normal
    u = np.cross(np.eye(3)[np.abs(normal).argmin()], normal)
    u /= np.linalg.norm(u)
    axes = np.stack([u, np.cross(normal, u), normal])
    local = {p['id']: np.asarray(p['vertices']).reshape(-1, 3) @ axes.T for p in sheets}
    low, high = local[anchor][:, 2].min(), local[anchor][:, 2].max()
    thickness = high-low
    if not .25 <= thickness <= 4:
        return None
    rigid, flex, panels = [], [], []
    for part in sheets:
        key = part['id']
        v = local[key]
        lo, hi = v[:, 2].min(), v[:, 2].max()
        if key in candidate_ids and abs(lo-low) < .01 and abs(hi-high) < .01:
            group = rigid
        elif low-.005 <= lo and hi <= high+.005 and .05 <= hi-lo <= min(.5, .5*thickness):
            group = flex
        elif key in candidate_ids:
            return None
        else:
            continue
        if re.search(r'heat[-_ ]?(?:sink|spreader)|shield|copper|alumin[iu]+m|散热|屏蔽|铜箔',
                     part['name'], re.I):
            return None
        polygon = _plate_polygon(v, part['indices'])
        if polygon is None or abs(part['volume_mm3'] / ((hi-lo)*polygon.area) - 1) > .02:
            return None
        group.append(polygon)
        panels.append((key, polygon, lo, hi))
    if len(rigid) < 2 or not flex or len(panels) > 16:
        return None

    # Never hide overlapping boards by dissolving their projected outlines.
    pieces = rigid + flex
    if sum(p.area for p in pieces) - shapely.union_all(pieces).area > 1e-5:
        return None
    if any(a.intersects(b) for i, a in enumerate(rigid) for b in rigid[:i]):
        return None
    # CAD exports can round neighbouring ends independently. Snap within
    # 5 microns and require substantial shared edges, not point contacts.
    bridges = shapely.union_all(flex)
    rigid = [shapely.snap(p, bridges, .005) for p in rigid]
    if any(not p.is_valid for p in rigid):
        return None
    contacts = np.array([[a.exterior.intersection(b.exterior).length for a in rigid] for b in flex])
    linked = contacts >= max(.25, .5*thickness)
    if not linked.any(axis=0).all() or (linked.sum(axis=1) < 2).any():
        return None
    merged = shapely.union_all(rigid + flex)
    if merged.geom_type != 'Polygon' or not merged.is_valid:
        return None

    def rim(polygon, mid):
        ring = np.asarray(shapely.orient_polygons(polygon).exterior.coords)[:-1]
        return (ring @ axes[:2] + normal * mid).tolist()

    # Keep the original unsnapped outlines and local midplanes for mounting.
    # The merged registration outline alone cannot distinguish flex surfaces.
    profiles = [dict(id=key, rim=rim(poly, (hi+lo)/2), thickness_mm=float(hi-lo))
                for key, poly, lo, hi in panels]
    return dict(ids=[p['id'] for p in profiles], normal=normal.tolist(),
                rim=rim(merged, (high+low)/2), thickness_mm=float(thickness), sheets=profiles)


def _assembly_parts(labels, warnings, reader, shape_tool):
    from OCP.TopLoc import TopLoc_Location

    designators = _designators(reader, shape_tool)
    parts, candidates = [], []
    vertices_left, triangles_left = ecu_step.MAX_VERTICES, ecu_step.MAX_TRIANGLES
    skipped = 0

    def skip_annotation():
        nonlocal skipped
        skipped += 1
        if skipped > MAX_ANNOTATIONS:
            raise ValueError('STEP 非实体图元过多，请简化模型。')

    for root in labels:
        for shape, placement, path in ecu_step._leaves(root, TopLoc_Location()):
            name, ref = _identity(path, designators)
            color_of = _solid_colors(path)
            for local in ecu_step._solids(shape, len(path)-1, skip_annotation):
                if len(parts) >= MAX_PARTS:
                    raise ValueError(f'PCBA STEP 超过 {MAX_PARTS} 个实体，请简化模型。')
                part_id = f'P{len(parts) + 1}'
                solid = local.Moved(placement)
                part = ecu_step._part(solid, part_id, name, vertices_left, triangles_left)
                part['ref'] = ref
                if color := color_of(local):
                    part['color'] = color
                vertices_left -= len(part['vertices']) // 3
                triangles_left -= len(part['indices']) // 3
                parts.append(part)
                candidate = _board_candidate(solid, part)
                if candidate:
                    candidates.append(candidate)
    if skipped:
        warnings.append(f'已跳过 {skipped} 个曲面、线框等非实体图元，请核对装配是否完整。')
    candidates.sort(reverse=True)
    board_id = ''
    if candidates and (len(candidates) == 1 or candidates[0][0] > 1.5*candidates[1][0]):
        board_id = candidates[0][1]
    result = dict(parts=parts, board_id=board_id)
    if len(candidates) >= 2:
        from shapely.errors import ShapelyError
        try:
            group = _board_group(parts, candidates)
        except ShapelyError:
            group = None  # An optional outline must not invalidate a valid import.
        if group:
            result['board_group'] = group
    return result
