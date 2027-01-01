"""Single-file STEP solids for the offline CAD worker. All output lengths are mm."""
import hashlib
import io
import math
import re

MAX_BYTES = 64 * 1024**2
MAX_PARTS = 256
MAX_TRIANGLES = 300_000
MAX_VERTICES = 600_000
MAX_ENTITIES = 1_000_000
MAX_HOLES = 512
MAX_BORE_FACES = 2048
_EXTERNAL = '不支持 STEP 外部引用，请在 CAD 中将全部零件导出为单个 STEP 文件。'


def read_step(raw: bytes) -> dict:
    """Read Part 21 bytes only. Run in the cancellable worker, never the web server."""
    return _read_step(raw, _enclosure_parts)


def _read_step(raw, collect, *, colors=False):
    """Share input guards, unit conversion and XDE transfer across STEP imports."""
    if not isinstance(raw, bytes) or not raw:
        raise ValueError('请选择非空的 STEP/STP 文件。')
    if len(raw) > MAX_BYTES:
        raise ValueError('STEP 文件超过 64 MiB，请简化模型。')
    data = raw.removeprefix(b'\xef\xbb\xbf').strip()
    if (not data.startswith(b'ISO-10303-21;') or not data.endswith(b'END-ISO-10303-21;')
            or b'\0' in data):
        raise ValueError('STEP 文件头或结尾无效，请检查文件是否完整。')
    # Block Part 21 edition 3 links and AP203/214 document references up front.
    # A second check uses OCCT's own decoded references before XDE transfer.
    if re.search(rb'\b(?:REFERENCE|ANCHOR)\s*;|\b(?:DOCUMENT_FILE|EXTERNAL_SOURCE|'
                 rb'\w*DOCUMENT_REFERENCE|PRODUCT_DEFINITION_WITH_ASSOCIATED_DOCUMENTS)\s*\(',
                 data, re.I):
        raise ValueError(_EXTERNAL)
    if data.count(b'=') > MAX_ENTITIES:
        raise ValueError('STEP 数据记录超过 100 万，请简化模型。')
    try:
        # OCCT otherwise prints diagnostics for malformed files to worker stdout.
        from OCP.Message import Message
        messenger = Message.DefaultMessenger_s()
        printers = list(messenger.Printers())
        try:
            for printer in printers:
                messenger.RemovePrinter(printer)
            result = _read_xde(data, collect, colors)
        finally:
            for printer in printers:
                messenger.AddPrinter(printer)
    except (ImportError, OSError) as exc:
        raise RuntimeError('本机 STEP 组件不可用，请安装包含 OCP 的桌面版。') from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('STEP 几何解析失败，请检查模型并重新导出闭合实体。') from exc
    result['sha256'] = hashlib.sha256(raw).hexdigest()
    return result


def _read_xde(data, collect, colors):
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.STEPConstruct import STEPConstruct_ExternRefs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TColStd import TColStd_SequenceOfAsciiString
    from OCP.TDF import TDF_LabelSequence
    from OCP.TDocStd import TDocStd_Document
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(colors)
    reader.SetLayerMode(False)
    reader.SetMatMode(False)
    reader.SetPropsMode(False)
    reader.SetGDTMode(False)
    reader.SetViewMode(False)
    if hasattr(reader, 'SetMetaMode'):  # OCCT 7.9+
        reader.SetMetaMode(False)
    if reader.ReadStream('assembly.step', io.BytesIO(data)) != IFSelect_RetDone:
        raise ValueError('无法读取 STEP 文件。')
    step = reader.ChangeReader()
    refs = STEPConstruct_ExternRefs(step.WS())
    refs.LoadExternRefs()
    if refs.NbExternRefs():
        raise ValueError(_EXTERNAL)
    checks = step.WS().ModelCheckList(False)
    if not checks.IsEmpty(True):
        raise ValueError('STEP 数据存在解析错误，请在 CAD 中修复后重新导出。')
    units = TColStd_SequenceOfAsciiString()
    step.FileUnits(units, TColStd_SequenceOfAsciiString(), TColStd_SequenceOfAsciiString())
    if not units.Length():
        raise ValueError('STEP 缺少长度单位，请按毫米重新导出。')
    step.SetSystemLengthUnit(1.0)
    roots = step.NbRootsForTransfer()
    doc = TDocStd_Document(TCollection_ExtendedString('BinXCAF'))
    if not roots or not reader.Transfer(doc) or step.NbShapes() != roots:
        raise ValueError('STEP 装配读取不完整，请导出全部闭合实体。')
    transferred = step.WS().TransferReader().LastCheckList()
    if not transferred.IsEmpty(True):
        raise ValueError('STEP 部分几何转换失败，请检查模型。')
    warnings = []
    if not checks.IsEmpty(False) or not transferred.IsEmpty(False):
        warnings.append('STEP 转换有警告，请核对零件数量和尺寸。')

    labels = TDF_LabelSequence()
    shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    shape_tool.GetFreeShapes(labels)
    result = collect(labels, warnings, reader, shape_tool)
    parts = result['parts']
    if not parts:
        raise ValueError('STEP 文件中没有可计算的闭合实体。')
    result['bounds'] = [fn(part['bounds'][i] for part in parts)
                        for i, fn in enumerate([min] * 3 + [max] * 3)]
    result['warnings'] = warnings
    return result


def _enclosure_parts(labels, warnings, _reader, _shape_tool):
    from OCP.TopLoc import TopLoc_Location

    parts = []
    vertices_left, triangles_left = MAX_VERTICES, MAX_TRIANGLES
    holes_left = MAX_HOLES
    for root in labels:
        for solid, name in _instances(root, TopLoc_Location()):
            if len(parts) >= MAX_PARTS:
                raise ValueError('STEP 超过 256 个实体，请仅导出所需外壳。')
            part_id = f'P{len(parts) + 1}'
            part = _part(solid, part_id, name, vertices_left, triangles_left)
            # Optional aids only. Never suggest alignment from a truncated set.
            if holes_left >= 0:
                try:
                    holes = _bores(solid)
                    holes_left -= len(holes)
                    if holes_left < 0:
                        raise ValueError('too many bores')
                    part['holes'] = holes
                except Exception:
                    holes_left = -1
                    for previous in parts:
                        previous.pop('holes', None)
                    warnings.append('圆孔提取失败或数量超限，已跳过孔位识别，可手动定位。')
            vertices_left -= len(part['vertices']) // 3
            triangles_left -= len(part['indices']) // 3
            parts.append(part)
    return dict(parts=parts)


def _label_name(label):
    from OCP.TDataStd import TDataStd_Name

    attr = TDataStd_Name()
    if not label.IsAttribute(attr.GetID_s()) or not label.FindAttribute(attr.GetID_s(), attr):
        return ''
    name = ' '.join(attr.Get().ToExtString().split())
    if name.startswith(('=>[', 'Open CASCADE STEP translator')) or name in ('SOLID', 'COMPOUND'):
        return ''
    return ''.join(c for c in name if c.isprintable() and c not in '<>')[:100]


def _instances(label, location):
    for shape, placement, path in _leaves(label, location):
        occurrence, definition = path[-1]
        instance = _label_name(occurrence) if occurrence is not None else ''
        name = _label_name(definition)
        if instance and instance != name:
            name = f'{name} ({instance})' if name else instance
        for solid in _solids(shape.Moved(placement), len(path)-1):
            yield solid, name


def _leaves(label, location, path=()):
    """Yield local shape, global placement and XDE (occurrence, definition) path."""
    from OCP.TDF import TDF_Label, TDF_LabelSequence
    from OCP.XCAFDoc import XCAFDoc_ShapeTool as Tool

    if len(path) > 64:
        raise ValueError('STEP 装配嵌套层数超过 64。')
    # A reference carries its placement. Its definition carries the shape.
    # Traverse occurrences, including repeated definitions, exactly once.
    occurrence = None
    if Tool.IsReference_s(label):
        occurrence = label
        location = location.Multiplied(Tool.GetLocation_s(label))
        definition = TDF_Label()
        if not Tool.GetReferredShape_s(label, definition):
            raise ValueError('STEP 装配缺少零件定义。')
        label = definition
    if Tool.IsExternRef_s(label):
        raise ValueError(_EXTERNAL)
    path = (*path, (occurrence, label))
    if Tool.IsAssembly_s(label):
        children = TDF_LabelSequence()
        if not Tool.GetComponents_s(label, children) or not children.Length():
            raise ValueError('STEP 装配没有可读零件。')
        location = location.Multiplied(Tool.GetLocation_s(label))
        for child in children:
            yield from _leaves(child, location, path)
        return

    shape = Tool.GetShape_s(label)
    if shape.IsNull():
        raise ValueError('STEP 包含空零件。')
    yield shape, location, path


def _solids(shape, depth, on_non_solid=None):
    from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_COMPSOLID, TopAbs_SOLID
    from OCP.TopoDS import TopoDS_Iterator

    if shape.ShapeType() == TopAbs_SOLID:
        yield shape
        return
    if shape.ShapeType() not in (TopAbs_COMPOUND, TopAbs_COMPSOLID):
        if on_non_solid is not None:
            on_non_solid()
            return
        raise ValueError('STEP 含曲面、线框或其他非实体，请仅导出闭合实体。')
    child = TopoDS_Iterator(shape)
    if not child.More() or depth > 64:
        raise ValueError('STEP 包含空组合或嵌套层数超过 64。')
    while child.More():
        yield from _solids(child.Value(), depth + 1, on_non_solid)
        child.Next()


def _subshapes(solid, kind):
    from OCP.TopExp import TopExp_Explorer

    explorer = TopExp_Explorer(solid, kind)
    while explorer.More():
        yield explorer.Current()
        explorer.Next()


def _bores(solid):
    """Full inward cylinders in assembly coordinates, including split faces."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepGProp import BRepGProp
    from OCP.GeomAbs import GeomAbs_Cylinder
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopoDS import TopoDS

    bands = {}
    count = 0
    for face in _subshapes(solid, TopAbs_FACE):
        # The adaptor already includes the nested TopLoc placement.
        surface = BRepAdaptor_Surface(TopoDS.Face_s(face), True)
        if surface.GetType() != GeomAbs_Cylinder:
            continue
        cylinder = surface.Cylinder()
        if (face.Orientation() == TopAbs_REVERSED) != cylinder.Position().Direct():
            continue  # Material on the inside (post, external boss or fillet).
        count += 1
        if count > MAX_BORE_FACES:
            raise ValueError('too many cylindrical faces')
        lo, hi = surface.FirstVParameter(), surface.LastVParameter()
        radius = cylinder.Radius()
        axis = list(cylinder.Axis().Direction().Coord())
        center = [x + (lo + hi) / 2 * n for x, n in zip(cylinder.Location().Coord(), axis)]
        if hi <= lo or radius <= 0 or not all(map(math.isfinite, [*center, *axis, radius, hi-lo])):
            continue
        if max(axis, key=abs) < 0:
            axis = [-n for n in axis]
        # On a valid solid, non-overlapping patches of the same band must
        # cover its entire lateral area. This rejects arcs and open slots.
        key = tuple(round(n, 6) for n in [*center, *axis, radius, hi-lo])
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        band = bands.setdefault(key, [center, axis, radius, 0.])
        band[3] += props.Mass() / (math.tau * radius * (hi-lo))
    return [dict(center=center, axis=axis, diameter_mm=2*radius)
            for center, axis, radius, coverage in bands.values()
            if math.isclose(coverage, 1., rel_tol=1e-6)]


def _part(solid, part_id, name, vertices_left, triangles_left):
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SHELL
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    if (not BRepCheck_Analyzer(solid).IsValid()
            or not all(BRep_Tool.IsClosed_s(s) for s in _subshapes(solid, TopAbs_SHELL))):
        raise ValueError(f'{part_id} 几何无效或未闭合，请在 CAD 中修复。')

    # Compute physical quantities from the B-rep before display tessellation.
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(solid, box, False, False)
    bounds = list(box.Get())
    volume, area = GProp_GProps(), GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, volume, True)
    BRepGProp.SurfaceProperties_s(solid, area)
    if (not all(map(math.isfinite, bounds + [volume.Mass(), area.Mass()]))
            or volume.Mass() <= 0 or area.Mass() <= 0
            or any(bounds[i] >= bounds[i+3] for i in range(3))):
        raise ValueError(f'{part_id} 尺寸、朝向、体积或表面积无效。')

    mesh = BRepMesh_IncrementalMesh(solid, .1, False, .35, False)
    if not mesh.IsDone():
        raise ValueError(f'{part_id} 三角网格生成失败。')
    vertices, indices = [], []
    for face in _subshapes(solid, TopAbs_FACE):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(TopoDS.Face_s(face), loc)
        if not tri or not tri.NbTriangles():
            raise ValueError(f'{part_id} 存在无法网格化的面。')
        vertices_left -= tri.NbNodes()
        triangles_left -= tri.NbTriangles()
        if vertices_left < 0 or triangles_left < 0:
            raise ValueError('STEP 网格超过 30 万三角形或 60 万顶点，请简化模型。')
        transform = loc.Transformation()
        reverse = (face.Orientation() == TopAbs_REVERSED) != transform.IsNegative()
        base = len(vertices) // 3 - 1  # OCCT node indices start at 1.
        nodes = [tri.Node(j).Transformed(transform).Coord()
                 for j in range(1, tri.NbNodes() + 1)]
        for xyz in nodes:
            vertices.extend(xyz)
        start = len(indices)
        for j in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(j).Get()
            # At a spherical pole multiple UV nodes can be the same 3D point.
            x, y, z = nodes[a-1], nodes[b-1], nodes[c-1]
            if x == y or y == z or z == x:
                continue
            if reverse:
                b, c = c, b
            indices.extend((base + a, base + b, base + c))
        if start == len(indices):
            raise ValueError(f'{part_id} 存在退化面。')
    if not indices or not all(map(math.isfinite, vertices)):
        raise ValueError(f'{part_id} 网格坐标无效。')
    return dict(id=part_id, name=name or f'实体 {part_id}', bounds=bounds,
                volume_mm3=volume.Mass(), area_mm2=area.Mass(),
                vertices=vertices, indices=indices)
