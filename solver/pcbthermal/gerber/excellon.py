#  Copyright (c) 2026 Pedro Silva (PMS Labs). All rights reserved.
#  This code is licensed under the MIT License. Inclusion of this notice is required in any redistribution.
"""!
@file excellon.py
@brief Excellon (and XNC) drill files, and Gerber X2 drill layers: the holes with position, diameter, plating and slot end.
@details Handles METRIC and INCH headers (or M71/M72), the format hint of the header (`METRIC,000.000`, `FILE_FORMAT=3:3` comments, default 3.3 metric and 2.4 inch),
         leading or trailing zero suppression (LZ/TZ, as the Excellon wording keeps the zeros that are written), explicit decimal points, tool definitions (`T01C0.8`) and the
         comment form some CAD tools use (`;T01 Holesize 1. = 12.000000 ... PLATED MILS`), repeats, straight and circular routing
         (G00, M15, G01/G02/G03, M16/M17) and canned slots (G85). Plating comes from the tool, X2, TYPE or Xpedition Contents.
         Incremental mode, patterns, canned circles and nonzero origin shifts are refused.
"""

import math
import re
from pathlib import Path
from typing import List, NamedTuple, Optional

from . import limits
from .errors import GerberError, UnsupportedFeatureError
from .parser import MAX_OPERATIONS, Layer, arc_points, parse_number

MAX_HOLES = MAX_OPERATIONS     # holes and slots of one drill file (a repeat command R<n> must not multiply a line into a hang)


class Hole(NamedTuple):
    """!@brief One drilled hole or routed slot (mm): the centre (the start of a slot), the tool diameter, the plating and the end of the slot."""
    x: float
    y: float
    diameter: float
    plated: Optional[bool]
    x_end: Optional[float] = None
    y_end: Optional[float] = None
    path: tuple = ()  # non-straight slot, sampled cutter centres including both ends

    @property
    def centreline(self):
        return self.path or ((self.x, self.y), (self.x_end, self.y_end))

    @property
    def is_slot(self):
        """!
        @brief Whether the hole is a routed slot.
        @return bool True when the end point is set.
        """
        return self.x_end is not None


class DrillFile(NamedTuple):
    """!@brief The content of a drill file: the holes, the plating of the whole file (None when unknown), the copper layers spanned and the tool diameters (mm)."""
    holes: List[Hole]
    plated: Optional[bool]
    span: Optional[tuple]
    tools: dict


def drill_function(text):
    """!
    @brief The X2 file function that KiCad (and others) write in a comment, for example `; #@! TF.FileFunction,Plated,1,4,PTH`, or Altium's `;TYPE=PLATED`.
    @param text Excellon file content.
    @return tuple (plated True/False/None when the file does not say, first copper layer or None, last copper layer or None).
    """
    contents = None
    for line in text.splitlines()[:60]:
        s = line.strip()
        m = re.match(r";\s*#@!\s*TF\.FileFunction,([^,*]+)(?:,(\d+),(\d+))?", s)
        if m:
            kind = m.group(1)
            plated = True if kind == "Plated" else False if kind == "NonPlated" else None
            return plated, (int(m.group(2)) if m.group(2) else None), (int(m.group(3)) if m.group(3) else None)
        m = re.match(r";\s*TYPE\s*=\s*(NON_)?PLATED", s, re.I)
        if m:
            return (m.group(1) is None), None, None
        m = re.fullmatch(r";\s*Contents\s*:\s*Thru\s*/\s*(?:Mill|Drill)\s*/\s*((?:Non|Un)[ _-]?)?Plated", s, re.I)
        if m:
            contents = m.group(1) is None
    return contents, None, None


def _arc_center(start, end, words, clockwise, where, resolution):
    """Excellon A is the tool-centre radius. I and J are signed offsets from the start."""
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    radius_keys = words.keys() & {"A", "R"}
    offsets = words.keys() & {"I", "J"}
    if len(radius_keys) + bool(offsets) != 1:
        raise GerberError(f"{where} 圆弧需要一种圆心定义，请检查半径 A/R 或偏移 I/J")
    if offsets:
        cx, cy = x + words.get("I", 0.), y + words.get("J", 0.)
        r = math.hypot(x - cx, y - cy)
        if r <= 0 or abs(math.hypot(end[0] - cx, end[1] - cy) - r) > resolution * 2:
            raise GerberError(f"{where} 圆弧 I/J 对应的起点和终点半径不一致或为零")
    else:
        signed = words[next(iter(radius_keys))]
        r = abs(signed)
        half = math.hypot(dx, dy) * .5
        if half == 0 or signed == 0 or half > abs(signed) + resolution:
            raise GerberError(f"{where} 圆弧半径与弦长不符，整圆需用 I/J 或分段输出")
        # Positive radius selects the minor arc. Negative selects the major arc.
        scale = math.sqrt(max(0., signed * signed - half * half)) / (2 * half)
        if clockwise != (signed < 0):
            scale = -scale
        cx, cy = x + dx * .5 - dy * scale, y + dy * .5 + dx * scale
    if not (math.isfinite(cx) and math.isfinite(cy)):
        raise GerberError(f"{where} 圆心坐标无效")
    return cx, cy, clockwise, r


def _same_circle(prev, arc, resolution):
    """Accumulate a consistent circle despite rounding of off-axis endpoints."""
    if prev is None:
        return None
    x, y, cw, r, count = prev
    tol = min(.002, 2 * resolution, .002 * r)
    if cw != arc[2] or math.dist((x, y), arc[:2]) > tol or abs(r - arc[3]) > tol:
        return None
    n = count + 1
    return x + (arc[0]-x)/n, y + (arc[1]-y)/n, cw, r + (arc[3]-r)/n, n


def _route_hole(points, circle, diameter, plated):
    """Reduce only a closed, consistently directed, concentric cut to a drilled hole."""
    start, end = points[0], points[-1]
    if circle and start == end:
        cx, cy, _, radius, _ = circle
        return Hole(cx, cy, 2 * radius + diameter, plated)
    # Xpedition can plunge in the middle and then retrace the first half.
    # Use the extreme centres, not the plunge point, for the overall span.
    if len(points) > 2 and (all(p[0] == start[0] for p in points) or all(p[1] == start[1] for p in points)):
        start, end = min(points), max(points)
        return Hole(*start, diameter, plated, *end)
    return Hole(*start, diameter, plated, *end, tuple(points) if len(points) > 2 else ())


def is_gerber_text(text):
    """!
    @brief Whether a drill file is in Gerber (X2) format instead of Excellon.
    @param text File content.
    @return bool True when the first kilobytes carry a Gerber format statement.
    """
    return bool(re.search(r"%FS[LTD]?[AI]X\d\dY\d\d", text[:4000]))


def read_drill(text, name=""):
    """!
    @brief Read the holes of an Excellon (or X2 Gerber) drill file.
    @param text File content.
    @param name File name, for the messages.
    @return DrillFile (holes in mm, file plating, layer span, tool diameters).
    @throws UnsupportedFeatureError For the constructs listed in the module description.
    @throws GerberError For a file that cannot be understood (also a malformed number or more than MAX_HOLES holes).
    """
    text = text.lstrip("\ufeff")                                               # a byte order mark would hide the first line (METRIC or M48)
    try:
        return _read_drill(text, name)
    except GerberError:
        raise
    except (ValueError, IndexError, KeyError, TypeError, ZeroDivisionError, OverflowError, MemoryError) as exc:
        # A malformed number or a hostile value: the reader's own error, naming the file, never a raw traceback
        raise GerberError(f"{name or 'file'}: malformed drill data ({type(exc).__name__}: {exc})") from exc


def _read_drill(text, name):
    """!
    @brief The body of read_drill (its errors are wrapped by the caller).
    @param text File content.
    @param name File name, for the messages.
    @return DrillFile.
    """
    if is_gerber_text(text):
        return drill_from_gerber(Layer(text, name))
    file_plated, first, last = drill_function(text)
    unit, zeros, ndec, nint = None, "L", None, None
    raw, mm_sizes, tool_plated = {}, {}, {}
    holes = []
    tool = None
    route = []
    circle = None
    segments = 0
    cur_g = None  # 0 positions the tool, 1/2/3 cut, None drills
    last_xy = (0.0, 0.0)
    positioned = False
    # [ \t]* and not \s*: with (?m)^ a \s* runs across the following blank lines at every line start, which is quadratic in a file of blank lines (review: 80 kB took 4.5 s)
    has_m48 = re.search(r"(?m)^[ \t]*M48\b", text) is not None
    seen_m48 = False
    zeros_from_suffix = False                                                 # the zeros named only by a ",TZ"/",LZ" after M71/M72 (not a standard form)
    zeros_from_header = False                                                 # the zeros named by METRIC,TZ / INCH,LZ (the standard form, which wins)

    def refuse(feature):
        """!@brief Raise the refusal. @param feature Description. @throws UnsupportedFeatureError Always."""
        raise UnsupportedFeatureError(name, feature)

    def diameter(t):
        """!@brief Diameter of a tool in mm. @param t Tool number. @return float. @throws GerberError If the tool has no diameter."""
        if t in mm_sizes:
            size = mm_sizes[t]
        elif t in raw:
            size = raw[t] * (unit or 1.0)
        else:
            raise GerberError(f"{name}: tool T{t} is used without a diameter")
        if not 0 < size < math.inf:
            raise GerberError(f"{name}: T{t} 刀具直径必须为正数")
        return size

    def plating(t):
        """!@brief Plating of a tool, falling back on the file. @param t Tool number. @return True, False or None."""
        return tool_plated[t] if tool_plated.get(t) is not None else file_plated

    def finish_route():
        nonlocal circle
        if len(route) > 1:
            holes.append(_route_hole(route, circle, diameter(tool), plating(tool)))
        route.clear()
        circle = None

    for lineno, rawline in enumerate(text.splitlines(), 1):
        line = rawline.strip()
        if not line:
            continue
        if line.startswith(";"):
            ff = re.match(r";\s*FILE_FORMAT\s*=\s*(\d+):(\d+)", line)
            if ff:                                                          # P-CAD, Altium: the format as a comment (integer:decimal digits)
                nint, ndec = int(ff.group(1)), int(ff.group(2))
            mf = re.match(
                r";\s*Format\s*:\s*(\d+)\.(\d+)\s*/\s*(Absolute|Incremental)\s*/\s*(Inch|MM)\s*/\s*(Leading|Trailing)",
                line,
                re.I,
            )
            if mf:                                                          # Mentor Xpedition .ncd format comment
                if mf.group(3).lower() == "incremental":
                    refuse("incremental mode in Mentor Xpedition NC drill")
                if nint is None:
                    nint, ndec = int(mf.group(1)), int(mf.group(2))
                if unit is None:
                    unit = 25.4 if mf.group(4).lower() == "inch" else 1.0
                if not zeros_from_header:
                    zeros = "T" if mf.group(5).lower() == "leading" else "L"
            m = re.match(r";\s*T(\d+)\s+Holesize\s+\d+\.\s*=\s*([\d.]+)", line, re.I)
            if m:
                u = re.search(r"\b(MILS|MM|INCH)\b", line, re.I)
                t, d = int(m.group(1)), float(m.group(2))
                u_up = u.group(1).upper() if u else ""
                mm_sizes[t] = d * (0.0254 if u_up == "MILS" else 25.4 if u_up == "INCH" else 1.0)
                up_cmt = line.upper()
                if "NON_PLATED" in up_cmt or "NON-PLATED" in up_cmt or "UNPLATED" in up_cmt or "NPTH" in up_cmt:
                    tool_plated[t] = False
                elif "PLATED" in up_cmt or "PTH" in up_cmt:
                    tool_plated[t] = True
                else:
                    tool_plated[t] = None
            continue
        line = line.partition(";")[0].strip().rstrip("*").upper()
        up = line
        if up.startswith(("METRIC", "INCH")):
            unit = 25.4 if up.startswith("INCH") else 1.0
            # Excellon names the zeros that are KEPT (LZ = leading zeros kept, trailing omitted; TZ = trailing zeros kept, leading omitted): the opposite of the Gerber FS wording
            zeros = "L" if "TZ" in up else "T" if "LZ" in up else zeros
            if "TZ" in up or "LZ" in up:
                zeros_from_header, zeros_from_suffix = True, False
            m = re.search(r"(0+)\.(0+)", line) or re.search(r"(\d)[.:](\d)", line)   # "000.000" or "3.3"
            if m:
                a, b = m.group(1), m.group(2)
                nint, ndec = (len(a), len(b)) if a.startswith("0") and len(a) + len(b) > 2 else (int(a), int(b))
            continue
        um = re.fullmatch(r"M7([12])(?:,\s*(TZ|LZ))?", up)
        if um:                                                             # the unit as a code: M71 metric, M72 inch; an optional ,TZ / ,LZ names the zeros as in METRIC,TZ
            unit = 25.4 if um.group(1) == "2" else 1.0
            if um.group(2) and not zeros_from_header:
                zeros = "L" if um.group(2) == "TZ" else "T"
                zeros_from_suffix = True
            continue
        if up.startswith("G93") and re.fullmatch(r"G93(?:[XY][-+]?[\d.]+){1,2}", up) and all(float(v) == 0.0 for v in re.findall(r"[-+]?[\d.]+", up[3:])):
            continue                                                       # G93X0Y0 (Xpedition NC drill): the origin set to zero is the identity, so nothing moves
        if up in ("ICI", "ICI,ON") or up.startswith("G91") or up.startswith("G93"):
            refuse("incremental mode or an origin shift (ICI, G91, G93 with an offset other than zero)")
        if up in ("M25", "M01") or up.startswith("M02X") or up.startswith("M02Y"):
            refuse("Excellon pattern commands (M25, M01, M02 with offsets)")
        if up.startswith(("G82", "G83", "G84", "G32", "G33")):
            refuse(f"Excellon canned cycle {up[:3]}")
        if re.search(r"G4[12](?!\d)", up):
            refuse(f"第 {lineno} 行启用了 G41/G42 刀具补偿，请导出未补偿的刀具中心轨迹")
        if up == "M48":
            seen_m48 = True
            continue
        if line == "%" and has_m48 and not seen_m48:
            continue                                                       # a stray % line before M48 (PADS, Fritzing) is not the end of a header
        if line == "%" or up.startswith("M95"):
            continue
        if up.startswith("T") or up in ("M16", "M17", "G05", "G5", "G81", "M30"):
            finish_route()
            cur_g = None
            if up == "M30":
                break
            if not up.startswith("T"):
                continue
        if up == "M15":
            if positioned and not route:
                route.append(last_xy)
            continue
        m_inline = re.match(r"T(\d+)([XY].*)$", line)
        if m_inline:
            tool = int(m_inline.group(1))
            line = m_inline.group(2).strip()
        else:
            m = re.match(r"T(\d+)(.*)$", line)
            if m:
                tool = int(m.group(1))
                c = re.search(r"C([\d.]+)", m.group(2))                           # other parameters (F, S, B, H, Z) may precede the diameter
                if c:
                    raw[tool] = float(c.group(1))
                continue
        rep = re.match(r"R(\d+)(?:X([-+]?[\d.]+))?(?:Y([-+]?[\d.]+))?$", line)
        if rep and cur_g is None and holes and nint is not None:           # R is a radius while routing an arc
            if holes[-1].is_slot:
                refuse(f"第 {lineno} 行使用 R 重复铣槽，请展开槽轨迹后再导入")
            n = int(rep.group(1))
            if len(holes) + segments + n > MAX_HOLES:
                raise GerberError(f"{name}: the repeat {line} makes more than {MAX_HOLES} holes")
            ddx = parse_number(rep.group(2), nint, ndec, zeros) * unit if rep.group(2) else 0.0
            ddy = parse_number(rep.group(3), nint, ndec, zeros) * unit if rep.group(3) else 0.0
            h = holes[-1]
            for k in range(1, n + 1):
                holes.append(Hole(h.x + k * ddx, h.y + k * ddy, h.diameter, h.plated))
            last_xy = (h.x + n * ddx, h.y + n * ddy)
            continue
        g = re.match(r"G0?([0-3])(?!\d)", line)
        if g:
            cur_g = g.group(1)
            line = line[g.end():].strip()
            if cur_g == "0":
                finish_route()
            if not line:
                continue  # interpolation mode only
        is_arc = cur_g in ("2", "3")
        if g or line.startswith(("X", "Y")) or (is_arc and line.startswith(("I", "J", "A", "R"))):
            if unit is None:                                                  # no METRIC or INCH line: inch when the file talks about mils or inches (Allegro)
                if re.search(r"INCH|MILS", text.upper()):
                    unit = 25.4
                elif re.search(r"\bMM\b|METRIC", text.upper()):
                    unit = 1.0
                elif not has_m48:                                             # Allegro writes the tool sizes as comments and no header: name the cause
                    refuse("a drill file without a header (no M48, no unit): Allegro writes the tool sizes as comments; export the drills with a header")
                else:                                                         # no unit anywhere: guessing would place the holes 25 times wrong
                    refuse("an Excellon file without unit information (no METRIC, INCH, M71 or M72): the unit must be chosen by the user")
            if nint is None:
                nint, ndec = (2, 4) if unit == 25.4 else (3, 3)
            if not 0 <= ndec <= 12 or not 0 <= nint <= 12:
                raise GerberError(f"{name}: invalid drill coordinate format")
            if zeros_from_suffix and re.search(r"[XYIJAR][-+]?\d+(?![\d.])", line):
                # M71,TZ is not in the Excellon or XNC specifications: it is read as METRIC,TZ only for the unit and for coordinates with a decimal point (Upverter writes them);
                # a coordinate without one would depend on that reading of the suffix, and a wrong guess moves every hole by a power of ten
                refuse("coordinates without a decimal point after M71/M72 with a ,TZ or ,LZ suffix (the zero convention of that form is not specified)")
            slot = re.match(r"(X[-+]?[\d.]+)?(Y[-+]?[\d.]+)?G85(X[-+]?[\d.]+)?(Y[-+]?[\d.]+)?$", line)
            if slot:                                                          # canned slot "X..Y..G85X..Y..": from the first point to the second
                finish_route()
                cur_g = None
                def coord(word, prev):
                    """!@brief One coordinate of a slot line. @param word "X.." / "Y.." or None. @param prev Value kept when the word is missing. @return Value (mm)."""
                    return parse_number(word[1:], nint, ndec, zeros) * unit if word else prev
                sx, sy = coord(slot.group(1), last_xy[0]), coord(slot.group(2), last_xy[1])
                ex, ey = coord(slot.group(3), sx), coord(slot.group(4), sy)
                holes.append(Hole(sx, sy, diameter(tool), plating(tool), ex, ey))
                last_xy = (ex, ey)
                positioned = True
                if len(holes) + segments > MAX_HOLES:
                    raise GerberError(f"{name}: more than {MAX_HOLES} holes and route segments")
                continue
            where = f"{name or 'Excellon'} 第 {lineno} 行"
            if is_arc:
                # A is a radius in the same format as X/Y. Only the G-code and
                # X/Y are modal. Reusing a previous radius can silently cut the wrong arc.
                body = "".join(line.split())
                fields = re.findall(r"([XYIJARF])([-+]?(?:\d+\.?\d*|\.\d+))", body)
                if "".join(k + v for k, v in fields) != body or len(dict(fields)) != len(fields):
                    raise GerberError(f"{where} G0{cur_g} 圆弧参数不完整或重复")
            else:
                fields = re.findall(r"([XY])([-+]?[\d.]+)", line)
            if not fields:
                continue
            words = {k: parse_number(v, nint, ndec, zeros) * unit for k, v in fields if k != "F"}
            if not words:
                continue  # feed rate only
            if not all(math.isfinite(v) for v in words.values()):
                raise GerberError(f"{where} 坐标无效")
            # A coordinate that is left out keeps its previous value (modal), as many CAD tools write repeated columns
            x, y = words.get("X", last_xy[0]), words.get("Y", last_xy[1])
            if cur_g == "0":
                finish_route()
                route.append((x, y))
            elif is_arc:
                if not route:
                    raise GerberError(f"{where} G0{cur_g} 圆弧缺少起点，请检查 G00 定位")
                resolution = unit * 10**-ndec
                arc = _arc_center(last_xy, (x, y), words, cur_g == "2", where, resolution)
                circle = (*arc, 1) if len(route) == 1 else _same_circle(circle, arc, resolution)
                pts = arc_points(*last_xy, x, y, *arc[:3])
                segments += len(pts)
                route.extend(pts)
            elif cur_g == "1":
                if route and (x, y) != last_xy:
                    circle = None
                    segments += 1
                if not route or (x, y) != last_xy:
                    route.append((x, y))
            else:
                holes.append(Hole(x, y, diameter(tool), plating(tool)))
            last_xy = (x, y)
            positioned = True
            if len(holes) + segments > MAX_HOLES:
                raise GerberError(f"{name}: more than {MAX_HOLES} holes and route segments")
    finish_route()
    sizes = {t: diameter(t) for t in set(raw) | set(mm_sizes)}
    return DrillFile(holes, file_plated, (first, last) if first else None, sizes)


def drill_from_gerber(layer):
    """!
    @brief The holes of an X2 Gerber drill layer (flashes are holes, draws are slots; the aperture is the tool).
    @param layer Parsed Layer whose file function is Plated or NonPlated.
    @return DrillFile.
    """
    ff = layer.file_function
    plated = True if ff[:1] == ["Plated"] else False if ff[:1] == ["NonPlated"] else None
    span = (int(ff[1]), int(ff[2])) if plated is not None and len(ff) >= 3 and ff[1].isdigit() and ff[2].isdigit() else None
    holes = []
    for kind, dark, a in layer.ops:
        if not dark or kind == "region":
            continue
        if kind == "flash":
            holes.append(Hole(a[1], a[2], 2.0 * a[0].radius, plated))
        else:
            holes.append(Hole(a[1], a[2], 2.0 * a[0].radius, plated, a[3], a[4]))
    return DrillFile(holes, plated, span, {i: ap.p[0] for i, ap in layer.apertures.items() if ap.kind == "C"})


def read_drill_file(path, max_bytes=None):
    """!
    @brief Read a drill file from disk.
    @param path File path.
    @param max_bytes Largest file in bytes (None: the preference `gerber.max_file_mb`); a larger file is refused from its size.
    @return DrillFile.
    @throws GerberError For a file above the limit or one that cannot be read.
    """
    p = Path(path)
    return read_drill(limits.read_text(p, max_bytes), p.name)
