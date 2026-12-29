"""Local archive, placement and pad helpers. No extraction to disk."""
import csv, io, re, zipfile, math
from pcbthermal import gerber, copper
from pcbthermal.gerber import profiles as gerber_profiles
from pcbthermal.gerber.components import parse_components, is_component_layer, heat_polygon, bbox as poly_bbox

def tables(text):
    """Read a BOM or a position table, preserving the original Gerber datum."""
    lines=text.splitlines()
    for i,line in enumerate(lines[:40]):
        if not line.strip():continue
        sep=max(',;\t',key=line.count)
        keys=[re.sub(r'[\W_]+','',s.lower()) for s in next(csv.reader([line],delimiter=sep))]
        def col(*names):
            return next((keys.index(k) for k in names if k in keys),None)
        ref=col('designator','ref','reference','refdes','references','位号','元件位号')
        if ref is None:continue
        x,y=[col(a,'mid'+a,'pos'+a,'center'+a,a+'mm','mid'+a+'mm','pos'+a+'mm','center'+a+'mm','mid'+a+'mil',a+'mil','pos'+a+'mil','位置'+a,a+'坐标') for a in 'xy']
        side=col('side','layer','层','层别','面')
        val=col('value','val','comment','part','型号','mpn','manufacturerpartnumber','规格')
        pkg=col('package','footprint','封装')
        def mm(t,k):
            t=t.lower().strip()
            n=float(re.sub('(mm|mil|in)$','',t).strip().replace(',','.'))
            if not math.isfinite(n):raise ValueError()
            return n*(.0254 if t.endswith('mil') else 25.4 if t.endswith('in') else .0254 if keys[k].endswith('mil') and not t.endswith('mm') else 1)
        for row in csv.reader(lines[i+1:],delimiter=sep):
            get=lambda k:row[k].strip() if k is not None and k<len(row) else ''
            for r in re.split('[,;\\s]+',get(ref)):
                if not re.fullmatch(r'[A-Za-z][\w.-]{0,39}',r):continue
                obj=dict(label=(get(val)+' '+get(pkg)).strip()[:100])
                if x is not None and y is not None:
                    try:obj.update(x=mm(get(x),x),y=mm(get(y),y),bottom=get(side).lower().startswith(('b','底','下')))
                    except ValueError:continue
                yield r,obj
        return

def parts(items):
    out={}
    for a in items:
        for r,o in tables(a['text']):
            entry=out.setdefault(r,{})
            if 'x' in entry and 'x' in o:raise ValueError('重复坐标 '+r)
            if not o['label']:o.pop('label')
            entry.update(o)
    return out

def archive(raw):
    data={}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if len(z.infolist())>400 or sum(i.file_size for i in z.infolist())>45000000:
            raise ValueError('请精简 ZIP 至 400 项、解压后 45 MB 以内')
        for i in z.infolist():
            if i.is_dir() or '__MACOSX' in i.filename:continue
            norm_path = i.filename.replace('\\','/')
            n = norm_path.split('/')[-1]
            if not n or n in ('.DS_Store', 'Thumbs.db'): continue
            buf=z.read(i)
            if b'\0' in buf:continue
            if n in data:
                # Disambiguate nested folder duplicates (e.g. two Status Report.Txt) instead of crashing
                n = norm_path
                if n in data:
                    raise ValueError('压缩包有重名文件，请只放一块板 '+n)
            try:data[n]=buf.decode('utf-8-sig')
            except UnicodeDecodeError:data[n]=buf.decode('gb18030','replace')
    heads = {n: t[:16000] for n, t in data.items()}
    prof_res = gerber.detect_profile(heads)
    prof_choice = gerber_profiles.choose(prof_res)
    kinds = gerber.detect_set([(n, heads[n]) for n in data], profile=prof_choice.key)
    cu = gerber.order_copper_layers([(n, f) for n, f in kinds.items() if f.kind == 'copper'])
    top_cu = [x for x in cu if x[1].side == 'top']
    bot_cu = [x for x in cu if x[1].side == 'bottom']
    if len(cu) < 2 or len(top_cu) != 1 or len(bot_cu) != 1:
        raise ValueError('无法唯一确定顶、底或内层。请检查压缩包铜层命名。识别到 ' + ', '.join(n for n, f in cu))
    def item(n): return dict(name=n, text=data[n])
    # Rank outline candidates so Altium sets containing both .GKO and .GM1 auto-select the best outline cleanly
    outline_names = [n for n, f in kinds.items() if f.kind == 'outline' and f.plated is not False]
    def _outline_rank(n):
        f = kinds[n]
        low = n.lower()
        ext = low.rpartition('.')[2] if '.' in low else ''
        if f.source == 'x2': return (0, n)
        if ext == 'gko' or 'edge_cuts' in low or 'boardoutline' in low or 'board_outline' in low: return (1, n)
        if 'outline' in low or 'profile' in low or ext in ('gml', 'oln', 'dim'): return (2, n)
        if ext == 'gm1': return (3, n)
        return (4, n)
    outline_names.sort(key=_outline_rank)
    edge = item(outline_names[0]) if outline_names else None
    notes = ['层序按属性或文件名推断，请核对。铜厚初始值 35 µm，请按叠层修改。']
    if prof_choice.key not in ('unknown', 'declared'):
        notes.append(f'已识别导出软件：{gerber_profiles.profile_name(prof_choice.key)}')
    if len(outline_names) > 1:
        notes.append(f'检测到多个板框/机械层，已优先采用 {outline_names[0]}（忽略：{"、".join(outline_names[1:])}）')
    def drill_item(n):
        return dict(name=n, text=data[n], plated=kinds[n].plated)
    dns = [n for n, f in kinds.items() if f.kind == 'drill' and f.plated is not False]
    npth = [n for n, f in kinds.items() if f.kind == 'drill' and f.plated is False]
    all_drills = dns + npth
    drill = drill_item(all_drills[0]) if all_drills else None
    if len(all_drills) > 1:
        drill['extra'] = [drill_item(n) for n in all_drills[1:]]
        notes.append('合并钻孔文件，按类型、孔径与中心排重 · ' + '、'.join(all_drills))
    if npth:
        notes.append('已导入非金属化钻孔文件（计入安装孔/槽孔开口与侧壁） · ' + '、'.join(npth))
    if not edge: notes.append('未识别板框，先补选板框再核对坐标。')
    if not dns: notes.append('未识别金属化钻孔。')
    # Default non-NPTH drills to plated through-holes (PTH) so Altium/Mentor drills without explicit ;TYPE=PLATED aren't silently dropped
    has_unknown_plating = any(kinds[n].plated is None for n in dns)
    pth = bool(dns)
    if dns and has_unknown_plating:
        notes.append('钻孔文件未显式标注镀层属性，已默认按金属化通孔 (PTH) 导入（已保留独立 NPTH 文件为非金属化孔）。')
    items = [item(n) for n in data if n.lower().endswith(('.csv', '.pos', '.tsv', '.txt')) and kinds[n].kind != 'drill']
    partslist=parts(items)
    silk_top = next((item(n) for n, f in kinds.items() if f.kind == 'silkscreen' and f.side == 'top'), None)
    silk_bot = next((item(n) for n, f in kinds.items() if f.kind == 'silkscreen' and f.side == 'bottom'), None)
    if silk_top or silk_bot:
        found_silk = [x['name'] for x in (silk_top, silk_bot) if x]
        notes.append('已识别丝印层：' + '、'.join(found_silk))
    for n,t in data.items():
        if n.lower()=='flyingprobetesting.json':
            fp=flying(t)
            for key,val in fp.items():partslist.setdefault(key,{}).update(val)
            notes.append(f'飞针文件读取 {len(fp)} 个器件，{sum(len(v["pins"]) for v in fp.values())} 个引脚。')
        if is_component_layer(t):
            for c in parse_components(t,n):
                poly, _src = heat_polygon(c)
                if c.origin or poly:
                    obj=partslist.setdefault(c.ref,{})
                    if 'pins' not in obj:
                        if c.origin:
                            obj.update(x=c.origin[0],y=c.origin[1],bottom=c.side=='bottom')
                        elif poly:
                            bx0,by0,bx1,by1=poly_bbox(poly)
                            obj.update(x=(bx0+bx1)/2,y=(by0+by1)/2,bottom=c.side=='bottom')
                    if poly:
                        bx0,by0,bx1,by1=poly_bbox(poly)
                        obj['poly']=[[round(pt[0],4),round(pt[1],4)] for pt in poly]
                        obj['w']=round(max(0.4,bx1-bx0),4)
                        obj['h']=round(max(0.4,by1-by0),4)
                        obj['source']='x3'
                    lbl=(c.value+' '+c.footprint).strip()
                    if lbl:obj.setdefault('label',lbl)
    used=set(all_drills)|{n for n,f in cu}|{a['name'] for a in (edge,drill,silk_top,silk_bot) if a}
    notes.append('其余文件（不作铜层或通孔） '+'、'.join(n for n in data if n not in used))
    return dict(
        files=[item(n) for n,f in cu],
        edge=edge,
        drill=drill,
        pth=pth,
        parts=partslist,
        silkscreen=dict(top=silk_top,bottom=silk_bot),
        report=notes,
    )

def candidates(layers,box):
    x0,y0,x1,y1=box
    pads=[]
    for k,l in enumerate(layers,1):
        if k not in (1,len(layers)) or l.negative:continue
        for j,(kind,dark,a) in enumerate(l.ops):
            if kind!='flash' or not dark:continue
            ap,x,y=a
            if ap.kind not in ('R','O','C','M') or 'Via' in ap.func:continue
            if ap.kind=='M':
                import numpy as np
                # Approximate the bounding rectangle of a macro without changing the copper raster.
                grid=np.linspace(-ap.radius,ap.radius,129)
                iy,ix=np.where(ap.inside(*np.meshgrid(grid,grid)))
                if not len(ix):continue
                w,h=[round((v.max()-v.min()+1)*ap.radius/64,5) for v in (ix,iy)]
            else:w,h=ap.p[:2] if ap.kind!='C' else [ap.p[0]]*2
            if min(w,h)<.2 or max(w,h)>25 or not(x0<=x<=x1 and y0<=y<=y1):continue
            tag=l.attr_table[l.attr_ids[j]]
            pads.append([k,round(x-x0,6),round(y-y0,6),w,h,tag.ref or '',tag.pin or '',ap.kind])
    return pads

def flying(text):
    import json
    o=json.loads(text)
    unit={'mil':.0254,'mm':1,'inch':25.4}[o['lengthUnit'].lower()]
    def records(key):
        t=o[key]
        for row in t['rows']:yield dict(zip(t['fields'],row))
    result={}
    for c in records('components'):
        result[c['COMPONENT_NAME']]=dict(x=c['X_COORDINATE']*unit,y=c['Y_COORDINATE']*unit,
            bottom=c['LAYER']=='B',pins=[])
    for p in records('pins'):
        name,_,pin=p['PIN_NAME'].rpartition('_')
        if name in result:
            result[name]['pins'].append([pin,p['PIN_X']*unit,p['PIN_Y']*unit,p['NET_NAME']])
    return result

EXACT_DEDUP_MM = 1e-4
NEAR_DEDUP_POS_MM = 0.02
NEAR_DEDUP_DIA_MM = 0.05


def _slot_endpoints(h):
    p0 = (h.x, h.y)
    p1 = (h.x_end, h.y_end)
    return (p0, p1) if p0 <= p1 else (p1, p0)


def combined_drills(first, confirm, layers, notes):
    files = [first] + first.get('extra', [])
    stack = copper.copper_numbering(layers)
    exact_duplicates = 0
    near_duplicates = 0
    imported_vias = 0
    imported_slots = 0
    imported_npth = 0
    out_files = []
    # Spatial hash buckets keyed by (kind_tag, span_key) -> {(bx, by): [entry, ...]}
    buckets = {}
    # Treat None as True by default so unknown-plating drills are never silently discarded
    treat_unknown_as_plated = (confirm is not False)

    def _bucket_coords(x, y):
        return (int(math.floor(x / NEAR_DEDUP_POS_MM)), int(math.floor(y / NEAR_DEDUP_POS_MM)))

    for f in files:
        name = f.get('name', '')
        text = f['text']
        df = gerber.read_drill(text, name)
        if re.search(r'(?im)^[ \t]*G0?[23](?!\d)', text) and not gerber.excellon.is_gerber_text(text):
            notes.append(f'{name} 的圆弧按刀具中心轨迹解析。同向同心的闭合整圆按圆孔导入，孔径为轨迹直径加刀径，请核对刀补和孔表。')
        if not copper.span_is_whole_board(df.span, stack):
            raise ValueError('不支持盲埋孔 ' + name)
        hint_plated = f.get('plated')
        if hint_plated is None and df.plated is None and name:
            det = gerber.detect_set([(name, text[:16000])]).get(name)
            if det and det.kind == 'drill':
                hint_plated = det.plated
        if df.plated is None:
            if hint_plated is False:
                df = df._replace(plated=False)
            elif hint_plated is True or treat_unknown_as_plated:
                df = df._replace(plated=True)
        span_key = tuple(sorted(df.span)) if df.span else (stack[0], stack[1])
        df_idx = len(out_files)
        holes = []
        out_files.append((df, holes))
        for h in df.holes:
            # Explicit non-plated file hint overrides missing per-hole plating flag
            plated = bool(df.plated if h.plated is None else h.plated)
            h = h._replace(plated=plated)
            kind_tag = ('slot_pth' if plated else 'slot_npth') if h.is_slot else ('via' if plated else 'npth')
            if h.path:
                # Endpoint equality says nothing about the swept path: two
                # semicircles can have the same ends on opposite sides.
                path = tuple((round(x, 8), round(y, 8)) for x, y in h.path)
                kind_tag = (kind_tag, min(path, path[::-1]))
            bmap = buckets.setdefault((kind_tag, span_key), {})

            if h.is_slot:
                p0, p1 = _slot_endpoints(h)
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                bx, by = _bucket_coords(mx, my)
                matched = None
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for entry in bmap.get((bx + dx, by + dy), ()):
                            ep0, ep1, ed, e_df, e_hi = entry
                            d0 = math.hypot(p0[0] - ep0[0], p0[1] - ep0[1])
                            d1 = math.hypot(p1[0] - ep1[0], p1[1] - ep1[1])
                            d_max = max(d0, d1)
                            if d_max <= EXACT_DEDUP_MM:
                                matched = ('exact', entry)
                                break
                            if d_max <= NEAR_DEDUP_POS_MM and abs(h.diameter - ed) <= NEAR_DEDUP_DIA_MM:
                                matched = ('near', entry)
                                break
                        if matched is not None:
                            break
                    if matched is not None:
                        break
                if matched is not None:
                    kind_m, entry = matched
                    if h.diameter > entry[2]:
                        entry[2] = h.diameter
                        _, prev_holes = out_files[entry[3]]
                        prev_holes[entry[4]] = prev_holes[entry[4]]._replace(diameter=h.diameter)
                    if kind_m == 'exact':
                        exact_duplicates += 1
                    else:
                        near_duplicates += 1
                    continue
                bmap.setdefault((bx, by), []).append([p0, p1, h.diameter, df_idx, len(holes)])
                imported_slots += 1
                holes.append(h)
                continue

            bx, by = _bucket_coords(h.x, h.y)
            matched = None
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for entry in bmap.get((bx + dx, by + dy), ()):
                        ex, ey, ed, e_df, e_hi = entry
                        dist = math.hypot(h.x - ex, h.y - ey)
                        if dist <= EXACT_DEDUP_MM:
                            matched = ('exact', entry)
                            break
                        if dist <= NEAR_DEDUP_POS_MM and abs(h.diameter - ed) <= NEAR_DEDUP_DIA_MM:
                            matched = ('near', entry)
                            break
                    if matched is not None:
                        break
                if matched is not None:
                    break
            if matched is not None:
                kind_m, entry = matched
                if h.diameter > entry[2]:
                    entry[2] = h.diameter
                    _, prev_holes = out_files[entry[3]]
                    prev_holes[entry[4]] = prev_holes[entry[4]]._replace(diameter=h.diameter)
                if kind_m == 'exact':
                    exact_duplicates += 1
                else:
                    near_duplicates += 1
                continue
            bmap.setdefault((bx, by), []).append([h.x, h.y, h.diameter, df_idx, len(holes)])
            if plated:
                imported_vias += 1
            else:
                imported_npth += 1
            holes.append(h)

    out = [df._replace(holes=holes) for df, holes in out_files]
    parts_msg = [f'导入金属化过孔 {imported_vias} 个']
    if exact_duplicates:
        parts_msg.append(f'精确去重 {exact_duplicates} 个')
    if near_duplicates:
        parts_msg.append(f'微偏移去重(≤{NEAR_DEDUP_POS_MM:g} mm) {near_duplicates} 个')
    if imported_npth:
        parts_msg.append(f'非金属化安装孔 {imported_npth} 个')
    if imported_slots:
        parts_msg.append(f'槽孔 {imported_slots} 个（计入板内开槽）')
    notes.append('钻孔统计：' + '，'.join(parts_msg) + '。')
    return out

def attach_pins(pads,parts,origin,last):
    """Pair by layer and centre. Keep one flash per pin, preferring larger pads at tied centres."""
    from scipy.spatial import cKDTree
    points=[]
    for ref,obj in parts.items():
        for pin,x,y,net in obj.get('pins',[]):
            points.append((last if obj.get('bottom') else 1,x-origin[0],y-origin[1],ref,pin,net))
    points=list(dict.fromkeys(points))
    if not points:return pads,0
    tree=cKDTree([r[:3] for r in points])
    winners={}
    others=[]
    for pad in pads:
        hits=tree.query_ball_point(pad[:3],.025)
        if len(hits)!=1:
            others.append(pad)
            continue
        i=hits[0]
        l,x,y,ref,pin,net=points[i]
        if pad[5] and pad[5]!=ref:
            others.append(pad)
            continue
        key=(round(math.hypot(x-pad[1],y-pad[2]),5),-pad[3]*pad[4])
        if i not in winners or key<winners[i][0]:
            winners[i]=(key,pad[:5]+[ref,str(pin)+' '+str(net),pad[7]])
    return others+[v[1] for v in winners.values()],len(winners)


def extract_silkscreen(silk_dict, box, max_segments=12000):
    """Extract board-local vector segments [[x0, y0, x1, y1], ...] from top/bottom silkscreen Gerbers."""
    if not silk_dict or not box:
        return dict(top=[], bottom=[])
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    margin = 1.0
    out = dict(top=[], bottom=[])
    for side in ('top', 'bottom'):
        entry = silk_dict.get(side)
        if not entry or not entry.get('text'):
            continue
        try:
            lay = gerber.parse_layer(entry['text'], entry.get('name', f'silk_{side}'))
        except Exception:
            continue
        segs = []
        for kind, dark, a in lay.ops:
            if not dark:
                continue
            if kind == 'stroke':
                _ap, sx0, sy0, sx1, sy1 = a
                lx0, ly0, lx1, ly1 = sx0 - x0, sy0 - y0, sx1 - x0, sy1 - y0
                if (max(lx0, lx1) < -margin or min(lx0, lx1) > bw + margin or
                        max(ly0, ly1) < -margin or min(ly0, ly1) > bh + margin):
                    continue
                if math.hypot(lx1 - lx0, ly1 - ly0) < 1e-4:
                    continue
                segs.append([round(lx0, 3), round(ly0, 3), round(lx1, 3), round(ly1, 3)])
            elif kind == 'region' and len(a) >= 2:
                pts = a - [x0, y0]
                n_pts = len(pts)
                for idx in range(n_pts):
                    p0 = pts[idx]
                    p1 = pts[(idx + 1) % n_pts]
                    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 1e-4:
                        continue
                    segs.append([round(float(p0[0]), 3), round(float(p0[1]), 3),
                                 round(float(p1[0]), 3), round(float(p1[1]), 3)])
            elif kind == 'flash':
                ap, fx, fy = a
                lx, ly = fx - x0, fy - y0
                if lx < -margin or lx > bw + margin or ly < -margin or ly > bh + margin:
                    continue
                r = max(0.08, min(0.8, float(getattr(ap, 'radius', 0.15) or 0.15)))
                segs.append([round(lx - r, 3), round(ly, 3), round(lx + r, 3), round(ly, 3)])
                segs.append([round(lx, 3), round(ly - r, 3), round(lx, 3), round(ly + r, 3)])
        if len(segs) > max_segments:
            stride = max(1, len(segs) // max_segments)
            segs = segs[::stride][:max_segments]
        out[side] = segs
    return out


def _estimate_default_size(ref, label=''):
    txt = f'{ref} {label}'.upper()
    if re.search(r'\b(Q|M|MOS|FET|IGBT|TO-?252|TO-?263|D2PAK|DPAK|DFN|LFPAK|PDFN)', txt) or ref.upper().startswith('Q'):
        return 5.5, 4.5
    if re.search(r'\b(RS|SHUNT|2512|2010)', txt) or ref.upper().startswith('RS'):
        return 6.0, 3.2
    if ref.upper().startswith('U') or 'IC' in txt or 'QFN' in txt or 'SOIC' in txt:
        return 5.0, 5.0
    if ref.upper().startswith(('R', 'C', 'L', 'D')):
        return 2.4, 1.4
    return 3.5, 2.5


def build_components(parts_dict, flashes, box, n_layers):
    """Build unified component list with board-local bounding boxes for 2D highlight, search & one-click conversion."""
    x0, y0, x1, y1 = box
    bw, bh = max(1e-6, x1 - x0), max(1e-6, y1 - y0)
    top_l, bot_l = 1, max(1, int(n_layers))

    # Index copper pad flashes by explicit ref and by layer
    by_ref = {}
    by_layer = {top_l: [], bot_l: []}
    for f in flashes or []:
        fl_layer, fx, fy, fw, fh, fref, _fpin, _fkind = f
        if fl_layer in by_layer:
            by_layer[fl_layer].append(f)
        if fref:
            by_ref.setdefault(fref, []).append(f)

    def to_local(rx, ry):
        # Handle both Gerber datum (offset by x0, y0) and board-local CSV coordinates cleanly
        if x0 - 0.5 <= rx <= x1 + 0.5 and y0 - 0.5 <= ry <= y1 + 0.5:
            return rx - x0, ry - y0
        if -0.5 <= rx <= bw + 0.5 and -0.5 <= ry <= bh + 0.5:
            return rx, ry
        return rx - x0, ry - y0

    components = []
    seen_refs = set()

    for ref, obj in (parts_dict or {}).items():
        if 'x' not in obj or 'y' not in obj:
            continue
        lx, ly = to_local(float(obj['x']), float(obj['y']))
        if not (-1.0 <= lx <= bw + 1.0 and -1.0 <= ly <= bh + 1.0):
            continue
        lx = max(0.2, min(bw - 0.2, lx))
        ly = max(0.2, min(bh - 0.2, ly))
        layer = bot_l if obj.get('bottom') else top_l
        label = str(obj.get('label') or '').strip()
        poly_local = None
        if obj.get('poly'):
            poly_local = [[round(to_local(pt[0], pt[1])[0], 3), round(to_local(pt[0], pt[1])[1], 3)] for pt in obj['poly']]

        # Match copper pads: first by explicit ref attribute, else by proximity on same layer
        matched = [f for f in by_ref.get(ref, []) if f[0] == layer]
        has_tag = bool(matched)
        if not matched and ref not in by_ref:
            near = []
            for f in by_layer.get(layer, []):
                dist = math.hypot(f[1] - lx, f[2] - ly)
                pad_rad = 0.5 * math.hypot(f[3], f[4])
                if dist <= max(2.6, pad_rad + 1.0):
                    near.append((dist, f))
            near.sort(key=lambda t: t[0])
            matched = [f for _, f in near[:32] if not f[5]]
        elif matched:
            # Also catch unattached exposed thermal pads (e.g. QFN center EP) inside component pad bbox
            min_x = min(f[1] - f[3] / 2.0 for f in matched)
            max_x = max(f[1] + f[3] / 2.0 for f in matched)
            min_y = min(f[2] - f[4] / 2.0 for f in matched)
            max_y = max(f[2] + f[4] / 2.0 for f in matched)
            seen_ids = {id(f) for f in matched}
            for f in by_layer.get(layer, []):
                if f[5] or id(f) in seen_ids:
                    continue
                if f[3] * f[4] >= 1.5 and min_x <= f[1] <= max_x and min_y <= f[2] <= max_y:
                    matched.append(f)
                    seen_ids.add(id(f))

        # Sort pads descending by area so exposed thermal pads / drain tabs are never truncated
        matched.sort(key=lambda f: f[3] * f[4], reverse=True)

        if obj.get('w') and obj.get('h'):
            cw, ch = float(obj['w']), float(obj['h'])
        elif matched:
            min_x = min(f[1] - f[3] / 2.0 for f in matched)
            max_x = max(f[1] + f[3] / 2.0 for f in matched)
            min_y = min(f[2] - f[4] / 2.0 for f in matched)
            max_y = max(f[2] + f[4] / 2.0 for f in matched)
            cw = max(1.0, min(28.0, max_x - min_x))
            ch = max(1.0, min(28.0, max_y - min_y))
            # Snap center toward matched pad cluster if very close
            cx = 0.5 * (min_x + max_x)
            cy = 0.5 * (min_y + max_y)
            if math.hypot(cx - lx, cy - ly) <= 2.5:
                lx, ly = cx, cy
        else:
            cw, ch = _estimate_default_size(ref, label)

        components.append(dict(
            ref=ref,
            label=label,
            layer=layer,
            x=round(lx, 3),
            y=round(ly, 3),
            w=round(cw, 3),
            h=round(ch, 3),
            poly=poly_local,
            pad_count=len(matched),
            pads=[[round(float(v), 6) for v in f[1:5]] for f in matched[:256]],
            pad_labels=[str(f[6] or '') if f[5] else '位置候选' for f in matched[:256]],
            pad_match='ref' if has_tag else 'proximity',
            source=obj.get('source', 'pos'),
        ))
        seen_refs.add(ref)

    # Also include copper X2/X3 ref-tagged pad groups not listed in parts_dict
    for ref, grp in by_ref.items():
        if ref in seen_refs or not grp:
            continue
        grp_sorted = sorted(grp, key=lambda f: f[3] * f[4], reverse=True)
        layer = grp_sorted[0][0]
        grp_sorted = [f for f in grp_sorted if f[0] == layer]
        min_x = min(f[1] - f[3] / 2.0 for f in grp_sorted)
        max_x = max(f[1] + f[3] / 2.0 for f in grp_sorted)
        min_y = min(f[2] - f[4] / 2.0 for f in grp_sorted)
        max_y = max(f[2] + f[4] / 2.0 for f in grp_sorted)
        components.append(dict(
            ref=ref,
            label=f'{len(grp_sorted)} 焊盘',
            layer=layer,
            x=round(0.5 * (min_x + max_x), 3),
            y=round(0.5 * (min_y + max_y), 3),
            w=round(max(0.8, max_x - min_x), 3),
            h=round(max(0.8, max_y - min_y), 3),
            poly=None,
            pad_count=len(grp_sorted),
            pads=[[round(float(v), 6) for v in f[1:5]] for f in grp_sorted[:256]],
            pad_labels=[str(f[6] or '') for f in grp_sorted[:256]],
            source='x2',
        ))
        seen_refs.add(ref)

    # Fallback: if no BOM/POS/X3/X2 refs exist, detect multi-pad power-IC clusters first, then lone large pads
    if not components and flashes:
        consumed = set()
        ic_counts = {top_l: 0, bot_l: 0}
        seeds = sorted(
            [f for f in flashes if f[3] * f[4] >= 1.5 and max(f[3], f[4]) <= 20.0],
            key=lambda f: f[3] * f[4],
            reverse=True,
        )
        for seed in seeds:
            if id(seed) in consumed:
                continue
            s_layer, sx, sy = seed[0], seed[1], seed[2]
            cluster = [
                f for f in flashes
                if id(f) not in consumed and f[0] == s_layer and max(f[3], f[4]) <= 20.0
                and math.hypot(f[1] - sx, f[2] - sy) <= 4.5
            ]
            if len(cluster) >= 3:
                cluster.sort(key=lambda f: f[3] * f[4], reverse=True)
                for f in cluster:
                    consumed.add(id(f))
                ic_counts[s_layer] = ic_counts.get(s_layer, 0) + 1
                side_tag = 'T' if s_layer == top_l else 'B'
                min_x = min(f[1] - f[3] / 2.0 for f in cluster)
                max_x = max(f[1] + f[3] / 2.0 for f in cluster)
                min_y = min(f[2] - f[4] / 2.0 for f in cluster)
                max_y = max(f[2] + f[4] / 2.0 for f in cluster)
                components.append(dict(
                    ref=f'IC_{side_tag}{ic_counts[s_layer]}',
                    label=f'多焊盘芯片 · {len(cluster)} 焊盘',
                    layer=int(s_layer),
                    x=round(0.5 * (min_x + max_x), 3),
                    y=round(0.5 * (min_y + max_y), 3),
                    w=round(max(1.0, max_x - min_x), 3),
                    h=round(max(1.0, max_y - min_y), 3),
                    poly=None,
                    pad_count=len(cluster),
                    pads=[[round(float(v), 6) for v in f[1:5]] for f in cluster[:256]],
                    source='ic_cluster',
                ))

        ranked = sorted(
            [f for f in flashes if id(f) not in consumed and f[3] * f[4] >= 0.8],
            key=lambda f: f[3] * f[4],
            reverse=True,
        )[:60]
        for idx, f in enumerate(ranked, 1):
            side_tag = 'T' if f[0] == top_l else 'B'
            components.append(dict(
                ref=f'PAD_{side_tag}{idx}',
                label=f'焊盘 {f[3]:.1f}×{f[4]:.1f}mm',
                layer=int(f[0]),
                x=round(f[1], 3),
                y=round(f[2], 3),
                w=round(f[3], 3),
                h=round(f[4], 3),
                poly=None,
                pad_count=1,
                pads=[[round(f[1], 3), round(f[2], 3), round(f[3], 3), round(f[4], 3)]],
                source='pad',
            ))

    def sort_key(c):
        m = re.match(r'^([A-Za-z_]+)(\d+)', c['ref'])
        return (m.group(1), int(m.group(2)), c['ref']) if m else (c['ref'], 0, c['ref'])

    components.sort(key=sort_key)
    return components

