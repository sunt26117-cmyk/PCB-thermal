"""Local archive, placement and pad helpers. No extraction to disk."""
import csv, io, re, zipfile, math
from pcbthermal import gerber, copper
from pcbthermal.gerber.components import parse_components, is_component_layer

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
            n=i.filename.replace('\\','/').split('/')[-1]
            if n in data:raise ValueError('压缩包有重名文件，请只放一块板 '+n)
            buf=z.read(i)
            if b'\0' in buf:continue
            try:data[n]=buf.decode('utf-8-sig')
            except UnicodeDecodeError:data[n]=buf.decode('gb18030','replace')
    kinds=gerber.detect_set([(n,t[:16000]) for n,t in data.items()])
    cu=gerber.order_copper_layers([(n,f) for n,f in kinds.items() if f.kind=='copper'])
    if len(cu)<2 or cu[0][1].side!='top' or cu[-1][1].side!='bottom' or len(set((f.side,f.index if f.side=='inner' else None) for n,f in cu))!=len(cu):
        raise ValueError('无法唯一确定顶、底或内层。请解压后手动选层。识别到 '+', '.join(n for n,f in cu))
    def item(n):return dict(name=n,text=data[n])
    def one(k):
        names=[n for n,f in kinds.items() if f.kind==k and f.plated is not False]
        if len(names)>1:raise ValueError('存在多个 '+k+' 文件，请手动选取：'+'、'.join(names))
        return item(names[0]) if names else None
    edge=one('outline')
    notes=['层序按属性或文件名推断，请核对。铜厚初始值 35 µm，请按叠层修改。']
    dns=[n for n,f in kinds.items() if f.kind=='drill' and f.plated is not False]
    drill=item(dns[0]) if dns else None
    if len(dns)>1:
        if any(kinds[n].plated is not True for n in dns):
            raise ValueError('多份钻孔含属性不明文件，需手动选择金属化通孔')
        drill['extra']=[item(n) for n in dns[1:]]
        notes.append('合并金属化孔，按中心与孔径排重 · '+'、'.join(dns))
    npth=[n for n,f in kinds.items() if f.kind=='drill' and f.plated is False]
    if npth:notes.append('非金属化孔未建模 · '+'、'.join(npth))
    if not edge:notes.append('未识别板框，先补选板框再核对坐标。')
    if not drill:notes.append('未识别金属化钻孔。')
    pth=bool(drill and kinds[drill['name']].plated is True)
    if drill and not pth:notes.append('孔属性不明，确认全部为金属化通孔后再勾选 PTH。')
    items=[item(n) for n in data if n.lower().endswith(('.csv','.pos','.tsv','.txt')) and kinds[n].kind!='drill']
    partslist=parts(items)
    for n,t in data.items():
        if n.lower()=='flyingprobetesting.json':
            fp=flying(t)
            for key,val in fp.items():partslist.setdefault(key,{}).update(val)
            notes.append(f'飞针文件读取 {len(fp)} 个器件，{sum(len(v["pins"]) for v in fp.values())} 个引脚。')
        if is_component_layer(t):
            for c in parse_components(t,n):
                if c.origin:
                    obj=partslist.setdefault(c.ref,{})
                    if 'pins' not in obj:obj.update(x=c.origin[0],y=c.origin[1],bottom=c.side=='bottom')
                    obj.setdefault('label',c.value+' '+c.footprint)
    used=set(dns)|{n for n,f in cu}|{a['name'] for a in (edge,drill) if a}
    notes.append('其余文件（不作铜层或通孔） '+'、'.join(n for n in data if n not in used))
    return dict(files=[item(n) for n,f in cu],edge=edge,drill=drill,pth=pth,parts=partslist,report=notes)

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

def combined_drills(first,confirm,layers,notes):
    files=[first]+first.get('extra',[])
    stack=copper.copper_numbering(layers)
    seen={}
    duplicates=0
    out=[]
    for f in files:
        df=gerber.read_drill(f['text'])
        if not copper.span_is_whole_board(df.span,stack):
            raise ValueError('不支持盲埋孔 '+f.get('name',''))
        if df.plated is None and confirm:df=df._replace(plated=True)
        holes=[]
        for h in df.holes:
            plated=df.plated if h.plated is None else h.plated
            if plated and not h.is_slot:
                key=round(h.x,5),round(h.y,5)
                if key in seen:
                    if abs(seen[key]-h.diameter)>1e-5:
                        raise ValueError(f'同心金属化孔孔径冲突 {key} mm，请核对钻孔文件')
                    duplicates+=1
                    continue
                seen[key]=h.diameter
            holes.append(h)
        out.append(df._replace(holes=holes))
    if duplicates:notes.append(f'已排除 {duplicates} 条重复金属化圆孔记录')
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
