"""Offline view of the actual PCB2_6 quadtree before any thermal stepping.

  python -B scripts/pcb2-mesh-report.py --board BOARD.zip --output NEW_PRIVATE_DIR
  python -B scripts/pcb2-mesh-report.py --self-test [--output NEW_PRIVATE_DIR]

Use --balanced-focus for post-balance merging or --protect-high-loss for
cold high-loss coverage. Use --source-edge-detail to check the copper edge
splits around sources instead of --balanced-focus.
Both generated files contain board geometry. Keep them outside the repository.
"""
import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'solver'))

import engine
from adaptive import load_focus
from benchmark_bldc_pulse import mesh_fingerprint
from electrical.coupling import probe_solver
from electrical.dc import Circuit
from pcbthermal.viawell import rim_sampling
from verify_pcb2_focus import _owner, check_high_loss_cover
from verify_pcb2_large import conditions, payload, require


def capture(data):
    """Observe the same 1 A mesh seed and cold load used by the production probe."""
    snap = {}
    prepare, solve = engine.prepare, Circuit.solve

    def prepared(*args, **kwargs):
        ctx = prepare(*args, **kwargs)
        snap['ctx'] = ctx
        return ctx

    def solved(circuit, current, temperatures):
        result = solve(circuit, current, temperatures)
        if current in (1., data['electrical']['current_A']):
            require('circuit' not in snap or snap['circuit'] is circuit, 'Expected one selected network')
            snap['circuit'] = circuit
            snap[current] = result['heat'][:circuit.foil_count]/circuit.side**2
        return result

    with patch.object(engine, 'prepare', prepared), patch.object(Circuit, 'solve', solved):
        probe = probe_solver(data)
    probe.pop('overlay', None)
    require(probe['mesh'] == 'quadtree' and 1. in snap and probe['current_A'] in snap,
            'Cold quadtree and both production electrical solves are required')
    return probe, snap


def touched(mesh, rt, pixels):
    """Leaves with positive XY overlap with one or more marked copper pixels."""
    lo = (mesh.origin*mesh.pitch*1000.-[0., rt.y_origin])/rt.pitch
    hi = lo+mesh.size[:, None]*mesh.pitch*1000./rt.pitch
    x, y = np.clip(np.floor(lo+1.e-8).astype(int), 0, (rt.nx, rt.ny)).T
    u, v = np.clip(np.ceil(hi-1.e-8).astype(int), 0, (rt.nx, rt.ny)).T
    integral = np.pad(pixels, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return integral[v, u]+integral[y, x] > integral[y, u]+integral[v, x]


def via_neighbourhood(mesh, vias, reach):
    centers = mesh.centers*1000.
    tree = cKDTree(centers)
    half = mesh.size[:, None]*mesh.pitch*500.
    extra = np.linalg.norm(half.max(axis=0))
    touched = np.zeros(len(centers), bool)
    for x, y, diameter in vias:
        radius = diameter/2+reach
        ids = np.asarray(tree.query_ball_point([x, y], radius+extra), dtype=int)
        dist = np.maximum(0., abs(centers[ids]-[x, y])-half[ids])
        touched[ids[np.sum(dist**2, axis=1) <= radius**2+1.e-12]] = True
    return touched


def encode(data):
    return base64.b64encode(np.ascontiguousarray(data, dtype='u1')).decode('ascii')


def inspect_mesh(data, probe, snap, *, synthetic=False):
    ctx, circuit = snap['ctx'], snap['circuit']
    net = ctx['net']
    mesh, board = net.mesh, net.problem.board
    rt = mesh.raster_topology
    require(rt is circuit.topology.raster_topology and rt.foil.shape == circuit.mask.shape,
            'Expected one registered thermal and DC mask')
    size = mesh.size.astype(int)
    require(np.allclose(mesh.pitch[0], mesh.pitch[1], rtol=1.e-10, atol=0)
            and not np.any(mesh.origin % size[:, None]) and size.max() < 64,
            'Expected the aligned square benchmark lattice')
    pitch = float(mesh.pitch[0]*1000.)
    base = float(mesh.base_size*pitch)
    steps, counts = np.unique(size, return_counts=True)
    levels = [dict(side_mm=float(s*pitch), leaves=int(n), area_mm2=float(mesh.area[size == s].sum()*1.e6))
              for s, n in zip(steps, counts)]
    a, b = mesh.faces[:, :2].T
    ratio_bad = np.maximum(size[a], size[b]) > 2*np.minimum(size[a], size[b])

    def stats(mask):
        sides = size[mask]
        if not len(sides):
            return dict(leaves=0)
        return dict(leaves=len(sides), min_mm=float(sides.min()*pitch), max_mm=float(sides.max()*pitch),
                    at_or_below_base_pct=float(100*np.mean(sides <= mesh.base_size)),
                    counts=[int((sides == s).sum()) for s in steps])

    network = circuit.mask.any(axis=0)
    high = np.zeros_like(network)
    load_focus._hot_fraction(circuit, snap[1.], high)
    density = np.zeros(rt.foil.shape)
    density[circuit.mask] = snap[probe['current_A']][circuit.pixel_node]
    total = density.sum(axis=0)
    require(high.any() and np.isfinite(total).all() and total.max() > 0., 'No cold copper losses')
    threshold = float(np.quantile(total[total > 0], .9))
    row, col = np.unravel_index(total.argmax(), total.shape)
    peak = dict(x_mm=float(rt.x[col]), y_mm=float(rt.y[row]), layer=int(density[:, row, col].argmax()+1),
                sum_W_mm2=float(total[row, col]))
    # The electrical mesh may span several copper pixels per node. Check the
    # repeated density against the actual loss assigned to the foil nodes.
    foil_watts = float(total.sum()*rt.pitch**2)
    require(np.isclose(foil_watts, snap[probe['current_A']] @ circuit.side**2, atol=1.e-12, rtol=1.e-10)
            and foil_watts <= probe['cold_loss_W']+1.e-10, 'Power map mismatch')
    vias = [[float(v.x*1000), float(v.y*1000), float(v.diameter*1000)] for v in net.problem.vias]
    reach = max(2*base, rt.pitch*rim_sampling(rt.pitch*.001)[1])
    via_mask = via_neighbourhood(mesh, vias, reach)
    rims = np.zeros(len(size), bool)
    for (ids, _, _), *_ in net.links.via_records.values():
        rims[ids] = True
    require(len(net.links.via_records) == len(vias), 'Missing thermal via records')
    deposits = np.zeros(len(size), bool)
    sources = []
    for j, (name, layer, x, y, w, h, watts) in enumerate(data['sources']):
        weights = ctx['Q_unit_board'][:, j]
        require(abs(weights.sum()-1) <= 1.e-10 and weights.min() >= 0., 'Unnormalized heater')
        support = (weights.reshape(-1, len(size)) > 0).any(0)
        deposits |= support
        port = ctx['info']['ports'][j]
        sources.append(dict(name=name, layer=layer, x_mm=x, y_mm=y, w_mm=w, h_mm=h, watts=watts,
                            copper_only=port['copperOnly'], coverage=stats(support)))
    areas = dict(network=stats(touched(mesh, rt, network)), high=stats(touched(mesh, rt, high)),
                 sources=stats(deposits), vias=stats(via_mask), via_contacts=stats(rims))
    loss = probe.get('protect_high_loss')
    if data['electrical']['adaptive_mesh'].get('protect_high_loss'):
        require(isinstance(loss, dict) and isinstance(loss.get('active'), bool),
                'Missing high-loss protection telemetry')
    unresolved = rt.unresolved_mask
    flags = dict(violations_2_to_1=int(ratio_bad.sum()), residual_islands=int(mesh.residual_multi_island),
                 omitted_faces=0 if mesh.omitted_faces is None else len(mesh.omitted_faces),
                 unresolved_pixels_by_layer=unresolved.sum(axis=(1, 2)).tolist(),
                 selected_unresolved_pixels=int((unresolved & circuit.mask).sum()),
                 cut_pixels_by_layer=rt.cut_pixels.sum(axis=(1, 2)).tolist(),
                 topology_events=dict(Counter(e['kind'] for e in rt.conflicts)),
                 electrical_warnings=list(circuit.topology_warnings),
                 notes=list(ctx['info'].get('notes', ())), budget_fallback=probe.get('budget_fallback'))
    result = dict(synthetic=synthetic, thermal_solve=False, conditions=conditions(data),
                  mesh_sha256=mesh_fingerprint(net), width_mm=rt.width, height_mm=rt.height,
                  leaves=len(size), levels=levels, base_mm=base, nodes=probe['nodes'], faces=len(a),
                  load_focus=probe['load_focus'], checks=flags, regions=areas, sources=sources,
                  via_count=len(vias), via_margin_mm=reach, selected_vias=len(circuit.selected),
                  network_pixels=int(network.sum()), high_pixels=int(high.sum()), peak=peak,
                  cold_loss_W=probe['cold_loss_W'], foil_loss_W=foil_watts, p90_W_mm2=threshold,
                  coverage_basis='Leaf counts in ascending size order. Regions overlap. Source weights > 0. '
                                 'XY pixel overlap for net and top decile of positive 1 A summed foil loss density.')
    if loss is not None:
        result['protect_high_loss'] = loss
        if loss['active']:
            coverage = result['high_loss_cover'] = check_high_loss_cover(mesh, high)
            require(all(loss[k] == v for k, v in coverage.items()) and areas['high']['max_mm'] <= base+1.e-12,
                    'High-loss coverage disagrees with the actual mesh')
    if data['electrical']['adaptive_mesh'].get('source_edge_detail'):
        detail = probe.get('source_edge_detail')
        require(isinstance(detail, dict) and isinstance(detail.get('active'), bool),
                'Missing source-edge telemetry')
        if detail['active'] and detail.get('method') == 'overlap':
            require(mesh.extra_level == 2 and mesh.source_edge_mask is None
                    and np.allclose(mesh.pitch*1000., detail['pitch_mm'], rtol=1.e-12, atol=0.)
                    and 0 < detail['mixed_cells'] <= detail['selected_cells'],
                    'Source-edge telemetry does not match the actual leaf lattice')
        result['source_edge_detail'] = detail
    owner = _owner(mesh)
    valid = owner >= 0
    tile = np.zeros(mesh.shape, dtype='u1')
    tile[valid] = (size+64*deposits+128*rims)[owner[valid]]
    code = (rt.foil.astype('u1')+2*circuit.mask+4*(high & circuit.mask)+8*unresolved+16*rt.cut_pixels)
    outline = [(np.asarray(r)*1000).tolist() for r in board.rings()]
    view = dict(shape=list(mesh.shape), pitch=pitch, tile=encode(tile), outline=outline,
                layers=len(code), width=rt.nx, height=rt.ny, raster=rt.pitch, y0=rt.y_origin,
                art=encode(code), vias=vias, ports=data['electrical']['ports'])
    return result, view


def tiny_board():
    from verify_v24_accuracy import payload as sample
    d = sample('full', 'smart', None, tiny=True)
    d.update(runMode='pulse', cell=1., rasterMM=.1, copperOnly=True, fields=True)
    d['electrical'].update(pixel_mm=.1, cell_mm=.2, current_A=8., auto_time_step=True,
                           adaptive_mesh=dict(solver='cg', max_level=2, max_extra_level=2, load_focus=True))
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--board', type=Path)
    mode.add_argument('--self-test', action='store_true')
    detail = p.add_mutually_exclusive_group()
    detail.add_argument('--balanced-focus', action='store_true')
    detail.add_argument('--source-edge-detail', action='store_true')
    p.add_argument('--protect-high-loss', action='store_true')
    p.add_argument('--output', type=Path, help='New private directory outside this checkout')
    args = p.parse_args()
    if args.board and not args.output:
        p.error('--board requires --output')
    if args.output:
        dest = args.output.resolve()
        if dest == ROOT or ROOT in dest.parents or dest.exists():
            p.error('Choose a new private directory outside the repository')
    d = tiny_board() if args.self_test else payload(args.board, balanced_focus=args.balanced_focus,
                                                    source_edge_detail=args.source_edge_detail,
                                                    protect_high_loss=args.protect_high_loss)
    if args.self_test and args.source_edge_detail:
        d['electrical']['adaptive_mesh']['source_edge_detail'] = True
    if args.self_test and args.balanced_focus:
        d['electrical']['adaptive_mesh']['balanced_focus'] = True
    if args.self_test and args.protect_high_loss:
        d['electrical']['adaptive_mesh']['protect_high_loss'] = True
    probe, snap = capture(d)
    report, view = inspect_mesh(d, probe, snap, synthetic=args.self_test)
    report['board_sha256'] = None if args.self_test else sha256(args.board.read_bytes()).hexdigest()
    if args.self_test:
        report['conditions'].update(assumed_load='generated strip', power_net='示例网络',
                                    pad_mm=d['sources'][0][4:6], contact_mm=None)
        assert sum(x['leaves'] for x in report['levels']) == report['leaves']
        assert report['checks']['violations_2_to_1'] == 0 and report['regions']['high']['leaves']
        assert report['via_count'] == 2 and len(report['sources']) == 6
        if args.protect_high_loss:
            assert report['protect_high_loss']['active'] and report['high_loss_cover']['protected_cells'] > 0
    summary = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    inline = json.dumps([report, view], ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    page = HTML.replace('__MESH_DATA__', inline.replace('<', r'\u003c'))
    if args.output:
        dest.mkdir(mode=0o700)
        for name, text in [('mesh.json', summary), ('index.html', page)]:
            with (dest/name).open('x', encoding='utf-8') as f:
                f.write(text)
    print('Synthetic check' if args.self_test else 'Cold quadtree', report['leaves'], 'leaves,',
          report['checks']['violations_2_to_1'], '2:1 violations, focus', report['load_focus'])


HTML = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>智能网格检查 · 离线报告</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#162f42;font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1400px;margin:auto;padding:23px 30px}header,.row,.tools,nav,.meter{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.row{justify-content:space-between}h1,h2,p{margin:0}h1{font-size:24px}h2{font-size:15px}small,.muted{font-size:12px;color:#567084}
.badge{background:#dceeea;color:#086457;padding:4px 10px;border-radius:6px;font-size:12px;font-weight:bold}
.layout{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:16px;align-items:start;margin:16px 0}
article,aside,details{background:white;border:1px solid #d9e2e9;border-radius:14px;overflow:hidden;box-shadow:0 2px 4px #1b435405}
aside{padding:17px 20px}button{border:1px solid #d1dce5;background:white;color:inherit;border-radius:7px;padding:5px 10px;font:inherit;font-size:13px;cursor:pointer}
button:hover{background:#eff7f7;border-color:#67aba6}button[aria-pressed=true]{background:#115f63;color:white;border-color:#115f63}
nav,.tools{gap:6px}nav{padding:12px 14px}.push{margin-left:auto}.tools{padding:11px 13px;gap:6px 12px}label{cursor:pointer;font-size:13px;display:flex;align-items:center;gap:4px}
input{margin:0;accent-color:#146668}.swatch{border-radius:3px;width:10px;height:10px;background:var(--c);box-shadow:inset 0 0 0 1px #15475920}
.viewport{position:relative;background:#0b1926}canvas{display:block;width:100%;height:clamp(465px,65vh,790px);touch-action:none;cursor:grab}canvas:active{cursor:grabbing}
#info{background:#11283a;color:#bfdae4;font:12px/1.5 monospace;padding:8px 14px;min-height:34px}
.help{padding:0 13px 13px}.value{font-size:26px;font-weight:650;line-height:1.3}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:15px}
hr{border:0;border-top:1px solid #e3ebef;margin:14px 0}.meter{font-size:12px;margin:6px 0}.meter>span:first-child{width:70px}.meter>span:last-child{width:67px;text-align:right}
.track{flex:1;overflow:hidden;background:#edf3f6;border-radius:4px}.bar{height:8px;background:#238782;border-radius:4px}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{text-align:right;padding:4px 0;border-bottom:1px solid #edf1f3}th{color:#5b7385;font-weight:500}td:first-child,th:first-child{text-align:left}
td button{padding:1px 8px;color:#126a70;background:#f5fafb}p{margin-top:6px}.focus{padding:10px 12px;background:#f0f6fa;border-radius:8px;margin-top:12px}
details{padding:14px 18px;margin:10px 0}summary{cursor:pointer;font-weight:600}details p{font-size:13px;overflow-wrap:anywhere}li{margin:3px 0}strong{color:#0a6467}.warn{color:#a85a12}
@media(max-width:860px){main{padding:12px}.layout{grid-template-columns:1fr}.push{margin-left:0}canvas{height:60vh}aside{padding:16px}button{padding:6px 9px}}
</style>
<main><header><div><div class="row" style="justify-content:flex-start"><h1>智能网格检查</h1><span class="badge" id="tag">冷态预检</span></div>
<p id="meta" class="muted"></p></div><div class="muted">离线私有报告　·　尺寸单位 mm</div></header>
<div class="layout"><article>
<nav><div id="layers" class="tools" style="padding:0"></div>
<button class="push" id="hot">定位铜耗峰值</button><button id="out" title="缩小">−</button><button id="plus" title="放大">＋</button><button id="fit">整板</button></nav>
<div class="viewport"><canvas id="board" aria-label="实际叶元及铜层图，可拖动缩放"></canvas></div>
<div id="info"></div><div class="tools" id="legend"></div>
<div class="muted help">滚轮缩放，拖动平移。点选表中器件可定位。整板视图以深浅显示密度，放大后可见单元边线。</div>
</article>
<aside><div class="grid"><div><small>平面叶元</small><div class="value" id="count"></div></div>
<div><small>相邻面 2∶1 违规</small><div class="value" id="bad"></div></div></div>
<div class="row"><h2>各级叶元</h2><small id="nodes"></small></div><div id="hist"></div><hr>
<h2>关键区域覆盖</h2><table><thead><tr><th>区域</th><th>叶元数</th><th>边长范围</th><th id="fine"></th></tr></thead><tbody id="regions"></tbody></table>
<p class="muted" id="definition"></p><div class="focus"><div id="loss"></div><p class="muted" id="warning"></p></div></aside></div>
<details open><summary>检查范围与分辨率</summary><p id="quality"></p><p id="focus"></p><p id="protection"></p><p id="sourceEdge"></p><p id="model"></p>
<p id="method"></p><p id="hash" class="muted"></p></details>
<details><summary>导入和网格提示</summary><ul id="notes"></ul></details>
</main>
<script id="data" type="application/json">__MESH_DATA__</script>
<script>
"use strict";
const $=id=>document.getElementById(id),[R,V]=JSON.parse($("data").textContent),C=R.conditions,K=R.checks;
const text=(id,s)=>$(id).textContent=s, add=(parent,tag,s)=>{const e=document.createElement(tag);if(s!=null)e.textContent=s;parent.append(e);return e};
const fmt=n=>n.toLocaleString("zh-CN"), mm=x=>Number(x.toFixed(5)), BW=R.width_mm,BH=R.height_mm;
text("tag",R.synthetic?"生成小板 · 自测":"冷态预检");
text("meta",BW+" × "+BH+" mm　·　"+V.layers+" 层铜　·　"+C.power_net+"　"+V.ports.map(p=>p.name).join(" → ")+"　·　"+C.current_A+" A　·　"+R.sources.length+" × "+C.per_mos_W+" W");
text("nodes","热节点 "+fmt(R.nodes));text("count",fmt(R.leaves));text("bad",fmt(K.violations_2_to_1));
if(K.violations_2_to_1)$("bad").className+=" warn";
for(const level of R.levels){let r=add($("hist"),"div");r.className="meter";add(r,"span",mm(level.side_mm)+" mm");
let t=add(r,"div");t.className="track";let b=add(t,"div");b.className="bar";b.style.width=100*level.leaves/R.leaves+"%";add(r,"span",fmt(level.leaves));r.title=level.area_mm2.toFixed(2)+" mm²"}
text("fine","≤ "+mm(R.base_mm));
function region(label,s,action){
 const row=add($("regions"),"tr"),cell=add(row,"td");
 if(action)add(cell,"button",label).onclick=action;else cell.textContent=label;
 add(row,"td",fmt(s.leaves));add(row,"td",!s.leaves?"—":s.min_mm===s.max_mm?mm(s.min_mm):mm(s.min_mm)+"–"+mm(s.max_mm));
 add(row,"td",!s.leaves?"—":s.at_or_below_base_pct.toFixed(1)+"%");
 if(s.leaves)row.title=s.counts.map((n,i)=>mm(R.levels[i].side_mm)+" mm · "+fmt(n)).join("\n");
}
for(const [key,label] of Object.entries({network:"选中网络",high:"高铜耗",vias:"过孔邻域",via_contacts:"孔壁连接",sources:"全部热源"}))region(label,R.regions[key]);
for(const s of R.sources)region(s.name,s.coverage,()=>{show("src");locate(s,Math.max(s.w_mm,s.h_mm)*3)});
text("definition","末列为边长不超过基础格 "+mm(R.base_mm)+" mm 的叶元占比。区域可重叠，悬停每行查看各级数量。");
text("loss","冷态总铜耗 "+(1000*R.cold_loss_W).toFixed(2)+" mW");
const unresolved=K.unresolved_pixels_by_layer.reduce((a,b)=>a+b,0);
text("warning","未解析像素 "+fmt(unresolved)+" 个，选中网络内 "+fmt(K.selected_unresolved_pixels)+" 个。残余多铜岛单元 "+fmt(K.residual_islands)+" 个。");
if(unresolved||K.residual_islands)$("warning").className="warn";
text("quality","共检查 "+fmt(R.faces)+" 个实际连接面，另有 "+fmt(K.omitted_faces)+" 个省略面。各层未解析像素按层序为 "+K.unresolved_pixels_by_layer.join(" / ")+"，切断像素为 "+K.cut_pixels_by_layer.join(" / ")+"。");
text("focus","工况分区"+(R.load_focus?.active?"已启用":"未启用")+ "。"+(R.load_focus?.reason||"")+(K.budget_fallback?"　预算回退 "+K.budget_fallback:""));
const protection=R.protect_high_loss;
const detail=R.source_edge_detail;
if(!detail)$("sourceEdge").hidden=true;
else if(!detail.active)text("sourceEdge","热源铜边细化未启用。"+(detail.reason||""));
else{
 const method=detail.method==="overlap"?"按交叠面积查出 "+fmt(detail.mixed_cells)+" 个混合基础格。":"铜边细化采用对齐的 4 × 4 原图像素。";
 text("sourceEdge",method+"热源附近共提升 "+fmt(detail.promoted_cells)+" 个基础格的目标等级，最小步长 "+mm(detail.step_mm??detail.native_mm)+" mm。");
}
text("protection",protection?.active?"高铜耗保护已启用。"+fmt(protection.power_pixels)+" 个高铜耗像素覆盖 "+fmt(protection.base_cells)+" 个基础格，外扩 "+protection.halo+" 圈后共保护 "+fmt(protection.protected_cells)+" 个基础格。":"高铜耗保护未启用。"+(protection?.reason||""));
text("model","以下为基准假设。环境 "+C.ambient_C+" °C，铜厚 "+C.cu_um.join(" / ")+" µm，铜图像素 "+mm(V.raster)+" mm。仅做冷态电气和网格检查，未求解温度或脉冲，不代表实测负载、温升或额定电流。");
text("method","选中网络覆盖端口相连的全部导体，含弱流分支。高铜耗按 1 A 网格种子的各层铜箔损耗密度之和取正值前 10%（含并列）。当前冷态 P90 约 "+(R.p90_W_mm2*1000).toPrecision(4)+" mW/mm²，峰值 "+(R.peak.sum_W_mm2*1000).toPrecision(4)+" mW/mm²。统计取像素与叶元的正面积交叠。热源按实际非零注热单元计，过孔邻域按孔缘外扩 "+mm(R.via_margin_mm)+" mm 计，共 "+R.via_count+" 孔，选中 "+R.selected_vias+" 孔。");
text("hash","网格 SHA-256　"+R.mesh_sha256);
for(const note of new Set([...K.electrical_warnings,...K.notes]))add($("notes"),"li",note);
const canvas=$("board"),ctx=canvas.getContext("2d"),mask=document.createElement("canvas");
mask.width=V.width;mask.height=V.height;
const decode=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const tile=decode(V.tile),art=decode(V.art),[ny,nx]=V.shape,pitch=V.pitch;
let z=1,X=BW/2,Y=BH/2,W,H,dpr,layer=0,frame=0,drag=null;
const config={cu:["铜层","#a36642"],net:["通流网络","#17877e"],high:["高铜耗","#ffb744"],src:["热源","#fa7387"],
              via:["过孔","#a4dff6"],mesh:["网格","#7795ce"],alert:["待核查","#dc87ff"]};
const toggles={},enabled=k=>toggles[k].checked;
for(const [id,[name,color]] of Object.entries(config)){
 let l=add($("legend"),"label"),b=add(l,"input");b.type="checkbox";b.checked=true;toggles[id]=b;
 b.onchange=refresh;let sw=add(l,"i");sw.className="swatch";sw.style.setProperty("--c",color);l.append(name);
}
function show(k){toggles[k].checked=true}
for(let i=0;i<V.layers;i++)add($("layers"),"button","L"+(i+1)+(i===0?" 顶":i===V.layers-1?" 底":"")).onclick=()=>{layer=i;refresh()};
function refresh(){
 [...$("layers").children].forEach((b,i)=>b.setAttribute("aria-pressed",String(i===layer)));
 const g=mask.getContext("2d"),a=g.createImageData(V.width,V.height),N=V.width*V.height;
 const colors=Array.from({length:32},(_,q)=>{
   const id=(enabled("alert")&&q&24)?"alert":(enabled("high")&&q&4)?"high":(enabled("net")&&q&2)?"net":(enabled("cu")&&q&1)?"cu":null;
   return id?parseInt(config[id][1].slice(1),16):0x203547;
 });
 for(let i=0;i<N;i++){
   const v=colors[art[i+layer*N]];a.data[4*i]=v>>16;a.data[4*i+1]=(v>>8)&255;a.data[4*i+2]=v&255;a.data[4*i+3]=255;
 }
 g.putImageData(a,0,0);queue();
}
const edge=new Path2D();
if(!V.outline.length)edge.rect(0,0,BW,BH);
for(const ring of V.outline){ring.forEach(([x,y],i)=>i?edge.lineTo(x,y):edge.moveTo(x,y));edge.closePath()}
const scale=()=>z*Math.min((W-40)/BW,(H-44)/BH);
const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x));
function queue(){if(!frame)frame=requestAnimationFrame(draw)}
function resize(){W=canvas.clientWidth;H=canvas.clientHeight;dpr=Math.min(devicePixelRatio||1,2);
 canvas.width=Math.round(W*dpr);canvas.height=Math.round(H*dpr);queue()}
function draw(){
 frame=0;const s=scale(),left=W/2-X*s,top=H/2+Y*s;
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);ctx.save();ctx.translate(left,top);ctx.scale(s,-s);
 ctx.save();ctx.clip(edge,"evenodd");ctx.imageSmoothingEnabled=false;
 ctx.drawImage(mask,0,V.y0,V.width*V.raster,V.height*V.raster);
 const i0=Math.max(0,Math.floor(-left/s/pitch)),i1=Math.min(nx,Math.ceil((W-left)/s/pitch));
 const j0=Math.max(0,Math.floor((top-H)/s/pitch)),j1=Math.min(ny,Math.ceil(top/s/pitch));
 const grid=enabled("mesh"),source=enabled("src")&&layer===0,via=enabled("via"),colors={};
 for(const l of R.levels)colors[Math.round(l.side_mm/pitch)]="rgba(156,198,255,"+(.04+.18*Math.sqrt(R.levels[0].side_mm/l.side_mm))+")";
 ctx.lineWidth=.75/s;ctx.strokeStyle="#091524b3";
 // Each aligned square is painted once, including partially visible edge cells.
 for(let j=j0;j<j1;j++)for(let i=i0;i<i1;){
   const key=tile[j*nx+i],n=key&63;if(!n){i++;continue}
   const x=i-i%n,y=j-j%n;i=x+n;
   if(j!==Math.max(y,j0))continue;
   const w=n*pitch,px=x*pitch,py=y*pitch;
   if(source&&(key&64)){ctx.fillStyle="#ff587488";ctx.fillRect(px,py,w,w)}
   else if(grid&&w*s<3.5){ctx.fillStyle=colors[n];ctx.fillRect(px,py,w,w)}
   if(grid&&w*s>=3.5)ctx.strokeRect(px,py,w,w);
 }
 if(via)for(const [x,y,d] of V.vias){
   ctx.beginPath();ctx.arc(x,y,Math.max(d/2,1.3/s),0,2*Math.PI);ctx.fillStyle="#081928";ctx.fill();
   ctx.strokeStyle=config.via[1];ctx.lineWidth=1/s;ctx.stroke();
 }
 ctx.restore();ctx.strokeStyle="#86aabc";ctx.lineWidth=1/s;ctx.stroke(edge);
 function box(item,color,dashed){
   const {x_mm:x,y_mm:y,w_mm:w,h_mm:h}=item;ctx.lineWidth=1.8/s;ctx.strokeStyle=color;
   if(dashed)ctx.setLineDash([4/s,3/s]);ctx.strokeRect(x-w/2,y-h/2,w,h);ctx.setLineDash([]);
 }
 if(source)for(const item of R.sources)box(item,config.src[1],false);
 if(enabled("net"))for(const p of V.ports)if(p.layer===layer+1)box(p,"#8ffff7",true);
 if(enabled("high")&&R.peak.layer===layer+1){
   const x=R.peak.x_mm,y=R.peak.y_mm,r=8/s;
   ctx.strokeStyle="#fff4a6";ctx.lineWidth=2/s;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.stroke();
 }
 ctx.restore();
 function label(item,color,below){
   const x=left+item.x_mm*s,y=top-item.y_mm*s+(below?1:-1)*(item.h_mm*s/2+10);
   ctx.font="600 12px sans-serif";ctx.textAlign="center";const w=ctx.measureText(item.name).width+9;
   ctx.fillStyle="#081623db";ctx.fillRect(x-w/2,y-8,w,16);ctx.fillStyle=color;ctx.fillText(item.name,x,y+4)
 }
 if(source)for(const item of R.sources)label(item,"#ffc4ca",false);
 if(enabled("net"))for(const p of V.ports)if(p.layer===layer+1)label(p,"#a7fff3",true);
 const span=[.001,.002,.005,.01,.02,.05,.1,.2,.5,1,2,5,10,20,50,100].filter(n=>n*s<=90).pop()||.001;
 ctx.textAlign="left";ctx.fillStyle="#0a1a2ae3";ctx.fillRect(10,H-44,110,36);ctx.fillStyle="#e2edf4";ctx.font="12px sans-serif";
 ctx.fillText(span+" mm",19,H-26);ctx.fillRect(19,H-20,span*s,2);
 if(!drag)text("info","L"+(layer+1)+"　"+z.toFixed(1)+"×　｜　左下角为原点　X 向右，Y 向上　｜　移动指针查看叶元");
}
function locate(item,span){
 layer=item.layer-1;X=item.x_mm;Y=item.y_mm;z=clamp(Math.max(BW,BH)/span,1,60);refresh();
}
function zoom(f,x=W/2,y=H/2){
 const before=scale();z=clamp(z*f,1,60);X=clamp(X+(x-W/2)*(1/before-1/scale()),0,BW);Y=clamp(Y-(y-H/2)*(1/before-1/scale()),0,BH);
 if(z===1){X=BW/2;Y=BH/2}queue();
}
$("hot").onclick=()=>{show("high");locate(R.peak,Math.min(7,Math.max(BW,BH)/3))};
$("fit").onclick=()=>zoom(0);$("out").onclick=()=>zoom(.66);$("plus").onclick=()=>zoom(1.5);
canvas.onwheel=e=>{e.preventDefault();zoom(Math.exp(-.0015*e.deltaY),e.offsetX,e.offsetY)};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,X,Y]};
canvas.onlostpointercapture=()=>{drag=null;queue()};
canvas.onpointermove=e=>{
 const s=scale();if(drag){X=clamp(drag[2]-(e.clientX-drag[0])/s,0,BW);Y=clamp(drag[3]+(e.clientY-drag[1])/s,0,BH);queue();return}
 const x=X+(e.offsetX-W/2)/s,y=Y-(e.offsetY-H/2)/s;
 if(x<0||y<0||x>=BW||y>=BH){text("info","板框外");return}
 const key=tile[Math.floor(y/pitch)*nx+Math.floor(x/pitch)],n=key&63;
 text("info","L"+(layer+1)+"　X "+x.toFixed(3)+"　Y "+y.toFixed(3)+" mm　｜　"+(n?"叶元 "+mm(n*pitch)+" mm":"板外")+
      (layer===0&&(key&64)?"　注热单元":"")+(key&128?"　孔壁连接":""));
};
resize();refresh();new ResizeObserver(resize).observe(canvas);
</script></html>"""

if __name__ == '__main__':
    main()
