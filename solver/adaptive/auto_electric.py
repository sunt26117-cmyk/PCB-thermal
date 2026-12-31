"""Carry a solved Circuit into a board-local, load-graded hybrid patch.

Coordinates are board-local mm throughout. Preserve the global DC selection
even when the artwork has no net attributes. An isolated sheet and projected
global losses are mutually exclusive ways of driving a patch.
"""
from bisect import bisect_right

import numpy as np
import shapely as s

from electrical.hybrid import _select_island
from electrical.topology import rectangle, require
from pcbthermal import memory
from .projection import _squares


# heater_power and the grading halos operate on individual regions. Limit
# their number independently of electrical raster size and contact count.
_MAX_REGIONS = 384


def _node_watts(member, amps, sample_A, row, ctx):
    """Recover Circuit._solve_dc's endpoint loads at frozen report resistances.

    The last unit solution includes the local barrel feedback. The displayed
    float32 copper map omits wall nodes, and the separate via report contains
    axial losses only. Using either would lose half of each foil/rim loss.
    """
    v, r = member._last_voltage, member._last_resistance
    if v is None or r is None:
        temp = member.mapping.T @ ctx['state'][:member.mapping.shape[0]] + ctx['ambient']
        watts = member.solve(amps, temp)['heat']
    else:
        watts = np.zeros(member.size)
        for start in range(0, len(r), 65536):
            part = slice(start, start+65536)
            dv = (v[member.a[part]]-v[member.b[part]])*amps
            half = .5*dv**2/r[part]
            np.add.at(watts, member.u[part], half)
            np.add.at(watts, member.v[part], half)
    require(np.isfinite(watts).all() and np.all(watts >= 0) and
            np.isclose(watts.sum()*(sample_A/amps)**2, row['copper_W'], rtol=1.e-8, atol=1.e-12),
            '局部铜耗与已求解的电网采样不符')
    return watts


def _wall_loads(member, watts, net):
    """Keep each via/slot's own XY support and its condensed layer split.

    The projected wall columns already include the thermal via model. Their
    layer sums remain available even after compacting the global thermal mesh.
    """
    n = member.foil_count
    if n == member.size:
        return
    require(net is not None and member.mapping is not None, '缺少孔壁到全板热网格的映射')
    layers = member.topology.layers
    # The regular and adaptive boards can also carry dielectric nodes after
    # the copper planes. Use the exact stride from Circuit.map_to_heat.
    stride = len(net.mesh.size) if hasattr(net, 'mesh') else net.nx*net.ny
    pitch = member.topology.pitch
    centers = [(v.x*1000, v.y*1000) for _, v, _ in member.barrels]
    radius = [v.diameter*500 + pitch/2 for _, v, _ in member.barrels]
    for wall in member.slot_walls:
        centers.extend(wall.contacts.xy*1000)
        radius.extend([pitch]*wall.ids.shape[1])
    xy = np.asarray(centers)
    radius = np.asarray(radius)[:, None]
    for k in range(layers):
        cols = member.mapping[k*stride:(k+1)*stride, n:]
        share = np.asarray(cols.sum(axis=0)).ravel()*watts[n:]
        via = share[:member.slot_start-n].reshape(-1, layers).sum(axis=1)
        power = np.concatenate([via, *(share[w.ids-n].sum(axis=0) for w in member.slot_walls)])
        pos = power > 0
        if pos.any():
            yield k, xy[pos], radius[pos], power[pos]


def _regions(case, k, low, high, watts, limit, wall):
    """Bin already clipped watts per layer, within their occupied extent.

    Group by centroid, then bound each group's actual footprints. A thin
    trace thus stays narrow even if the bin is wider. heater_power distributes
    each total over its covered FEM area, excluding all drilled openings.
    """
    if len(watts) > limit:
        a = low.min(axis=0)
        span = high.max(axis=0)-a
        nx = int(np.clip(round(np.sqrt(limit*span[0]/span[1])), 1, limit))
        counts = np.array([nx, limit//nx])
        i, j = np.clip(((.5*(low+high)-a)*counts/span).astype(int), 0, counts-1).T
        group = i + j*nx
        power = np.bincount(group, weights=watts)
        lo = np.full((len(power), 2), np.inf)
        hi = np.full((len(power), 2), -np.inf)
        np.minimum.at(lo, group, low)
        np.maximum.at(hi, group, high)
        pos = power > 0
        low, high, watts = lo[pos], hi[pos], power[pos]
    regions = s.box(*low.T, *high.T)
    if not wall:
        # Constrain heating to real foil where resolved. A cut through a
        # partially filled raster pixel can miss that exact contour.
        foil = case.copper[k]
        s.prepare(foil)
        edges = np.flatnonzero(~s.covers(foil, regions))
        metal = s.intersection(regions[edges], foil)
        resolved = s.area(metal) > 1.e-12
        regions[edges[resolved]] = metal[resolved]
    return [(int(k), region, float(w)) for region, w in zip(regions, watts)]


class _Network:
    def __init__(self, member, row, ctx):
        cfg = member.cfg
        profile = cfg.get('current_profile') or [dict(time_s=0., scale=1.)]
        self.times = [p['time_s'] for p in profile]
        factors = np.array([p['scale'] for p in profile])
        self.current_A = float(cfg['current_A'])*float(factors.max())
        self.factors = factors/factors.max()
        self.sample_A = float(row.get('current_A', cfg['current_A']))
        watts = _node_watts(member, self.current_A, self.sample_A, row, ctx)
        self.total = float(watts.sum())
        self.layer, self.low, self.high = _squares(member)
        self.power = watts[:member.foil_count]
        self.walls = list(_wall_loads(member, watts, ctx.get('net')))
        mapped = self.power.sum() + sum(q.sum() for _, _, _, q in self.walls)
        require(np.isclose(mapped, self.total, atol=1.e-12, rtol=1.e-10), '孔壁与板铜焦耳热映射未守恒')

    def candidates(self):
        density = self.power/(self.high-self.low).prod(axis=1)
        i = int(density.argmax())
        yield density[i], .5*(self.low[i]+self.high[i])
        for _, xy, r, q in self.walls:
            density = q/(2*r[:, 0])**2
            i = int(density.argmax())
            yield density[i], xy[i]

    def clip(self, bounds):
        """Weight cut foil cells by overlap. Windows cannot cut through a drill."""
        a, b = np.reshape(bounds, (2, 2))
        # Do not manufacture a microscopic heater where a top-aligned raster
        # edge coincides with the window to floating-point precision.
        keep = ((self.low < b-1.e-11) & (self.high > a+1.e-11)).all(axis=1) & (self.power > 0)
        lo, hi = self.low[keep], self.high[keep]
        low, high = np.maximum(lo, a), np.minimum(hi, b)
        watts = self.power[keep]*((high-low)/(hi-lo)).prod(axis=1)
        layers = self.layer[keep]
        for k in np.unique(layers):
            mask = layers == k
            yield k, low[mask], high[mask], watts[mask], False
        for k, xy, radius, power in self.walls:
            keep = ((xy >= a) & (xy <= b)).all(axis=1)
            if keep.any():
                lo, hi = xy[keep]-radius[keep], xy[keep]+radius[keep]
                yield k, np.maximum(lo, a), np.minimum(hi, b), power[keep], True


class ElectricLoad:
    """One read of the accepted electrical state, reusable across window trials.

    current_A is the peak drive for grading. scale(t, network) replays each
    validated piecewise-constant current relative to that network's peak.
    """
    def __init__(self, project, circuit, thermal_ctx, electrical):
        self.circuit = circuit
        self.sample_s = thermal_ctx.get('sample_s')
        self.heat = float(project['heat']) if project['runMode'] == 'pulse' else None
        members = getattr(circuit, 'members', [circuit])
        rows = electrical.get('networks', [electrical])
        require(len(rows) == len(members), '电网数量与求解报告不符')
        estimate = memory.process_rss_bytes() + circuit.size*256 + 8*2**20
        require(memory.check_desktop_budget('hybrid_electric_load', estimate)[0], '局部铜耗投影超出内存预算')
        self.networks = [_Network(c, row, thermal_ctx) for c, row in zip(members, rows)]
        self.current_A = self.networks[0].current_A
        self.peak_A = max(n.current_A for n in self.networks)
        self.switches = sorted({t for net in self.networks for t in net.times[1:]})
        ranked = sorted((pair for n in self.networks for pair in n.candidates()),
                        key=lambda pair: -pair[0])
        self.candidates = list(dict.fromkeys(tuple(map(float, xy)) for w, xy in ranked if w > 0))
        self.required_bounds = None
        self.reason = self._contacts()

    def scale(self, time_s, network=0):
        if time_s is None or self.heat is None:
            return 1.
        if time_s < 0. or time_s >= self.heat:
            return 0.
        net = self.networks[network]
        return float(net.factors[bisect_right(net.times, time_s)-1])

    def _contacts(self):
        c = self.circuit
        ports = c.cfg['ports']
        if len(self.networks) != 1:
            return '多网络电流需保留各路全板分布'
        if len(ports) != 2:
            return '多端口分流需保留全板电流分配'
        if any('via_index' in p for p in ports):
            return '过孔端口需保留孔壁电流'
        if c.topology_conflicts:
            return '所选电网仍有未解析的铜面连通冲突'
        if c.barrels or c.slot_walls or ports[0]['layer'] != ports[1]['layer']:
            return '选中网络含过孔、槽壁或跨层电流路径'
        topo = c.topology
        self.pads = []
        for port in ports:
            k, x, y, w, h = rectangle(port, topo.layers, topo.width, topo.height)
            self.pads.append(s.box(x-w/2, y-h/2, x+w/2, y+h/2))
        self.layer = k
        bounds = s.total_bounds(self.pads)
        self.required_bounds = (max(0., float(bounds[0])), max(0., float(bounds[1])),
                                min(topo.width, float(bounds[2])), min(topo.height, float(bounds[3])))
        return ''

    def _sheet(self, case, local_W):
        a, b = np.reshape(case.bounds, (2, 2))
        lo, hi = np.reshape(self.required_bounds, (2, 2))
        if (lo < a-1.e-8).any() or (hi > b+1.e-8).any():
            return '电极未完整落入窗口'
        # A pair of local pads alone does not guarantee an isolated sheet.
        # Reject significant parallel return paths beyond the insulating cut.
        if local_W < .99*self.networks[0].total:
            return '窗外铜耗超过该网的 1%，局部绝缘切边会改变电流路径'
        try:
            foil = _select_island(case.copper[self.layer], self.pads)
        except ValueError:
            return '两端口在窗口内未唯一命中同一连续铜面'
        c = self.circuit
        case.layer, case.foil = self.layer, foil
        case.source, case.sink = self.pads
        case.electric_options = dict(rho=c.rho*.001, alpha=c.alpha, reference_C=c.reference)
        return ''

    def apply(self, case, force_project=False):
        """Install either a true sheet or conservative projected source groups."""
        previous = getattr(case, '_auto_projection', None)
        if previous is not None:
            del case.sources[previous]
            case._auto_projection = None
        case.foil = case.source = case.sink = None
        case.electric_options = {}
        chunks = [list(n.clip(case.bounds)) for n in self.networks]
        local = sum(float(q.sum()) for pieces in chunks for _, _, _, q, _ in pieces)
        reason = self.reason or ('局部电网格未采用，沿用全板电流分布' if force_project
                                 else self._sheet(case, local))
        if reason and self.heat is not None:
            reason += '。按加热末端温度固定电阻，各路投影铜耗随电流平方变化'
        first = len(case.sources)
        samples = [n.sample_A for n in self.networks]
        info = dict(mode='projected' if reason else 'sheet', reason=reason,
                    current_A=0. if reason else self.current_A,
                    sample_A=samples[0] if len(samples) == 1 else samples, sample_s=self.sample_s,
                    global_W=sum(n.total for n in self.networks), projected_W=0., via_W=0.,
                    first_source=first, source_count=0, groups=[])
        if not reason:
            return info
        limit = max(1, _MAX_REGIONS//max(1, sum(map(len, chunks))))
        sources = []
        for index, pieces in enumerate(chunks):
            net = self.networks[index]
            begin = len(sources)
            for k, lo, hi, q, wall in pieces:
                sources.extend(_regions(case, k, lo, hi, q, limit, wall))
                if wall:
                    info['via_W'] += float(q.sum())
            watts = sum(w for _, _, w in sources[begin:])
            info['groups'].append(dict(network=index, current_A=net.current_A, sample_A=net.sample_A,
                                       first_source=first+begin, source_count=len(sources)-begin,
                                       projected_W=watts))
        total = sum(w for _, _, w in sources)
        require(np.isclose(total, local, rtol=1.e-10, atol=1.e-12), '窗口铜耗空间投影未守恒')
        info.update(projected_W=total, source_count=len(sources))
        case.sources.extend(sources)
        if not first and sources:
            case.layer = max(sources, key=lambda row: row[2])[0]
        case._auto_projection = slice(first, len(case.sources))
        return info
