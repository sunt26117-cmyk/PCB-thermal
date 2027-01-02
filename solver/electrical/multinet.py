"""Independent DC terminal sets coupled through a single thermal state."""
import base64
from bisect import bisect_right
import numpy as np

from pcbthermal import memory
from .dc import Circuit
from .topology import encoded, number, require


def _prepare_networks(topo, cfg, *, signed=False, max_pixels=None):
    extra = cfg.get('additional_networks', [])
    require(isinstance(extra, list) and len(extra) <= 7, '最多支持 8 路独立网络')
    if extra and cfg.get('action') == 'ampacity':
        search = cfg.get('search')
        require(isinstance(search, dict) and search.get('fixed_ratio') is True,
                '多网络载流反推需明确按各路标称电流固定比例缩放')
        require(all(isinstance(r, dict) and type(r.get('current_A')) in (int, float)
                    for r in [cfg, *extra]), '多网络载流反推需明确各路标称电流')
    first = str(cfg.get('name') or '').strip() or '主网络'
    require(len(first) <= 64, '网络名称最多 64 字符')
    names = [first]
    configs = [cfg]
    for pos, row in enumerate(extra, 2):
        require(isinstance(row, dict), '附加网络格式无效')
        name = str(row.get('name') or '').strip() or f'网络 {pos}'
        require(name not in names and len(name) <= 64, '网络名请勿重复或超过 64 字符')
        names.append(name)
        amps = number(row.get('current_A', 0), -1e6 if signed else 1e-9, 1e6, name+' 入口电流')
        configs.append(dict(cfg, name=name, current_A=amps, ports=row.get('ports'),
                            current_profile=row.get('current_profile', []),
                            return_mode=row.get('return_mode', 'shared')))
    seen = {}
    required = pixels = 0
    for name, config in zip(names, configs):
        ports = config['ports']
        require(isinstance(ports, list) and 2 <= len(ports) <= 64, name+' 需要一个入口和至少一个出口')
        try:
            key, _ = topo.contact(ports[0])
            if key in seen:
                raise ValueError(f'与{seen[key]}属于同一连通网络，请合并端口以免重复计算')
            seen[key] = name
            mask, _, _ = topo.select(ports)
        except ValueError as exc:
            raise ValueError(f'{name} · {exc}') from exc
        wall_nodes = sum(len(c.xy)*mask.shape[0] for c in getattr(topo, 'slot_contacts', ())
                         if c.selected(mask))
        count = int(mask.sum())
        pixels += count
        if max_pixels is not None and pixels > max_pixels:
            raise MemoryError(f'电网络合计超过 {max_pixels} 个活跃像素')
        required += (count + wall_nodes) * 2400 + int(mask.size) * 24
        del mask
    ok, _ = memory.check_desktop_budget('pre_circuit', required)
    require(ok and required < memory.limit_bytes(), '电路网络组装超出桌面内存预算')
    return names, configs


def constant_members(topo, cfg, *, max_pixels):
    """Independently prescribed signed currents. Never scale by a reference rail."""
    names, configs = _prepare_networks(topo, cfg, signed=True, max_pixels=max_pixels)
    if len(names) == 1:
        return [(names[0], Circuit(topo, cfg))]
    group = NetworkGroup(topo, names, configs)
    return list(zip(names, group.members))


def build_circuit(topo, cfg):
    names, configs = _prepare_networks(topo, cfg)
    if len(names) == 1:
        if cfg.get('current_profile', []) != []:
            return ProfiledCircuit(topo, cfg)
        return Circuit(topo, cfg)
    return NetworkGroup(topo, names, configs)


def _schedule(data, cfg, names, raw):
    """Validate all networks against one clock before any thermal solve."""
    if all(p == [] for p in raw):
        return [], []
    require(data.get('runMode') == 'pulse' and cfg.get('action', 'coupled') in ('coupled', 'ampacity'),
            '独立电流曲线仅适用于单脉冲电热耦合或载流反推')
    heat = float(data['heat'])
    changes, profiles = set(), []
    for name, points in zip(names, raw):
        require(isinstance(points, list) and len(points) <= 17, name+' 电流曲线最多 17 段')
        times, factors = [], []
        for point in points:
            require(isinstance(point, dict) and type(point.get('time_s')) in (int, float)
                    and type(point.get('scale')) in (int, float), name+' 电流曲线格式无效')
            t = point['time_s']
            require((t > times[-1] if times else t == 0) and t < heat,
                    name+' 电流曲线需从 0 s 递增且早于加热结束')
            times.append(t)
            factors.append(number(point['scale'], 0., 1., name+' 电流倍率'))
        require(not factors or any(factors), name+' 电流曲线不能始终关断')
        changes.update(times[1:])
        profiles.append((times or [0.], factors or [1.]))
    switches = sorted(changes)
    require(len(changes) <= 16, '各路电流切换时刻合计最多 16 个')
    edges = [0., *switches, heat]
    require(all(b-a >= max(1e-9, heat*1e-12) for a, b in zip(edges, edges[1:])),
            '电流曲线切换时刻过密')
    return switches, profiles


class ProfiledCircuit(Circuit):
    """Keep a single network's native geometry, reports and ampacity search."""

    def configure_pulse(self, data):
        self.profile_times, (self.profile,) = _schedule(
            data, self.cfg, [self.cfg.get('name') or '网络 1'], [self.cfg['current_profile']])
        self.set_profile_time(0.)

    def set_profile_time(self, t):
        times, factors = self.profile
        self.factor_at_time = factors[bisect_right(times, t)-1]

    def load(self, current, theta, ambient):
        return super().load(current*self.factor_at_time, theta, ambient)

    def drop_mv(self, current):
        # Circuit.probe_drop calls load() and drop_mv() with the same nominal I.
        return super().drop_mv(current*self.factor_at_time)

    def report(self, current, temperatures, maps, thermal_ctx=None):
        amps = current*self.factor_at_time
        out = super().report(amps, temperatures, maps, thermal_ctx=thermal_ctx)
        out.update(current_A=amps, rated_A=current, current_profile=self.cfg['current_profile'])
        return out


class NetworkGroup:
    def __init__(self, topo, names, configs):
        self.cfg = configs[0]
        self.topology = topo
        self.names = names
        self.rated_currents = [float(c['current_A']) for c in configs]
        self.profile_times = []
        self.profiles = []
        self.segment_currents = self.rated_currents
        self.members = []
        self.topology_warnings = []
        self.barrels = []
        self.size = 0
        self.net_tier = 'passive'
        self.mask = np.zeros_like(topo.labels, dtype=bool)
        for name, config in zip(names, configs):
            try:
                c = Circuit(topo, config)
            except ValueError as exc:
                raise ValueError(f'{name} · {exc}') from exc
            require(not np.any(c.mask & self.mask), '网络铜区重叠')
            self.mask |= c.mask
            self.members.append(c)
            self.size += c.size
            require(self.size <= 600000, '多网络总电节点数超出限制')
            self.barrels.extend(c.barrels)
            self.topology_warnings.extend(c.topology_warnings)
            if c.net_tier == 'power':
                self.net_tier = 'power'
        require(len(set(i for i, _, _ in self.barrels)) == len(self.barrels), '网络共用过孔，请检查连通性')
        self.budget_bytes = sum(c.budget_bytes for c in self.members) + self.mask.nbytes

    def configure_pulse(self, data):
        raw = [c.cfg.get('current_profile', []) for c in self.members]
        self.profile_times, self.profiles = _schedule(data, self.cfg, self.names, raw)
        self.set_profile_time(0.)

    def set_profile_time(self, t):
        # Held constant throughout retries, accepted substeps and event probes.
        if self.profiles:
            self.segment_currents = [rated * factors[bisect_right(times, t)-1]
                                     for rated, (times, factors) in zip(self.rated_currents, self.profiles)]

    def _currents(self, current):
        scale = current / self.rated_currents[0]
        return [scale*amps for amps in self.segment_currents]

    def map_to_heat(self, net):
        for c in self.members:
            c.map_to_heat(net)

    def load(self, current, theta, ambient):
        total, watts = None, 0.
        for c, amps in zip(self.members, self._currents(current)):
            q, power = c.load(amps, theta, ambient)
            if total is None:
                total = q
            else:
                total += q
            watts += power
        require(abs(total.sum()-watts) <= max(1e-12, watts*1e-9), '多网焦耳热映射不守恒')
        return total, watts

    def drop_mv(self, current):
        return max(c.drop_mv(a) for c, a in zip(self.members, self._currents(current)))

    def probe_drop(self, current, state, ambient):
        return max(c.probe_drop(a, state, ambient) for c, a in zip(self.members, self._currents(current)))

    def report(self, current, temperatures, maps, thermal_ctx=None):
        networks, vias, slots = [], [], []
        if maps:
            # Each sparse field is packed in the C-order of its own mask.
            union_ids = np.flatnonzero(self.mask)
            fields = {}
        for name, c, amps in zip(self.names, self.members, self._currents(current)):
            result = c.report(amps, temperatures, maps, thermal_ctx=thermal_ctx)
            drop = max(abs(p['drop_mV']) for p in result['ports'])
            result.update(name=name, current_A=amps, max_drop_mV=drop)
            if self.profiles:
                result.update(rated_A=c.cfg['current_A'], current_profile=c.cfg.get('current_profile', []))
            if thermal_ctx is not None:
                result['sample_s'] = thermal_ctx['sample_s']
            for row in result.pop('vias'):
                vias.append(dict(row, network_name=name))
            for row in result.pop('plated_slots', ()):
                slots.append(dict(row, network_name=name))
            result.pop('via_top10')
            if maps:
                indices = np.searchsorted(union_ids, np.flatnonzero(c.mask))
                for field, payload in result.pop('fields').items():
                    if field not in fields:
                        fields[field] = np.empty(len(union_ids), dtype='<f4')
                    fields[field][indices] = np.frombuffer(base64.b64decode(payload), dtype='<f4')
                result.pop('network')
            networks.append(result)
        vias.sort(key=lambda row: -row['peak_A'])
        out = dict(networks=networks, vias=vias, via_top10=vias[:10],
                   max_drop_mV=max(r['max_drop_mV'] for r in networks),
                   kcl_error_A=max(r['kcl_error_A'] for r in networks),
                   topology_warnings=self.topology_warnings)
        if slots:
            out['plated_slots'] = slots
        for key in ('copper_W', 'power_error_W', 'nodes', 'branches', 'projected_W'):
            if key in networks[0]:
                out[key] = sum(r[key] for r in networks)
        if maps:
            out['network'] = self.topology.describe(self.mask, sorted(i for i, _, _ in self.barrels))
            out['fields'] = {k: encoded(v, '<f4') for k, v in fields.items()}
        return out
