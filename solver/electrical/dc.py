"""Finite-volume DC network. Distances in mm, areas in mm², resistances in ohms."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg, LinearOperator

from pcbthermal import fvm, memory
from .topology import encoded, number, require


def tile(mask, protected, max_side):
    """Merge only complete copper squares. Refine edges, contacts and holes."""
    nodes = np.full(mask.shape, -1, np.int32)
    free = mask & ~protected
    count = 0
    side = 1 << (max_side.bit_length()-1)
    while side > 1:
        ny = mask.shape[1] // side
        nx = mask.shape[2] // side
        if ny and nx:
            part = free[:, :ny*side, :nx*side]
            full = part.reshape(len(mask), ny, side, nx, side).all(axis=(2,4))
            k, y, x = np.nonzero(full)
            ids = np.arange(count, count+len(x), dtype=np.int32)
            for dy in range(side):
                for dx in range(side):
                    nodes[k, y*side+dy, x*side+dx] = ids
            count += len(x)
            part &= nodes[:, :ny*side, :nx*side] < 0
        side //= 2
    single = mask & (nodes < 0)
    nodes[single] = np.arange(count, count+int(single.sum()), dtype=np.int32)
    return nodes


def terminal_groups(cfg, nodes, contacts, size):
    ports = cfg['ports']
    require(2 <= len(ports) <= 64, '需要一个入口和至少一个出口')
    mode = cfg.get('return_mode', 'shared')
    require(mode in ('shared', 'split'), '出口模式应为 shared 或 split')
    shares = None
    if mode == 'split':
        shares = [number(row['share'], 1e-12, 1, '出口份额') for row in ports[1:]]
        require(abs(sum(shares)-1.) < 1e-10, '所有出口电流份额之和应为 1')
    ties = np.arange(size)
    owners = np.full(size, -1, np.int32)
    terminal_ids = []
    for i, contact in enumerate(contacts):
        ids = np.unique(nodes[contact])
        require(np.all(owners[ids] == -1), '端口接触区域重叠')
        owners[ids] = i
        rep = terminal_ids[1] if i > 1 and mode == 'shared' else ids[0]
        terminal_ids.append(rep)
        ties[ids] = rep
    _, groups = np.unique(ties, return_inverse=True)
    terminals = groups[terminal_ids]
    injection = np.zeros(groups.max()+1)
    injection[terminals[0]] = 1.
    injection[terminals[1:]] = -np.asarray(shares) if shares else -1.
    return groups, terminals, injection, owners


class Circuit:
    def __init__(self, topology, cfg):
        self.topology = topology
        self.cfg = cfg
        self.rho = 1000 * number(cfg.get('rho_ohm_m', 1.724e-8), 1e-10, 1e-5, '铜电阻率')
        self.alpha = number(cfg.get('alpha_per_K', .00393), 0, .02, '电阻温度系数')
        self.reference = number(cfg.get('reference_C', 20), -100, 300, '电阻率参考温度')
        board = topology.problem.board
        pitch = topology.pitch
        mask, contacts, selected = topology.select(cfg['ports'])
        tier, conflicts, warnings = topology.check_net_conflicts(
            mask, contacts, cfg,
            action=cfg.get('action', 'dc'),
            current_A=cfg.get('current_A', 0.0),
            sources=cfg.get('_sources', ()),
        )
        self.net_tier = tier
        self.topology_conflicts = conflicts
        self.topology_warnings = warnings
        self.mask, self.selected = mask, selected
        protected = np.zeros_like(mask)
        for c in contacts:
            protected[c] = True
        for i in selected:
            protected[topology.via_contacts[i]] = True
        slots = [c for c in getattr(topology, 'slot_contacts', ()) if c.selected(mask)]
        for c in slots:
            protected[c.pixels] = True
        if topology.blocked_x.any():
            bx = topology.blocked_x
            protected[:, :, :-1] |= bx
            protected[:, :, 1:] |= bx
        if topology.blocked_y.any():
            by = topology.blocked_y
            protected[:, :-1, :] |= by
            protected[:, 1:, :] |= by
        cell = number(cfg.get('cell_mm', max(.2, pitch)), pitch, 2, '电单元尺寸')
        nodes = tile(mask, protected, min(16, int(cell/pitch + 1e-9)))
        self.pixel_node = nodes[mask]
        area = np.bincount(self.pixel_node)
        n = self.foil_count = len(area)
        self.side = np.sqrt(area) * pitch
        self.slot_start = n + len(selected)*board.layers
        self.size = self.slot_start + sum(len(c.xy)*board.layers for c in slots)
        self.budget_bytes = self.size*2400 + mask.size*24
        require(self.size <= 600000 and self.size * 2400 + mask.size*24 < memory.limit_bytes(),
                '电网络超出内存预算，请调整电网格或缩小选中网络')
        self.groups, self.terminals, self.injection, self.owners = terminal_groups(
            cfg, nodes, contacts, self.size)
        self.free = np.arange(len(self.injection)) != self.terminals[1]
        self.thickness = np.array(board.copper_thickness)*1000
        # Each shared face contributes width × foil thickness / centre distance.
        edges = []
        for axis in (2, 1):
            a, b = (nodes[:, :, :-1], nodes[:, :, 1:]) if axis == 2 else (nodes[:, :-1], nodes[:, 1:])
            blocked = topology.blocked_x if axis == 2 else topology.blocked_y
            k, y, x = np.nonzero((a >= 0) & (b >= 0) & (a != b) & ~blocked)
            left, right = a[k,y,x], b[k,y,x]
            edges.append((left, right, (self.side[left]+self.side[right])*.5,
                          pitch*self.thickness[k]))
        self.face_counts = [len(edge[0]) for edge in edges]
        heights = np.asarray(board.gap_thicknesses()) * 1000 + .5*(self.thickness[:-1]+self.thickness[1:])
        self.barrels = []
        vertical = []
        for m, i in enumerate(selected):
            v = topology.problem.vias[i]
            pixels = topology.via_contacts[i]
            ids = n + m*board.layers + np.arange(board.layers)
            k = pixels[0]
            require(np.all(nodes[pixels] >= 0), '过孔接触跨越多个未合并的电气网络')
            edges.append((nodes[pixels], ids[k], np.full(len(k), pitch*.5),
                          pitch*self.thickness[k]))
            cross_section = v.copper_area(board.via_plating)*1e6
            vertical.append((ids[:-1], ids[1:], heights, np.full(len(heights), cross_section)))
            self.barrels.append((i, v, ids))
        # Keep circular PTH axial branches last for the barrel feedback and
        # history reducers. Slot wall unknowns follow circular PTH unknowns.
        self.slot_walls = []
        if slots:
            from .slots import append_walls
            self.slot_walls = append_walls(slots, board, nodes, self.slot_start, edges,
                                           pitch, self.thickness, heights)
        self.first_barrel = sum(len(e[0]) for e in edges)
        self.u, self.v, length, self.area = (np.concatenate(a) for a in zip(*(edges + vertical)))
        self.a, self.b = self.groups[self.u], self.groups[self.v]
        self.r0 = length / self.area * self.rho
        self.dofs = len(self.injection)
        self._factor = None
        self._last_voltage = None
        self._last_resistance = None
        self._fixed = None
        self.mapping = None
        self.wall = None

    def map_to_heat(self, net):
        """Area-weighted pixel scatter, with its transpose used for temperature sampling."""
        self._fixed = None
        self.wall = None
        self._map_board(net)
        if self.barrels:
            from .barrel import BarrelModel
            self.wall = BarrelModel(self, net)

    def _map_board(self, net):
        if hasattr(net, 'mesh'):
            from adaptive.projection import mapping
            self.mapping = mapping(self, net)
            return
        ny, nx = net.ny, net.nx
        t = self.topology
        k, y, x = np.nonzero(self.mask)
        cells = ((k*ny+np.clip((t.y[y]*ny/t.height).astype(int), 0, ny-1))*nx
                 + np.clip((t.x[x]*nx/t.width).astype(int), 0, nx-1))
        counts = np.bincount(self.pixel_node)
        weights = 1./counts[self.pixel_node]
        extra = []
        for _, via, ids in self.barrels:
            j = min(nx-1, int(via.x/net.dx))
            i = min(ny-1, int(via.y/net.dy))
            extra.extend((layer*ny+i)*nx+j for layer in range(len(ids)))
        cells = np.concatenate((cells, np.asarray(extra, dtype=int)))
        active_flat = net.active.ravel()
        bad = np.flatnonzero(~active_flat[cells % (nx*ny)])
        if bad.size:
            for idx_b in bad:
                layer_b, rem = divmod(int(cells[idx_b]), nx*ny)
                row_b, col_b = divmod(rem, nx)
                r0, r1 = max(0, row_b - 1), min(ny, row_b + 2)
                c0, c1 = max(0, col_b - 1), min(nx, col_b + 2)
                nr, nc = np.nonzero(net.active[r0:r1, c0:c1])
                require(nr.size > 0, '电热映射命中板框外的热单元，请细化热网格')
                nr, nc = nr + r0, nc + c0
                best = int(np.argmin((nr - row_b)**2 + (nc - col_b)**2))
                cells[idx_b] = (layer_b * ny + int(nr[best])) * nx + int(nc[best])
        columns = np.concatenate((self.pixel_node, np.arange(self.foil_count, self.slot_start)))
        weights = np.concatenate((weights, np.ones(len(extra))))
        if self.slot_walls:
            from .slots import projection
            pieces = [(cells, columns, weights), *projection(self.slot_walls, net)]
            cells, columns, weights = (np.concatenate(arrays) for arrays in zip(*pieces))
        self.mapping = sp.csr_matrix((weights, (cells, columns)), shape=(net.K.shape[0], self.size))
        require(np.allclose(self.mapping.sum(axis=0), 1, atol=1e-10, rtol=0), '电热投影未归一化')

    def unit_voltage(self, resistance):
        # Fix one return potential. For multiple prescribed returns the others
        # are floating equipotential electrodes with specified total current.
        if self._last_resistance is not None and np.array_equal(resistance, self._last_resistance):
            return self._last_voltage
        if self._factor is not None and getattr(self, 'refactor_on_resistance_change', False):
            # The P3 feedback route does not use the previous numerical
            # factor even as a preconditioner when branch values change.
            fvm._close_factor(self._factor)
            self._factor = None
        g = 1./resistance
        a, b = self.a, self.b
        matrix = sp.coo_matrix((np.concatenate((g,g,-g,-g)),
                                (np.concatenate((a,b,a,b)), np.concatenate((a,b,b,a)))),
                               shape=(self.dofs, self.dofs)).tocsr()
        matrix = matrix[self.free][:, self.free]
        rhs = self.injection[self.free]
        x = None
        if self._factor is not None:
            pre = LinearOperator(matrix.shape, matvec=self._factor.solve, dtype=float)
            approx, code = cg(matrix, rhs, x0=self._last_voltage[self.free], M=pre, rtol=1e-10, maxiter=12)
            if not code and np.linalg.norm(matrix @ approx - rhs, np.inf) <= 1e-9:
                x = approx
        if x is None:
            self._factor = None
            self._factor = fvm.lu_factor(matrix)
            x = self._factor.solve(rhs)
        voltage = np.zeros(self.dofs)
        voltage[self.free] = x
        self._last_voltage = voltage
        self._last_resistance = resistance
        return voltage

    def solve(self, current, temperatures):
        temp = np.broadcast_to(np.asarray(temperatures, dtype=float), (self.size,))
        if self.wall is None or not self.alpha or not current:
            return self._solve_dc(current, temp)
        # No thermal DOFs for massless barrels. Close their local electrical
        # feedback at fixed board temperature, including in rollback probes.
        trial = temp.copy()
        via = slice(self.foil_count, self.slot_start)
        correction = np.zeros_like(self.wall.gap)
        for _ in range(20):
            sol = self._solve_dc(current, trial, correction)
            rise, updated = self.wall.feedback(self, sol)
            wall = temp[via] + rise.ravel()
            if max(abs(wall-trial[via]).max(), abs(updated-correction).max()) <= 1e-8:
                return sol
            trial[via] = wall
            correction = updated
        raise ValueError('过孔电热反馈未收敛，请检查过孔接触及电流')

    def _solve_dc(self, current, temp, correction=None):
        mean = .5*(temp[self.u]+temp[self.v])
        if correction is not None:
            mean[self.first_barrel:] += correction.ravel()
        resistance = self.r0 * (1+self.alpha*(mean-self.reference))
        require(np.all(np.isfinite(resistance) & (resistance > 0)), '温度或电阻率无效')
        voltage = self.unit_voltage(resistance) * current
        dv = voltage[self.a] - voltage[self.b]
        amps = dv/resistance
        imbalance = (np.bincount(self.u, amps, minlength=self.size)
                     - np.bincount(self.v, amps, minlength=self.size))
        node_error = np.bincount(self.groups, imbalance) - current*self.injection
        error = float(np.max(abs(node_error)))
        require(error <= max(1e-10, abs(current)*1e-7), '节点电流未守恒，请检查电网络或细化网格')
        terminals = self.owners >= 0
        port_i = np.bincount(self.owners[terminals], imbalance[terminals])
        port_v = voltage[self.terminals]
        loss = dv*amps
        watts = float(loss.sum())
        power_error = abs(float(port_i @ port_v)-watts)
        require(power_error <= max(1e-12, watts*1e-7), '端口功率与铜损不一致')
        heat = (np.bincount(self.u, loss*.5, minlength=self.size)
                + np.bincount(self.v, loss*.5, minlength=self.size))
        return dict(voltage=voltage, amps=amps, heat=heat, power_W=watts, port_i=port_i,
                    port_v=port_v, kcl_error_A=error, power_error_W=power_error, loss=loss)

    def load(self, current, theta, ambient):
        if not current:
            return np.zeros(self.mapping.shape[0]), 0.
        if self.alpha == 0 and self._fixed is not None:
            unit_heat, unit_power = self._fixed
            return unit_heat*current**2, unit_power*current**2
        temperatures = self.mapping.T @ theta[:self.mapping.shape[0]] + ambient
        solved = self.solve(current, temperatures)
        q = self.mapping @ solved['heat']
        watts = solved['power_W']
        require(abs(q.sum()-watts) <= max(1e-12, watts*1e-9), '焦耳热映射不守恒')
        if self.alpha == 0:
            self._fixed = q/current**2, watts/current**2
        return q, watts

    def drop_mv(self, current):
        if not current:
            return 0.
        voltage = self._last_voltage[self.terminals]
        return float(np.max(abs(voltage[0]-voltage[1:]))*abs(current)*1000.)

    def probe_drop(self, current, state, ambient):
        saved = self._last_voltage, self._last_resistance, self._factor
        try:
            self.load(current, state, ambient)
            return self.drop_mv(current)
        finally:
            self._last_voltage, self._last_resistance, self._factor = saved

    def _current_density_vectors(self, sol):
        """Recover in-plane (Jx, Jy) and magnitude |J| (A/mm²) per foil node from signed face fluxes."""
        u, v, amps = self.u, self.v, sol['amps']
        axes = []
        start = 0
        for size in self.face_counts:
            # An empty weighted bincount has integer dtype. There is no
            # transverse flux on a single row or column of foil.
            if size == 0:
                axes.append(np.zeros(self.foil_count, dtype=float))
                continue
            s = slice(start, start + size)
            start += size
            def flux_sum(ids, values):
                return np.bincount(ids[s], values[s], minlength=self.foil_count)
            total = flux_sum(u, amps) + flux_sum(v, amps)
            cross = flux_sum(u, self.area) + flux_sum(v, self.area)
            axes.append(np.divide(total, cross, out=np.zeros_like(total), where=cross > 0))
        jx, jy = axes[0], axes[1]
        return jx, jy, np.hypot(jx, jy)

    def report(self, current, temperatures, maps, thermal_ctx=None):
        if thermal_ctx is not None and temperatures is None:
            temperatures = (self.mapping.T @ thermal_ctx['state'][:self.mapping.shape[0]]
                            + thermal_ctx['ambient'])
        sol = self.solve(current, temperatures)
        u, v, amps = self.u, self.v, sol['amps']
        power = sol['power_W']
        voltage = sol['voltage'][self.groups]
        ports = [dict(name=str(row.get('name', i)), current_A=float(amp), potential_mV=float(volts*1000),
                      drop_mV=float(1000*(sol['port_v'][0]-volts)))
                 for i, (row, amp, volts) in enumerate(zip(self.cfg['ports'], sol['port_i'], sol['port_v']))]
        via_rows = []
        j = self.first_barrel
        temperature = np.broadcast_to(temperatures, (self.size,))
        details = (self.wall.report(self, sol, temperature, thermal_ctx)
                   if self.wall is not None and thermal_ctx is not None else None)
        for slot, (i, via, ids) in enumerate(self.barrels):
            s = slice(j, j+len(ids)-1)
            extra = details[slot] if details is not None else {}
            via_rows.append(dict(via_index=i, x_mm=via.x*1000, y_mm=via.y*1000,
                segments_A=amps[s].tolist(), peak_A=float(abs(amps[s]).max()),
                peak_A_mm2=float(np.max(abs(amps[s])/self.area[s])),
                copper_W=float(sol['loss'][s].sum()), segment_W=sol['loss'][s].tolist(),
                layer_C=extra.get('board_layer_C', temperature[ids].tolist()), **extra))
            j += len(ids)-1
        via_rows.sort(key=lambda row: -row['peak_A'])
        result = dict(ports=ports, copper_W=power, via_top10=via_rows[:10], vias=via_rows,
                      kcl_error_A=sol['kcl_error_A'], power_error_W=sol['power_error_W'],
                      nodes=self.dofs, branches=len(amps))
        if self.slot_walls:
            result['plated_slots'] = [wall.report(sol, self.area) for wall in self.slot_walls]
        if current:
            result['effective_mOhm'] = power/current**2*1000
            if len(ports) == 2 or self.cfg.get('return_mode','shared') == 'shared':
                result['drop_mV'] = ports[1]['drop_mV']
        if self.mapping is not None:
            result['projected_W'] = float((self.mapping @ sol['heat']).sum())
        run_diag = bool(self.cfg.get('diagnostics', True)) and bool(current)
        jx = jy = density = None
        if maps or run_diag:
            jx, jy, density = self._current_density_vectors(sol)
        if maps:
            result['network'] = self.topology.describe(self.mask, self.selected)
            result['fields'] = dict(
                J_A_mm2=encoded(density[self.pixel_node], '<f4'),
                drop_mV=encoded((sol['port_v'][0]-voltage[self.pixel_node])*1000, '<f4'),
                copper_W=encoded(sol['heat'][self.pixel_node]/np.bincount(self.pixel_node)[self.pixel_node], '<f4'))
        if run_diag:
            from .diagnostics import diagnose_circuit
            result['diagnostics'] = diagnose_circuit(
                self, sol, jx, jy, density, via_rows, current, temperatures, thermal_ctx=thermal_ctx
            )
        if self.topology_warnings:
            result['topology_warnings'] = list(self.topology_warnings)
        return result
