"""Bounded probes of individual plated barrels at outer accepted times only."""
from copy import copy

import numpy as np

from .barrel import axial_profile
from .topology import require


def requested_indices(cfg, run_mode, action):
    ids = cfg.get('via_history_indices', [])
    require(isinstance(ids, list) and len(ids) <= 4
            and all(type(i) is int and i >= 0 for i in ids) and len(set(ids)) == len(ids),
            '过孔历史需要 1 至 4 个不同的非负整数孔号，或留空')
    if ids:
        require(action == 'coupled' and run_mode == 'pulse', '过孔历史仅支持电热单脉冲')
    return ids


class Recorder:
    def __init__(self, circuit, ids):
        self.circuit = circuit
        self.data = dict(via_indices=list(ids), samples=[])
        self.probes = []
        members = getattr(circuit, 'members', [circuit])
        slots = {i:(m,c,k,nodes) for m,c in enumerate(members)
                 for k,(i,_,nodes) in enumerate(c.barrels)}
        for i in ids:
            require(i in slots, f'过孔 #{i} 不在参与求解的电网络中，请重新选择')
            m, c, k, nodes = slots[i]
            # Contact losses on the barrel side and both halves of each
            # vertical link are included exactly as in the main DC solve.
            count = len(nodes)
            rim = np.flatnonzero((c.v[:c.first_barrel] >= nodes[0])
                                 & (c.v[:c.first_barrel] <= nodes[-1]))
            first = c.first_barrel + k*(count-1)
            edges = np.r_[rim, first:first+count-1]
            self.probes.append((i,m,c,k,count,edges,len(rim),c.mapping[:,nodes].T.tocsr()))
        self.cap = min(20001, 8000000 // sum(1000+280*p[4] for p in self.probes))

    def sample(self, state, t, ambient, current, heating, initial=False):
        rows = self.data['samples']
        require(len(rows)<self.cap, '过孔历史超过内存限额，请减少所选孔数或采样步数')
        currents = (self.circuit._currents(current) if hasattr(self.circuit, 'members')
                    else [current * getattr(self.circuit, 'factor_at_time', 1.)])
        out = []
        cold = {}
        for index,m,c,k,n,edges,nrim,mapping in self.probes:
            amps = currents[m] if heating else 0.
            model = c.wall
            board = state[model.centers[k*n:(k+1)*n]] + ambient
            wall = mapping @ state[:mapping.shape[1]] + ambient
            losses = np.zeros(len(edges))
            segment = np.zeros(n-1)
            if amps:
                if initial and m not in cold:
                    # Isolate the t=0 read from the iterative DC warm start.
                    clone = cold[m] = copy(c)
                    clone._factor = clone._last_voltage = clone._last_resistance = None
                    clone.solve(amps, c.mapping.T @ state[:c.mapping.shape[0]] + ambient)
                    clone._factor = None
                src = cold.get(m,c)
                v = src._last_voltage
                drop = v[c.a[edges]]*amps - v[c.b[edges]]*amps
                branch = drop / src._last_resistance[edges]
                segment = branch[nrim:]
                losses = drop*branch
                q = np.bincount(c.v[edges]-c.foil_count-k*n, weights=.5*losses, minlength=n)
                q[:-1] += .5*losses[nrim:]
                wall += model.h[k] @ q
            watts = losses[nrim:]
            mid, mean, peak, pos = axial_profile(wall, watts, model.gap[k])
            out.append(dict(via_index=index, sample_s=float(t),
                            board_layer_C=board.tolist(), layer_C=board.tolist(),
                            barrel_layer_C=wall.tolist(), barrel_mean_C=mean.tolist(),
                            barrel_mid_C=mid.tolist(), barrel_peak_C=peak.tolist(),
                            barrel_peak_fraction=pos.tolist(), rim_contact=model.contact[k].tolist(),
                            segments_A=segment.tolist(), segment_W=watts.tolist(),
                            peak_A=float(abs(segment).max()), copper_W=float(watts.sum()),
                            peak_A_mm2=float(np.max(abs(segment)/c.area[edges[nrim:]]))))
        rows.append(dict(time_s=float(t), phase='heat' if heating else 'cool', vias=out))
