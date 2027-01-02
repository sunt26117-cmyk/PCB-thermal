"""Fixed single-pad Cauer ladders, ordered from junction to copper."""
from dataclasses import replace
import math

import numpy as np
import scipy.sparse as sp

from pcbthermal import memory


def _check_stages(name, stages):
    if (not isinstance(stages, (tuple, list)) or not 1 <= len(stages) <= 12
            or any(not isinstance(pair, (list, tuple)) or len(pair) != 2
                   or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0
                          for v in pair) for pair in stages)):
        raise ValueError(f'{name} 需要 1–12 级固定 Cauer 正值 [K/W, J/K]')


def ladders(d):
    models = d.get('packages', {})
    if not isinstance(models, dict):
        raise ValueError('P3 需要按热源位号绑定 Cauer 封装')
    if not models:
        return ()
    if d.get('copperOnly') is not True:
        raise ValueError('P3 封装末端需接铜，请开启仅铜面注热')
    rows = []
    for j, source in enumerate(d['sources']):
        name = source[0]
        if name not in models:
            continue
        if source[1] not in (1,len(d['files'])):
            raise ValueError(f'{name} 的 P3 封装需要顶层或底层铜面')
        stages = models[name]
        _check_stages(name, stages)
        rows.append((j, name, tuple(map(tuple, stages))))
    if len(rows) != len(models):
        raise ValueError('P3 封装必须唯一对应已定义的热源')
    return tuple(rows)


def coupled(model, packages, watts):
    """Append one algebraic block. Only the original mesh maps reconstruct board T."""
    indices, names = set(), set()
    for j, name, stages in packages:
        if (type(j) is not int or not 0 <= j < len(watts) or j in indices
                or not isinstance(name, str) or not name or name in names):
            raise ValueError('P3 封装位号和热源索引须有效且唯一')
        indices.add(j)
        names.add(name)
        _check_stages(name, stages)
    n = len(model.C)
    m = sum(len(stages) for _, _, stages in packages)
    need = 64*model.K.nnz + 120*n + 256*sum(u.nnz for _, _, u in model.source_maps)
    if not memory.check_desktop_growth('p3_cauer', need)[0]:
        raise MemoryError('P3 封装矩阵超出内存预算')
    contacts = {j:(k,u) for k,j,u in model.source_maps}
    if set(contacts) != set(range(len(watts))) or len(contacts) != len(model.source_maps):
        raise ValueError('P3 要求每个热源对应一个铜面投影')
    mapping = []
    rhs = np.zeros(n+m)
    caps, coords, links = [], [], []
    for j,(k,u) in contacts.items():
        if j not in indices:
            mapping.append((k,j,u))
            np.add.at(rhs, model.offsets[k]+u.indices, watts[j]*u.data)
    for j, name, stages in packages:
        k, u = contacts[j]
        weights = u.data
        if (np.any(weights < -1.e-12) or not np.isclose(weights.sum(),1.,rtol=0.,atol=1.e-10)):
            raise ValueError(f'{name} 铜面接触权重无效')
        weights = np.maximum(weights,0.)
        weights /= weights.sum()
        center = weights @ model.control_xy[k][u.indices]
        start = len(caps)
        mapping.append((len(model.meshes),j,sp.csr_matrix(([1.],([0],[start])),shape=(1,m))))
        rhs[n+start] = watts[j]
        for r,c in stages:
            i = n+len(caps)
            caps.append(c)
            coords.append(center)
            g = 1./r
            if not np.isfinite(g) or g <= 0:
                raise ValueError(f'{name} 热导无效')
            if len(caps)-start < len(stages):
                links.append((np.array([i]), np.array([i+1]), np.array([g])))
            else:
                links.append((np.full(u.nnz,i), model.offsets[k]+u.indices, g*weights))
    a,b,g = (np.concatenate(col) for col in zip(*links))
    edges = sp.coo_matrix((np.r_[g,g,-g,-g],(np.r_[a,b,a,b],np.r_[a,b,b,a])),shape=(n+m,n+m))
    K = (sp.block_diag((model.K, sp.csr_matrix((m,m))),format='csr') + edges).tocsr()
    film = np.r_[model.g,np.zeros(m)]
    if (not np.isfinite(K.data).all() or
            np.any(abs(K@np.ones(n+m)-film)>1.e-11+1.e-10*abs(K).sum(axis=1).A1)):
        raise ValueError('P3 封装矩阵未通过守恒检查')
    return replace(model,K=K,C=np.r_[model.C,caps],g=film,power=rhs,
                   offsets=np.r_[model.offsets,n+m],control_xy=(*model.control_xy,np.array(coords)),
                   source_maps=tuple(mapping))
