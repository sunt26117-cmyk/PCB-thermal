"""Small 20x20 Dirichlet grid, ctypes only."""
import ctypes as c
from math import dist, sin
from pathlib import Path

dll = c.CDLL(str(Path(__file__).resolve().with_name("amg_cpu.dll")))
i, d, h = c.c_int, c.c_double, c.c_void_p
ip, dp = c.POINTER(i), c.POINTER(d)
dll.create.argtypes, dll.create.restype = [i,ip,ip,dp,i], h
dll.solve.argtypes, dll.solve.restype = [h,dp,dp], i
dll.destroy.argtypes, dll.destroy.restype = [h], None

w = 20
n = w*w
p, col, val = [0], [], []
for row in range(n):
    for j in (row-w, row-1, row, row+1, row+w):
        if 0 <= j < n and abs(j%w - row%w) <= 1:
            col.append(j)
            val.append(4. if row==j else -1.)
    p.append(len(col))

def mv(x):
    return [sum(val[k]*x[col[k]] for k in range(p[r],p[r+1])) for r in range(n)]

vec = d*n
zero = vec()
assert dll.solve(None,zero,zero)==-1
dll.destroy(None)
for t in (1,2):
    a = dll.create(n,(i*len(p))(*p),(i*len(col))(*col),(d*len(val))(*val),t)
    assert a
    try:
        x = vec()
        for truth in ([1.]*n,[sin(k/12) for k in range(n)],zero):
            b = vec(*mv(truth))
            it = dll.solve(a,b,x)
            res = dist(mv(x),b)
            print(f"threads={t} iterations={it} absres={res:.5g} normb={dist(b,zero):.5g}",flush=True)
            assert 0<=it<5000 and res<=max(1e-14,1e-11*dist(b,zero))
            assert dist(x,truth)<1e-8
            assert dll.solve(a,b,x)==0
    finally:
        dll.destroy(a)
