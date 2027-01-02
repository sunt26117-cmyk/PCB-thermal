"""Uniform two-layer Gerber oracle for the P3 enclosure and contact network.

Spatially uniform loads, through-plane paths and adiabatic edges reduce the
full problem exactly to two board temperatures plus the lumped nodes.
All coefficients below use the fixture dimensions, independent of the solver.
"""
import numpy as np
from numpy.testing import assert_allclose

import engine
from verify_submodel import _base_payload, _gerber_rect, _make_outline_gerber, _wrap_gerber


def fixture(mode, dynamic=False, deduct=True):
    d = _base_payload(width=12, height=8, cu=(35,35), thick=1, cell=.5,
                      h_top=80, h_bottom=30, h_side=0, heat=4., steps=8)
    foil = _wrap_gerber([_gerber_rect(0,0,12,8)])
    d.update(files=[dict(name=n, text=foil) for n in ('top.gtl','bottom.gbl')],
             edge=dict(name='edge.gko', text=_make_outline_gerber([(0,0),(12,0),(12,8),(0,8)])),
             sources=[['Q',1,6,4,12,8,.25]],
             probes=[['Top',1,4,4,1,1],['Bottom',2,8,4,1,1]],
             rhoCu=8960., cpCu=385., copperOnly=True, gaps=[.93], fields=False,
             independent_thermal=dict(pitch_mm=1.2))
    d['nonlinear']['deductTimOcclusion'] = deduct
    if mode != 'bare':
        metal = mode == 'metal'
        d['environment'] = dict(mode=mode, length=20., width=16., height=9., wall=1.,
                                topGap=5.9, botGap=.1, inside=6., outside=10., base=.015,
                                grams=0. if metal else 2., density=2700. if metal else 1300.,
                                specific=900. if metal else 1100., conductivity=150. if metal else .2)
    # Two rectangles tile the upper face. Unequal areas, same coefficient.
    pads = [[1,2,4,4,8,1600.], [1,8,4,8,8,1600.]]
    if dynamic:
        d['heatsinkBlocks'] = [dict(name='A', dynamic=True, pads=pads, mass_g=.5, cp=900.,
                                    block_height_mm=2., block_k=100., r_sink_K_W=.75)]
    else:
        d['pads'] = pads
    return d


def matrix(d):
    # Primitive SI areas in m², heat capacities in J/K, conductances in W/K.
    area = 96.e-6
    dielectric = .93e-3
    copper = 35.e-6
    layer_c = area*(copper*8960*385 + dielectric*.5*1850*1100)
    caps = [layer_c, layer_c]
    links = [(0,1,area*.3/dielectric)]
    names = []
    sink = None
    mode = d['environment']['mode']
    block = any(b['dynamic'] for b in d['heatsinkBlocks'])
    if d['packages']:
        names.append('Tj_Q')
        caps.append(.12)
        links.append((0,2,1/1.5))
    hs = len(caps)
    if block:
        names.append('HS_A')
        caps.append(.0005*900)
    if mode != 'bare':
        air = len(caps)
        inside, outside = air+1, air+2
        names.extend(['Air','Shell_in','Shell_out'])
        # Explicit 2 g mass override on the plastic case, volume-based
        # aluminium mass on the metal case. PCB volume displaces air.
        mass = (20*16*9-18*14*7)*1.e-9*2700 if mode == 'metal' else .002
        wall_c = mass*(900 if mode == 'metal' else 1100)
        caps.extend([(18*14*7-12*8)*1.e-9*1200, wall_c/2, wall_c/2])
        # 0.1 mm actual gap uses the 0.2 mm film floor, so h_bottom=130.
        gw = (18*14*(130+6)+2*(18+14)*7*6)*1.e-6
        mid_area = 2*(19*15+19*8+15*8)*1.e-6
        shell = mid_area*(150 if mode == 'metal' else .2)/.001
        ext = 10*2*(20*16+20*9+16*9)*1.e-6 + .015
        links.extend([(air,inside,gw), (inside,outside,shell), (outside,sink,ext)])
    else:
        air = inside = sink

    # The exposed area passes through half the copper before the film.
    def film(h):
        return area*h/(1.+h*copper/(2*398))
    if not d['nonlinear']['deductTimOcclusion']:
        links.append((0,air,film(d['top'])))
    links.append((1,air,film(d['bottom'])))
    # Parallel TIM conductance with slab and exit resistance shared once.
    tim = (32+64)*1.e-6*1600
    if block:
        links.extend([(0,hs,tim), (hs,inside,1/(.002/(100*area)+.75))])
    else:
        links.append((0,inside,tim))

    # Oriented incidence rows make conservation and reciprocity explicit.
    B = np.zeros((len(links),len(caps)))
    for i, (a,b,_) in enumerate(links):
        B[i,a] = 1
        if b is not None:
            B[i,b] = -1
    K = B.T @ np.diag([g for _,_,g in links]) @ B
    return names, np.array(caps), K


def check(d):
    names, C, K = matrix(d)
    power = np.zeros_like(C)
    power[2 if d['packages'] else 0] = .25
    steady = np.linalg.solve(K,power)
    dt = d['heat']/d['steps']
    history = [np.zeros_like(C)]
    for _ in range(d['steps']):
        history.append(np.linalg.solve(K+np.diag(C/dt),power+C*history[-1]/dt))

    r = engine.run(d)
    assert r['aux_names'] == names
    assert r['has_cauer_tj'] == bool(d['packages'])
    actual = np.r_[r['steady'][0],r['aux_steady'][0]]
    trace = np.c_[np.array(r['z'])[:,0,:], np.array(r['aux'])[:,0,:]]
    assert_allclose(actual,steady,rtol=2.e-7,atol=1.e-8)
    assert_allclose(trace,history,rtol=2.e-7,atol=1.e-8)
    stats = r['independent_thermal']
    assert stats['active'] and not stats['fallback']
    assert_allclose(stats['capacity_J_K'], C.sum(),rtol=1.e-10)
    assert_allclose(K.sum(axis=0) @ actual,.25,atol=1.e-8)
    rejected = np.cumsum(dt*(trace[1:] @ K.sum(axis=0)))
    assert_allclose(trace[1:] @ C + rejected,.25*np.array(r['t'][1:]),atol=1.e-8)
    print('PASS', d['environment']['mode'], names, 'max steady and BE error K',
          max(abs(actual-steady)), np.max(abs(trace-history)))
    return actual


def series_path():
    # Bottom and sides insulated, entire top covered. With zero exposed
    # film, all steady power must pass through the single TIM/block path.
    for dynamic in (False, True):
        d = fixture('bare', dynamic)
        d['bottom'] = 0.
        rise = check(d)
        resistance = 1./(.000096*1600.)
        if dynamic:
            resistance += .002/(100*.000096)+.75
        assert_allclose(rise[:2],.25*resistance,rtol=1.e-8)


def invalid_contacts():
    def reject(d):
        try:
            engine.run(d)
        except ValueError:
            return
        raise AssertionError('Invalid thermal boundary accepted')

    d = fixture('metal')
    for rect in ([1,1.99,4,4,8,1600], [1,2.01,4,4,8,1600], [3,2,4,4,8,1600]):
        # Beyond outline, same-face overlap, nonexistent layer.
        reject(dict(d,pads=[rect,d['pads'][1]]))
    for params in (dict(topGap=0), dict(length=9), dict(botGap=.5)):
        reject(dict(d,environment=dict(d['environment'],**params)))
    dynamic = fixture('plastic', True)
    block = dynamic['heatsinkBlocks'][0]
    for params in (dict(cp=0), dict(area_mm2=90), dict(r_sink_K_W=-1.),
                   dict(tim_k=2.,tim_thick_mm=1.,tim_contact_r=124.)):
        reject(dict(dynamic, heatsinkBlocks=[dict(block,**params)]))
    print('PASS misaligned contacts, invalid enclosures and inconsistent TIM')


def run():
    series_path()
    for mode in ('metal','plastic'):
        check(fixture(mode))
        d = fixture(mode,True)
        # 1 mm / (2 W/m/K) + 125 mm² K/W gives 1600 W/m²/K.
        d['heatsinkBlocks'][0].update(tim_k=2.,tim_thick_mm=1.,tim_contact_r=125.)
        check(d)
    d['packages'] = dict(Q=[[1.5,.12]])
    rise = check(d)
    assert_allclose(rise[2]-rise[0], .25*1.5, atol=1.e-9)
    d = fixture('plastic',deduct=False)
    # Static equivalent includes slab and shared exit, folded into h.
    # 450 + 83 + 20 + 72 = 625 mm² K/W.
    d['heatsinkBlocks'] = [dict(dynamic=False, pads=d.pop('pads'), tim_k=2.,
                                tim_thick_mm=.9, tim_contact_r=83., block_height_mm=2.,
                                block_k=100., r_sink_K_W=.75)]
    check(d)
    invalid_contacts()


if __name__ == '__main__':
    run()
