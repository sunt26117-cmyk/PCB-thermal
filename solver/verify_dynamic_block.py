"""Series block conduction regression. Optional real artwork, assumed load and TIM."""
import argparse
from copy import deepcopy
import json
import unittest

import numpy as np

import engine
from thermal_ports import extend
from verify_submodel import _base_payload


def block(x=10., y=10., dynamic=True, height=10.):
    # Wizard geometry and materials. 100 mm2, 1 mm TIM, 50 mm2 K/W contact.
    contact = .001/(3.*1e-4) + 50./100.
    total = contact if dynamic else contact + height*.001/(96.*1e-4) + 3.
    return dict(dynamic=dynamic, name='ADC12', area_mm2=100., block_k=96., block_height_mm=height,
                mass_g=2.7, cp=900., r_sink_K_W=3., tim_k=3., tim_thick_mm=1., tim_contact_r=50.,
                pads=[[1,x,y,10.,10.,round(1.e4/total, 2)]])


def small():
    d = _base_payload(20.,20.,cu=(35,35),cell=1.,run_mode='steady')
    d.update(sources=[['Q',1,10.,10.,2.,2.,1.]], probes=[['P',1,10.,10.,2.,2.]],
             heatsinkBlocks=[block()])
    return d


class DynamicBlock(unittest.TestCase):
    def test_assembly_and_duplicate_calls(self):
        d = small()
        ctx = engine.prepare(d)
        net = ctx['net']
        b = d['heatsinkBlocks'][0]
        for _ in range(2):
            info = dict(notes=[])
            k, c, _, ground, aux, _ = extend(net, d, np.zeros((net.C.size,1)), info)
            i = aux[0]
            contact = -1./float(k[i,:i].sum())
            self.assertAlmostEqual(1./ground[i], 3.+.01/(96.*1.e-4), places=12)
            self.assertAlmostEqual(contact + 1./ground[i], 7.875, delta=1.e-5)
            self.assertAlmostEqual(c[i], 2.43)
            self.assertEqual(b['r_sink_K_W'],3.)
        b['pads'] = [[1,7.5,10.,5.,10.,b['pads'][0][5]],[1,12.5,10.,5.,10.,b['pads'][0][5]]]
        k, _, _, ground, aux, _ = extend(net, d, np.zeros((net.C.size,1)), dict(notes=[]))
        self.assertAlmostEqual(1./ground[aux[0]], 3.+1./.96, places=12)

    def test_isothermal_contact_matches_equivalent_h(self):
        d = small()
        d.update(width=10., height=10., side=0., sources=[['Q',1,5.,5.,10.,10.,1.]],
                 probes=[['P',1,5.,5.,10.,10.]])
        readings = []
        for dynamic in (True, False):
            case = dict(deepcopy(d), heatsinkBlocks=[block(5.,5.,dynamic=dynamic)])
            r = engine.run(case)
            self.assertLess(r['balance'], 1.e-9)
            readings.append(r['steady'][0][0])
        # Contact films in the desktop wizard are stored to 0.01 W/(m² K).
        self.assertAlmostEqual(*readings, delta=2.e-5)

    def test_ecu_wall_adds_slot_resistance_only_once(self):
        from verify_ecu_thermal import payload, network
        hs = block()
        hs.update(area_mm2=25., pads=[[2,8.4,4.1,5.,5.,2000.]])
        d = payload(pads=[], heatsinkBlocks=[hs])
        ctx, k, c, _, g, aux = network(d)
        idx = aux['HS_ADC12']
        self.assertEqual(g[idx],0.)
        self.assertAlmostEqual(c[idx],2.43)
        self.assertAlmostEqual(-float(k[idx,:ctx['net'].C.size].sum()), .05)
        series = 3. + .010/(96.*25.e-6) + .0005/(200.*25.e-6)
        self.assertAlmostEqual(k[idx,idx], .05+1./series, places=11)

    def test_missing_geometry_and_invalid_material(self):
        d = small()
        b = d['heatsinkBlocks'][0]
        b['block_k'] = 0.
        with self.assertRaises(ValueError):
            engine.run(d)
        del b['block_k'], b['block_height_mm']
        legacy = engine.run(deepcopy(d))
        zero = engine.run(dict(d,heatsinkBlocks=[block(height=0.)]))
        np.testing.assert_allclose(legacy['steady'],zero['steady'],rtol=1.e-12)

    def test_shells_and_storage(self):
        for mode in ('bare','metal','plastic'):
            d = small()
            if mode != 'bare':
                d['environment'] = dict(mode=mode,length=25.,width=25.,height=15.,wall=1.,
                    density=2700.,specific=900.,conductivity=200. if mode=='metal' else .2,inside=8.,outside=15.)
            d.update(runMode='pulse',heat=.1,steps=6)
            a = engine.run(deepcopy(d))
            b = engine.run(dict(d,heatsinkBlocks=[block(height=0.)]))
            self.assertGreater(a['steady'][0][0], b['steady'][0][0])
            self.assertLess(a['balance'],1.e-8)
            self.assertLess(a['transient_balance_W'],1.e-8)


def board_study(path):
    from verify_pcb2_large import payload
    d = payload(path, mode='steady',mos_W=4.)
    del d['electrical']
    d['sources'] = [s for s in d['sources'] if s[0] in ('Q2','Q6')]
    d['probes'] = [s for s in d['probes'] if s[0] in ('P_Q2','P_Q6')]
    assert len(d['sources']) == len(d['probes']) == 2
    # Fixed contact centre at x=12, y=15 mm. Cell-aligned 10 x 10 mm region.
    for name,hs in [('dynamic_no_slab',block(12.,15.,height=0.)),
                    ('dynamic',block(12.,15.)), ('static',block(12.,15.,dynamic=False))]:
        result = engine.run(dict(deepcopy(d),heatsinkBlocks=[hs]))
        assert result['balance'] < 1.e-7
        print(json.dumps(dict(case=name, peak_C=result['peak_ref_C'], balance_W=result['balance'],
                              probe_rise_K=result['steady'][0], aux_rise_K=result['aux_steady'],
                              paths=result.get('heatsink_paths'))),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--board')
    args = p.parse_args()
    if args.board:
        board_study(args.board)
    else:
        unittest.main(argv=['verify_dynamic_block'], verbosity=2)
