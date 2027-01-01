"""End-to-end Gerber tests for a heated shared shoulder and two independent rails."""
import unittest

import numpy as np
import shapely as s

import engine
from electrical.mixed_dc import ConnectivityError
from verify_loaded_contour_guards import _board, _build
from verify_shared_arc_guards import _cap, _interlayer_W_K
from verify_submodel import _gerber_rect, _gerber_region


# The full-width equipotential contacts cover 0.1 mm at each end. With
# alpha=0 the exact solution in each 35 um foil is a linear voltage ramp.
RESISTANCE = 1.724e-8 * .0198 / (.002 * 35.e-6)
CURRENTS = (10., 3.)
HEATER_W = .12


def _project(enabled, action, *, split=False):
    # Sample the same radius at different angles and displace one shoulder
    # by one Gerber unit (0.1 um). Neither shoulder belongs to a live net.
    a, b = [_gerber_region(s.get_coordinates(_cap(n, dy))[:-1])
            for n, dy in ((96, 0.), (97, .0001))]
    rail = _gerber_rect(0., 4., 20., 6.)
    top = [_gerber_rect(0., 4., 9.98, 6.), _gerber_rect(10.02, 4., 20., 6.)] if split else [rail]
    data, cfg = _board([a, *top], [b, rail])
    ports = [dict(p, layer=1, h_mm=2.) for p in cfg['ports']]
    cfg.update(action=action, ports=ports, current_A=CURRENTS[0], alpha_per_K=0.,
               additional_networks=[dict(name='B', current_A=CURRENTS[1],
                                         ports=[dict(p, layer=2) for p in ports])])
    # The heater makes the shoulder the hottest island. With insulated
    # edges the lower face must remove lower-rail loss plus net axial flow.
    data.update(mixed_shared_contours=enabled, fields=True, top=40., bottom=80., side=0.,
                sources=[['Q', 1, 3., 2.5, .5, .4, HEATER_W]],
                probes=[[f'P{k}', k, 3., 2.88, .4, .15] for k in (1, 2)])
    return data


class SharedPhysics(unittest.TestCase):
    def _solve(self, enabled, action):
        data = _project(enabled, action)
        result = engine.run(data)
        mesh = result['mixed_mesh']
        self.assertTrue(mesh['active'])
        g = mesh['geometry']
        self.assertEqual(g.get('shared_fits', 0), int(enabled))
        if enabled:
            self.assertGreater(g['shared_integrated'], 0)
        dc = result['electrical']
        self.assertEqual(len(dc['networks']), 2)
        for net, amps in zip(dc['networks'], CURRENTS):
            np.testing.assert_allclose([p['current_A'] for p in net['ports']],
                                       [amps, -amps], atol=1.e-8, rtol=0.)
            np.testing.assert_allclose([net['resistance_ohm'], net['drop_mV'], net['copper_W']],
                                       RESISTANCE*np.array([1., 1000.*amps, amps**2]), rtol=1.e-9)
        self.assertLess(dc['kcl_error_A'], 1.e-8)
        self.assertLess(dc['power_error_W'], 1.e-9)
        self.assertAlmostEqual(dc['copper_W'], RESISTANCE*sum(i*i for i in CURRENTS), delta=1.e-9)
        return data, result

    def _thermal(self, data, result):
        dc = result['electrical']
        self.assertTrue(dc['resolved'])
        self.assertLess(dc['projection_error_W'], 1.e-10)
        watts = HEATER_W + RESISTANCE*sum(i*i for i in CURRENTS)
        face = result['boundary_flux'][0][0]
        self.assertAlmostEqual(result['power_W'][0], watts, delta=1.e-9)
        self.assertAlmostEqual(face['top_W']+face['bottom_W'], watts, delta=1.e-9)
        self.assertLess(abs(result['balance']), 1.e-8)

        # Use the actual steady field. Rebuild the fast mesh only to access
        # the assembled interlayer block, including any sliver constraints.
        system = _build(data)
        h = system.heat
        window, = result['auto_hybrid']['windows']
        field = window['thermal']
        np.testing.assert_array_equal(field['xy'], h.mesh.xy)
        t = np.asarray(field['temperature_C'])
        self.assertAlmostEqual(t.max(), result['peak_ref_C'], delta=1.e-8)
        self.assertEqual(window['peak_layer'], 0)
        x, y = window['peak_xy_mm']
        self.assertTrue(abs(x-3.) <= .25 and abs(y-2.5) <= .2)
        n = t.shape[1]
        vertical = -h.K[:n, n:]
        # Independent unit-jump reference from the four intersections of
        # the original Gerber foils, before any contour or mesh processing.
        exact = _interlayer_W_K(h.board, system.case.domain, system.case.original_copper)
        self.assertAlmostEqual(vertical.sum(), exact, delta=1.e-10)
        flow = vertical @ (t[0]-t[1])
        self.assertAlmostEqual(flow.sum(), face['bottom_W']-RESISTANCE*CURRENTS[1]**2,
                               delta=1.e-9)
        # Smooth 0.5 mm aperture avoids a mesh-dependent inclusion rule
        # for nodes exactly on a box edge. The signed transfer must be local.
        weight = np.exp(-np.sum(((h.mesh.xy-[3., 3.06])/.5)**2, axis=1))
        local_W = weight @ flow
        self.assertGreater(local_W, .002)

        # Seven fixed locations on each side of the shoulder. 30 um exceeds
        # the 1 um fit allowance and keeps both sets clear of the interface.
        x = np.tile(np.linspace(2.45, 3.55, 7), 2)
        y = 3.+np.sqrt(4.-(x-3.)**2)-np.sqrt(4.-.6**2)+np.repeat([-.03, .03], 7)
        local = h.sample(t, np.c_[x, y])
        return local, local_W

    def test_independent_rails_and_heated_shoulder(self):
        for action in ('dc', 'coupled'):
            with self.subTest(action=action):
                ref, trial = [self._solve(on, action) for on in (False, True)]
                before, after = [r['mixed_mesh']['geometry'] for _, r in (ref, trial)]
                self.assertLess(after['copper_vertices_after'], before['copper_vertices_after']//2)
                self.assertLess(after['integration_xy'], before['integration_xy'])
                if action == 'dc':
                    continue
                a, b = ref[1], trial[1]
                old, old_W = self._thermal(*ref)
                new, new_W = self._thermal(*trial)
                # Bounds for this fast mesh: 0.01 K at the heater and pad
                # averages, 0.05 K for point samples near the k discontinuity.
                # 0.05 K is below 0.1% of the measured peak rise.
                self.assertAlmostEqual(a['peak_ref_C'], b['peak_ref_C'], delta=.01)
                np.testing.assert_allclose(a['steady'], b['steady'], atol=.01, rtol=0.)
                np.testing.assert_allclose(old, new, atol=.05, rtol=0.)
                np.testing.assert_allclose(old_W, new_W, rtol=.001)
                for key in ('top_W', 'bottom_W'):
                    self.assertAlmostEqual(a['boundary_flux'][0][0][key],
                                           b['boundary_flux'][0][0][key], delta=1.e-7)

    def test_unplated_overlap_and_open_rail(self):
        # No vias. The intact lower rail must neither connect the two
        # layers nor bypass a 40 um break in the directly superposed rail.
        for split in (False, True):
            for enabled in (False, True):
                for action in ('dc', 'coupled'):
                    with self.subTest(split=split, enabled=enabled, action=action):
                        data = _project(enabled, action, split=split)
                        cfg = data['electrical']
                        cfg.pop('additional_networks')
                        if not split:
                            cfg['ports'][1]['layer'] = 2
                        with self.assertRaises(ConnectivityError):
                            engine.run(data)


if __name__ == '__main__':
    unittest.main()
