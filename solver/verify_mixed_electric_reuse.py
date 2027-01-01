"""Transient unit-current reuse, wall feedback and rollback on generated boards."""
from copy import deepcopy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp

from adaptive.mixed_backend import Backend
from adaptive.mixed_primary import Circuit
from verify_mixed_dc import _circuit, _model
from verify_slot_electrical import fixture


class ElectricReuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = fixture()
        d.update(runMode='pulse', heat=.1, cool=0., hybrid_quality='fast')
        # A parallel round via and routed slot share the two foils.
        d['drill']['text'] = d['drill']['text'].replace('T03\nG00', 'T03\nX2200Y2200\nG00')
        d['electrical']['current_profile'] = [
            dict(time_s=0., scale=.5), dict(time_s=.01, scale=1.), dict(time_s=.05, scale=0.)]
        cls.model = _model(d)
        cls.project = d

    def setUp(self):
        env = patch.dict(os.environ, PCB_THERMAL_ELECTRIC_REUSE='1')
        env.start()
        self.addCleanup(env.stop)

    def backend(self, route='direct'):
        backend = Backend(route)
        self.addCleanup(backend.close)
        return backend

    def circuit(self, route='direct', **options):
        d = deepcopy(self.project)
        d['electrical'].update(options)
        dc = _circuit(d, self.model, self.backend(route))
        net = SimpleNamespace(C=dc.heat.C, board_size=dc.heat.C.size)
        return Circuit(dc, net, d['electrical'])

    def test_scope_and_fixed_resistivity(self):
        cg = self.circuit(route='cg')
        cg.begin_transient()
        self.assertIsNone(cg.dc.members[0].reuse)
        for opts in (dict(action='dc', current_profile=[]), dict(action='ampacity'),
                     dict(alpha_per_K=0.), {}):
            c = self.circuit(**opts)
            member, = c.dc.members
            c.dc.solve(25.)
            self.assertIsNone(member.reuse)
            with patch.dict(os.environ, PCB_THERMAL_ELECTRIC_REUSE='1' if opts else '0'):
                c.begin_transient()
            c.dc.solve(25., 0.)
            c.dc.solve(25.001, 0.)
            self.assertIsNone(member.reuse)
            self.assertNotIn('network_reuse', member.factor.stats)
            if opts.get('alpha_per_K') == 0.:
                self.assertIsNotNone(member.fixed)
                self.assertEqual(member.factor.stats['calls'], 1)

    def test_switches_slots_vias_and_numeric_fallback(self):
        candidate, original = self.circuit(), self.circuit()
        candidate.begin_transient()
        member, = candidate.dc.members
        for temperature, time in [(25., 0.), (25., 0.), (25.0001, .01), (120., .02), (120., .05)]:
            actual, report = candidate.dc.solve(temperature, time)
            expected, reference = original.dc.solve(temperature, time)
            np.testing.assert_allclose(actual, expected, rtol=1.e-7, atol=1.e-13)
            for key in ('copper_W', 'slot_W', 'via_W', 'foil_W', 'max_drop_mV'):
                self.assertAlmostEqual(report[key], reference[key], delta=1.e-9)
            for rows, key in [('vias', 'barrel_mean_C'), ('plated_slots', 'axial_A')]:
                np.testing.assert_allclose(report[rows][0][key], reference[rows][0][key],
                                           rtol=0., atol=1.e-8)
            self.assertLess(report['kcl_error_A'], 1.e-7)
            self.assertLess(report['projection_error_W'], 1.e-12)
            self.assertLess(report['power_error_W'], 1.e-10)
            self.assertLess(report['transfer_error_W_C'], 1.e-10)
        self.assertFalse(actual.any())
        stats = member.factor.stats
        self.assertGreater(stats['zero_backsolves'], 0)
        self.assertGreater(stats['frozen_corrections'], 0)
        self.assertGreater(stats['frozen_rejections'], 0)
        self.assertLess(stats['factors'], original.dc.members[0].factor.stats['factors'])

    def test_probe_and_rejected_step(self):
        c = self.circuit()
        c.begin_transient()
        m, = c.dc.members
        state = np.zeros(c.net.board_size)
        _, row = c.compute(state, 25.)
        saved = c.dc.view()
        factor, unit = m.factor, m.reuse.unit
        matrix = factor.matrix.data.copy()
        self.assertGreater(c.probe_drop(4., state+100., 25.), row['max_drop_mV'])
        load = SimpleNamespace(last_drop=1., last_power=2.)
        restore = c.snapshot_probe(load)
        self.assertIsNone(m.reuse)
        c.compute(state+50., 25.)
        probe = m.factor
        restore()
        self.assertIsNone(probe.matrix)
        self.assertIs(m.factor, factor)
        self.assertIs(m.reuse.unit, unit)
        np.testing.assert_array_equal(factor.matrix.data, matrix)
        self.assertEqual(c.dc.view(), saved)
        restore = c.snapshot_step(load)
        c.compute(state+120., 25.)
        load.last_power = c.drop = 99.
        restore()
        self.assertEqual((load.last_power, c.drop), (2., 0.))
        self.assertIsNone(factor.matrix)
        self.assertIsNone(m.factor)
        self.assertIsNone(m.reuse.unit)
        self.assertEqual(c.dc.view(), saved)
        _, again = c.compute(state, 25.)
        self.assertAlmostEqual(again['copper_W'], row['copper_W'], delta=1.e-11)
        self.assertIsNot(m.factor, factor)

    def test_physics_failure_replays_from_original_wall_load(self):
        c = self.circuit()
        c.begin_transient()
        m, = c.dc.members
        c.dc.solve(25., 0.)
        saved = m.wall_loss
        # Simulate a false linear acceptance. KCL must reject the candidate
        # after wall closure and start the direct replay with the old watts.
        with patch.object(m.factor, 'try_electric', return_value=np.zeros_like(m.rhs)), \
                patch.object(m.vias, 'state', wraps=m.vias.state) as walls:
            watts, report = c.dc.solve(25.001, .01)
        self.assertEqual(sum(call.args[1] is saved for call in walls.call_args_list), 2)
        self.assertEqual(m.reuse.stats['physical_retries'], 1)
        self.assertGreater(m.reuse.stats['retry_s'], 0.)
        self.assertIsNone(m.reuse.unit)
        self.assertGreater(report['via_W'], 0.)
        self.assertGreater(report['slot_W'], 0.)
        self.assertAlmostEqual(float(watts.sum()), report['copper_W'])
        c.dc.solve(25.001, .01)
        saved = c.dc.view()
        with patch.object(m.slots[0], 'solve', side_effect=ValueError('bad wall')) as solve:
            with self.assertRaisesRegex(ValueError, 'bad wall'):
                c.dc.solve(25.001, .01)
        self.assertEqual(solve.call_count, 2)
        self.assertEqual(c.dc.view(), saved)
        self.assertIsNone(m.factor)
        self.assertIsNone(m.reuse.unit)

    def test_cost_exit_is_per_network(self):
        c = self.circuit()
        c.begin_transient()
        c.dc.solve(25., 0.)
        m, = c.dc.members
        s = m.reuse.stats
        # F=.5 s, p=.75. Break even at C=.375 s.
        s.update(attempts=8, hits=6, direct_calls=2, direct_s=1., attempt_s=2.999)
        m.reuse.check_cost()
        self.assertFalse(s['stopped'])
        s.update(attempt_s=3.)
        m.reuse.check_cost()
        self.assertTrue(s['stopped'])
        self.assertIsNone(m.reuse.unit)
        c.dc.solve(26., 0.)
        self.assertEqual(s['attempts'], 8)
        factor = m.factor
        restore = c.dc.snapshot(probe=True)
        self.assertIs(m.factor, factor)
        restore()
        self.assertIs(m.factor, factor)

    def test_exact_operator_is_not_priced_as_a_new_factor(self):
        c = self.circuit()
        c.begin_transient()
        m, = c.dc.members
        m.reuse.stats.update(attempts=8, hits=8, exact_hits=8, direct_calls=1,
                             direct_s=1., attempt_s=.01)
        m.reuse.check_cost()
        self.assertFalse(m.reuse_active)

    def test_reference_survives_graph_change_and_stagnation(self):
        backend = self.backend()
        a = sp.diags([2., 3., 4.], format='csr')
        b = np.ones(3)
        f = backend.factor(a, kind='electric')
        seed = f.solve(b)
        initial = seed.copy()
        changed = a + sp.diags([.01, .01], [-1, 1], shape=(3, 3))
        self.assertIsNone(f.try_electric(changed, b, seed))
        self.assertIsNone(f.try_electric(a, b, np.full_like(seed, np.nan)))
        with patch.object(f, '_reference_solve', return_value=np.zeros_like(b)) as solve:
            self.assertIsNone(f.try_electric(a*1.0001, b, seed))
            self.assertEqual(solve.call_count, 1)
        self.assertIsNone(f.try_electric(a*1.5, b, seed))
        self.assertEqual(f.stats['frozen_corrections'], 3)
        candidate = f.try_electric(a*1.0001, b, seed)
        np.testing.assert_allclose((a*1.0001) @ candidate, b, atol=1.e-9, rtol=0.)
        np.testing.assert_array_equal(seed, initial)
        np.testing.assert_array_equal(f.matrix.data, a.data)
        self.assertEqual(f.stats['factors'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
