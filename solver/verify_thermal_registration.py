"""Small cross-resolution contact and island checks. No production Gerbers."""
import unittest

import numpy as np

import engine
from electrical.dc import Circuit
from electrical.thermal_registration import check_connectivity, _match_layer
from electrical.topology import Topology, require
from pcbthermal.raster_topology import RasterTopology
from verify_v24_accuracy import payload


class Registration(unittest.TestCase):
    def setUp(self):
        self.data = payload('full', 'smart', None, tiny=True)
        cfg = self.data['electrical']
        cfg['pixel_mm'] = self.data['rasterMM'] = .1
        cfg['ports'][0] = dict(via_index=0, layer=2)
        cfg['ports'][1].pop('name')
        art = {}
        board, _ = engine.board(self.data, artwork=art)
        self.circuit = Circuit(Topology(board, art, cfg), cfg)

    def thermal(self, scale):
        art = {}
        board, _ = engine.board(dict(self.data, rasterMM=.1/scale), artwork=art)
        return RasterTopology(board, art)

    def test_unnamed_ports_and_via_layer(self):
        for scale in (1, 2, 4):
            with self.subTest(scale=scale):
                result = check_connectivity(self.circuit, self.thermal(scale), require, scales=(scale,))
                self.assertEqual(result, dict(scale=scale, selected_vias=2, matched_islands=2))

    def test_lost_via_contact_on_one_layer(self):
        for index, failure in ((0, 'port 1 PTH 0 L2 contact changed'),
                               (1, 'PTH 1 selected network rim connectivity changed')):
            with self.subTest(via=index):
                rt = self.thermal(2)
                via = self.circuit.topology.problem.vias[index]
                x, y = via.x*1000, via.y*1000
                near = (rt.x[None, :]-x)**2 + (rt.y[:, None]-y)**2 <= (via.diameter*500+2*rt.pitch)**2
                rt.labels[1, near] = 0
                with self.assertRaisesRegex(ValueError, failure):
                    check_connectivity(self.circuit, rt, require)

    def test_lost_rectangle(self):
        rt = self.thermal(2)
        p = self.circuit.cfg['ports'][1]
        rt.labels[0, rt._span(rt.y, p['y_mm'], p['h_mm']), rt._span(rt.x, p['x_mm'], p['w_mm'])] = 0
        with self.assertRaisesRegex(ValueError, 'port 2 contact changed'):
            check_connectivity(self.circuit, rt, require)


class Islands(unittest.TestCase):
    def setUp(self):
        # Many unrelated islands precede the selected label by two bands.
        self.a = np.zeros((131, 257), np.int32)
        sites = self.a[::2, ::2]
        sites[:] = np.arange(1, sites.size+1).reshape(sites.shape)
        self.b = np.repeat(np.repeat(self.a*2, 2, 0), 2, 1)
        self.mask = np.zeros_like(self.a, bool)
        self.mask[-1, -1] = True
        self.unresolved = np.zeros_like(self.b, bool)

    def match(self):
        return _match_layer(self.a, self.b, self.mask, self.unresolved, 2, 1, require)

    def test_unrelated_and_missing(self):
        self.assertEqual(self.match(), {int(self.a[-1, -1]): int(self.b[-1, -1])})
        self.b[-2:, -2:] = 0
        with self.assertRaisesRegex(ValueError, 'split or missing'):
            self.match()

    def test_split_outside_contact_mask(self):
        self.a[0, 0] = self.a[-1, -1]
        with self.assertRaisesRegex(ValueError, 'split or missing'):
            self.match()

    def test_merge_with_selected_or_other_island(self):
        self.b[:2, :2] = self.b[-1, -1]
        for mask in (False, True):
            self.mask[0, 0] = mask
            with self.assertRaisesRegex(ValueError, 'bridges distinct DC islands'):
                self.match()

    def test_unresolved_across_row_band(self):
        self.mask[64, 0] = True
        self.unresolved[127, 0] = True
        with self.assertRaisesRegex(ValueError, 'unresolved'):
            self.match()


if __name__ == '__main__':
    unittest.main()
