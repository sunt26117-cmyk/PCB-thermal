"""Offline tests for shallow, symmetric ends on a long fan. No board solve."""
import unittest

import numpy as np
import shapely as s

from adaptive.hybrid_fans import repair_fans
from adaptive.hybrid_mesh import Mesh
from adaptive.mixed_board import _control_mesh
from verify_hybrid_mesh import _verify


def _fan(stretch=1.):
    # Upper half of an intersected copper arc, rounded to nm relative
    # to its tip. The lower half mirrors it, including the short teeth.
    upper = np.array([
        [-115243, 79748], [-104658, 67997], [-102882, 65971], [-100373, 62914],
        [-98732, 60776], [-96429, 57561], [-94932, 55321], [-92843, 51962],
        [-91496, 49629], [-89632, 46141], [-88440, 43724], [-86808, 40122],
        [-85777, 37633], [-85105, 35773], [-84383, 33931], [-83517, 31380],
        [-82968, 29480], [-82369, 27595], [-81672, 24992], [-81248, 23061],
        [-80774, 21141], [-80248, 18498], [-79952, 16543], [-79604, 14596],
        [-79252, 11925], [-79084, 9954], [-78865, 7989], [-78688, 5300],
        [-78650, 3323], [-78559, 1347],
    ]) * 1.e-6
    xy = np.vstack(([0., 0.], upper, upper[::-1]*[1., -1.])) * [stretch, 1.]
    i = np.arange(1, len(xy)-1)
    return Mesh(xy, np.column_stack((0*i, i, i+1)), np.empty((0, 4), int))


def _angles(mesh):
    points = mesh.xy[mesh.tri]
    u = np.roll(points, -1, axis=1)-points
    v = np.roll(points, 1, axis=1)-points
    cross = u[:, :, 0]*v[:, :, 1]-u[:, :, 1]*v[:, :, 0]
    assert (cross > 0.).all()
    return np.degrees(np.arctan2(cross, (u*v).sum(2))), np.linalg.norm(u, axis=2).min()


class FanTips(unittest.TestCase):
    def test_full_perimeter_and_control(self):
        for stretch in (1., 1.05):
            # With a slightly different aspect ratio the wider strip fails.
            # Keep the ordinary core in that case, with all original seams.
            mesh = _fan(stretch)
            face = np.zeros(len(mesh.tri), int)
            self.assertIs(repair_fans(mesh, face, 6), mesh)
            fitted = repair_fans(mesh, face, 7)
            self.assertEqual(fitted.fan_nodes, 6)
            np.testing.assert_array_equal(fitted.xy[:len(mesh.xy)], mesh.xy)
            old_angles, shortest = _angles(mesh)
            self.assertEqual(np.sum(old_angles[:, 0] < 5.), 59)
            domain = s.Polygon(mesh.xy)
            fill = np.ones((1, len(fitted.tri)), bool)
            control, _ = _control_mesh(fitted, fill, .001)
            for candidate in (fitted, control):
                _verify(candidate, domain)
                angles, edge = _angles(candidate)
                new = (candidate.tri >= len(mesh.xy)).any(1)
                self.assertLessEqual(angles[new].max(), 165.)
                self.assertGreaterEqual(edge, shortest)
                self.assertEqual(new.sum(), 59 if stretch == 1. else 57)
                if stretch == 1.:
                    self.assertEqual(np.sum(angles[candidate.tri == 0] < 5.), 12)
                    self.assertEqual(np.sum(angles[new].min(1) < 5.), 9)
                    self.assertGreater(angles[new].min(), 1.9)

    def test_material_seams(self):
        mesh = _fan()
        face = np.arange(len(mesh.tri)) // 3
        self.assertIs(repair_fans(mesh, face, 16), mesh)
        split = np.arange(len(mesh.tri)) >= 29
        out = repair_fans(mesh, split, 16)
        _verify(out, s.Polygon(mesh.xy), [s.Polygon(mesh.xy[:31])])
        self.assertEqual((np.isin(out.tri, [0, 30]).sum(1) == 2).sum(), 2)


if __name__ == '__main__':
    unittest.main()
