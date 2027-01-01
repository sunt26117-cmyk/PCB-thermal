"""Independent counterexamples for cross-foil tessellation and local grading."""
from dataclasses import replace
import unittest

import numpy as np
import shapely as s

from adaptive.hybrid_fans import _runs
from adaptive.hybrid_heat import build_heat
from adaptive.hybrid_quality import triangle_quality
from adaptive.mixed_board import compact_foil
from adaptive.shared_material import _copper_side,_disk_area,integrate
from verify_inward_arcs import artwork


def _stroke(offset=0.,count=98):
    # Two exporters sample the same small arc at slightly different phases.
    a = np.linspace(-.77+offset,.77+offset,count+1)
    p = np.c_[.102*np.sin(a),.102*np.cos(a)]
    q = p[[0,-1]]+.20*np.array([[-1.,1.]])*np.c_[np.cos(a[[0,-1]]),-np.sin(a[[0,-1]])]
    return s.Polygon(np.vstack(((-.5,-.4),(.5,-.4),q[1],p[::-1],q[0]))+[1.,1.])


def _case():
    case = artwork(s.Polygon(),_stroke(),_stroke(),_stroke(.0024))
    case.domain = s.box(0.,0.,2.,2.)
    case.bounds = case.domain.bounds
    return case


def _mesh(case,enabled):
    obj,info = compact_foil(case,.16,{'mixed_shared_contours':enabled},[],case.copper,True,[],True)
    heat = build_heat(case.domain,.16,obj.copper,thickness_um=[70,35,35,70],
                      dielectric_mm=[.3,.7,.3],h=10.,ambient_C=25.,full_board=True,
                      cut_C=None,foil_arcs=getattr(obj,'foil_arcs',None),
                      material_patch=getattr(obj,'material_patch',None),
                      levels=np.ones((13,13),dtype=np.uint8))
    return heat,obj,info


class CrossLayerContours(unittest.TestCase):
    def test_pinned_interior_preserves_real_gap(self):
        from adaptive.shared_contours import align
        def pad(t):
            arc = np.c_[.102*np.sin(t),.102*np.cos(t)][::-1]+1.
            return s.Polygon(np.vstack([[[.5,.6],[1.5,.6],[1.215,.934]],arc,[[.785,.934]]]))
        angles = np.linspace(-.77,.77,97)
        a = pad(angles)
        angles[1::2] += .003
        b = pad(angles)
        for gap in (.023,.00005):
            with self.subTest(gap=gap):
                bar = s.box(.987,1.102+gap,1.013,1.5)
                old = artwork(s.MultiPolygon([a,bar]),s.MultiPolygon([b,bar]))
                raw = s.to_wkb(old.copper)
                new,stats = align(old,.16)
                np.testing.assert_array_equal(raw,s.to_wkb(old.copper))
                if gap<.001:
                    self.assertEqual(stats['shared_fits'],0)
                    self.assertIs(old,new)
                    continue
                self.assertEqual(stats['shared_anchored'],1)
                self.assertLessEqual(stats['shared_max_mm'],.025*gap)
                for layer in new.copper:
                    reduced,unchanged = layer.geoms
                    self.assertTrue(unchanged.equals_exact(bar,0.))
                    self.assertLessEqual(abs(reduced.distance(bar)-gap),.05*gap)

    def test_signed_strip_with_subgrid_tail(self):
        # A long collinear sliver biases the scanline point outside the foil.
        strip = s.Polygon([(0.,0.),(.1,0.),(.1,.1),(1.e-15,.1),(1.e-15,4.),(0.,4.)])
        region = s.box(0,0,.1,.1)
        self.assertFalse(region.contains(strip.point_on_surface()))
        self.assertTrue(_copper_side(region,np.array([strip]))[0])

    def test_split_shoulder_preserves_each_crossing(self):
        from adaptive.shared_contours import align
        crossing = s.box(1.01,.95,1.02,1.15)
        old = artwork(_stroke(),_stroke(.0024),crossing)
        new,stats = align(old,.16)
        self.assertGreater(stats['shared_partial'],0)
        self.assertTrue(new.copper[2].equals_exact(crossing,0.))
        for before,after in zip(old.copper[:2],new.copper[:2]):
            self.assertTrue((before.boundary & crossing.boundary).equals(
                after.boundary & crossing.boundary))
            self.assertLess(s.get_num_coordinates(after),s.get_num_coordinates(before))

    def test_phase_shifted_chords_do_not_create_an_acute_fan(self):
        old = _case()
        source = s.to_wkb(old.copper)
        crossings = old.copper[1].boundary & old.copper[3].boundary
        self.assertGreater(len(s.get_parts(crossings)),90)
        base,_,_ = _mesh(old,False)
        heat,obj,stats = _mesh(old,True)
        np.testing.assert_array_equal(source,s.to_wkb(old.copper))
        self.assertEqual(stats['shared_fits'],1)
        self.assertLessEqual(stats['shared_max_mm'],.001)
        self.assertGreater(heat.material_audit['shared_integrated'],0)
        self.assertLessEqual(heat.mesh.fan_nodes,2)
        self.assertLess(len(heat.mesh.xy),len(base.mesh.xy)//2)
        def quality(mesh):
            audit = triangle_quality(mesh,.16,origin=(0.,0.),steps=np.full((13,13),2))
            run = max((len(f) for _,f in _runs(mesh.xy,mesh.tri,np.zeros(len(mesh.tri)))),default=0)
            return run,audit['acute_triangles']
        r0,n0 = quality(base.mesh)
        r1,n1 = quality(heat.mesh)
        self.assertGreater(r0,80)
        self.assertLessEqual(r1,8)
        self.assertLess(n1,n0//5)
        self.assertAlmostEqual(sum(heat.op.areas),old.domain.area,places=11)
        np.testing.assert_allclose(heat.thermal_fill@heat.op.areas,s.area(old.copper),rtol=0.,atol=5.e-9)
        np.testing.assert_allclose(heat.thermal_fill[1],heat.thermal_fill[2],rtol=0.,atol=1.e-12)
        self.assertGreater(np.max(abs(heat.thermal_fill[1]-heat.thermal_fill[3])),0.)
        # Preserve original per-foil strips even with only chords admissible.
        chord = build_heat(old.domain,.16,obj.copper,thickness_um=[70,35,35,70],
                           dielectric_mm=[.3,.7,.3],h=10.,ambient_C=25.,full_board=True,
                           cut_C=None,material_patch=obj.material_patch)
        self.assertEqual(chord.material_audit['shared_integrated'],0)
        np.testing.assert_allclose(chord.thermal_fill@chord.op.areas,s.area(old.copper),rtol=0.,atol=5.e-9)
        patch = replace(obj.material_patch,strips=tuple(g[:0] for g in obj.material_patch.strips))
        with self.assertRaises(ValueError):
            integrate(chord.mesh,chord.op,chord.fill,patch)

    def test_missing_connectivity_and_reference_preset(self):
        old = _case()
        for known,adaptive in ((True,False),(False,True)):
            _,stats = compact_foil(old,.16,{},[old.domain],old.copper,known,[],adaptive)
            self.assertEqual(stats.get('shared_fits',0),0)

    def test_disk_integral_with_hole_tangency_and_partial_cut(self):
        centre = np.array([2.,-1.])
        def area(g):
            return _disk_area(g,centre,1.)
        self.assertAlmostEqual(area(s.box(1.,-2.,3.,0.)),np.pi,places=13)
        self.assertAlmostEqual(area(s.box(3.,-2.,4.,0.)),0.,places=13)
        cap = np.pi/3.-np.sqrt(3.)*.25
        self.assertAlmostEqual(area(s.box(2.5,-2.,3.25,0.)),cap,places=13)
        frame = s.box(0.,-3.,4.,1.)-s.box(1.75,-1.25,2.25,-.75)
        self.assertAlmostEqual(area(frame.reverse()),np.pi-.25,places=13)


if __name__ == '__main__':
    unittest.main()
