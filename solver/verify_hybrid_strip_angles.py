"""Small graded-mesh experiment. No solver run or production mesh changes."""
import numpy as np
import shapely as s

from adaptive import hybrid_mesh as hm
from adaptive.hybrid_fans import _shape, repair_fans
from adaptive.hybrid_fem import operators
from adaptive.hybrid_heat import copper_fill
from adaptive.hybrid_quality import macro_mesh
from verify_hybrid_mesh import _verify


def _bisect(faces, walls, upper_only, spare):
    # Fixture only. Split each undirected edge once, then use the same
    # midpoint in both incident rings. Do not touch the short arc chords.
    def key(a, b):
        return tuple(sorted((tuple(a), tuple(b))))

    cuts = {}
    rings = [np.asarray(face.exterior.coords) for face in faces]
    for ring in rings:
        for a, b in zip(ring, ring[1:]):
            if (a[0] == b[0] and a[0] in walls and abs(b[1]-a[1]) > .5
                    and (not upper_only or min(a[1], b[1]) > 1.)):
                cuts[key(a, b)] = (a+b)*.5
    if len(cuts) > spare:
        return faces
    result = []
    for face, ring in zip(faces, rings):
        points = []
        for a, b in zip(ring, ring[1:]):
            points.append(a)
            if key(a, b) in cuts:
                points.append(cuts[key(a, b)])
        result.append(s.Polygon(points, face.interiors))
    assert s.equals(result, faces).all()
    return np.asarray(result)


def _quality(mesh):
    _, sine, _, edges = _shape(mesh.xy[mesh.tri])
    angles = np.degrees(np.arcsin(sine))
    return angles.min(), int((angles < 5.).sum()), np.sqrt(edges[:, 0].min())


def main():
    board = s.box(0., 0., 4., 4.)
    x, y, r = 1.1797047651233936, .9820496952907184, .08443976819100844
    cuts = [s.Point(x, y).buffer(r, quad_segs=10), s.box(0., 0., x, 4.),
            s.box(x+.02, 0., 4., 4.)]
    levels = np.full((16, 16), 2, int)
    origin, pitch, steps = np.zeros(2), .25, hm._balanced_steps(levels)
    baseline = hm.build_mesh(board, pitch, interfaces=cuts, levels=levels)
    snapped = hm._snap(cuts)
    walls = snapped[1].bounds[2], snapped[2].bounds[0]
    faces = hm._partition(board, snapped, origin, pitch, hm._MAX_NODES, steps)
    assert _bisect(faces, walls, False, 5) is faces

    def candidate(upper_only, fan_limit):
        split = _bisect(faces, walls, upper_only, 6)
        mesh, _, owners = hm._elements(split, origin, pitch, steps)
        return repair_fans(mesh, owners, fan_limit)

    def check(label, mesh):
        _verify(mesh, board, cuts)
        np.testing.assert_array_equal(mesh.xy[mesh.quad], baseline.xy[baseline.quad])
        fill = copper_fill(mesh, operators(mesh), [board, *cuts], board)
        reduced, _ = macro_mesh(mesh, fill, .04)
        _verify(reduced, board)
        for name, part in [('integration', mesh), ('macro', reduced)]:
            angle, sharp, edge = _quality(part)
            print(f'{label:12} {name:11} nodes={len(part.xy)} P1={len(part.tri)} '
                  f'min={angle:.5f} deg <5={sharp} min_edge={edge:.8f} mm')
        return _quality(reduced)

    before = check('original', baseline)
    # An innocent-looking partial split can make a nearby angle smaller.
    partial = check('upper only', candidate(True, 16))
    assert partial[0] < before[0]
    # Keep the same number of fan knots as the original local mesh.
    trial = candidate(False, baseline.fan_nodes)
    assert len(trial.xy) == len(baseline.xy)+6
    after = check('paired', trial)
    assert after[0] > before[0] and after[1] <= before[1]
    assert _quality(trial)[2] >= _quality(baseline)[2]


if __name__ == '__main__':
    main()
