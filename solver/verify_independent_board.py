"""P3 desktop contract, plus an independent physical-probe BLDC reference."""
import json
import sys

import numpy as np
import engine
from adaptive.independent_board import validate
from verify_pure_tree_native import project


def check(d):
    r = engine.run(d)
    json.dumps(r, allow_nan=False)
    stats = r['independent_thermal']
    assert stats['active'] and not stats['fallback']
    assert stats['max_residual'] < 1e-7 and stats['peak_energy_error_J'] < 1e-7
    solves = stats['solves']
    assert not solves[0]['assembly_reused']
    assert all(x['assembly_reused'] for x in solves[1:])
    assert all(x['matrix_reused'] for x in solves[2:])
    meta = r['fields_meta']
    images = np.frombuffer(engine.LAST_FIELD_BYTES, '<f4').reshape(
        meta['moments'], meta['layers'], meta['ny'], meta['nx'])
    assert np.all(np.nanmax(images, axis=(2,3)) > 0)
    print('P3', d['runMode'], stats['backend'], stats['layer_vertices'], stats['max_residual'])
    return r


def synthetic():
    d = project('pulse')
    d.update(independent_thermal=dict(pitch_mm=1.2), submodel={}, fields=True, steps=4, heat=2, cool=0)
    for change in (dict(ecu=True), dict(contacts=[1]), dict(pads=[1]), dict(packages=[1]),
                   dict(nonlinear=dict(radiation=dict(enabled=True))), dict(nonlinear=dict(enabled=True)),
                   dict(electrical=dict(enabled=True)), dict(runMode='periodic'), dict(cool=1),
                   dict(independent_thermal=dict(pitch_mm=.01)), dict(steps=61), dict(waveform=True), dict(unknown_boundary=1),
                   dict(environment=dict(mode='metal')), dict(thermal_rom=dict(enabled=True))):
        try:
            validate(dict(d, **change))
        except ValueError:
            continue
        raise AssertionError(change)
    a = check(d)
    assert a['z'][0] == [[0.,0.]] and a['t'][-1] == 2.
    d['sources'][0][-1] *= 2
    b = check(dict(d, runMode='steady'))
    np.testing.assert_allclose(b['steady'], 2*np.array(a['steady']), rtol=1.e-7)


def bldc():
    from verify_nonmatching_real import prepare_fixture
    from benchmark_auto_hybrid import project as board
    from adaptive.nonmatching_session import IndependentSession
    from adaptive.hybrid_fem import sampling
    d = board(False)
    d.update(independent_thermal=dict(pitch_mm=.6), submodel={}, auto_hybrid=False,
             fields=True, steps=8, heat=2, cool=0, runMode='pulse',
             probes=[['P10',1,17.5,47.5,1.,1.]])
    r = check(d)
    opts, _, _, backend, *_ = prepare_fixture(.6,compact=True,controls=True,arcs=True,
                                              fast_match=True,spatial_workers=4,mesh_workers=2)
    backend.close()
    assert len(opts['sources']) == 1
    k, area, _ = opts['sources'][0]
    opts['sources'] = [(k, area, 1.)]
    with IndependentSession(coarse_mm=10.) as session:
        ref = session.solve(**opts)
        mesh = session.model.meshes[0]
        pts = np.array([(17.5+i/13,47.5+j/13) for i in range(-6,7) for j in range(-6,7)])
        op = sampling(mesh,pts)
        def probe(step):
            return (op @ step.field[:len(mesh.xy)]).mean()
        np.testing.assert_allclose(probe(ref), r['steady'][0][0], atol=1.e-8)
        prev = None
        for row in r['z'][1:]:
            prev = session.solve(**opts, dt=.25, previous=prev)
            np.testing.assert_allclose(probe(prev), row[0][0], atol=1.e-8)
        print('BLDC P10 steady, 2 s rise (K)', probe(ref), probe(prev))


if __name__ == '__main__':
    synthetic()
    if '--bldc' in sys.argv:
        bldc()
