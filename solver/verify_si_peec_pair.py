"""Pair-only checks. Requires the pinned GroundTruth and local ngspice."""
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np

from signal_integrity import peec_pair, peec_model
from signal_integrity.spice_runtime import run_spice
from verify_si_board_transient import artwork, settings, api


def sample(asymmetric=False):
    # Three X2 strips with R at y=22 mm and outer legs at y=21 and y=23.
    data = artwork(23.4 if asymmetric else 23.)
    layer = data['files'][0]
    layer['text'] = layer['text'].replace('Y288000', 'Y220000').replace('8.4X0.9', '8.4X0.6')
    return data


def config():
    pair = dict(p='A', n='B', hz=[0., 115e6, 175e6], confirmed=True, rs_p=10., rs_n=10.,
                rl_p=1000., rl_n=1000., rd=120.)
    return dict(settings(), known_terms_only=True, peec=dict(mode='pair', mesh_mm=.1, branches=[], pair=pair))


def matrix(frame, key):
    a = np.array(frame[key])
    return a[:, :, 0]+1j*a[:, :, 1]


def run(data, cfg):
    old = api(data, {k: v for k, v in cfg.items() if k != 'peec'})
    output = api(data, cfg)
    for key in ('waveform', 'baseline', 'matrix', 'known_terms_only', 'omitted'):
        assert output[key] == old[key], key
    report = output['peec']
    assert not report['applied']
    return report


def spice_column(z, f, differential):
    # Realize this coupon's reciprocal Z at ONE frequency. Common return
    # resistor, two private series resistors and physically coupled inductors.
    common = z[0, 1].real
    rp, rn = z.diagonal().real-common
    lp, ln = z.diagonal().imag/(2*np.pi*f)
    k = z[0, 1].imag/(2*np.pi*f*np.sqrt(lp*ln))
    assert min(common, rp, rn, lp, ln) > 0 and abs(k) < 1
    ep, en = ('0.5 0', '0.5 180') if differential else ('1 0', '1 0')
    deck = f"""Coupled loop verification
Vp sp ret DC 0 AC {ep}
Vn sn ret DC 0 AC {en}
Rret ret 0 {common}
Rsp sp a 10
Rsn sn b 10
Rp a c {rp}
Rn b d {rn}
Lp c p {lp}
Ln d n {ln}
Kpn Lp Ln {k}
Rlp p 0 1000
Rln n 0 1000
Rd p n 120
.save v(p) v(n)
.ac lin 1 {f} {f}
.end
"""
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work/'circuit.cir').write_text(deck, encoding='ascii')
        (work/'spinit').write_text('set filetype=binary\n', encoding='ascii')
        status = run_spice(['-n', '-b', '-r', 'trace.raw', 'circuit.cir'], work, 30)
        assert status == 0, (work/'spice.log').read_text(errors='replace')
        header, binary = (work/'trace.raw').read_bytes().split(b'Binary:\n', 1)
        names = [line.split()[1] for line in header.decode().rsplit('Variables:', 1)[1].splitlines() if line.strip()]
        values = dict(zip(names, np.frombuffer(binary, dtype=np.complex128), strict=True))
        p, n = values['v(p)'], values['v(n)']
        return [p-n, (p+n)/2]


def geometry():
    start = time.perf_counter()
    symmetric = run(sample(), config())
    assert symmetric['status'] == 'estimated', symmetric['warnings']
    for frame in symmetric['matrices']:
        h = matrix(frame, 'h_mixed')
        assert max(abs(h[0, 1]), abs(h[1, 0])) < 1e-9
        assert frame['min_loss_ohm'] > 0 and frame['reciprocity_ohm'] < 1e-8
        assert max(frame['kcl_A']) < 1e-4
    z = matrix(symmetric['matrices'][0], 'z_ohm')
    # 7 mm by 0.6 mm per rail. Allow point-contact spreading relative to a
    # full-width contact. Identical rails cancel exactly in the second check.
    sheet = 1.724e-8*(1+.00393*35)/35e-6
    np.testing.assert_allclose(z[0, 1], sheet*7/.6, rtol=.06)
    np.testing.assert_allclose(z[0, 0]-2*z[0, 1], sheet*2/.4, atol=1e-11)
    print('PASS shared rails, symmetry, DC sheet resistance, positive loss; %.3f s including transient' %
          (time.perf_counter()-start))
    data, cfg = sample(True), config()
    report = run(data, cfg)
    assert report['status'] == 'estimated', report['warnings']
    cfg['peec']['pair'].update(p='B', n='A')
    reverse = run(data, cfg)
    assert reverse['ports'][0]['net'] == 'B'
    for frame, swapped in zip(report['matrices'], reverse['matrices'], strict=True):
        z = matrix(frame, 'z_ohm')
        h = matrix(frame, 'h_mixed')
        assert min(abs(h[0, 1]), abs(h[1, 0])) > 1e-8
        np.testing.assert_allclose(matrix(swapped, 'z_ohm'), z[::-1, ::-1], atol=1e-10)
        np.testing.assert_allclose(matrix(swapped, 'h_mixed'), h*[[1, -1], [-1, 1]], atol=1e-10)
        if frame['frequency_Hz']:
            for j in range(2):
                column = spice_column(z, frame['frequency_Hz'], j == 0)
                np.testing.assert_allclose(h[:, j], column, atol=1e-9, rtol=1e-7)
            print('PASS asymmetric, swap and ngspice R/L/K', frame['frequency_Hz'], abs(h[0, 1]), abs(h[1, 0]))


def guards():
    cfg, data = config(), sample()
    pair = cfg['peec']['pair']
    for invalid in [dict(confirmed=1), dict(hz=[]), dict(hz=[1, 1]), dict(hz=[5e8+1]),
                    dict(hz=list(range(9))), dict(hz=[False]), dict(p='B'), dict(rs_p=-1),
                    dict(rl_p=0.), dict(rd=None), dict(rs_p='open')]:
        opts = dict(cfg['peec'], pair=dict(pair, **invalid))
        rejected = api(data, dict(cfg, peec=opts))['peec']
        assert rejected['status'] == 'fallback' and 'matrices' not in rejected, invalid
    with patch.object(peec_model, 'backend', side_effect=ImportError('missing')):
        assert 'missing' in run(data, cfg)['warnings'][0]
    broken = sample()
    layer = broken['files'][0]
    layer['text'] = layer['text'].replace('D10*X150000Y210000D03*',
        '%ADD12R,3.4X0.6*%%ADD13R,2X0.01*%D12*X125000Y210000D03*X175000Y210000D03*')
    with np.testing.assert_raises_regex(ValueError, '铜网分离'):
        api(broken, cfg)
    # Now physically continuous, but a 10 µm bridge missed by the PEEC grid.
    layer['text'] = layer['text'].replace('X175000Y210000D03*', 'X175000Y210000D03*D13*X150000Y210100D03*')
    coarse = config()
    coarse['peec']['mesh_mm'] = .2
    assert '断开' in run(broken, coarse)['warnings'][0]
    assert '重叠' in run(artwork(), cfg)['warnings'][0]
    flipped = config()
    flipped['receivers'][0]['port'].update(ref_start='JR_2', ref_end='JR_1')
    assert '同向' in run(data, flipped)['warnings'][0]
    flipped['receivers'][0]['port'].update(ref_start='JR_1', ref_end='JR_2', start='JB_2', end='JB_1')
    assert '方向' in run(data, flipped)['warnings'][0]
    alternate = config()
    alternate['receivers'][0].update(reference='E')
    alternate['receivers'][0]['port'].update(ref_start='JE_1', ref_end='JE_2')
    assert '同一参考网' in run(data, alternate)['warnings'][0]
    for z in (np.array([[1., 1.], [0., 1.]]), np.array([[1., 2.], [2., 1.]])):
        with np.testing.assert_raises(ValueError):
            peec_pair.loaded(z, pair)
    z = np.array([[2+1j, .2j], [.2j, 1+1j]])
    opened = peec_pair.loaded(z, dict(pair, rl_p='open', rl_n='open', rd='open'))
    np.testing.assert_allclose(matrix(opened, 'h_mixed'), np.eye(2))
    np.testing.assert_allclose(matrix(opened, 'loop_A_per_V'), 0)
    assert abs(matrix(opened, 'zm_ohm')[0, 0] - (3+1.6j)) < 1e-12
    finite = config()
    finite.update(engine='ngspice', periodic=False, duration_ns=200., step_ns=.5)
    finite['sources'][0]['stimulus'] = dict(voltage=dict(kind='dc', value=1.),
                                            current=dict(kind='pwl', points=[[0., 0.], [200., .1]]))
    preview = run(data, finite)
    assert preview['status'] == 'estimated'
    np.testing.assert_allclose(matrix(preview['matrices'][0], 'z_ohm'),
                               matrix(run(data, cfg)['matrices'][0], 'z_ohm'))
    print('PASS invalid inputs, direction, overlap, missing backend, fallback, passivity, open circuit')


if __name__ == '__main__':
    geometry()
    guards()
