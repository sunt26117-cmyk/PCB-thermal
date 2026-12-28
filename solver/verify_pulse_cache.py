"""Compare identical electrothermal pulses with stage reuse disabled/enabled."""
import argparse
from unittest.mock import patch

import numpy as np
from nonlinear_step import PicardStepper


def compare(data, fine=False, dynamic=False):
    from electrical.coupling import run_electrical
    original = PicardStepper.__init__

    def uncached(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._cache_stage = False

    with patch.object(PicardStepper, '__init__', uncached):
        ref = run_electrical(data, fine=fine)
    result = run_electrical(data, fine=fine)
    for r in (ref, result):
        e = r['electrical']
        print(e['peak_C'], e['max_drop_mV'], e['performance'], flush=True)
        assert e['resolved'] and e['performance']['trial_count'] == 1
    for k in ('peak_C', 'max_drop_mV', 'margin_K'):
        np.testing.assert_allclose(result['electrical'][k], ref['electrical'][k], atol=1e-9, rtol=0)
    for k in ('t', 'z', 'aux'):
        np.testing.assert_allclose(result[k], ref[k], atol=1e-9, rtol=0)
    log = result['nonlinear_log']['transient']
    assert log['matrix_builds'] + log.get('matrix_reuses', 0) == log['iterations']
    assert (log.get('matrix_reuses', 0) == 0) == dynamic
    assert log['max_balance_W'] < 1e-6
    assert ref['nonlinear_log']['transient']['matrix_builds'] == log['iterations']
    assert result['electrical']['thermal_mesh'] == ('full_fine' if fine else 'board')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--board', action='store_true')
    parser.add_argument('--fine', action='store_true')
    args = parser.parse_args()
    if args.board:
        import verify_gerber
        from verify_stage4_v24 import BOARD, ports
        d = verify_gerber.fixture(BOARD.read_bytes(), .1)[0]
        d.update(width=100., height=100., layers=4, cell=1.25, runMode='pulse', heat=5., cool=0.,
                 steps=12, mode='load', fields=False, submodel=dict(fine_cell_mm=.5),
                 electrical=dict(enabled=True, action='coupled', current_A=20., pixel_mm=.1,
                                 cell_mm=1., ports=ports('VIN'), maps=False, alpha_per_K=.00393))
        compare(d, args.fine)
    else:
        from verify_adaptive import coupled_payload
        d, cfg = coupled_payload(False, 'pulse', cell=.5)
        d.update(submodel=dict(fine_cell_mm=.25))
        compare(d, fine=True)
        d.update(nonlinear=dict(enabled=True, autoNaturalConv=True))
        compare(d, dynamic=True)
