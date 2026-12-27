"""Small synthetic checks of the active I-ring diagnostic; no PDE solve."""
import json
from types import SimpleNamespace

import numpy as np
from submodel import _seam_quality


def run():
    info = dict(dx_f=.5, dy_f=2., sub_x0=10., sub_y0=4., pad_l=1, pad_r=1, pad_b=1, pad_t=1)
    active = np.ones((3, 4), dtype=bool)
    steady = np.zeros((2, 3, 4))
    end = np.zeros_like(steady)
    coarse = {key: np.zeros((3, 5, 6)) for key in ('steady_full', 'end_full')}
    recorder = SimpleNamespace(extract_init_fine=lambda field: field)

    def check():
        result = _seam_quality(info, active, steady, end, recorder, coarse)
        json.dumps(result, allow_nan=False)
        return result

    assert check()['seam_location']['phase'] == 'steady_full'  # all-zero tie
    active[0, 1] = False
    steady[0, 0, 1] = steady[1, 1, 1] = 100.  # inactive and interior
    coarse['steady_full'][2] = 200.  # not copper
    steady[0, 1, 0] = 5.
    end[1, 2, 3] = 2.
    coarse['end_full'][1, 3, 4] = 9.
    q = check()
    assert q['seam_samples'] == 9 and q['seam_max_K'] == 7.
    assert q['seam_lengths_mm'] == dict(left=6., right=6., bottom=1.5, top=2.)
    assert q['seam_location'] == dict(phase='end_full', layer=2, x_mm=12.25, y_mm=11.,
                                      sides=['right', 'top'], local_rise_K=2., coarse_rise_K=9., delta_K=-7.)
    for field, bad in [(end, np.nan), (coarse['steady_full'], np.inf)]:
        with np.testing.assert_raises(ValueError):
            field[0, 1, 1 if field is not end else 0] = bad
            check()
        field[0, 1, 1 if field is not end else 0] = 0.
    info.update(pad_r=0, pad_t=0)
    q = check()
    assert q['seam_max_K'] == 5. and q['seam_location']['sides'] == ['left']
    assert q['seam_lengths_mm'] == dict(left=6., right=0., bottom=1.5, top=0.)
    empty = dict(seam_max_K=0., seam_samples=0, seam_location=None,
                 seam_lengths_mm=dict.fromkeys(('left', 'right', 'bottom', 'top'), 0.))
    active[:] = False
    assert check() == empty
    active[:] = True
    info.update(pad_l=0, pad_b=0)
    assert check() == empty


if __name__ == '__main__':
    run()
    print('seam location checks passed')
