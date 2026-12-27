"""Synthetic checks of run_submodel's window policy, independent of the PDE solve."""
from unittest.mock import patch

import submodel as sm


def window(*reasons, status='converged', names=('A',), power=2., error=-1e-9):
    return dict(quality=dict(reasons=list(reasons)), outer_feedback=dict(status=status),
                sources=list(names), energy=dict(steady=dict(input_W=power, error_W=error)))


def check(rounds, expected, strategy='adaptive', *, unchanged=False, full=False):
    cfg = dict(window_strategy=strategy, adaptive=strategy != 'adaptive', max_margin_trials=2)

    def plan(d, ctx, margin, *_):
        n = 0 if margin == 2 or unchanged else len(rounds) - 1
        return [dict(c_left=i * 10, c_right=i * 10 + 4 + n, r_bot=0, r_top=5,
                     cut_edges_count=0 if full else 1) for i in range(len(rounds[n]))]

    with patch.object(sm, '_prepare_global_network', return_value=dict(w=40, h=20)), \
            patch.object(sm, '_plans', side_effect=plan), \
            patch.object(sm, '_solve_windows', side_effect=rounds) as solve:
        result = sm.run_submodel(dict(cell=1, submodel=cfg), margin_mm=2)
    assert solve.call_count == len(rounds)
    assert solve.call_args_list[0].args[2] == (40 if strategy == 'full_board' else 2)
    assert result is rounds[-1][0]
    assert result['stop_reason'] == expected, (result['stop_reason'], expected)
    assert result['window_strategy'] == strategy
    assert result['refinement_status'] == dict(fixed_complete='fixed_single', full_board_complete='full_board',
        extreme_temp_fuse='fused_stopped', thermal_runaway_risk='fused_stopped').get(expected, expected)
    return result['margin_trials']


def run():
    for issue in ('energy', 'limit_exceeded', 'power_feedback', 'picard', 'transient'):
        expected = 'not_converged' if issue in ('picard', 'transient') else 'review_stopped'
        for extra in ((), ('cut_flux',)):
            check([[window(*extra), window(issue)]], expected)
    check([[window('energy', 'transient')]], 'not_converged')
    check([[window('energy', status='thermal_runaway_risk'), window('extreme_temp_fuse')]], 'extreme_temp_fuse')
    check([[window('source_resolution')]], 'converged')
    for strategy in ('fixed', 'full_board'):
        check([[window('energy', 'cut_flux')]], strategy + '_complete', strategy)
        check([[window(status='thermal_runaway_risk')]], 'thermal_runaway_risk', strategy)
    trials = check([[window('cut_flux'), window(names=('B',), power=3., error=2e-9)],
                    [window(names=('A', 'B'), power=5.)]], 'converged')
    assert [t['sources'] for t in trials] == [[['A'], ['B']], [['A', 'B']]]
    assert [t['input_W'] for t in trials] == [[2., 3.], [5.]]
    assert [t['error_W'] for t in trials] == [[-1e-9, 2e-9], [-1e-9]]
    assert trials[1]['margin_mm'] == 3.2
    check([[window('seam_temperature')], [window('cut_flux')]], 'max_trials_reached')
    check([[window('cut_flux')], [window('energy')]], 'review_stopped')
    check([[window('cut_flux')]], 'window_full_board', full=True)
    skipped = check([[window('cut_flux')]], 'window_unchanged', unchanged=True)[-1]
    assert skipped['skipped'] and 'input_W' not in skipped
    return {'seam_status': 'pass'}


if __name__ == '__main__':
    print(run())
