"""Bracket a thermal/voltage constraint using independent cold-start simulations."""
import math

from .topology import integer, number


def search(evaluate, settings, rated):
    ceiling = number(settings.get('max_A', max(10., rated*4)), .001, 1e6, '搜索电流上界')
    tolerance = number(settings.get('tolerance_A', .1), 1e-6, 1e6, '电流容差')
    budget = integer(settings.get('max_trials', 16), 3, 64, '最大试算次数')
    trials = []
    lo = hi = None

    def result(status, reason):
        failing = next((t for t in trials if t['current_A'] == hi and t['resolved']), {})
        return dict(status=status, reason=reason, trials=trials, lower_A=lo, upper_A=hi,
                    first_exceeded=failing.get('first_exceeded'),
                    allowable_A=lo if status == 'bracketed' else None,
                    margin_A=lo-rated if status == 'bracketed' else None)

    current = 0.
    suspect = None
    for _ in range(budget):
        outcome = evaluate(current)
        trials.append(dict(current_A=current, **outcome))
        if not outcome['resolved']:
            # A failed nonlinear iteration supplies neither a pass nor a proven fail.
            if lo is None:
                return result('undetermined', '背景工况未收敛')
            suspect = current
            if current-lo <= tolerance:
                return result('undetermined', '未收敛或触发熔断，无法确认上界')
            current = .5*(lo+current)
            continue
        if any((old['current_A'] < current and old['exceeded'] and not outcome['exceeded'])
               or (old['current_A'] > current and not old['exceeded'] and outcome['exceeded'])
               for old in trials[:-1] if old['resolved']):
            return result('undetermined', '发现非单调响应')
        if outcome['exceeded']:
            if current == 0:
                hi = 0.
                return result('background_exceeded', '零电流背景已超限')
            hi = current
        else:
            lo = current
            if current == ceiling:
                return result('ceiling_reached', '搜索上界内尚未超限')
        if hi is not None and hi-lo <= tolerance:
            return result('bracketed', '已获得满足电流容差的通过和超限区间')
        if current == 0:
            current = min(ceiling, rated or ceiling/10)
        elif hi is not None or suspect is not None:
            upper = min(v for v in (hi, suspect) if v is not None)
            current = .5*(lo+upper)
        else:
            current = min(ceiling, lo*2)
        if len(trials) == 2 and trials[1]['resolved']:
            # Only seed the next trial with I² scaling. Verify all bounds nonlinearly.
            test = trials[1]
            baseline = trials[0]['peak_C']
            rise = test['peak_C'] - baseline
            if rise > 0 and test['limit_C'] > baseline:
                estimate = test['current_A'] * math.sqrt((test['limit_C']-baseline)/rise)
                if lo < estimate < (hi or ceiling):
                    current = estimate
    return result('undetermined', '已达到试算次数上限')
