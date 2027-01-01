"""Bracket a thermal/voltage constraint using independent cold-start simulations."""
import math

from .topology import integer, number, require


def _predict(trials, drop_limit):
    """Estimate constraint crossings from two solved currents.

    For a fixed linear thermal network with prescribed DC, sqrt(rise) and
    terminal drop are proportional to current. With temperature feedback
    only use this as a local secant model. Never report a predicted bound.
    """
    if not all(t['resolved'] for t in trials):
        return None
    bg = trials[0]['peak_C']
    limit = trials[0]['limit_C']
    if limit <= bg or (drop_limit is not None and drop_limit <= 0):
        return None
    a, b = sorted(trials[-2:], key=lambda row: row['current_A'])
    if not all(t['limit_C'] == limit and t['peak_C'] >= bg for t in (a,b)):
        return None
    curves = [('temperature', *(math.sqrt((t['peak_C']-bg)/(limit-bg)) for t in (a,b)))]
    if drop_limit is not None:
        curves.append(('drop', a['max_drop_mV']/drop_limit, b['max_drop_mV']/drop_limit))
    estimates = []
    for kind, left, right in curves:
        if not (0 <= left < right and math.isfinite(right) and right-left > 1e-12):
            return None
        value = a['current_A'] + (1-left)*(b['current_A']-a['current_A'])/(right-left)
        if not math.isfinite(value) or value <= 0:
            return None
        estimates.append((value, kind))
    return min(estimates)


def search(evaluate, settings, rated, circuit=None, *, allow_response=False, project=None, net=None):
    ceiling = number(settings.get('max_A', max(10., rated*4)), .001, 1e6, '搜索电流上界')
    joint = hasattr(circuit, 'rated_currents')
    if joint:
        require(settings.get('fixed_ratio') is True and rated == circuit.rated_currents[0] > 0,
                '多网络反推需要固定比例和明确主网络基准')
        require(all(0 < ceiling/rated*amps <= 1e6 for amps in circuit.rated_currents),
                '按固定比例换算后某路超过电流上限，请降低主网络搜索上界')
    tolerance = number(settings.get('tolerance_A', .1), 1e-6, 1e6, '电流容差')
    budget = integer(settings.get('max_trials', 16), 3, 64, '最大试算次数')
    trials = []
    lo = hi = None
    requested = settings.get('response_model') is True
    model = requested and allow_response
    fallback_reason = None if allow_response else 'device_sources'
    predictions = []
    pending = []
    drop_limit = getattr(circuit, 'cfg', {}).get('drop_limit_mV')
    option = (project or {}).get('electrical', {}).get('thermal_rom')
    accelerator = None
    if isinstance(option, dict) and option.get('enabled') is True:
        from ampacity_rom import Search
        accelerator = Search(project, net, budget)
    if (model or accelerator) and drop_limit is not None:
        drop_limit = number(drop_limit, 0, 1e12, '压降上限')

    def result(status, reason):
        failing = next((t for t in reversed(trials) if t['current_A'] == hi and t['resolved']
                        and t.get('method', 'full') == 'full'), {})
        bounds = dict(status=status, reason=reason, trials=trials, lower_A=lo, upper_A=hi,
                    first_exceeded=failing.get('first_exceeded'),
                    allowable_A=lo if status == 'bracketed' else None,
                    margin_A=lo-rated if status == 'bracketed' else None)
        if requested:
            bounds['response_model'] = dict(eligible=bool(allow_response), proposals=predictions,
                                            attempted_trials=len(trials), fallback_reason=fallback_reason,
                                            verified_trials=sum(bool(t['resolved']) for t in trials
                                                                if t.get('method', 'full') == 'full'))
        if joint:
            bounds.update(fixed_ratio=True, networks=[])
            for name, amps, c in zip(circuit.names, circuit.rated_currents, circuit.members):
                row = dict(name=name, rated_A=amps, ratio=amps/rated,
                           current_profile=c.cfg.get('current_profile', []))
                for key in ('lower_A', 'upper_A', 'allowable_A'):
                    row[key] = None if bounds[key] is None else bounds[key]/rated*amps
                bounds['networks'].append(row)
        if accelerator:
            accelerator.finish(bounds)
        return bounds

    if accelerator and accelerator.enabled:
        # Both methods propose unverified currents. Only one may schedule trials.
        if requested:
            fallback_reason = 'ampacity_rom'
        status, reason, lo, hi = accelerator.run(evaluate, trials, ceiling, tolerance, rated, drop_limit)
        return result(status, reason)

    current = 0.
    suspect = None
    for _ in range(budget):
        outcome = evaluate(current)
        trials.append(dict(current_A=current, **outcome))
        if not outcome['resolved']:
            model = False
            fallback_reason = 'unresolved'
            pending.clear()
            # A failed nonlinear iteration supplies neither a pass nor a proven fail.
            if lo is None:
                return result('undetermined', '背景工况未收敛')
            suspect = current
            if current-lo <= tolerance:
                return result('undetermined', '未收敛或触发熔断，无法确认上界')
            current = .5*(lo+current)
            continue
        if model:
            keys = ('peak_C', 'max_drop_mV') if drop_limit is not None else ('peak_C',)
            for old in trials[:-1]:
                small, large = (old, outcome) if old['current_A'] < current else (outcome, old)
                if any(small[k] > large[k] + max(1e-8, 1e-9*abs(large[k])) for k in keys):
                    pending.clear()
                    model = False
                    fallback_reason = 'nonmonotone_response'
                    break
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
        # Keep ordinary bisection when every remaining solve is needed.
        # At most two pairs of proposals, each followed by a real solve.
        if model and 2 <= len(trials) < budget:
            upper = hi if hi is not None else ceiling
            left = budget-len(trials)
            if hi is not None and hi-lo > tolerance * (2**max(0, left-1)):
                continue
            if not pending and len(predictions) < 2:
                pred = _predict(trials, drop_limit)
                if pred is None:
                    model = False
                    fallback_reason = 'invalid_slope'
                    continue
                center, kind = pred
                if center > ceiling and hi is None:
                    pending = [ceiling]
                else:
                    pending = [center-.45*tolerance, center+.45*tolerance]
                predictions.append(dict(estimate_A=center, constraint=kind, tested_A=[]))
            while pending:
                candidate = pending.pop(0)
                if ((lo < candidate < upper or (hi is None and candidate == ceiling))
                        and all(t['current_A'] != candidate for t in trials)):
                    current = candidate
                    predictions[-1]['tested_A'].append(candidate)
                    break
    return result('undetermined', '已达到试算次数上限')
