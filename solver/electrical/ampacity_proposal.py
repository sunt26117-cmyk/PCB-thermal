"""Suggest one crossing current from completed, fixed-ratio ampacity trials.

The search owns validation, trial budgets and the verified pass/fail bounds.
No estimated current from this module is a certified ampacity.
"""
import math


def _hotspot(row):
    point = row.get('thermal_hotspot') or {}
    return tuple(point.get(key) for key in ('kind', 'name', 'layer', 'x_mm', 'y_mm'))


def _thermal(a, b, baseline):
    """Secant of minimum temperature margin in squared primary current."""
    lo, hi = a['current_A'], b['current_A']
    left, right = a['margin_K'], b['margin_K']
    if left-right <= max(1.e-10, 1.e-9*abs(left)):
        return None
    if right > 0 and lo > 0 and _hotspot(a) != _hotspot(b):
        # Interpolation remains bounded when the limiting site migrates.
        # Extrapolating the slope between two different sites is unreliable.
        return None
    background = baseline['margin_K']
    if (lo > 0 and right < 0 and background-left > 1.e-8 and baseline.get('thermal_hotspot')
            and _hotspot(baseline) == _hotspot(a) == _hotspot(b)):
        # With linear resistivity feedback the extra rise can take the form
        # A I²/(1 - B I²). Multiplying each margin by I²/extra_rise then
        # makes it affine in I². Only use a mild correction inside a bracket.
        ratio = (hi/lo)**2 * (background-left)/(background-right)
        if .5 <= ratio <= 1.5:
            right *= ratio
    return math.sqrt(lo*lo + (hi-lo)*(hi+lo) * (left/(left-right)))


def propose(trials, ceiling, tolerance, drop_limit):
    """Return (estimated primary amps, limiting constraint) or None.

    Use the closest pass/fail pair, or the two largest passing currents for
    limited extrapolation. The first event in time need not be the constraint
    reached at the lowest current. The hottest node need not set the margin.
    """
    try:
        if not (math.isfinite(ceiling) and ceiling > 0 and math.isfinite(tolerance) and tolerance > 0):
            return None
        if drop_limit is not None and not (math.isfinite(drop_limit) and drop_limit > 0):
            return None
        rows = sorted(trials, key=lambda t: t['current_A'])
        if len(rows) < 2 or rows[0]['current_A'] != 0 or rows[0]['exceeded']:
            return None
        first_fail = None
        for i, row in enumerate(rows):
            amps, margin, drop = row['current_A'], row['margin_K'], row['max_drop_mV']
            values = (amps, margin, drop, row['peak_C'], row['limit_C'])
            if (row['resolved'] is not True or not all(math.isfinite(v) for v in values)
                    or amps > ceiling or drop < 0 or row['limit_C'] != rows[0]['limit_C']):
                return None
            failed = margin < 0 or (drop_limit is not None and drop > drop_limit)
            if row['exceeded'] != failed or (not failed and row.get('first_exceeded') is not None):
                return None
            if failed and first_fail is None:
                first_fail = i
            if i:
                prev = rows[i-1]
                if (amps <= prev['current_A'] or (prev['exceeded'] and not failed)
                        or margin > prev['margin_K'] + max(1.e-8, 1.e-9*abs(margin))
                        or (drop_limit is not None and drop < prev['max_drop_mV'] - max(1.e-8, 1.e-9*drop))):
                    return None

        bracketed = first_fail is not None
        a, b = rows[first_fail-1:first_fail+1] if bracketed else rows[-2:]
        lo, hi = a['current_A'], b['current_A']
        if (bracketed and hi-lo <= tolerance) or (not bracketed and hi >= ceiling):
            return None
        candidates = []
        if not bracketed or b['margin_K'] < 0:
            temp = _thermal(a, b, rows[0])
            if temp is not None:
                candidates.append((temp, 'temperature'))
        if drop_limit is not None and (not bracketed or b['max_drop_mV'] > drop_limit):
            delta = b['max_drop_mV'] - a['max_drop_mV']
            if delta > max(1.e-10, 1.e-9*b['max_drop_mV']):
                amps = lo + (hi-lo) * ((drop_limit-a['max_drop_mV'])/delta)
                candidates.append((amps, 'drop'))
        if not candidates:
            return None
        estimate, kind = min(candidates)
        if not math.isfinite(estimate) or estimate <= 0:
            return None
        if bracketed:
            return min(hi, max(lo, estimate)), kind
        if hi <= estimate <= 4*hi:
            return min(estimate, ceiling), kind
    except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
        return None
    return None
