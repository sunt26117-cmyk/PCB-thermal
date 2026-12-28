"""Conservative full Picard steps for the optional steady pulse reference."""
import numpy as np
from nonlinear_step import solve_steady_picard


class RetryReference(Exception):
    pass


def eligible(data, net, load, native_stats):
    return (native_stats is not None and load is not None
            and data['electrical'].get('fast_pulse_reference') is True
            and not data.get('sources') and not data.get('heatsinkBlocks')
            and (data.get('environment') or {}).get('mode','bare')=='bare'
            and not hasattr(load.circuit, 'members')
            and not net.boundary.variable and net.boundary.law is None
            and data.get('runMode')=='pulse'
            and data['electrical'].get('action','coupled')=='coupled')


def try_reference(initial, power, config, ambient, step, check, load, stats):
    """The current is prescribed. Reject strong feedback or a near-limit reference.

    Use the ordinary Picard convergence, balance, deferred correction and fuse
    checks. Only the relaxation changes. The caller can restart from the cold
    state. Keep the DC iterate cache separate from transient initialisation.
    """
    from copy import copy
    previous = np.inf
    result = None
    limit = min(load.limit, float(config.get('tLimitC',175.)))
    margin = max(1., 10.*float(config.get('tolT',.02)))
    circuit = load.circuit
    cached = load.last_power, load.last_drop
    meta = stats['reference'] = dict(accepted=False, attempted_iterations=0)

    def checked_step(theta, iteration):
        meta['attempted_iterations'] = iteration
        out = step(theta, iteration)
        candidate = out['theta_new']
        # Limit susceptibility to electrothermal runaway. The 10% resistivity
        # excursion is an eligibility filter, never a convergence tolerance.
        rise = float(np.max(candidate))
        if rise+ambient >= limit-margin:
            raise RetryReference('near limit')
        if rise > 25. or abs(float(circuit.alpha))*float(np.max(np.abs(candidate))) > .1:
            raise RetryReference('strong copper feedback')
        return out

    def checked_balance(theta, p, dt, dp, info):
        nonlocal previous
        if dt > previous*.85:
            raise RetryReference('insufficient contraction')
        previous = dt
        return check(theta,p,dt,dp,info)

    load.circuit = copy(circuit)
    try:
        result = solve_steady_picard(initial,power,dict(config,relax=1.),ambient,
                                     checked_step,checked_balance)
        if not result['converged'] or result['status'] != 'converged':
            raise RetryReference(result['status'])
        meta['accepted'] = True
        return result
    except (RetryReference, ValueError) as err:
        meta['retry_reason'] = str(err)[:160]
        return None
    finally:
        load.circuit = circuit
        load.last_power, load.last_drop = cached
