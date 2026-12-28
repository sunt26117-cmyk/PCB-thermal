"""Optional next-step control for a single continuous thermal load segment."""
import math

import numpy as np


class ThermalClock:
    # Curvature indicator, not an upper bound on Crank-Nicolson truncation error.
    target = .01

    def __init__(self, log):
        self.stats = log.setdefault('auto_time_step', dict(
            target_K=self.target, max_indicator_K=0., over_target=0, floor_hits=0, steps=0))
        self.slope = self.previous_dt = self.suggested = None
        self.subdivided = False

    def intervals(self, start, end, base, snapshot_cap):
        limit = min(4*base, snapshot_cap if snapshot_cap is not None else math.inf)
        t = start
        while t < end:
            # The recommendation already includes growth from the last accepted
            # step. Do not multiply it again when the stage spacing doubles.
            h = self.suggested if self.suggested is not None else base
            if not self.subdivided and h < base/8:
                self.stats['floor_hits'] += 1
                h = base/8
            h = min(h, limit)
            remaining = end-t
            if remaining <= h + 8*math.ulp(end):
                h = remaining
            if not math.isfinite(h) or t+h <= t or self.stats['steps'] >= 20000:
                raise ValueError('自动时间步无法推进或超过 20000 步')
            yield h
            t = end if h == remaining else t+h

    def accepted(self, before, after, dt, subdivided):
        # Includes every thermal DOF (board, junctions and auxiliary nodes).
        slope = (after-before)/dt
        factor = 1.
        if self.slope is not None:
            indicator = float(np.max(np.abs(slope-self.slope))) * dt**2/(dt+self.previous_dt)
            if not math.isfinite(indicator):
                raise ValueError('自动时间步曲率指标非有限')
            self.stats['max_indicator_K'] = max(self.stats['max_indicator_K'], indicator)
            self.stats['over_target'] += int(indicator > self.target)
            # Quantize 0.8 * sqrt(target/indicator) for operator reuse.
            if indicator <= .16*self.target:
                factor = 2.
            elif indicator > self.target:
                factor = .5
        self.subdivided = subdivided
        self.suggested = dt * (.5 if subdivided else factor)
        self.slope, self.previous_dt = slope, dt
        self.stats['steps'] += 1
