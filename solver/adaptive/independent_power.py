"""Compile the desktop's left-held multistage watts into an edge-aligned BE grid."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Schedule:
    names: tuple
    energy: tuple
    # Each record is (physical end time, integration step, ordered source watts).
    intervals: tuple

    @property
    def mean(self):
        # A convex average cannot exceed the validated upper bound. At the
        # endpoint, e.g. 1000 W for .0013 s, division can add one ULP.
        return tuple(min(1000., e / self.intervals[-1][0]) for e in self.energy)

    def metadata(self):
        return dict(names=list(self.names), interpolation='left_hold',
                    reference='time_mean', initial='ambient',
                    mean_W=list(self.mean), energy_J=list(self.energy),
                    total_J=math.fsum(self.energy), steps=[])


def _number(value, limit):
    return type(value) in (int, float) and 0 <= value <= limit and math.isfinite(value)


def compile_schedule(d):
    """No sort, implicit missing sources, extension, compression or cycle averaging."""
    rows = d.get('multistage')
    steps = d.get('steps')
    if type(steps) is not int or not 4 <= steps <= 60:
        raise ValueError('P3 每段须为 4–60 个整数步')
    if not isinstance(rows, (list, tuple)) or len(rows) < 2 or (len(rows)-1)*steps > 600:
        raise ValueError('P3 需要起始行与结束行，总步数不可超过 600，请核对时间点和每段步数')
    sources = d.get('sources')
    if (not isinstance(sources, (list, tuple)) or not 1 <= len(sources) <= 24 or
            any(not isinstance(r, (tuple, list)) or len(r) != 7 or not isinstance(r[0], str)
                or not r[0].strip() or not _number(r[6], 1000) for r in sources)):
        raise ValueError('P3 多段工况需要有效的热源及额定功率')
    names = tuple(r[0] for r in sources)
    if len(set(names)) != len(names):
        raise ValueError('P3 多段热源名称重复')
    events = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {'t', 'powers'}:
            raise ValueError(f'P3 多段第 {i+1} 行需要时间和各热源功率')
        t, watts = row['t'], row['powers']
        if not _number(t, 100000) or (t != 0 if not i else t <= events[-1][0]):
            raise ValueError('P3 时间须从 0 s 开始、严格递增且不超过 100000 s')
        if not isinstance(watts, dict) or set(watts) != set(names):
            raise ValueError(f'P3 第 {i+1} 行须按真实名称完整指定所有热源，关闭的热源请填 0 W')
        if not all(_number(value, 1000) for value in watts.values()):
            raise ValueError('P3 各热源功率须为有限的 0–1000 W，不能使用电压或电流')
        events.append((float(t), tuple(float(watts[name]) for name in names)))
    grid = []
    joules = [[] for _ in names]
    for (start, power), (end, _) in zip(events, events[1:]):
        duration = end-start
        dt = duration/steps
        if dt < 1.e-12 or math.ulp(end) > dt*1.e-4:
            raise ValueError('P3 时间步过短或相对记录时长无法精确表示，请缩短记录或减少每段步数')
        for col, p in zip(joules, power):
            col.append(p*duration)
        for i in range(1, steps+1):
            # Give the factorization a single exact dt within each segment.
            # Force the final timestamp to the original knot without accumulation.
            grid.append((end if i == steps else start+i*dt, dt, power))
    energy = tuple(map(math.fsum, joules))
    if any(e == 0 and any(p[j] for _,p in events[:-1]) for j,e in enumerate(energy)):
        raise ValueError('P3 输入能量低于可表示范围')
    return Schedule(names, energy, tuple(grid))
