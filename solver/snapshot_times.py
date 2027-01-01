"""Plan snapshot times without materialising an unbounded dense schedule."""
import math


def frame_label(t, key_marks):
    """bounded_times preserves the actual event keys, even for close events."""
    stamp = f'{t*1000:.12g} ms' if 0 < t < 1 else f'{t:.12g} s'
    return f'{stamp} ({key_marks[t]})' if t in key_marks else stamp


def bounded_times(total_dur, req_step, key_marks, cap):
    if not (math.isfinite(total_dur) and math.isfinite(req_step) and total_dur > 0 and req_step > 0):
        raise ValueError('快照时长与间隔须为有限正数')
    marks = {0., float(total_dur)}
    marks.update(float(t) for t in key_marks if 0 < t < total_dur)
    if len(marks) > cap:
        raise ValueError('关键时刻数量超出快照内存限额')
    tol = min(req_step/4, max(1.e-6, 1.e-4 * min(req_step, total_dur)))
    # Only build the exact requested list when its length is bounded.
    if total_dur/req_step <= cap:
        times = marks.copy()
        for i in range(1, 1+int(total_dur/req_step)):
            t = i * req_step
            if all(abs(t-m) > tol for m in marks):
                times.add(t)
        if len(times) <= cap:
            return sorted(times), False

    # Key instants remain exact. Fill the largest remaining gaps first,
    # spacing the quota approximately uniformly, even for subnormal steps.
    times = sorted(marks)
    counts = [1] * (len(times)-1)
    for _ in range(cap-len(times)):
        j = max(range(len(counts)), key=lambda k: (times[k+1]-times[k])/counts[k])
        counts[j] += 1
    for a, b, n in zip(times, times[1:], counts):
        marks.update(a+(b-a)*i/n for i in range(1,n))
    return sorted(marks), True
