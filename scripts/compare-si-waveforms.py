#!/usr/bin/env python3
"""离线核对 SI 波形与示波器 CSV。只按指定零点换算，保留原始极性。"""
import argparse
import csv
import io
import json
import math
import sys
from array import array
from bisect import bisect_left, bisect_right
from decimal import Decimal, DecimalException

NS = {"s": 10**9, "ms": 10**6, "us": 1000, "ns": 1}
MV = {"V": 1000, "mV": 1, "uV": 0.001}


def number(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("要求有限数值")
    return value


def read_trace(stream, options=None):
    """Keep only timestamps and the receiver channel(s), even for multi-source CSV."""
    rows = csv.reader(stream, strict=True)
    header = [name.strip() for name in next(rows, [])]
    if not header or len(set(header)) != len(header) or "" in header:
        raise ValueError("CSV 表头缺失、空白或重复")
    if options is None:
        names = header[:-1] if header[-1] == "baseline_mV" else header
        drive = names[1:-4]
        if names != ["time_ns", "total_mV"] and (not names or names[0] != "time_ns"
                or names[-4:] != ["capacitive_mV", "inductive_mV", "common_mV", "total_mV"]
                or not drive or (drive != ["drive_V", "drive_A"]
                                 and drive != [f"source_{i+1}_mV" for i in range(len(drive))])):
            raise ValueError("需要从单路或多路指定受扰端导出的波形 CSV")
        time, zero, scale, gain = "time_ns", 0, 1, 1
        channels = {"total_mV": ("total_mV", 0)}
        if "baseline_mV" in header:
            channels["baseline_mV"] = ("baseline_mV", 0)
    else:
        time, zero = options.time_column, Decimal(options.time_zero)
        scale, gain = NS[options.time_unit], MV[options.voltage_unit]
        channels = {"total_mV": (options.channel, options.voltage_zero)}
        if options.baseline_channel is not None:
            channels["baseline_mV"] = (options.baseline_channel, options.baseline_zero)
    selected = [time] + [name for name, _ in channels.values()]
    if len(set(selected)) != len(selected):
        raise ValueError("时间列和各电压通道必须分开指定")
    for name in selected:
        if name not in header:
            raise ValueError(f"CSV 缺少列 {name}")
    t = array("d")
    values = {key: array("d") for key in channels}
    columns = [(values[key], header.index(name), ref) for key, (name, ref) in channels.items()]
    ti = header.index(time)
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"CSV 第 {rows.line_num} 行列数不符")
        try:
            # Subtract trigger time in decimal before conversion to avoid losing a
            # shared endpoint when timestamps are expressed in seconds.
            stamp = number((Decimal(row[ti]) - zero) * scale if options else row[ti])
            if t and stamp <= t[-1]:
                raise ValueError("时间须严格递增")
            t.append(stamp)
            for series, i, ref in columns:
                series.append(number((number(row[i]) - ref) * gain))
        except (ValueError, DecimalException, OverflowError) as exc:
            raise ValueError(f"CSV 第 {rows.line_num} 行数据无效 ({exc})") from exc
    return t, values


def summarize(t, values, args, label):
    lo, hi = args.window_ns
    a, b = bisect_left(t, lo), bisect_right(t, hi)
    if not t or t[0] > lo or t[-1] < hi:
        raise ValueError(f"{label}未覆盖整个窗口 [{lo}, {hi}] ns，禁止外推")
    if b - a < 3:
        raise ValueError(f"{label}窗口内只有 {b-a} 点，无法核对尖峰，至少需要 3 点")
    # Include the two sampling intervals straddling the edges of the window.
    start, stop = bisect_right(t, lo) - 1, bisect_left(t, hi)
    gap = max(t[i+1] - t[i] for i in range(start, stop))
    if label == "示波器" and gap > args.max_gap_ns and not math.isclose(gap, args.max_gap_ns):
        raise ValueError(f"示波器最大采样间距 {gap:g} ns 超过指定上限 {args.max_gap_ns:g} ns")
    j = bisect_left(t, args.sample_ns)
    i = j if t[j] == args.sample_ns else j - 1
    weight = (args.sample_ns - t[i]) / (t[j] - t[i]) if i != j else 0
    out = dict(points=b-a, max_gap_ns=gap, sample_bracket_ns=[t[i], t[j]],
               nearest_sample_offset_ns=min(t[i]-args.sample_ns, t[j]-args.sample_ns, key=abs))
    for name, y in values.items():
        k = max(range(a, b), key=lambda r: abs(y[r]))
        out[name] = dict(peak_mV=y[k], peak_abs_mV=abs(y[k]), peak_ns=t[k],
                         polarity="+" if y[k] > 0 else "-" if y[k] < 0 else "0",
                         peak_at_edge=k in (a, b-1),
                         sample_mV=y[i] * (1-weight) + y[j] * weight)
    if "baseline_mV" in values:
        base, total = out["baseline_mV"], out["total_mV"]
        raw = base["peak_abs_mV"]
        out["filter"] = dict(peak_abs_change_mV=total["peak_abs_mV"] - raw,
                             peak_reduction_pct=100*(1-total["peak_abs_mV"]/raw) if raw else None,
                             sample_change_mV=total["sample_mV"] - base["sample_mV"])
    return out


def window_error(left, right, channel, window):
    """Integrate the difference of two piecewise linear traces at their joint knots.

    No resampling grid or automatic delay/gain fit. Clipped end segments
    count with their actual durations, independent of export sample density.
    """
    lo, hi = window
    t, x = left[0], left[1][channel]
    s, y = right[0], right[1][channel]
    i, j = bisect_right(t, lo) - 1, bisect_right(s, lo) - 1

    def at(times, values, k, stamp):
        f = (stamp-times[k]) / (times[k+1]-times[k])
        return (1-f)*values[k] + f*values[k+1]

    start = peak_at = lo
    previous = peak = at(s, y, j, lo) - at(t, x, i, lo)
    mean = square = 0.
    count = 0
    while start < hi:
        end = min(t[i+1], s[j+1], hi)
        current = at(s, y, j, end) - at(t, x, i, end)
        weight = (end-start)/(hi-lo)
        mean += weight*(previous+current)/2
        square += weight*(previous**2 + previous*current + current**2)/3
        if abs(current) > abs(peak):
            peak, peak_at = current, end
        i += int(end == t[i+1])
        j += int(end == s[j+1])
        previous, start = current, end
        count += 1
    return dict(segments=count, mean_mV=number(mean), rmse_mV=number(math.sqrt(square)),
                max_abs_mV=abs(peak), worst_signed_mV=peak, worst_ns=peak_at)


def compare(sim, scope, args):
    if not args.window_ns[0] <= args.sample_ns <= args.window_ns[1] or args.window_ns[0] >= args.window_ns[1]:
        raise ValueError("窗口须有正长度并包含指定采样时刻")
    if args.max_gap_ns <= 0:
        raise ValueError("最大采样间距须为正数")
    if (args.baseline_channel is None) != (args.baseline_zero is None):
        raise ValueError("未滤波对照须同时指定通道和电压零点")
    predicted = read_trace(sim)
    model = summarize(*predicted, args, "仿真")
    if args.baseline_channel is not None and "baseline_mV" not in model:
        raise ValueError("导出文件中没有未滤波对照 baseline_mV")
    captured = read_trace(scope, args)
    measured = summarize(*captured, args, "示波器")
    diff = {}
    for key in ("total_mV", "baseline_mV"):
        if key in measured:
            x, y = model[key], measured[key]
            diff[key] = {field: y[field] - x[field] for field in
                         ("peak_mV", "peak_abs_mV", "peak_ns", "sample_mV")}
            diff[key]["same_polarity"] = x["polarity"] == y["polarity"]
            diff[key]["window"] = window_error(predicted, captured, key, args.window_ns)
    if "filter" in measured:
        diff["filter"] = {key: measured["filter"][key] - model["filter"][key]
                          for key in ("peak_abs_change_mV", "sample_change_mV")}
    return dict(status="diagnostic_only", settings=vars(args), simulation=model, scope=measured,
                scope_minus_simulation=diff)


def parser():
    p = argparse.ArgumentParser(description=__doc__, epilog="仅用 --self-test 可运行离线合成 CSV 自测。")
    p.add_argument("--sim", required=True, help="接收端导出波形 CSV，使用 total_mV")
    p.add_argument("--scope", required=True, help="UTF-8 示波器 CSV")
    p.add_argument("--time-column", required=True, help="示波器时间列名")
    p.add_argument("--time-unit", required=True, choices=NS)
    p.add_argument("--time-zero", required=True, help="对应仿真零时刻的示波器时间，原单位")
    p.add_argument("--channel", required=True, help="示波器受扰端电压列名")
    p.add_argument("--voltage-unit", required=True, choices=MV)
    p.add_argument("--voltage-zero", required=True, type=number, help="零扰动电压，原单位")
    p.add_argument("--baseline-channel", help="未装滤波器时的受扰端对照列名")
    p.add_argument("--baseline-zero", type=number, help="对照通道零扰动电压，原单位")
    p.add_argument("--window-ns", nargs=2, required=True, type=number, metavar=("START", "END"))
    p.add_argument("--sample-ns", required=True, type=number, help="相对共同零点的采样时刻")
    p.add_argument("--max-gap-ns", required=True, type=number, help="可接受的示波器最大采样间距")
    return p


def self_test():
    if not __debug__:
        raise SystemExit("自测需要启用 Python 断言，请移除 -O。")
    single = ("time_ns,drive_V,drive_A,capacitive_mV,inductive_mV,common_mV,total_mV,baseline_mV\r\n"
              "0,0,0,0,0,0,0,0\r\n1,24,5,3,-1,1,3,10\r\n2,24,5,1,-1,1,1,2\r\n")
    multi = ("time_ns,source_1_mV,source_2_mV,capacitive_mV,inductive_mV,common_mV,total_mV\r\n"
             "0,0,0,0,0,0,0\r\n1,5,-2,3,-1,1,3\r\n2,3,-2,1,-1,1,1\r\n")
    capture = ("Time,CH1,CH2\n1,1,1\n1.0005,1.002,0.999\n"
               "1.001,1.012,0.998\n1.0015,1.006,0.996\n1.002,1,1\n")
    flags = ("--sim single.csv --scope scope.csv --time-column Time --time-unit us --time-zero 1 "
             "--channel CH2 --voltage-unit V --voltage-zero 1 --window-ns 0 2 "
             "--sample-ns 1.25 --max-gap-ns 0.5").split()
    pair = ["--baseline-channel", "CH1", "--baseline-zero", "1"]

    def run(data, scope=capture, more=()):
        args = parser().parse_args([*flags, *more])
        return compare(io.StringIO(data), io.StringIO(scope), args)

    result = run(single, more=pair)
    assert run("time_ns,total_mV,baseline_mV\n0,0,0\n1,3,10\n2,1,2\n", more=pair) == result
    delta = result["scope_minus_simulation"]["total_mV"]
    assert not delta["same_polarity"] and delta["peak_ns"] == 0.5
    assert math.isclose(delta["peak_abs_mV"], 1) and math.isclose(delta["sample_mV"], -5.5)
    assert math.isclose(result["scope"]["filter"]["peak_reduction_pct"], 200/3)
    assert result["simulation"]["filter"]["peak_reduction_pct"] == 70
    assert run(multi)["scope_minus_simulation"] == {"total_mV": delta}
    assert "filter" not in run(single)["scope"]
    # A triangular residual of height 2 mV. Only the scope sees the apex,
    # and the model has a redundant point on the descending edge.
    triangle = "Time,CH1,CH2\n1,1,1\n1.0005,1,1.001\n1.001,1,1.002\n1.0015,1,1.001\n1.002,1,1\n"
    flat = "time_ns,total_mV\n0,0\n0.35,0\n1.6,0\n2,0\n"
    err = run(flat, triangle)["scope_minus_simulation"]["total_mV"]["window"]
    assert math.isclose(err["mean_mV"], 1) and math.isclose(err["rmse_mV"], 2/math.sqrt(3))
    assert err["worst_ns"] == 1 and math.isclose(err["max_abs_mV"], 2)
    inside = run(flat.replace("1.6,0", "1.2,0\n1.4,0"), triangle, ["--window-ns", ".25", "1.75"])
    assert math.isclose(inside["scope_minus_simulation"]["total_mV"]["window"]["mean_mV"], 1.25)
    for data, text, extra, reason in [
        ("baseline_mV\n", capture, [], "需要从单路"),
        ("time_ns,partial_total_mV\n", capture, [], "需要从单路"),
        (single, capture, ["--window-ns", "0", "3"], "未覆盖"),
        (single, capture.replace("1.002,1,1\n", ""), [], "示波器未覆盖"),
        (single, capture, ["--max-gap-ns", "0.4"], "采样间距"),
        (single, capture, ["--sample-ns", "3"], "采样时刻"),
        (single, capture.replace("1.0015", "1.001"), [], "严格递增"),
        (single, capture.replace("0.999", "NaN"), [], "有限数值"),
        (single, capture.replace("CH1", "CH2"), [], "重复"),
        (single, capture, ["--channel", "Time"], "分开"),
        (multi, capture, pair, "baseline_mV"),
        (multi, capture, ["--window-ns", "1", "2"], "至少需要"),
    ]:
        try:
            run(data, text, extra)
        except ValueError as exc:
            assert reason in str(exc), exc
        else:
            raise AssertionError(reason)
    print("单路、多路合成 CSV 自测完成。未使用实测数据。")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return
    args = parser().parse_args()
    try:
        with open(args.sim, encoding="utf-8-sig", newline="") as sim, \
             open(args.scope, encoding="utf-8-sig", newline="") as scope:
            report = compare(sim, scope, args)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, DecimalException, OSError, OverflowError, csv.Error) as exc:
        raise SystemExit(f"无法核对波形，{exc}") from exc


if __name__ == "__main__":
    main()
