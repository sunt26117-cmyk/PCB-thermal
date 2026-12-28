"""Exercise the four-terminal SI solver, including the real BLDC Gerber import.

Run python -B solver/verify_si_ground.py. Add --convergence for a four-mesh
comparison and different return path. No output files or UI are required.
"""
import argparse
import copy
import json
import math
from pathlib import Path

import shapely as s

import engine
import intake
import signal_integrity as si
from signal_integrity.ground import solve_ground
from verify_si_geometry import payload


def reject(fn, expected):
    try:
        fn()
    except ValueError as exc:
        assert expected in str(exc), (expected, str(exc))
    else:
        raise AssertionError(f"accepted invalid input: {expected}")


def point(x, y=5., layer=0, **kwargs):
    return dict(x=x, y=y, layer=layer, **kwargs)


def copper(*polygons, vias=(), layers=()):
    return dict(width_mm=20., height_mm=10., nets={"GND": polygons}, pins={"GND":[]},
                vias={"GND": vias}, via_layers={"GND": layers})


def compare(value, reference):
    assert math.isclose(value, reference, rel_tol=1e-8, abs_tol=1e-10), (value,reference)


def checks(result):
    assert result["action"] == "ground"
    assert result["kcl_error_A"] < 1e-7
    assert result["power_error_W"] < 1e-9
    assert result["drive_mOhm"] > 0.
    json.dumps(result, allow_nan=False)


def strip():
    d = dict(cu=[35], plate=20, thick=1.6)
    cfg = dict(net="GND", source=point(.1,w_mm=.2,h_mm=2), sink=point(19.9,w_mm=.2,h_mm=2),
               positive=point(6), negative=point(14), current_A=5)
    board = copper(s.box(0,4,20,6))

    def solve(**overrides):
        result = solve_ground(d,board,dict(cfg,**overrides))
        checks(result)
        return result

    ref = 1.724e-8*.008/(.002*35e-6)*1e3
    for h in (3., 1., .5, .25):
        r = solve(mesh_mm=h)
        compare(r["transfer_mOhm"],ref)
        compare(r["offset_mV"],ref*5)
        compare(r["drive_mOhm"],ref*19.6/8)

    r = solve()
    moved = solve(positive=point(7.183),negative=point(13.941))
    assert r["nodes"] == moved["nodes"] and r["triangles"] == moved["triangles"]
    compare(moved["drive_mOhm"],r["drive_mOhm"])
    compare(moved["transfer_mOhm"],ref*(13.941-7.183)/8)
    compare(solve(positive=point(14),negative=point(6))["transfer_mOhm"],-ref)
    compare(solve(source=cfg["sink"],sink=cfg["source"])["transfer_mOhm"],-ref)
    compare(solve(positive=point(14))["transfer_mOhm"],0)
    compare(solve(current_A=0)["offset_mV"],0)
    compare(solve(current_A=-5)["offset_mV"],-5*ref)
    compare(solve(temperature_C=80)["transfer_mOhm"],ref*(1+.00393*60))
    compare(solve(sink=point(4.,w_mm=.2,h_mm=2))["offset_mV"],0)
    for bad, expected in [
        (dict(net="other"),"单一铜网"), (dict(positive="foreign"),"唯一命中"),
        (dict(negative=point(16,7)),"所选网铜面"), (dict(negative=point(9,layer=1)),"层号"),
        (dict(source=cfg["sink"]),"重叠"), (dict(current_A=float("nan")),"回流变化"),
        (dict(mesh_mm=0),"网格"), (dict(contact_mm=-1),"接触直径"),
        (dict(positive=point(float("inf"))),"X mm"), (dict(temperature_C=True),"铜温")
    ]:
        reject(lambda:solve(**bad),expected)
    reject(lambda:solve_ground(dict(d,cu=[35,35]),board,cfg),"厚度和顺序")
    reject(lambda:solve_ground(d,copper(s.box(0,0,500,500)),dict(cfg,mesh_mm=.25)),"网格预算")

    # Air slot much narrower than the mesh. Reconnect it using only a 20-um neck.
    split = s.union_all([s.box(0,4,9.9,6),s.box(10.1,4,20,6)])
    reject(lambda:solve_ground(d,copper(split),cfg),"未导通")
    neck = split.union(s.box(9.8,4.99,10.2,5.01))
    narrow = solve_ground(d,copper(neck),cfg)
    checks(narrow)
    assert narrow["drive_mOhm"] > r["drive_mOhm"] + 4.
    print("SI strip, current sign, passive probes, 20 um bridge and invalid contacts OK")


def barrel():
    pad = s.box(0,0,10,10).difference(s.Point(5,5).buffer(.25,quad_segs=24))
    # The two internal foils are isolated from this barrel. The wall spans
    # directly between the mid-planes of the two contacted outer layers.
    board = copper(pad,s.Polygon(),s.Polygon(),pad,vias=[(5,5,.5)],layers=[[0,3]])
    d = dict(cu=[35]*4,plate=20,thick=1.6,gaps=[.25,.96,.25])
    cfg = dict(net="GND",source=point(5),sink=point(5,layer=3),
               positive=point(5),negative=point(5,layer=3),current_A=5)
    r = solve_ground(d,board,cfg)
    checks(r)
    ref = 1.724e-5*1.565/(math.pi*(.5-.02)*.02)*1000
    compare(r["transfer_mOhm"],ref)
    compare(r["drive_mOhm"],ref)
    compare(solve_ground(d,board,dict(cfg,positive=point(6),negative=point(8,layer=3)))["transfer_mOhm"],ref)
    reject(lambda:solve_ground(d,board,dict(cfg,positive=point(5,layer=1))),"未连接")
    reject(lambda:solve_ground(d,board,dict(cfg,sink=point(5))),"不能重合")
    reject(lambda:solve_ground(dict(d,gaps=[.2]*3),board,cfg),"板厚")
    reject(lambda:solve_ground(d,board,dict(cfg,source=point(5.3))),"覆盖")
    print("SI plated wall area, antipad and stackup checks OK")


def api_cache():
    d = dict(payload(),cu=[35,35],plate=20,thick=1.6)
    cfg = dict(action="ground",net="A",source="J_1",sink="K_1",positive="J_1",negative="K_1")
    si._recent = None

    def request(data, settings):
        return engine.run(dict(data,signal_integrity=settings))["signal_integrity"]

    initial = request(d,dict(action="inspect"))
    assert not initial["geometry_reused"]
    initial["nets"][0]["pins"].clear()
    initial["layers"].clear()
    assert request(d,dict(action="inspect"))["nets"][0]["pins"]
    a = request(d,cfg)
    checks(a)
    assert a["geometry_reused"]
    compare(a["transfer_mOhm"],1.724e-5*1.565/(math.pi*(.5-.02)*.02)*1000)
    assert request(d,dict(action="pair",aggressor="A",victim="B"))["geometry_reused"]
    reject(lambda:request(d,dict(cfg,positive="J_2")),"唯一命中")
    # An unconnected board cannot displace the last successful geometry.
    reject(lambda:request(dict(d,drill=None),cfg),"单一铜网")
    assert request(d,cfg)["geometry_reused"]
    changed = copy.deepcopy(d)
    changed["parts"]["J"]["pins"][-1][-1] = "new-net"
    renamed = request(changed,dict(action="inspect"))
    assert not renamed["geometry_reused"] and "new-net" in [n["name"] for n in renamed["nets"]]
    assert not request(dict(changed,plate=25),cfg)["geometry_reused"]
    assert si._geometry_key(dict(d,extra="A"*(si._MAX_KEY_BYTES+1))) is None
    reject(lambda:request(d,dict(action="unknown")),"未知")
    print("SI engine dispatch, cache immutability, failed-request and metadata checks OK")


def bldc(convergence=False):
    path = Path(__file__).resolve().parents[1]/"fixtures/gerber/Gerber_无刷驱动_2026-12-25.zip"
    # Application import defaults. These are model inputs, not measured dimensions.
    d = dict(intake.archive(path.read_bytes()),cu=[70,35,35,70],plate=20,
             thick=1.6,gaps=[.1968,.9964,.1968])
    cfg = dict(action="ground",net="GND",source="R1_1",sink="P4_2",positive="U7_4",
               negative="H4_7",current_A=5,temperature_C=20,contact_mm=.4,mesh_mm=1.)

    def solve(**params):
        r = engine.run(dict(d,signal_integrity=dict(cfg,**params)))["signal_integrity"]
        checks(r)
        assert r["via_count"] == 76
        print("BLDC",params,r["nodes"],"nodes",r["transfer_mOhm"],"mOhm",r["offset_mV"],"mV")
        return r

    base = solve()
    assert .03 < base["transfer_mOhm"] < .04 and 1 < base["drive_mOhm"] < 1.2
    if convergence:
        coarse = solve(mesh_mm=.75)
        middle = solve(mesh_mm=.5)
        fine = solve(mesh_mm=.4)
        assert abs(fine["transfer_mOhm"]/middle["transfer_mOhm"]-1)<.01
        assert abs(fine["transfer_mOhm"]/coarse["transfer_mOhm"]-1)<.05
        assert abs(fine["transfer_mOhm"]/base["transfer_mOhm"]-1)<.05
        compare(solve(positive="H4_7",negative="U7_4")["transfer_mOhm"],-base["transfer_mOhm"])
        compare(solve(source="P4_2",sink="R1_1")["transfer_mOhm"],-base["transfer_mOhm"])
        assert solve(sink="C7_2")["transfer_mOhm"] < 0
    reject(lambda:solve(negative="H4_9"),"唯一命中")
    print("BLDC SI transfer and cross-network rejection OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--convergence",action="store_true")
    args = parser.parse_args()
    strip()
    barrel()
    api_cache()
    bldc(args.convergence)
