"""P3 fixed-geometry, fixed-property 2 s pulse convergence on a local PCB archive.

No production dispatch, no external upload. One explicit thermal session per
mesh; repeated dt tests start from ambient and retain only verified operators.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import shapely as s
from adaptive.hybrid_fem import sampling
from adaptive.nonmatching_session import IndependentSession
from pcbthermal.memory import peak_rss_bytes
from verify_nonmatching_real import prepare_fixture


def probe_layout(d, options, n=13):
    """Fixed physical samples, independent of refinement. P10 fully on top copper."""
    probes = [list(row) for row in d["probes"]]
    x, y = probes[0][2:4]
    probes.append(["P10_Q2", 1, x+10., y, 1., 1.])
    points, counts = [], []
    for name, layer, x, y, w, h in probes:
        assert layer == 1
        xx, yy = np.meshgrid(x + ((np.arange(n)+.5)/n-.5)*w,
                             y + ((np.arange(n)+.5)/n-.5)*h)
        coords = np.column_stack((xx.ravel(), yy.ravel()))
        valid = s.contains_xy(options["domain"], *coords.T)
        valid &= s.distance(options["domain"].boundary, s.points(coords)) > 1.e-6
        if name == "P10_Q2":
            area = s.box(x-w/2, y-h/2, x+w/2, y+h/2)
            assert area.intersection(options["copper"][0]).area >= w*h*(1-1.e-9)
            assert valid.all()
        assert valid.sum() > 0
        points.append(coords[valid])
        counts.append(int(valid.sum()))
    return [r[0] for r in probes], points, counts


def digest(options, points):
    """Physical CAD geometry digest, deliberately excludes mesh pitch/algorithm."""
    h = hashlib.sha256()
    for g in [options["domain"], *options["copper"], *(x[1] for x in options["sources"])]:
        h.update(g.wkb)
    for key in ("vias", "passive_vias"):
        h.update(np.asarray(options[key],dtype=np.float64).tobytes())
    h.update(np.asarray([w for _,_,w in options["sources"]],dtype=np.float64).tobytes())
    for p in points:
        h.update(p.tobytes())
    return h.hexdigest()


def run(board, pitch, dts, out):
    start = perf_counter()
    options, d, fixture, backend, geom_pitch, _ = prepare_fixture(
        pitch, compact=True, controls=True, arcs=True, fast_match=True,
        board_path=board, spatial_workers=4, mesh_workers=3, geometry_pitch=.8)
    backend.close()
    # Use only the first MOS (Q2) at 1 W. Retain all known physical
    # footprints in the mesh and protection inputs, including inactive MOS.
    assert len(options["sources"]) == 6 and d["probes"][0][0]=="P_Q2"
    options["sources"] = [(k,r,1. if j==0 else 0.)
                          for j,(k,r,_) in enumerate(options["sources"])]
    names, points, counts = probe_layout(d, options)
    report = dict(fixture=fixture,pitch_mm=pitch,geometry_pitch_mm=geom_pitch,
                  geometry_hash=digest(options,points),ambient_C=d["ambient"],
                  source="Q2",source_W=1.,sample_names=names,sample_counts=counts,
                  p10_distance_mm=10.,p10_copper_fraction=1.,
                  prep_s=perf_counter()-start,runs=[])
    with IndependentSession(coarse_mm=10.) as session:
        sampler = None
        for dt in dts:
            n = int(round(2./dt))
            assert abs(n*dt-2.)<1.e-10
            prev = None
            t0 = perf_counter()
            conv_J = 0.
            history = []
            for i in range(1,n+1):
                res = session.solve(**options,dt=dt,previous=prev)
                model = session._solver.model  # private test instrumentation only
                if sampler is None:
                    mesh = model.meshes[0]
                    W = sampling(mesh,np.concatenate(points))
                    assert np.allclose(np.asarray(W.sum(axis=1)).ravel(),1.,rtol=0.,atol=1.e-12)
                    sampler = W.tocsr()
                    starts = np.r_[0,np.cumsum(counts)]
                    report.update(thermal_dofs=res.stats["thermal_dofs"],nnz=res.stats["nnz"],
                                  capacity_J_K=float(model.C.sum()))
                values = sampler@res.field[:sampler.shape[1]]
                field = [float(values[a:b].mean()) for a,b in zip(starts[:-1],starts[1:])]
                storage = float(model.C@res.rise)
                conv_J += dt*float(model.g@res.rise)
                energy = storage + conv_J - i*dt
                assert abs(energy)<3.e-7,energy
                stats=res.stats
                assert not stats.get("fallbacks") and all(x in ("pardiso","superlu") for x in stats["actual"])
                if i>1:
                    assert stats["assembly_reused"] and stats["matrix_reused"] and stats["numeric_reuses"]==4
                row=dict(t_s=i*dt,rise_K=field,peak_rise_K=float(res.field.max()),
                         storage_J=storage,rejected_J=conv_J,energy_error_J=energy,
                         step_s=stats["elapsed_s"],cg_s=stats["cg_s"],
                         residual=stats["residual"],balance_W=stats["balance_W"],
                         iterations=stats["iterations"],numeric_builds=stats["numeric_builds"],
                         numeric_reuses=stats["numeric_reuses"],actual=stats["actual"])
                history.append(row)
                if i==1 or i==n or i%max(1,round(.5/dt))==0:
                    print(f"pitch={pitch} dt={dt} t={i*dt:.3f} s "
                          f"P10={field[-1]:.9g} K iterations={stats['iterations']} "
                          f"step={stats['elapsed_s']:.3f}s energy={energy:.2e}J",flush=True)
                prev=res
            run=dict(dt_s=dt,elapsed_s=perf_counter()-t0,steps=n,
                     peak_RSS_MiB=peak_rss_bytes()/2**20,history=history)
            report["runs"].append(run)
            # Checkpoint after each full independently restarted pulse.
            out.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    print("PASS P3 pulse",pitch,dts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--board",type=Path,required=True)
    p.add_argument("--pitch",type=float,required=True)
    p.add_argument("--dt",type=float,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("Use a new output file")
    run(a.board,a.pitch,a.dt,a.out)

