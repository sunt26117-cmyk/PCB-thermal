"""Compare local P3 pulse reports without mixing geometry, units or time grids."""
import argparse,json
from pathlib import Path
import numpy as np

TIMES=(.1,.5,1.,2.)
FLOOR_K=.05

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def take(report,dt):
    return next(x for x in report["runs"] if np.isclose(x["dt_s"],dt,rtol=0.,atol=1e-12))

def arrays(run):
    rows=run["history"]
    return np.round([x["t_s"] for x in rows],9),np.asarray([x["rise_K"] for x in rows]),np.asarray([x["peak_rise_K"] for x in rows])

def pair(name,left,right,names):
    ta,a,pa=arrays(left);tb,b,pb=arrays(right)
    times,ia,ib=np.intersect1d(ta,tb,return_indices=True)
    assert len(times)==min(len(ta),len(tb))
    a,b,pa,pb=a[ia],b[ib],pa[ia],pb[ib]
    delta=np.abs(a-b)
    mask=np.abs(b)>=FLOOR_K
    rel=np.divide(delta,np.abs(b),out=np.full_like(delta,np.nan),where=mask)
    indices=[int(np.flatnonzero(np.isclose(times,t,rtol=0.,atol=1e-9))[0]) for t in TIMES]
    return dict(name=name,common_steps=len(times),max_probe_delta_K=float(delta.max()),
                max_peak_delta_K=float(abs(pa-pb).max()),
                max_relative_above_floor_pct=float(np.nanmax(rel)*100),
                max_p10_delta_K=float(delta[:,-1].max()),
                max_p10_relative_above_floor_pct=float(np.nanmax(rel[:,-1])*100),
                samples=[dict(t_s=t,prior_p10_K=float(a[i,-1]),finer_p10_K=float(b[i,-1]),
                              delta_p10_K=float(delta[i,-1]),max_probe_delta_K=float(delta[i].max()))
                         for t,i in zip(TIMES,indices)],
                final=[dict(probe=n,prior_K=float(x),finer_K=float(y),delta_K=float(z),
                            relative_pct=None if abs(y)<FLOOR_K else float(z/abs(y)*100))
                       for n,x,y,z in zip(names,a[-1],b[-1],delta[-1])])

def main(paths,out,extra=None):
    a,b,c,d=map(read,paths)
    names=b["sample_names"]
    extra_report=read(extra) if extra is not None else None
    board_reports=(a,b,c,d) if extra_report is None else (a,b,c,d,extra_report)
    for x in board_reports:
        for field in ("geometry_hash","ambient_C","source_W","source","sample_names","sample_counts","p10_distance_mm","p10_copper_fraction","geometry_pitch_mm"):
            assert x[field]==b[field],(field,x[field],b[field])
    assert np.isclose(b["capacity_J_K"],d["capacity_J_K"],atol=1e-9,rtol=0)
    coarse,medium,fine=take(a,.05),take(b,.05),take(c,.05)
    output=dict(relative_floor_K=FLOOR_K,notes="All comparisons same geometry and pulse; relative errors below 0.05 K suppressed, not a sensor specification.",
                spatial=[pair("0.8→0.6 mm, dt=0.05 s",coarse,medium,names),pair("0.6→0.4 mm, dt=0.05 s",medium,fine,names)],
                temporal=[pair("dt=0.1→0.05 s, mesh=0.6 mm",take(b,.1),medium,names),pair("dt=0.05→0.025 s, mesh=0.6 mm",medium,take(d,.025),names)],
                model=[dict(pitch_mm=x["pitch_mm"],dofs=x["thermal_dofs"],nnz=x["nnz"],capacity_J_K=x["capacity_J_K"]) for x in (a,b,c)],
                acceptance=[dict(pitch_mm=x["pitch_mm"],dt_s=r["dt_s"],steps=r["steps"],elapsed_s=r["elapsed_s"],peak_RSS_MiB=r["peak_RSS_MiB"],
                                max_energy_error_J=max(abs(row["energy_error_J"]) for row in r["history"]),
                                max_residual=max(row["residual"] for row in r["history"]),
                                max_balance_W=max(row["balance_W"] for row in r["history"])) for x in (a,b,c,d) for r in x["runs"]])
    if extra_report is not None:
        x=extra_report
        output["spatial"].append(pair("0.4→0.3 mm, dt=0.05 s",fine,take(x,.05),names))
        output["model"].append(dict(pitch_mm=x["pitch_mm"],dofs=x["thermal_dofs"],nnz=x["nnz"],capacity_J_K=x["capacity_J_K"]))
        for r in x["runs"]:
            output["acceptance"].append(dict(pitch_mm=x["pitch_mm"],dt_s=r["dt_s"],steps=r["steps"],elapsed_s=r["elapsed_s"],peak_RSS_MiB=r["peak_RSS_MiB"],
                                             max_energy_error_J=max(abs(row["energy_error_J"]) for row in r["history"]),
                                             max_residual=max(row["residual"] for row in r["history"]),
                                             max_balance_W=max(row["balance_W"] for row in r["history"])))
    out.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports",type=Path,nargs=4,required=True,help="0.8,0.6 temporal,0.4,0.6 finer temporal")
    p.add_argument("--extra",type=Path,help="Optional 0.3-mm mesh report")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():p.error("Use a new output file")
    main(a.reports,a.out,a.extra)

