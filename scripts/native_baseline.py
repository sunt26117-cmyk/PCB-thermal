"""Record the Windows native baseline from an isolated Git revision."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType, SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
THREADS = {
    "MKL_NUM_THREADS": "2",
    "OMP_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "2",
    "PCB_THERMAL_NATIVE_64BIT": "1",
    "PCB_THERMAL_DISABLE_PARDISO": "0",
}
PROBES = ("pardiso", "geometry", "quadtree", "full_fine")


def report(name, **metrics):
    print(name, json.dumps(metrics, ensure_ascii=False, allow_nan=False), flush=True)


def peak_rss_bytes():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def pardiso_probe():
    import numpy as np
    import psutil
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    import shapely
    from pypardiso import PyPardisoSolver
    from threadpoolctl import threadpool_info

    from pcbthermal.fvm import _PardisoFactor, solver_backend_name

    report(
        "Environment",
        python=platform.python_version(),
        architecture=platform.machine(),
        platform=platform.platform(),
        logical_cpus=psutil.cpu_count(),
        physical_cpus=psutil.cpu_count(logical=False),
        ram_MiB=psutil.virtual_memory().total / 1024**2,
        packages={
            key: version(key) for key in
            ("numpy", "scipy", "shapely", "psutil", "pypardiso", "mkl", "intel-openmp", "threadpoolctl")
        },
        geos=shapely.geos_version_string,
        backend=solver_backend_name(),
    )
    n = 1024
    original = sp.diags([-1., 4., -1.], [-1, 0, 1], shape=(n, n), format="csr")
    changed = sp.diags([-1., 5., -1.], [-1, 0, 1], shape=(n, n), format="csr")
    rhs = np.linspace(.5, 2., n)
    tolerance_K = 1e-6
    factor = _PardisoFactor(original, mtype=2)
    observed = factor.solve(rhs)
    expected = splu(original.tocsc()).solve(rhs)
    error = float(np.max(np.abs(observed - expected)))
    report(
        "PardisoWrapper", n=n, mtype=factor._solver.mtype,
        solve_phase=factor._solver.phase, mkl_library=factor._solver.libmkl._name,
        max_delta_K=error, tolerance_K=tolerance_K,
    )
    if error > tolerance_K:
        raise AssertionError("Pardiso wrapper and SuperLU exceeded the tolerance")
    report("ThreadPools", libraries=threadpool_info())
    del factor

    if version("pypardiso") != "0.4.7":
        raise RuntimeError("Pardiso phase probe requires pypardiso 0.4.7")
    solver = PyPardisoSolver(mtype=2)
    upper = sp.triu(original, format="csr")
    updated = sp.triu(changed, format="csr")
    upper.sort_indices()
    updated.sort_indices()
    np.testing.assert_array_equal(updated.indptr, upper.indptr)
    np.testing.assert_array_equal(updated.indices, upper.indices)
    try:
        for case, full, entries, phases in (
            ("initial", original, upper, (11, 22, 33)),
            ("same_structure_new_values", changed, updated, (22, 33)),
        ):
            for phase in phases:
                started = perf_counter()
                solver.set_phase(phase)
                observed = solver._call_pardiso(entries, rhs)
                report("PardisoPhase", case=case, phase=phase, seconds=perf_counter() - started)
            error = float(np.max(np.abs(observed - splu(full.tocsc()).solve(rhs))))
            report("PardisoDelta", case=case, max_delta_K=error, tolerance_K=tolerance_K)
            if error > tolerance_K:
                raise AssertionError(f"Pardiso phase probe exceeded tolerance in {case}")
    finally:
        started = perf_counter()
        solver.free_memory(everything=True)
        report("PardisoRelease", phase=-1, seconds=perf_counter() - started)


def geometry_probe():
    import numpy as np
    from shapely import STRtree, area, box, buffer, intersection, length, linestrings, points

    seed = 692
    rng = np.random.default_rng(seed)
    polygons = buffer(
        points(rng.uniform(1, 99, (4000, 2))), rng.uniform(.08, .9, 4000), quad_segs=16,
    )
    x, y = np.meshgrid(np.arange(0., 100., 2.), np.arange(0., 100., 2.))
    x = x.ravel()
    y = y.ravel()
    cells = box(x, y, x + 2, y + 2)
    starts = np.concatenate((
        np.column_stack((x[x > 0], y[x > 0])),
        np.column_stack((x[y > 0], y[y > 0])),
    ))
    along_y = np.count_nonzero(x > 0)
    ends = starts.copy()
    ends[:along_y, 1] += 2
    ends[along_y:, 0] += 2
    edges = linestrings(np.stack((starts, ends), axis=1))
    durations = []
    for run in range(6):
        started = perf_counter()
        tree = STRtree(polygons)
        built = perf_counter()
        cell_ids, area_ids = tree.query(cells)
        edge_ids, width_ids = tree.query(edges)
        queried = perf_counter()
        areas = area(intersection(cells[cell_ids], polygons[area_ids]))
        widths = length(intersection(edges[edge_ids], polygons[width_ids]))
        ended = perf_counter()
        times = (built - started, queried - built, ended - queried, ended - started)
        report(
            "ShapelyRun", run=run, warmup=run == 0,
            build_ms=times[0]*1000, query_ms=times[1]*1000,
            intersection_ms=times[2]*1000, total_ms=times[3]*1000,
        )
        if run:
            durations.append(times)
    reference = float(area(polygons).sum())
    error = abs(float(areas.sum()) - reference) / reference
    build, query, intersection_time, total = np.median(durations, axis=0) * 1000
    report(
        "ShapelyMedian", seed=seed, board_mm=[100, 100], polygons=len(polygons),
        cells=len(cells), shared_edges=len(edges), area_candidates=len(areas),
        width_candidates=len(widths), area_relative_error=error, width_sum_mm=float(widths.sum()),
        build_ms=build, query_ms=query, intersection_ms=intersection_time, total_ms=total,
    )
    if error > 1e-10:
        raise AssertionError("Synthetic per-polygon intersections did not preserve area")


def v15_probe(mode):
    from pcbthermal.fvm import solver_backend_name
    from verify_adaptive import v15

    if sys.platform == "win32":
        # V15 reads ru_maxrss in KiB on non-macOS hosts. Windows exposes an
        # equivalent process lifetime working-set watermark through psutil.
        resource = ModuleType("resource")
        resource.RUSAGE_SELF = 0

        def getrusage(who):
            if who != resource.RUSAGE_SELF:
                raise ValueError("Only process-self measurements are available")
            return SimpleNamespace(ru_maxrss=peak_rss_bytes() / 1024)

        resource.getrusage = getrusage
        sys.modules["resource"] = resource

    report("V15Backend", backend=solver_backend_name(), mode=mode)
    v15(mode)


def run_probe(name, source, output):
    cmd = [sys.executable, "-X", "utf8", "-B", "-u", str(SCRIPT), "--source", str(source), "--probe", name]
    with (output / f"{name}.stdout.txt").open("wb") as stdout, (output / f"{name}.stderr.txt").open("wb") as stderr:
        started = perf_counter()
        child = subprocess.run(cmd, cwd=source, env=os.environ | THREADS, stdout=stdout, stderr=stderr)
        record = dict(probe=name, command=cmd, exit_code=child.returncode, wall_seconds=perf_counter() - started)
    report("Process", **record)
    return record


def run_baseline(revision, output):
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"], cwd=ROOT, text=True,
    ).strip()
    archive_cmd = ["git", "archive", "--format=tar", commit, "solver", "fixtures"]
    metadata = dict(
        recorded_at=datetime.now(timezone.utc).isoformat(), revision=commit, archive_command=archive_cmd,
        command=[sys.executable, *sys.orig_argv[1:]], environment=THREADS, processes=[],
    )
    with (output / "git-archive.stderr.txt").open("wb") as stderr:
        archive = subprocess.check_output(archive_cmd, cwd=ROOT, stderr=stderr)
    with TemporaryDirectory(prefix="pcb-thermal-native-baseline-") as staging:
        source = Path(staging)
        with tarfile.open(fileobj=io.BytesIO(archive)) as exported:
            exported.extractall(source, filter="data")
        for probe in PROBES:
            metadata["processes"].append(run_probe(probe, source, output))
    (output / "commands.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return int(any(probe["exit_code"] for probe in metadata["processes"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="069113e", help="Git commit sampled by the baseline")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--probe", choices=PROBES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        if args.source is None:
            parser.error("--probe requires --source")
        sys.path.insert(0, str(args.source / "solver"))
        if args.probe == "pardiso":
            pardiso_probe()
        elif args.probe == "geometry":
            geometry_probe()
        else:
            v15_probe(args.probe)
        report("PeakMemory", peak_RSS_MiB=peak_rss_bytes() / 1024**2)
        return 0
    if args.out is None:
        parser.error("--out is required")
    return run_baseline(args.revision, args.out.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
